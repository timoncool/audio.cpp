#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/model_spec/metadata.h"
#include "engine/framework/runtime/cache.h"
#include "engine/framework/runtime/partial_text.h"
#include "engine/framework/runtime/session.h"
#include "engine/models/nemotron_asr/frontend.h"
#include "engine/models/nemotron_asr/loader.h"

#include <algorithm>
#include <iostream>

namespace engine::models::nemotron_asr {
NemotronFrontendFeatures extract_stream_tail(const NemotronFrontend & frontend,
    std::vector<float> waveform, int64_t samples_per_chunk);
runtime::StreamEvent transcript_update(runtime::PartialTextPublisher & partials,
    const runtime::Transcript & transcript, const std::vector<runtime::WordTimestamp> & tokens,
    int64_t received, bool final);
void check_stream_cancelled(const runtime::RuntimeCache & cache);
}

using namespace engine;
using namespace engine::models::nemotron_asr;

void compare_parakeet(const std::filesystem::path & v3, const std::filesystem::path & candidate) {
    const assets::GgufMetadata base(v3);
    const assets::GgufMetadata other(candidate);
    const auto architecture = base.require_string("general.architecture");
    if (other.require_string("general.architecture") != architecture)
        throw std::runtime_error("different GGUF architectures; cannot compare tensor names");
    const auto stock = assets::open_tensor_source(v3);
    const auto ultra = assets::open_tensor_source(candidate);
    size_t additions = 0;
    size_t shared = 0;
    for (const auto & tensor : ultra->tensors()) {
        if (stock->has_tensor(tensor.name)) {
            if (stock->require_metadata(tensor.name).shape == tensor.shape) ++shared;
            continue;
        }
        ++additions;
        std::cout << "Additional tensor: " << tensor.name << " " << tensor.dtype;
        for (const auto dim : tensor.shape) std::cout << " " << dim;
        std::cout << '\n';
    }
    if (!shared || !additions)
        throw std::runtime_error("no common backbone or no additional tensors versus v3");
    std::cout << "Shared shapes: " << shared << "; additions: " << additions
              << ". Tensor differences alone do not establish VAD support.\n";
}

void check_recording(const char * package, const char * recording, const std::string & suffix) {
    auto wav = audio::read_wav_f32(std::filesystem::u8path(recording));
    if (wav.channels != 1 || wav.sample_rate != 16000 || wav.samples.empty() || suffix.empty())
        throw std::runtime_error("expected mono 16 kHz speech and its nonempty final phrase");
    const runtime::AudioBuffer input{wav.sample_rate, wav.channels, std::move(wav.samples)};
    auto model = load_nemotron_asr_model(std::filesystem::u8path(package));
    const runtime::TaskSpec task{runtime::VoiceTaskKind::Asr, runtime::RunMode::Streaming};
    auto a = model->create_task_session(task, {});
    auto b = model->create_task_session(task, {});
    auto & first = dynamic_cast<runtime::IStreamingVoiceTaskSession &>(*a);
    auto & second = dynamic_cast<runtime::IStreamingVoiceTaskSession &>(*b);
    first.prepare(runtime::build_preparation_request(input));
    second.prepare(runtime::build_preparation_request(input));
    runtime::TaskRequest request;
    auto cancel = std::make_shared<std::atomic_bool>(false);
    request.cancel_flag = cancel;
    const auto send = [&](runtime::IStreamingVoiceTaskSession & stream, size_t offset, size_t count) {
        const auto end = std::min(input.samples.size(), offset + count);
        return stream.process_audio_chunk({16000, 1, static_cast<int64_t>(offset),
            {input.samples.begin() + offset, input.samples.begin() + end}});
    };
    first.start_stream(request);
    second.start_stream({});
    send(first, 0, 1);
    send(second, 0, 1);
    *cancel = true;
    try {
        first.finalize();
        throw std::runtime_error("cancelled stream finalized");
    } catch (const runtime::TaskCancelled &) {
        *cancel = false;
    }
    const auto run = [&] {
        std::string deltas;
        int finals = 0;
        std::vector<runtime::WordTimestamp> words;
        first.set_stream_event_sink([&](const runtime::StreamEvent & event) {
            if (finals) throw std::runtime_error("event after final");
            if (event.partial_text) deltas += event.partial_text->text;
            if (event.is_final) ++finals;
            if (event.word_timestamps.size() < words.size())
                throw std::runtime_error("settled words removed");
            for (size_t i = 0; i < words.size(); ++i) {
                const auto & current = event.word_timestamps[i];
                if (current.word != words[i].word || current.span.start_sample != words[i].span.start_sample ||
                    current.span.end_sample != words[i].span.end_sample)
                    throw std::runtime_error("settled word changed");
            }
            words = event.word_timestamps;
        });
        first.start_stream(request);
        for (size_t offset = 0; offset < input.samples.size(); offset += 97) {
            auto returned = send(first, offset, 97);
            if (returned.partial_text || !returned.word_timestamps.empty())
                throw std::runtime_error("sink event returned twice");
        }
        auto result = first.finish_stream();
        first.set_stream_event_sink({});
        const auto & text = result.text_output.value().text;
        if (finals != 1 || text != deltas || text.size() < suffix.size() ||
            text.compare(text.size() - suffix.size(), suffix.size(), suffix) != 0 ||
            words.empty() || result.word_timestamps.size() != words.size() ||
            words.back().span.end_sample > static_cast<int64_t>(input.samples.size()))
            throw std::runtime_error("final phrase, deltas or timestamps mismatch");
        return text;
    };
    const auto expected = run();
    send(second, 1, input.samples.size() - 1);
    if (second.finalize().text_output.value().text != expected || run() != expected)
        throw std::runtime_error("session isolation or repeat mismatch");
    std::cout << "Nemotron CPU recording: " << expected << '\n';
}

int main(int argc, char ** argv) try {
    const auto assets = std::make_shared<NemotronASRAssets>();
    const NemotronFrontend frontend(assets);
    const auto & config = assets->config.frontend;
    const auto samples = 32 * config.hop_length + config.win_length;
    std::vector<float> short_tail(257, 0.0f);
    const auto silence = extract_stream_tail(frontend, short_tail, samples);
    short_tail.back() = 0.5f;
    const auto tail = extract_stream_tail(frontend, short_tail, samples);
    if (tail.frames != 32 || tail.values == silence.values)
        throw std::runtime_error("last sample lost in a short window");

    runtime::PartialTextPublisher first, second;
    const auto run = [&] {
        std::vector<runtime::WordTimestamp> tokens;
        runtime::WordTimestamp token;
        token.span = {0, 1280};
        token.word = "one";
        tokens.push_back(token);
        auto start = transcript_update(first, {"one", "en"}, tokens, 1280, false);
        if (start.partial_text.value().text != "one" || !start.word_timestamps.empty())
            throw std::runtime_error("open word committed early");
        if (transcript_update(first, {"one", "en"}, tokens, 1281, false).partial_text)
            throw std::runtime_error("duplicate delta");
        token.span = {1280, 2560};
        token.word = " tw";
        tokens.push_back(token);
        auto next = transcript_update(first, {"one tw", "en"}, tokens, 2560, false);
        if (next.partial_text.value().text != " tw" || next.word_timestamps.size() != 1 ||
            next.word_timestamps.front().word != "one" ||
            next.word_timestamps_update != runtime::WordTimestampsUpdate::ReplaceFinal)
            throw std::runtime_error("wrong settled word");
        token.word = "o";
        token.span = {2560, 3840};
        tokens.push_back(token);
        auto end = transcript_update(first, {"one two", "en"}, tokens, 2561, true);
        if (!end.is_final || end.partial_text.value().text != "o" || first.published() != "one two" ||
            end.word_timestamps.size() != 2 || end.word_timestamps.back().word != "two" ||
            end.word_timestamps.back().span.end_sample != 2561 || second.published() != "other")
            throw std::runtime_error("tail lost, padded or shared");
    };
    transcript_update(second, {"other", "en"}, {}, 1, false);
    run();
    first.reset();
    run();
    runtime::TaskRequest request;
    auto flag = std::make_shared<std::atomic_bool>(true);
    request.cancel_flag = flag;
    runtime::RuntimeCache cache;
    cache.put("nemotron_asr.stream.cancellation", request);
    try {
        check_stream_cancelled(cache);
        throw std::runtime_error("cancellation ignored");
    } catch (const runtime::TaskCancelled &) {
        *flag = false;
    }
    check_stream_cancelled(cache);
    const auto stock = model_spec::model_contract("parakeet_tdt").value();
    if (stock.capabilities.supported_tasks.size() != 1 ||
        stock.capabilities.supported_tasks.front().task != runtime::VoiceTaskKind::Asr ||
        !stock.session_option_keys.count("parakeet_tdt.vad_model_path"))
        throw std::runtime_error("Parakeet TDT external VAD is not an Ultra head");
    std::cout << "Nemotron deltas, words, tail, reset, isolation, cancellation; Parakeet ASR contract OK\n";
    if (argc == 4 && std::string(argv[1]) == "--compare-parakeet") {
        compare_parakeet(std::filesystem::u8path(argv[2]), std::filesystem::u8path(argv[3]));
    } else if (argc == 4) {
        check_recording(argv[1], argv[2], argv[3]);
    } else if (argc != 1) {
        throw std::runtime_error("expected: eng_live_contract [package speech.wav final_phrase | --compare-parakeet v3.gguf ultra.gguf]");
    } else {
        std::cout << "Contract only; no model inference\n";
    }
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
