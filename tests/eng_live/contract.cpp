#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/model_spec/metadata.h"
#include "engine/framework/runtime/cache.h"
#include "engine/framework/runtime/partial_text.h"
#include "engine/framework/runtime/session.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/core/backend.h"
#include <cmath>
#include <thread>
#include <cstdlib>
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

void check_ultra(const char * path, const char * recording) {
    auto registry = runtime::make_default_registry();
    runtime::ModelLoadRequest load;
    load.model_path = std::filesystem::u8path(path);
    load.family_hint = "parakeet_tdt";
    auto model = registry.load(load);
    if (!model->capabilities().supports_native_vad || model->metadata().variant.find("Ultra") == std::string::npos)
        throw std::runtime_error("validated Ultra GGUF advertised as stock v3");
    const runtime::TaskSpec streaming{runtime::VoiceTaskKind::Asr, runtime::RunMode::Streaming};
    const runtime::TaskSpec offline{runtime::VoiceTaskKind::Asr, runtime::RunMode::Offline};
    runtime::SessionOptions options;
    options.backend.type = core::BackendType::Cpu;
    options.backend.threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    options.options["parakeet_tdt.require_ultra"] = "false";
    try {
        (void)model->create_task_session(streaming, options);
        throw std::logic_error("Ultra was accepted as v3");
    } catch (const std::runtime_error & e) {
        if (std::string(e.what()).find("require_ultra") == std::string::npos) throw;
    }
    options.options["parakeet_tdt.require_ultra"] = "true";
    options.options["parakeet_tdt.audio_chunk_duration_sec"] = "1.6";
    options.options["parakeet_tdt.left_context_sec"] = "3.2";
    options.options["parakeet_tdt.right_context_sec"] = "0.8";
    auto wav = audio::read_wav_f32(std::filesystem::u8path(recording));
    if (wav.channels != 1 || wav.sample_rate != 16000 || wav.samples.size() < 40000)
        throw std::runtime_error("expected at least 2.5 seconds of mono 16 kHz speech");
    runtime::AudioBuffer input{wav.sample_rate, wav.channels, std::move(wav.samples)};
    auto prepared = runtime::build_preparation_request(input);
    auto base = model->create_task_session(streaming, options);
    auto & stream = dynamic_cast<runtime::IStreamingVoiceTaskSession &>(*base);
    stream.prepare(prepared);
    const auto exercise = [&](size_t size, size_t chunk) {
        std::vector<float> observations;
        int64_t offset = 0;
        stream.set_stream_event_sink([&](const runtime::StreamEvent & event) {
            if (!event.native_vad) return;
            const auto & window = *event.native_vad;
            if (window.start_sample != offset || window.hop_samples != 1280 ||
                window.sample_rate != 16000 || window.valid_samples <= 0)
                throw std::runtime_error("invalid activity clock");
            offset += window.valid_samples;
            observations.insert(observations.end(), window.probabilities.begin(), window.probabilities.end());
        });
        stream.start_stream({});
        for (size_t at = 0; at < size; at += chunk) {
            auto returned = stream.process_audio_chunk({16000, 1, static_cast<int64_t>(at),
                {input.samples.begin() + at, input.samples.begin() + std::min(at + chunk, size)}});
            if (returned.native_vad) throw std::runtime_error("VAD returned twice");
        }
        auto result = stream.finish_stream();
        stream.set_stream_event_sink({});
        if (offset != static_cast<int64_t>(size) || !result.native_vad ||
            result.native_vad->valid_samples != offset || result.native_vad->start_sample ||
            result.native_vad->probabilities != observations ||
            observations.size() != (size / 160 + 7) / 8)
            throw std::runtime_error("lost or repeated VAD observations at EOF");
        return result;
    };
    const auto reference = exercise(input.samples.size(), 97);
    const auto & p = reference.native_vad->probabilities;
    const auto range = std::minmax_element(p.begin(), p.end());
    if (reference.word_timestamps.empty() || reference.text_output.value().text.empty() ||
        *range.first >= 0.5f || *range.second < 0.5f)
        throw std::runtime_error("missing transcript or uninformative speech head");
    // A shorter clip in the same graph must not inherit padding or the prior tail.
    (void)exercise(25600 + 159, 113);
    (void)exercise(25600 + 160, 2051);
    const auto repeat = exercise(input.samples.size(), input.samples.size());
    if (repeat.text_output.value().text != reference.text_output.value().text ||
        repeat.native_vad->probabilities.size() != p.size())
        throw std::runtime_error("packetization changed number of observations or transcript");
    for (size_t i = 0; i < p.size(); ++i) {
        if (std::abs(p[i] - repeat.native_vad->probabilities[i]) > 1e-5f)
            throw std::runtime_error("packetization changed native activity");
    }
    runtime::TaskRequest cancel;
    cancel.cancel_flag = std::make_shared<std::atomic_bool>(true);
    try {
        stream.start_stream(cancel);
        throw std::logic_error("cancelled Ultra request accepted");
    } catch (const runtime::TaskCancelled &) {}
    base.reset();
    const auto verify = [&](const char * strategy, const char * mode) {
        options.options["parakeet_tdt.long_form_strategy"] = strategy;
        auto file = model->create_task_session(offline, options);
        auto & session = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*file);
        runtime::TaskRequest request;
        request.audio_input = input;
        request.options["audio_chunk_mode"] = mode;
        prepared.options = request.options;
        session.prepare(prepared);
        const auto result = session.run(request);
        if (!result.native_vad || result.native_vad->probabilities.size() != p.size() ||
            result.word_timestamps.empty() || (std::string(mode) == "vad" && result.speech_segments.empty()))
            throw std::runtime_error("missing activity, time spans or words in offline Ultra");
        if (std::string(mode) == "vad") {
            std::fill(request.audio_input->samples.begin(), request.audio_input->samples.end(), 0.f);
            const auto silence = session.run(request);
            if (!silence.speech_segments.empty() || !silence.text_output.value().text.empty() ||
                !silence.native_vad || silence.native_vad->probabilities.size() != p.size())
                throw std::runtime_error("silence must retain a complete track but no speech");
        }
    };
    verify("stateful", "fixed");
    verify("stateless", "fixed");
    verify("stateful", "vad");
    std::cout << "Ultra file, buffered streaming, reset, cancellation, native VAD: " << p.size() << " frames\n";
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
        !stock.session_option_keys.count("parakeet_tdt.require_ultra") ||
        !stock.session_option_keys.count("parakeet_tdt.vad_model_path"))
        throw std::runtime_error("Parakeet TDT external VAD is not an Ultra head");
    std::cout << "Nemotron deltas, words, tail, reset, isolation, cancellation; Parakeet ASR contract OK\n";
    const auto * ultra = std::getenv("SPEECH_ULTRA_GGUF");
    const auto * wav = std::getenv("SPEECH_ULTRA_WAV");
    if (ultra && wav) check_ultra(ultra, wav);
    if (argc == 4 && std::string(argv[1]) == "--compare-parakeet") {
        compare_parakeet(std::filesystem::u8path(argv[2]), std::filesystem::u8path(argv[3]));
    } else if (argc == 4) {
        check_recording(argv[1], argv[2], argv[3]);
    } else if (argc != 1) {
        throw std::runtime_error("expected: eng_live_contract [package speech.wav final_phrase | --compare-parakeet v3.gguf ultra.gguf]");
    } else {
        if (!ultra || !wav) std::cout << "Contract only; no model inference\n";
    }
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
