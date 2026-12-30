#include "../../app/server/runtime.h"
#include "engine/models/silero_vad/session.h"

#include <ggml-cpp.h>
#include <gguf.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>

using minitts::server::VadFrames;
using namespace engine::runtime;

void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

// Contract input at the model/server boundary, not an inference reference.
StreamEvent frame(float probability) {
    StreamEvent event;
    auto & artifact = event.output_artifacts.emplace_back();
    artifact.id = "silero_vad.probabilities.f32";
    artifact.meta = {{"sample_rate", "16000"}, {"hop_samples", "512"}, {"valid_samples", "512"}};
    artifact.payload.resize(sizeof(float));
    std::memcpy(artifact.payload.data(), &probability, sizeof(float));
    return event;
}

void verify(const std::vector<float> & pcm, const std::vector<float> & expected,
            const std::vector<size_t> & cuts) {
    VadFrames frames;
    std::vector<float> scores;
    size_t position = 0;
    size_t index = 0;
    auto inspect = [&](const AudioChunk & chunk) {
        check(chunk.start_sample == index * 512 && chunk.samples.size() == 512 &&
              chunk.sample_rate == 16000 && chunk.channels == 1, "frame clock");
        for (size_t i = 0; i < 512; ++i) {
            const size_t offset = index * 512 + i;
            check(chunk.samples[i] == (offset < pcm.size() ? pcm[offset] : 0.f), "PCM boundary or padding");
        }
        return frame(expected.at(index++));
    };
    for (auto end : cuts) {
        auto batch = frames.append({pcm.begin() + position, pcm.begin() + end}, false, inspect);
        scores.insert(scores.end(), batch.begin(), batch.end());
        check(scores.size() == end / 512 && frames.pending.start_sample == end / 512 * 512, "early padding");
        position = end;
    }
    auto tail = frames.append({pcm.begin() + position, pcm.end()}, true, inspect);
    scores.insert(scores.end(), tail.begin(), tail.end());
    check(scores == expected && frames.pending.start_sample == pcm.size(), "lost samples or probabilities");
    check(frames.append({}, true, inspect).empty(), "duplicate flush");
}

namespace silero = engine::models::silero_vad;

void verify_loader() {
    const auto path = std::filesystem::temp_directory_path() /
        ("eng_vad_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    ggml_context_ptr context(ggml_init({2 * 1024 * 1024, nullptr, false}));
    gguf_context_ptr file(gguf_init_empty());
    check(context && file, "GGUF fixture allocation");
    auto add = [&](const char * name, std::initializer_list<int64_t> ne) {
        auto * tensor = ggml_new_tensor(context.get(), GGML_TYPE_F32, static_cast<int>(ne.size()), ne.begin());
        ggml_set_name(tensor, name);
        std::memset(tensor->data, 0, ggml_nbytes(tensor));
        gguf_add_tensor(file.get(), tensor);
    };
    add("frontend.stft_basis", {256, 258});
    const int32_t channels[] = {129, 128, 64, 64, 128};
    const int32_t strides[] = {1, 2, 2, 1};
    for (int i = 0; i < 4; ++i) {
        const auto prefix = "enc." + std::to_string(i) + ".conv.";
        add((prefix + "weight").c_str(), {3, channels[i], channels[i + 1]});
        add((prefix + "bias").c_str(), {channels[i + 1]});
    }
    add("lstm.weight_ih", {128, 512});
    add("lstm.weight_hh", {128, 512});
    add("lstm.bias_ih", {512});
    add("lstm.bias_hh", {512});
    add("head.weight", {128});
    add("head.bias", {1});
    auto * header = file.get();
    gguf_set_val_str(header, "general.architecture", "silero_vad");
    gguf_set_val_str(header, "stt.variant", "silero-vad-v6.2");
    gguf_set_val_str(header, "stt.silero_vad.source_sha256",
                     "e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720");
    gguf_set_val_i32(header, "stt.frontend.sample_rate", 16000);
    gguf_set_val_i32(header, "stt.frontend.n_fft", 256);
    gguf_set_val_i32(header, "stt.frontend.hop_length", 128);
    gguf_set_val_i32(header, "stt.vad.frame_samples", 512);
    gguf_set_val_i32(header, "stt.silero_vad.context_samples", 64);
    gguf_set_val_i32(header, "stt.silero_vad.reflect_pad", 64);
    gguf_set_arr_data(header, "stt.silero_vad.encoder_channels", GGUF_TYPE_INT32, channels, 5);
    gguf_set_arr_data(header, "stt.silero_vad.encoder_strides", GGUF_TYPE_INT32, strides, 4);
    gguf_set_val_i32(header, "stt.silero_vad.lstm_hidden", 128);
    gguf_set_val_bool(header, "stt.capability.streaming", true);
    gguf_set_val_bool(header, "stt.capability.translate", false);
    gguf_set_val_bool(header, "stt.capability.lang_detect", false);
    gguf_set_val_bool(header, "stt.capability.speaker_diarization", false);
    check(gguf_write_to_file(header, path.string().c_str(), false), "write GGUF fixture");
    {
        const auto weights = silero::load_silero_weights_cached(path);
        check(weights->speech_v62, "Speech layout not detected");
        engine::assets::require_tensor_shape(*weights->source, "stft_conv.weight", {258, 256});
        engine::assets::require_tensor_shape(*weights->source, "final_conv.weight", {128});
    }
    auto reject = [&](const char * message) {
        try {
            silero::load_silero_weights_cached(path);
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error(message);
    };
    check(gguf_write_to_file(header, path.string().c_str(), true), "write truncated GGUF");
    reject("missing tensor payload accepted");
    gguf_set_val_i32(header, "stt.vad.frame_samples", 256);
    check(gguf_write_to_file(header, path.string().c_str(), false), "write invalid GGUF");
    reject("wrong frame size accepted");
    std::filesystem::remove(path);
}

void verify_speech(const char * path, const std::vector<float> & pcm) {
    check(std::filesystem::is_regular_file(path), "SPEECH_SILERO_GGUF must name a file");
    ModelLoadRequest request_without_hint;
    request_without_hint.model_path = path;
    const auto loader = silero::make_silero_vad_loader();
    check(loader->can_load(request_without_hint), "ASR VAD did not recognize a standalone Silero GGUF");
    const auto inspection = loader->inspect(request_without_hint);
    check(inspection.discovered_weights.size() == 1 &&
          std::filesystem::equivalent(inspection.discovered_weights.front().path, path),
          "ASR VAD did not claim the requested checkpoint");
    const auto weights = silero::load_silero_weights_cached(path);
    check(weights->speech_v62, "expected Speech Silero v6.2");
    SessionOptions options;
    options.options["silero_vad.frame_scores"] = "true";
    silero::SileroVADSession offline({VoiceTaskKind::Vad, RunMode::Offline}, options, weights);
    silero::SileroVADSession stream({VoiceTaskKind::Vad, RunMode::Streaming}, options, weights);
    TaskRequest request;
    request.audio_input = AudioBuffer{16000, 1, pcm};
    offline.prepare({});
    stream.prepare({});
    const auto result = offline.run(request);
    const auto & artifact = result.output_artifacts.at(0);
    check(artifact.id == "silero_vad.probabilities.f32" && artifact.meta.at("sample_rate") == "16000" &&
          artifact.meta.at("hop_samples") == "512" && artifact.meta.at("valid_samples") == std::to_string(pcm.size()),
          "offline frame metadata");
    std::vector<float> expected((pcm.size() + 511) / 512);
    check(artifact.payload.size() == expected.size() * sizeof(float), "offline frame count");
    std::memcpy(expected.data(), artifact.payload.data(), artifact.payload.size());
    auto infer = [&](const AudioChunk & chunk) { return stream.process_audio_chunk(chunk); };
    VadFrames cancelled;
    cancelled.append({pcm.begin(), pcm.begin() + 777}, false, infer);
    stream.reset();
    VadFrames frames;
    size_t start = 0;
    size_t index = 0;
    for (size_t end : {3, 517, 1023, 1521, 2049, 2567}) {
        const auto scores = frames.append({pcm.begin() + start, pcm.begin() + end}, end == pcm.size(), infer);
        for (float score : scores) {
            check(std::abs(score - expected.at(index++)) < 1e-5f, "Speech offline/stream mismatch");
        }
        start = end;
    }
    check(index == expected.size() && frames.pending.start_sample == pcm.size(), "Speech tail lost");
}

int main() try {
    verify_loader();
    verify(std::vector<float>(1024), {0.f, 0.003f}, {1, 511, 513, 1024});
    verify({0.1f}, {0.12f}, {});
    std::vector<float> pcm(2567);
    for (size_t i = 0; i < pcm.size(); ++i) {
        if (i < 1024 || i >= 1536) pcm[i] = std::sin(i * (i < 1024 ? 0.067 : 0.13));
    }
    const std::vector<float> scores{0.49f, 0.9f, 0.01f, 0.51f, 1.f, 0.375f};
    verify(pcm, scores, {});
    verify(pcm, scores, {3, 517, 1023, 1521, 2049, 2567});
    if (const char * path = std::getenv("SPEECH_SILERO_GGUF")) verify_speech(path, pcm);
    VadFrames first, second;
    auto inspect = [](const AudioChunk & chunk) {
        check(chunk.start_sample == 0 && chunk.samples.front() == 0.2f, "cross-stream contamination");
        return frame(0.45f);
    };
    first.append({0.9f}, false, inspect);
    second.append({0.2f}, false, inspect);
    first = VadFrames{};
    first.append({0.2f}, true, inspect);
    second.append({}, true, inspect);
    for (float value : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
        try {
            VadFrames{}.append({0.f}, true, [value](const AudioChunk &) { return frame(value); });
        } catch (const std::runtime_error &) {
            continue;
        }
        throw std::runtime_error("invalid probability accepted");
    }
    std::cout << "VAD frame contract: silence, two tones, pause, odd splits, flush and reset OK\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
