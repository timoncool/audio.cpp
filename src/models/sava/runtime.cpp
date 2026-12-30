// Adapted from transcribe.cpp SAVA (490110a7), MIT.
// Copyright (c) 2026 The transcribe.cpp authors. See THIRD-PARTY.

#include "detail.h"

#include "engine/framework/assets/gguf_metadata.h"

#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace engine::models::sava {
namespace {

float probability(float logit) {
    if (!std::isfinite(logit)) throw std::runtime_error("SAVA produced a non-finite logit");
    return 1.0f / (1.0f + std::exp(-logit));
}

}  // namespace

Runtime::Impl::Impl(core::ExecutionContext & execution) : backend(execution.backend()) {
    if (!backend) throw std::runtime_error("SAVA requires an initialized backend");
}

Runtime::Impl::~Impl() {
    if (graph) core::release_backend_graph_resources(backend, graph, true);
}

ggml_tensor * Runtime::Impl::weight(const std::string & name, int width, int rows, bool linear) const {
    auto * tensor = ggml_get_tensor(weights.get(), name.c_str());
    if (!tensor || tensor->ne[0] != width || tensor->ne[1] != rows ||
        tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
        (tensor->type != GGML_TYPE_F32 &&
         !(linear && (tensor->type == GGML_TYPE_Q8_0 || tensor->type == GGML_TYPE_F16)))) {
        throw std::runtime_error("SAVA missing or incompatible tensor: " + name);
    }
    return tensor;
}

void Runtime::Impl::load(const std::filesystem::path & path) {
    const assets::GgufMetadata meta(path);
    if (meta.require_string("general.architecture") != "sava" ||
        meta.require_string("stt.frontend.window") != "hann" ||
        meta.require_string_array("stt.sava.layers") !=
            std::vector<std::string>{"mamba", "mamba", "mamba", "attention"} ||
        meta.require_int_array("stt.sava.turn_horizons") != std::vector<int64_t>{0, 5, 10, 20}) {
        throw std::runtime_error("Unsupported SAVA architecture");
    }
    const auto expect = [&](const std::string & key, int value) {
        (void)meta.require_int(key.c_str(), value, value);
    };
    expect("stt.frontend.sample_rate", 16000);
    expect("stt.frontend.n_fft", fft_size);
    expect("stt.frontend.win_length", fft_size);
    expect("stt.frontend.hop_length", hop);
    expect("stt.frontend.num_mels", mels);
    expect("stt.sava.frame_samples", frame_samples);
    expect("stt.sava.context_samples", history);
    expect("stt.sava.hidden_size", hidden);
    expect("stt.sava.ffn_size", 2048);
    expect("stt.sava.mixer_context_frames", 2);
    expect("stt.sava.mamba.expand", 2);
    expect("stt.sava.mamba.head_dim", head_dim);
    expect("stt.sava.mamba.state_size", state_size);
    expect("stt.sava.mamba.num_groups", 1);
    expect("stt.sava.mamba.conv_kernel", 4);
    expect("stt.sava.vad_embed_size", 64);
    for (const std::string prefix : {"stt.sava.", "stt.sava.vad_branch.", "stt.sava.turn_branch."}) {
        if (prefix != "stt.sava.") {
            expect(prefix + "hidden_size", hidden);
            expect(prefix + "ffn_size", 1536);
        }
        const auto key = prefix + "attention.";
        expect(key + "num_heads", 8);
        expect(key + "num_kv_heads", 2);
        expect(key + "head_dim", head_dim);
        expect(key + "sliding_window", window);
        if (!meta.require_bool((key + "xsa").c_str()) ||
            meta.require_f32((key + "xsa_alpha").c_str()) != 1.0f ||
            meta.require_f32((key + "rope_theta").c_str()) != 10000.0f) {
            throw std::runtime_error("Unsupported SAVA attention: " + prefix);
        }
    }
    lookahead = static_cast<int>(meta.require_int("stt.sava.lookahead_frames", 0, 64));
    mel_floor = meta.require_f32("stt.sava.mel_floor");
    energy_floor = meta.require_f32("stt.sava.log_energy_floor");
    epsilon = meta.require_f32("stt.sava.rms_eps");
    no_speech_logit = meta.require_f32("stt.sava.no_speech_logit");
    for (float value : {mel_floor, energy_floor, epsilon}) {
        if (!std::isfinite(value) || value <= 0) throw std::runtime_error("Invalid SAVA floor or epsilon");
    }
    if (!std::isfinite(no_speech_logit)) throw std::runtime_error("Invalid SAVA no_speech_logit");

    ggml_context * tensors = nullptr;
    const auto filename = path.u8string();
    gguf_context_ptr file(gguf_init_from_file(reinterpret_cast<const char *>(filename.c_str()), {true, &tensors}));
    weights.reset(tensors);
    if (!file || !weights) throw std::runtime_error("Cannot read SAVA GGUF");
    const auto size = std::filesystem::file_size(path);
    const auto start = gguf_get_data_offset(file.get());
    for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
        const auto offset = gguf_get_tensor_offset(file.get(), i);
        if (start > size || offset > size - start || gguf_get_tensor_size(file.get(), i) > size - start - offset) {
            throw std::runtime_error("Truncated SAVA tensor data");
        }
    }
    weight_buffer.reset(ggml_backend_alloc_ctx_tensors(weights.get(), backend));
    if (!weight_buffer) throw std::runtime_error("SAVA weight allocation failed");
    ggml_backend_buffer_set_usage(weight_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream stream(path, std::ios::binary);
    std::vector<char> bytes;
    for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
        if (core::is_run_cancelled()) throw std::runtime_error("SAVA load cancelled");
        auto * tensor = ggml_get_tensor(weights.get(), gguf_get_tensor_name(file.get(), i));
        if (!tensor || ggml_nbytes(tensor) != gguf_get_tensor_size(file.get(), i)) {
            throw std::runtime_error("Invalid SAVA tensor descriptor");
        }
        bytes.resize(ggml_nbytes(tensor));
        stream.seekg(static_cast<std::streamoff>(start + gguf_get_tensor_offset(file.get(), i)));
        if (!stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
            throw std::runtime_error("Cannot read SAVA tensor: " + std::string(tensor->name));
        }
        ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
    }
    bank = core::read_tensor_f32(weight("frontend.mel_filterbank", bins, mels));
    frequencies = core::read_tensor_f32(weight("rope.freqs", head_dim / 2));
    for (int i = 0; i < fft_size; ++i) {
        const double angle = 6.28318530717958647692 * i / fft_size;
        hann[i] = 0.5 - 0.5 * std::cos(angle);
        twiddles[i] = {std::cos(angle), -std::sin(angle)};
    }
    build_graph();
    reset();
}

void Runtime::Impl::reset() {
    ggml_backend_synchronize(backend);
    ggml_backend_buffer_clear(state_buffer.get(), 0);
    audio.fill(0);
    position = 0;
    needs_reset = false;
}

void Runtime::Impl::fft(const double * samples, int stride, int count, std::complex<double> * output) const {
    if (count % 2) {
        for (int k = 0; k < count; ++k) {
            std::complex<double> sum{};
            for (int j = 0; j < count; ++j) {
                sum += samples[j * stride] * twiddles[(k * j % count) * stride];
            }
            output[k] = sum;
        }
        return;
    }
    const int half = count / 2;
    fft(samples, stride * 2, half, output);
    fft(samples + stride, stride * 2, half, output + half);
    for (int k = 0; k < half; ++k) {
        const auto even = output[k];
        const auto odd = output[k + half] * twiddles[k * stride];
        output[k] = even + odd;
        output[k + half] = even - odd;
    }
}

void Runtime::Impl::features(const float * pcm) {
    std::copy_n(pcm, frame_samples, audio.begin() + history);
    std::array<float, row_width> values;
    std::array<double, fft_size> samples;
    std::array<std::complex<double>, fft_size> spectrum;
    std::array<double, bins> power;
    for (int frame = 0; frame < frame_samples / hop; ++frame) {
        for (int i = 0; i < fft_size; ++i) samples[i] = audio[frame * hop + i] * hann[i];
        fft(samples.data(), 1, fft_size, spectrum.data());
        for (int k = 0; k < bins; ++k) power[k] = std::norm(spectrum[k]);
        for (int b = 0; b < mels; ++b) {
            double sum = 0;
            for (int k = 0; k < bins; ++k) sum += bank[b * bins + k] * power[k];
            values[frame * mels + b] = static_cast<float>(
                (std::log10(std::max(sum, static_cast<double>(mel_floor))) + 4.0) / 4.0);
        }
    }
    double energy = 0;
    for (int i = 0; i < frame_samples; ++i) energy += static_cast<double>(pcm[i]) * pcm[i];
    values.back() = std::log(std::max(energy_floor, static_cast<float>(std::sqrt(energy / frame_samples))));
    ggml_backend_tensor_set(row, values.data(), 0, ggml_nbytes(row));
    std::copy_n(audio.begin() + frame_samples, history, audio.begin());
}

Frame Runtime::Impl::step(const float * pcm) {
    if (!pcm || !std::all_of(pcm, pcm + frame_samples, [](float x) { return std::isfinite(x); })) {
        throw std::invalid_argument("SAVA requires a finite 640-sample frame");
    }
    if (needs_reset) throw std::runtime_error("SAVA requires reset after interrupted step");
    if (core::is_run_cancelled()) throw std::runtime_error("SAVA step cancelled");

    // A cancelled graph may have committed only some of its state writes.
    needs_reset = true;
    features(pcm);
    std::array<float, head_dim / 2> cs, sn;
    for (int i = 0; i < head_dim / 2; ++i) {
        const double angle = static_cast<double>(position) * frequencies[i];
        cs[i] = static_cast<float>(std::cos(angle));
        sn[i] = static_cast<float>(std::sin(angle));
    }
    ggml_backend_tensor_set(cosine, cs.data(), 0, ggml_nbytes(cosine));
    ggml_backend_tensor_set(sine, sn.data(), 0, ggml_nbytes(sine));
    const int32_t zero = 0;
    const int64_t index = position % ring;
    ggml_backend_tensor_set(ids, &zero, 0, sizeof(zero));
    ggml_backend_tensor_set(slot, &index, 0, sizeof(index));
    std::array<float, ring * columns> scores;
    scores.fill(-std::numeric_limits<float>::infinity());
    for (int i = 0; i < columns; ++i) {
        for (int distance = 0; distance < window && distance <= position; ++distance) {
            scores[i * ring + (position - distance) % ring] = 0.0f;
        }
    }
    ggml_backend_tensor_set(mask, scores.data(), 0, ggml_nbytes(mask));
    const auto status = core::compute_backend_graph(backend, graph);
    if (status == GGML_STATUS_ABORTED || core::is_run_cancelled()) throw std::runtime_error("SAVA step cancelled");
    if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("SAVA graph execution failed");

    float speech_logit, turn_logit, current;
    ggml_backend_tensor_get(on_time, &current, 0, sizeof(current));
    ggml_backend_tensor_get(speech, &speech_logit, 0, sizeof(speech_logit));
    ggml_backend_tensor_get(turn, &turn_logit, 0, sizeof(turn_logit));
    if (!std::isfinite(current) || !std::isfinite(speech_logit)) {
        throw std::runtime_error("SAVA produced non-finite speech logits");
    }
    const Frame result{probability(position < lookahead ? no_speech_logit : speech_logit), probability(turn_logit)};
    ++position;
    needs_reset = false;
    return result;
}

Runtime::Runtime(const std::filesystem::path & gguf, core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(execution)) {
    impl_->load(gguf);
}

Runtime::~Runtime() = default;

void Runtime::reset() { impl_->reset(); }
Frame Runtime::step(const float * pcm) { return impl_->step(pcm); }
int Runtime::lookahead_frames() const { return impl_->lookahead; }

}  // namespace engine::models::sava
