// Adapted from transcribe.cpp SAVA (490110a7), MIT.
// Copyright (c) 2026 The transcribe.cpp authors. See THIRD-PARTY.

#pragma once

#include "engine/models/sava/runtime.h"

#include <ggml-alloc.h>
#include <ggml-cpp.h>

#include <array>
#include <complex>
#include <string>
#include <vector>

namespace engine::models::sava {

class Runtime::Impl {
public:
    explicit Impl(core::ExecutionContext & execution);
    ~Impl();

    void load(const std::filesystem::path & path);
    void reset();
    Frame step(const float * pcm);
    int lookahead = 0;

private:
    static constexpr int fft_size = 400;
    static constexpr int hop = 160;
    static constexpr int history = fft_size - hop;
    static constexpr int bins = fft_size / 2 + 1;
    static constexpr int mels = 128;
    static constexpr int row_width = mels * (frame_samples / hop) + 1;
    static constexpr int window = 512;
    static constexpr int ring = window + 64;
    static constexpr int columns = 4;
    static constexpr int hidden = 512;
    static constexpr int head_dim = 64;
    static constexpr int inner = 1024;
    static constexpr int state_size = 128;
    static constexpr int conv_dim = inner + 2 * state_size;

    using Tensor = ggml_tensor *;
    struct MambaState {
        Tensor conv;
        Tensor scan;
    };
    struct AttentionState {
        Tensor keys;
        Tensor values;
    };

    Tensor weight(const std::string & name, int width, int rows = 1, bool linear = false) const;
    Tensor project(const std::string & name, Tensor x, int rows);
    Tensor norm(const std::string & name, Tensor x);
    Tensor rotate(Tensor x);
    Tensor attention(const std::string & prefix, Tensor x, AttentionState state);
    Tensor mamba(const std::string & prefix, Tensor x, MambaState state);
    Tensor mlp(const std::string & prefix, Tensor x, int width);
    void build_graph();
    void fft(const double * samples, int stride, int count, std::complex<double> * output) const;
    void features(const float * pcm);

    ggml_backend_t backend;
    ggml_context_ptr weights;
    ggml_backend_buffer_ptr weight_buffer;
    ggml_context_ptr state_context;
    ggml_backend_buffer_ptr state_buffer;
    ggml_context_ptr context;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{nullptr, ggml_gallocr_free};
    ggml_cgraph * graph = nullptr;

    std::array<MambaState, 3> recurrent{};
    std::array<AttentionState, 3> attention_cache{};
    Tensor tail{}, previous_speech{}, row{}, ids{}, cosine{}, sine{}, slot{}, mask{};
    Tensor on_time{}, speech{}, turn{};
    std::vector<Tensor> writes;

    float mel_floor{}, energy_floor{}, epsilon{}, no_speech_logit{};
    std::vector<float> bank, frequencies;
    std::array<double, fft_size> hann{};
    std::array<std::complex<double>, fft_size> twiddles{};
    std::array<float, history + frame_samples> audio{};
    int64_t position = 0;
    bool needs_reset = true;
};

}  // namespace engine::models::sava
