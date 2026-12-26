#pragma once

#include "engine/framework/codecs/qwen3_audio_tokenizer_runtime.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::assets::studio_gguf {

template <typename LoadJson>
codecs::Qwen3AudioTokenizerEncoderConfig encoder_config(
    bool qwentts_cpp, int64_t decoder_quantizers, LoadJson load_json) {
    auto config = qwentts_cpp
        ? codecs::Qwen3AudioTokenizerEncoderConfig{}
        : codecs::parse_qwen3_audio_tokenizer_encoder_config(load_json());
    if (config.active_quantizers != decoder_quantizers) {
        throw std::runtime_error("Qwen3 speech tokenizer encoder/decoder quantizer count mismatch");
    }
    return config;
}

struct CodebookWeights {
    std::vector<float> cluster_usage;
    std::vector<float> embedding_sum;
};

inline void validate_codebook_dimensions(const codecs::Qwen3AudioTokenizerEncoderConfig & config) {
    if (config.active_quantizers <= 0 || config.codebook_size <= 0 || config.codebook_dim <= 0 ||
        config.codebook_size > std::numeric_limits<int64_t>::max() / config.codebook_dim) {
        throw std::runtime_error("Invalid Qwen3 speech tokenizer codebook dimensions");
    }
}

inline std::vector<CodebookWeights> load_codebooks(
    const TensorSource & source, const codecs::Qwen3AudioTokenizerEncoderConfig & config) {
    validate_codebook_dimensions(config);
    std::vector<CodebookWeights> books;
    for (int64_t group = 0; group < config.active_quantizers; ++group) {
        const std::string prefix = group == 0
            ? "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook."
            : "encoder.quantizer.acoustic_residual_vector_quantizer.layers." + std::to_string(group - 1) + ".codebook.";
        auto & book = books.emplace_back();
        if (source.has_tensor(prefix + "embed")) {
            // qwentts.cpp stores the normalized embedding, so its divisor is one.
            book.embedding_sum = source.require_f32(prefix + "embed", {config.codebook_size, config.codebook_dim});
            book.cluster_usage.assign(static_cast<size_t>(config.codebook_size), 1.0F);
        } else {
            book.cluster_usage = source.require_f32(prefix + "cluster_usage", {config.codebook_size});
            book.embedding_sum = source.require_f32(prefix + "embed_sum", {config.codebook_size, config.codebook_dim});
        }
    }
    return books;
}

inline std::vector<float> codebook_embedding(
    const CodebookWeights & weights, const codecs::Qwen3AudioTokenizerEncoderConfig & config) {
    constexpr float kCodebookEps = 1.0e-5F;
    if (static_cast<int64_t>(weights.cluster_usage.size()) != config.codebook_size ||
        static_cast<int64_t>(weights.embedding_sum.size()) != config.codebook_size * config.codebook_dim) {
        throw std::runtime_error("Qwen3 speech tokenizer codebook has invalid shape");
    }
    std::vector<float> embedding(weights.embedding_sum.size(), 0.0F);
    for (int64_t code = 0; code < config.codebook_size; ++code) {
        const float denom = std::max(weights.cluster_usage[static_cast<size_t>(code)], kCodebookEps);
        for (int64_t dim = 0; dim < config.codebook_dim; ++dim) {
            const size_t offset = static_cast<size_t>(code * config.codebook_dim + dim);
            embedding[offset] = weights.embedding_sum[offset] / denom;
        }
    }
    return embedding;
}

template <typename Store>
std::vector<modules::LSTMCellWeights> load_rnnt_layers(
    Store & store, const TensorSource & source, bool transcribe_cpp,
    int64_t layers, int64_t hidden, TensorStorageType storage_type) {
    const std::string prefix = "decoder.lstm";
    if (!transcribe_cpp) {
        return modules::binding::lstm_stack_from_source(
            store, source, prefix, layers, hidden, hidden, storage_type).layers;
    }
    std::vector<modules::LSTMCellWeights> cells;
    const int64_t gates = 4 * hidden;
    for (int64_t layer = 0; layer < layers; ++layer) {
        const std::string suffix = "_l" + std::to_string(layer);
        if (source.has_tensor(prefix + ".bias_hh" + suffix)) {
            cells.push_back(modules::binding::lstm_cell_from_source(
                store, source, prefix, layer, hidden, hidden, storage_type));
        } else {
            // transcribe.cpp can fold bias_hh into bias_ih independently for each layer.
            cells.push_back({
                store.load_tensor(source, prefix + ".weight_ih" + suffix, storage_type, {gates, hidden}),
                store.load_tensor(source, prefix + ".weight_hh" + suffix, storage_type, {gates, hidden}),
                store.load_f32_tensor(source, prefix + ".bias_ih" + suffix, {gates}),
                store.make_f32(core::TensorShape::from_dims({gates}), std::vector<float>(static_cast<size_t>(gates), 0.0F)),
            });
        }
    }
    return cells;
}

}  // namespace engine::assets::studio_gguf
