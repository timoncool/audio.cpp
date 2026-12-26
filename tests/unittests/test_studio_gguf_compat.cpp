#include "../../src/framework/assets/studio_gguf_compat.h"
#include "engine/framework/core/backend_weight_store.h"
#include "test_assert.h"

#include <cstring>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace compat = engine::assets::studio_gguf;
using engine::test::require;
using Shape = std::vector<int64_t>;
using Values = std::vector<float>;

template <typename Operation>
void require_error(const std::string & expected, Operation operation) {
    try {
        operation();
    } catch (const std::runtime_error & error) {
        require(std::string_view(error.what()).find(expected) != std::string_view::npos,
                "Expected " + expected + ", got " + error.what());
        return;
    }
    throw std::runtime_error("Expected an error for " + expected);
}

class TinySource final : public engine::assets::TensorSource {
public:
    struct Entry {
        Shape shape;
        Values values;
        mutable int reads = 0;
    };
    std::map<std::string, Entry, std::less<>> entries;
    mutable int probes = 0;

    const std::filesystem::path & source_path() const noexcept override { return path_; }
    bool has_tensor(std::string_view name) const noexcept override {
        ++probes;
        return entries.find(name) != entries.end();
    }
    engine::assets::TensorMetadata require_metadata(std::string_view name) const override {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("Missing " + std::string(name));
        return {it->first, "F32", it->second.shape};
    }
    std::vector<float> require_f32(std::string_view name, const std::optional<Shape> & expected) const override {
        const auto metadata = require_metadata(name);
        if (expected && *expected != metadata.shape) throw std::runtime_error("Wrong shape: " + metadata.name);
        const auto & entry = entries.at(metadata.name);
        ++entry.reads;
        return entry.values;
    }
    engine::assets::RawTensorData require_tensor_data(std::string_view name) const override {
        engine::assets::RawTensorData raw;
        raw.metadata = require_metadata(name);
        const auto values = require_f32(name, std::nullopt);
        raw.bytes.resize(values.size() * sizeof(float));
        std::memcpy(raw.bytes.data(), values.data(), raw.bytes.size());
        return raw;
    }
    std::vector<engine::assets::TensorMetadata> tensors() const override {
        throw std::logic_error("Unexpected tensor enumeration");
    }
    std::optional<Values> optional_f32(std::string_view, const std::optional<Shape> &) const override {
        throw std::logic_error("Unexpected optional tensor");
    }
    int64_t require_i64_scalar(std::string_view) const override {
        throw std::logic_error("Unexpected scalar");
    }

private:
    std::filesystem::path path_;
};

void check_codebooks() {
    engine::codecs::Qwen3AudioTokenizerEncoderConfig config;
    config.codebook_size = 3;
    config.codebook_dim = 2;
    config.active_quantizers = 1;
    const std::string semantic = "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.";
    const std::string acoustic = "encoder.quantizer.acoustic_residual_vector_quantizer.layers.";
    const std::string first = acoustic + "0.codebook.";
    const std::string second = acoustic + "1.codebook.";
    const std::string extra = acoustic + "2.codebook.embed";
    const Values normalized{1, -2, 3, 4, 1, -1};
    TinySource source;
    source.entries[semantic + "embed"] = {{3, 2}, normalized};
    source.entries[first + "cluster_usage"] = {{3}, {2, 4, 0}};
    source.entries[first + "embed_sum"] = {{3, 2}, {2, -4, 12, 16, 1.e-5F, -1.e-5F}};
    source.entries[second + "embed"] = {{3, 2}, {7, 6, 5, 4, 3, 2}};
    source.entries[extra] = {{1}, {0}};
    const auto single = compat::load_codebooks(source, config);
    require(single.size() == 1 && source.probes == 1 && source.entries.at(first + "cluster_usage").reads == 0,
            "Semantic-only encoder accessed acoustic weights");
    require(single[0].cluster_usage == Values(3, 1) && single[0].embedding_sum == normalized &&
            compat::codebook_embedding(single[0], config) == normalized, "Divided embedding changed");

    config.active_quantizers = 3;
    source.probes = 0;
    const auto books = compat::load_codebooks(source, config);
    require(books.size() == 3 && source.probes == 3 && source.entries.at(extra).reads == 0,
            "Encoder must read only active codebooks");
    require(compat::codebook_embedding(books[1], config) == normalized, "Usage or epsilon normalization failed");
    require(compat::codebook_embedding(books[2], config) == Values{7, 6, 5, 4, 3, 2}, "Acoustic order changed");

    source.entries[semantic + "cluster_usage"] = {{3}, {2, 2, 2}};
    source.entries[semantic + "embed_sum"] = {{3, 2}, {2, -4, 6, 8, 2, -2}};
    source.entries.at(semantic + "embed").shape = {2, 3};
    require_error("Wrong shape: " + semantic + "embed", [&] { compat::load_codebooks(source, config); });
    source.entries.erase(semantic + "embed");
    require(compat::codebook_embedding(compat::load_codebooks(source, config).front(), config) == normalized,
            "Semantic sums not normalized");
    source.entries.at(first + "embed_sum").shape = {2, 3};
    require_error("Wrong shape: " + first + "embed_sum", [&] { compat::load_codebooks(source, config); });
    source.entries.erase(first + "cluster_usage");
    source.entries.erase(first + "embed_sum");
    require_error("Missing " + first + "cluster_usage", [&] { compat::load_codebooks(source, config); });

    source.probes = 0;
    for (auto * dimension : {&config.codebook_size, &config.codebook_dim, &config.active_quantizers}) {
        const auto valid = *dimension;
        for (int invalid : {0, -1}) {
            *dimension = invalid;
            require_error("codebook dimensions", [&] { compat::load_codebooks(source, config); });
        }
        *dimension = valid;
    }
    require(source.probes == 0, "Invalid dimensions reached the tensor source");
}

void check_encoder_config() {
    int reads = 0;
    const auto load_json = [&] {
        ++reads;
        return engine::io::json::parse(R"({
            "decoder_config":{"num_quantizers":3},
            "encoder_config":{
                "sampling_rate":16000, "num_filters":4, "kernel_size":5, "last_kernel_size":3,
                "residual_kernel_size":3, "compress":2, "upsampling_ratios":[7,3,2],
                "hidden_size":12, "intermediate_size":24, "num_hidden_layers":2,
                "num_attention_heads":3, "codebook_dim":2, "codebook_size":3
            }
        })");
    };
    const auto direct = compat::encoder_config(true, 16, load_json);
    require(direct.active_quantizers == 16 && direct.strides == Shape{4, 5, 6, 8} &&
            direct.codebook_size == 2048 && direct.codebook_dim == 256, "Wrong qwentts.cpp profile");
    require_error("quantizer count mismatch", [&] { compat::encoder_config(true, 3, load_json); });
    require(reads == 0, "GGUF requested a JSON sidecar");
    const auto package = compat::encoder_config(false, 3, load_json);
    require(reads == 1 && package.active_quantizers == 3 && package.strides == Shape{2, 3, 7} &&
            package.codebook_size == 3 && package.codebook_dim == 2 && package.sample_rate == 16000,
            "Package encoder config was not parsed");
    require_error("quantizer count mismatch", [&] { compat::encoder_config(false, 16, load_json); });
}

Values read_bias(const engine::core::TensorValue & bias) {
    require(bias.shape.rank == 1 && bias.shape.dims[0] == 8 && bias.type == GGML_TYPE_F32,
            "RNNT bias must have four F32 gates per hidden unit");
    Values values(8);
    ggml_backend_tensor_get(bias.tensor, values.data(), 0, values.size() * sizeof(float));
    return values;
}

void check_rnnt() {
    engine::core::ExecutionContext context(engine::core::BackendConfig{});
    TinySource source;
    for (int layer = 0; layer < 2; ++layer) {
        const auto suffix = "_l" + std::to_string(layer);
        source.entries["decoder.lstm.weight_ih" + suffix] = {{8, 2}, Values(16, 1)};
        source.entries["decoder.lstm.weight_hh" + suffix] = {{8, 2}, Values(16, 2)};
        source.entries["decoder.lstm.bias_ih" + suffix] = {{8}, Values(8, 1 + layer)};
        source.entries["decoder.lstm.bias_hh" + suffix] = {{8}, Values(8, 3 + layer)};
    }
    const auto load = [&](bool direct) {
        engine::core::BackendWeightStore store(context.backend(), context.backend_type(), "rnnt.test", 65536);
        const auto layers = compat::load_rnnt_layers(store, source, direct, 2, 2, engine::assets::TensorStorageType::F16);
        store.upload();
        require(layers.size() == 2, "Wrong RNNT layer count");
        std::vector<Values> biases;
        for (const auto & layer : layers) {
            require(layer.weight_ih.type == GGML_TYPE_F16 && layer.weight_hh.type == GGML_TYPE_F16,
                    "RNNT weight storage changed");
            biases.push_back(read_bias(layer.bias_ih));
            biases.push_back(read_bias(layer.bias_hh));
        }
        return biases;
    };
    const std::vector<Values> separate{Values(8, 1), Values(8, 3), Values(8, 2), Values(8, 4)};
    require(load(false) == separate, "Package biases changed");
    require(load(true) == separate, "Explicit transcribe.cpp biases changed");
    source.entries.erase("decoder.lstm.bias_hh_l0");
    source.entries["decoder.lstm.bias_ih_l0"] = {{8}, Values(8, 4)};
    require(load(true) == std::vector<Values>{Values(8, 4), Values(8, 0), Values(8, 2), Values(8, 4)},
            "Folded bias affected another layer");
    require(source.entries.at("decoder.lstm.bias_ih_l0").reads == 1, "Folded bias read more than once");
    require_error("Missing decoder.lstm.bias_hh_l0", [&] { load(false); });
    source.entries.erase("decoder.lstm.bias_hh_l1");
    source.entries["decoder.lstm.bias_ih_l1"] = {{8}, Values(8, 6)};
    require(load(true) == std::vector<Values>{Values(8, 4), Values(8, 0), Values(8, 6), Values(8, 0)},
            "Folded RNNT biases changed or counted twice");
    require(source.entries.at("decoder.lstm.bias_ih_l1").reads == 1, "Second folded bias read more than once");
    for (const std::string name : {"decoder.lstm.weight_ih_l1", "decoder.lstm.weight_hh_l1", "decoder.lstm.bias_ih_l1"}) {
        auto entry = source.entries.extract(name);
        require_error("Missing " + name, [&] { load(true); });
        source.entries.insert(std::move(entry));
    }
    source.entries.at("decoder.lstm.bias_ih_l1").shape = {2, 4};
    require_error("Wrong shape: decoder.lstm.bias_ih_l1", [&] { load(true); });
}

}  // namespace

int main() {
    try {
        check_codebooks();
        std::cout << "passed: active codebooks, normalization and errors\n";
        check_encoder_config();
        std::cout << "passed: Base GGUF and package encoder configurations\n";
        check_rnnt();
        std::cout << "passed: RNNT separate, mixed and folded biases and required tensors\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
