#include "engine/community_models/amphionlive/backbone.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {
namespace amph = engine::community_models::amphionlive;
namespace core = engine::core;
namespace modules = engine::modules;
namespace fs = std::filesystem;
using amph::Fp8Kernel;
using Values = std::vector<float>;

void require(bool ok, const std::string & scenario) {
    if (!ok) throw std::runtime_error(scenario);
}

template<class F>
void rejects(const std::string & reason, F operation) {
    try {
        operation();
    } catch (const std::runtime_error & error) {
        require(std::string(error.what()).find(reason) != std::string::npos,
            "expected " + reason + ", got " + error.what());
        return;
    }
    throw std::runtime_error("accepted invalid case: " + reason);
}

void compare(const Values & actual, const Values & expected, const std::string & scenario, float tolerance = 0.0002f) {
    require(!expected.empty() && actual.size() == expected.size(), scenario + " size");
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::abs(actual[i] - expected[i]) <= tolerance * (1 + std::abs(expected[i])),
            scenario + " element " + std::to_string(i) + ": " + std::to_string(actual[i]) +
            " vs " + std::to_string(expected[i]));
    }
}

void check_linear(core::ExecutionContext & execution) {
    core::BackendWeightStore store(execution.backend(), execution.backend_type(), "linear", 1 << 20);
    using Shape = core::TensorShape;
    auto input = store.make_f32(Shape::from_dims({1, 2, 2}), {1, 3, -2, 4});
    auto weight = store.make_f32(Shape::from_dims({2, 1}), {2, -1});
    auto bias = store.make_f32(Shape::from_dims({2}), {5, -3});
    auto factor = store.make_f32(Shape::from_dims({1, 2}), {3, -1});
    store.upload();
    core::PreparedGraph graph(execution, {"linear", 1 << 20, 128});
    modules::LinearModule linear({2, 2, true});
    rejects("bias", [&] { linear.build(graph.build_context(), input, {weight, std::nullopt, factor}); });
    auto output = linear.build(graph.build_context(), input, {weight, bias, factor});
    ggml_set_output(output.tensor);
    ggml_build_forward_expand(graph.graph(), output.tensor);
    graph.allocate();
    graph.compute();
    compare(core::read_tensor_f32(output.tensor), {5, -3, -15, 7}, "bias and input factor");
    std::cout << "passed: ordinary_linear_factor_bias\n";
}

struct Fixture {
    fs::path packed, dense;
    amph::TensorTable tensors;
    size_t bytes = 0;

    Fixture() {
        const auto id = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        packed = fs::temp_directory_path() / ("mimo-" + id + ".safetensors");
        dense = fs::temp_directory_path() / ("dense-" + id + ".safetensors");
        std::vector<engine::io::SafeTensorWriteEntry> entries, oracle;
        std::map<std::string, float> scales;
        const std::string root = "model.language_model";
        auto bf16 = [&](const std::string & name, std::vector<int64_t> shape, const Values & values) {
            std::vector<uint8_t> data(values.size() * 2);
            for (size_t i = 0; i < values.size(); ++i) {
                const auto value = ggml_fp32_to_bf16(values[i]);
                std::memcpy(data.data() + 2 * i, &value, 2);
            }
            entries.push_back({name, "BF16", shape, data});
            oracle.push_back(entries.back());
        };
        Values embedding(17 * 64), head(17 * 64);
        for (int t = 0; t < 17; ++t) {
            for (int j = 0; j < 64; ++j) embedding[t * 64 + j] = ((t * 11 + j * 7) % 23 - 11) / 16.f;
            head[t * 64 + 2 * t] = 2;
        }
        bf16(root + ".embed_tokens.weight", {17, 64}, embedding);
        bf16("lm_head.weight", {17, 64}, head);
        bf16(root + ".norm.weight", {64}, Values(64));
        for (int layer = 0; layer < 4; ++layer) {
            const auto prefix = root + ".layers." + std::to_string(layer) + ".";
            auto matrix = [&](const std::string & role, int rows, int columns) {
                const auto name = prefix + role + ".weight";
                const int index = static_cast<int>(scales.size());
                const float scale = (2 + index % 3) / 16.f;
                scales.emplace(name, scale);
                std::vector<uint8_t> codes(rows * columns);
                Values values(codes.size());
                for (int r = 0; r < rows; ++r) {
                    for (int k = 0; k < 3; ++k) {
                        const auto pos = r * columns + (r * 5 + index * 7 + k * 13) % columns;
                        const bool negative = (r + k + index) % 3 == 0;
                        codes[pos] = negative ? 0xb8 : 0x38;
                        values[pos] = negative ? -scale : scale;
                    }
                }
                bytes += codes.size();
                entries.push_back({name, "F8_E4M3", {rows, columns}, codes});
                std::vector<uint8_t> data(values.size() * sizeof(float));
                std::memcpy(data.data(), values.data(), data.size());
                oracle.push_back({name, "F32", {rows, columns}, data});
            };
            bf16(prefix + "input_layernorm.weight", {64}, Values(64));
            bf16(prefix + "post_attention_layernorm.weight", {64}, Values(64));
            matrix("mlp.down_proj", 64, 128);
            matrix("mlp.gate_proj", 128, 64);
            matrix("mlp.up_proj", 128, 64);
            if (layer == 3) {
                matrix("self_attn.q_proj", 128, 64);
                matrix("self_attn.k_proj", 64, 64);
                matrix("self_attn.v_proj", 64, 64);
                matrix("self_attn.o_proj", 64, 64);
                bf16(prefix + "self_attn.q_norm.weight", {64}, Values(64));
                bf16(prefix + "self_attn.k_norm.weight", {64}, Values(64));
            } else {
                matrix("linear_attn.in_proj_a", 2, 64);
                matrix("linear_attn.in_proj_b", 2, 64);
                matrix("linear_attn.in_proj_qkv", 256, 64);
                matrix("linear_attn.in_proj_z", 128, 64);
                matrix("linear_attn.out_proj", 64, 128);
                bf16(prefix + "linear_attn.A_log", {2}, {-.5f, -.25f});
                bf16(prefix + "linear_attn.dt_bias", {2}, {.25f, -.25f});
                bf16(prefix + "linear_attn.norm.weight", {64}, Values(64, 1));
                bf16(prefix + "linear_attn.conv1d.weight", {256, 1, 4}, Values(1024, .5f));
            }
        }
        engine::io::write_safetensors_file(packed, entries);
        engine::io::write_safetensors_file(dense, oracle);
        auto index = engine::io::load_safetensors_index(packed);
        for (const auto & [name, info] : index.tensors) {
            amph::Tensor tensor{info, packed, index.header_bytes, std::nullopt};
            if (info.dtype == "F8_E4M3") tensor.scale = scales.at(name);
            tensors.emplace(name, tensor);
        }
    }
};

Values dense_oracle(core::ExecutionContext & execution, const Fixture & fixture) {
    modules::Qwen35DecoderConfig config;
    config.weight_prefix = "model.language_model";
    config.lm_head_prefix = "lm_head";
    config.hidden_size = config.head_dim = 64;
    config.linear_key_head_dim = config.linear_value_head_dim = 64;
    config.linear_num_key_heads = config.heads = config.kv_heads = 1;
    config.linear_num_value_heads = 2;
    config.intermediate_size = 128;
    config.layers = 4;
    config.vocab_size = 17;
    config.lazy_decode_cache = true;
    modules::Qwen35DecoderRuntime decoder(engine::assets::open_tensor_source(fixture.dense), config,
        execution, 128ull << 20, 4ull << 20, engine::assets::TensorStorageType::F32);
    return decoder.forward_embeddings(decoder.token_embedding({16, 3, 7}), 3).hidden;
}

Values check_sessions(core::ExecutionContext & execution, const Fixture & fixture, Fp8Kernel reference,
    bool cuda = false) {
    auto model = amph::Backbone::synthetic(fixture.tensors, execution, reference, 4096);
    auto a = model.create_session(256);
    auto b = model.create_session(256);
    require(model.stats().launches == 0 && model.stats().matrices == 31 &&
        model.stats().code_bytes == fixture.bytes && model.stats().weight_buffer_bytes >= fixture.bytes &&
        model.stats().weight_buffer_bytes < 2 * fixture.bytes, "shared packed weight residency");
    auto x = model.token_embeddings({16});
    auto y = model.token_embeddings({3});
    auto z = model.token_embeddings({7});
    require(x.size() == 64 && x[0] == 4.f / 16, "last embedding");
    rejects("outside vocabulary", [&] { model.token_embeddings({17}); });
    auto prefix = model.token_embeddings({16, 3});
    auto first = b->run_embedding_step(x);
    auto prefill = a->prefill_embeddings(prefix, 2);
    for (int capacity : {0, 257}) {
        const auto scenario = "create_session(" + std::to_string(capacity) + ")";
        try {
            model.create_session(capacity);
            throw std::runtime_error(scenario + " accepted invalid capacity");
        } catch (const std::invalid_argument & error) {
            require(std::string(error.what()) == "Qwen3.5 decoder independent session cache length is out of range",
                scenario + " unexpected rejection: " + error.what());
        }
        require(a->valid_steps() == 2 && b->valid_steps() == 1, scenario + " changed active session lengths");
    }
    auto second = b->run_embedding_step(y);
    require(prefill.steps == 2 && a->valid_steps() == 2 && b->valid_steps() == 2, "prefix lengths");
    first.insert(first.end(), second.begin(), second.end());
    compare(prefill.hidden, first, "prefill versus steps", cuda ? .005f : .0002f);
    std::cout << "passed: session_capacity_bounds_preserve_decode\n";
    const auto last = a->run_embedding_step(z);
    a->reset();
    require(a->valid_steps() == 0 && b->valid_steps() == 2, "reset isolation");
    const auto fresh = a->run_embedding_step(z);
    compare(b->run_embedding_step(z), last, "interleaved independent context", cuda ? .005f : .0002f);
    b->reset();
    compare(b->run_embedding_step(z), fresh, "reset after different histories");
    a->reset();
    compare(a->run_embedding_step(x), Values(first.begin(), first.begin() + 64), "reset KV, conv and recurrence");
    float delta = 0;
    for (size_t i = 0; i < last.size(); ++i) delta += std::abs(last[i] - fresh[i]);
    require(delta > .01f, "fixture must depend on history");
    const auto logits = model.logits(last);
    require(logits.size() == 17 && std::abs(logits.back() - 2 * last.at(32)) <= .01f * (1 + std::abs(last[32])),
        "untied last vocabulary logit");
    rejects("embedding size mismatch", [&] { b->run_embedding_step({1}); });
    const auto stats = model.stats();
    require(stats.kernel && stats.launches == 8 * 31 && stats.code_bytes == fixture.bytes, "projection dispatch count");
    if (!cuda) require(*stats.kernel == reference, "CPU reference kernel");
    if (cuda) require(stats.workspace_bytes == (*stats.kernel == Fp8Kernel::DynamicE4M3Mma ? 264 : 0),
        "CUDA plan workspace");
    std::cout << "passed: prefill_step_reset_independent_last_vocab backend=" << ggml_backend_name(execution.backend())
              << " kernel=" << (*stats.kernel == Fp8Kernel::DynamicE4M3Mma ? "DynamicE4M3Mma" : "WeightOnlyF32")
              << " packed_bytes=" << stats.code_bytes << " workspace=" << stats.workspace_bytes << '\n';
    prefill.hidden.insert(prefill.hidden.end(), last.begin(), last.end());
    return prefill.hidden;
}

void check_rejections(core::ExecutionContext & cpu, const Fixture & fixture) {
    rejects("requires CUDA", [&] { amph::Backbone model(amph::Bundle{}, cpu, 256); });
    auto invalid = fixture.tensors;
    const std::string name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
    auto load = [&] { amph::Backbone::synthetic(invalid, cpu, Fp8Kernel::WeightOnlyF32, 0); };
    invalid.at(name).info.shape = {64, 256};
    rejects("shape mismatch", load);
    invalid.at(name) = fixture.tensors.at(name);
    invalid.at(name).scale.reset();
    rejects("missing weight scale", load);
    invalid.erase(name);
    rejects("matrix count", load);
    auto renamed = fixture.tensors.at(name);
    renamed.info.name = "unrelated.weight";
    invalid.emplace(renamed.info.name, renamed);
    rejects("Missing MiMo FP8 projection", load);
    auto limited = amph::Backbone::synthetic(fixture.tensors, cpu, Fp8Kernel::DynamicE4M3Mma, 67);
    auto session = limited.create_session(256);
    rejects("workspace", [&] { session->run_embedding_step(Values(64, 1)); });
    require(session->valid_steps() == 0, "workspace failure committed a step");
    std::cout << "passed: profile_binding_shape_scale_workspace_errors\n";
}
}  // namespace

int main() {
    try {
        core::ExecutionContext cpu({core::BackendType::Cpu, 0, 1});
        check_linear(cpu);
        Fixture fixture;
        check_rejections(cpu, fixture);
        const auto expected = dense_oracle(cpu, fixture);
        const auto full = check_sessions(cpu, fixture, Fp8Kernel::WeightOnlyF32);
        compare(full, expected, "FP8 versus independent dense F32 forward");
        std::cout << "passed: fp8_dense_forward_oracle\n";
#if (defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)) || defined(ENGINE_HAS_CUDA_ISTFT)
        core::ExecutionContext cuda({core::BackendType::Cuda, 0, 1});
        require(cuda.backend_type() == core::BackendType::Cuda, "expected CUDA backend");
        auto probe = amph::Backbone::synthetic(fixture.tensors, cuda, Fp8Kernel::DynamicE4M3Mma, 4096);
        probe.create_session(256)->run_embedding_step(Values(64, 1));
        const auto kernel = probe.stats().kernel.value();
        if (kernel == Fp8Kernel::DynamicE4M3Mma) {
            auto limited = amph::Backbone::synthetic(fixture.tensors, cuda, kernel, 67);
            rejects("workspace", [&] { limited.create_session(256)->run_embedding_step(Values(64, 1)); });
        }
        const auto oracle = kernel == Fp8Kernel::WeightOnlyF32 ? full : check_sessions(cpu, fixture, kernel);
        compare(check_sessions(cuda, fixture, kernel, true), oracle, "CUDA FP8 versus CPU", .01f);
        std::cout << "passed: cuda_fp8_session_oracle\n";
#endif
        require(fs::remove(fixture.packed) && fs::remove(fixture.dense), "fixture cleanup");
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "amphion_backbone_test failed: " << error.what() << '\n';
        return 1;
    }
}
