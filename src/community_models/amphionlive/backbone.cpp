#include "engine/community_models/amphionlive/backbone.h"

#include <ggml-alloc.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#if (defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)) || defined(ENGINE_HAS_CUDA_ISTFT)
#define AMPHION_BACKBONE_CUDA
#endif

namespace engine::community_models::amphionlive {

class Backbone::Projections final : public modules::Qwen35LayerProjections {
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    struct Matrix {
        Tensor source;
        ggml_tensor * tensor;
    };

public:
    Projections(const TensorTable & tensors, core::ExecutionContext & execution,
        const modules::Qwen35DecoderConfig & config, std::optional<Fp8Kernel> reference, size_t limit)
        : backend_(execution.backend()), reference_(reference), limit_(limit) {
        const auto full = config.layers / config.full_attention_interval;
        const size_t expected = (config.layers - full) * 8 + full * 7;
        const auto channels = 2 * config.linear_num_key_heads * config.linear_key_head_dim +
            config.linear_num_value_heads * config.linear_value_head_dim;
        const auto max_width = std::max(config.intermediate_size, channels);
        ctx_.reset(ggml_init({expected * ggml_tensor_overhead() + 1024, nullptr, true}));
        if (!ctx_) throw std::runtime_error("MiMo FP8 context allocation failed");
        for (const auto & [name, weight] : tensors) {
            if (weight.info.dtype != "F8_E4M3") continue;
            const auto & shape = weight.info.shape;
            if (matrices_.size() == expected || name != weight.info.name || shape.size() != 2 ||
                shape[0] <= 0 || shape[1] <= 0 || shape[0] > max_width || shape[1] > max_width) {
                throw std::runtime_error("Invalid MiMo FP8 matrix: " + name);
            }
            auto * tensor = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_I8, shape[1], shape[0]);
            matrices_.emplace(name, Matrix{weight, tensor});
        }
        if (matrices_.size() != expected) throw std::runtime_error("Wrong MiMo FP8 matrix count");
        storage_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(), backend_));
        if (!storage_) throw std::runtime_error("MiMo FP8 weight allocation failed");
        stats.weight_buffer_bytes = ggml_backend_buffer_get_size(storage_.get());
    }

    core::TensorValue bind(const std::string & name, int64_t rows, int64_t columns) override {
        auto it = matrices_.find(name);
        if (it == matrices_.end()) throw std::runtime_error("Missing MiMo FP8 projection: " + name);
        auto & matrix = it->second;
        auto * tensor = matrix.tensor;
        if (tensor->ne[1] != rows || tensor->ne[0] != columns) {
            throw std::runtime_error("MiMo FP8 shape mismatch: " + name);
        }
        auto host = read_fp8_matrix(matrix.source);
        auto view = host.view();
        ggml_backend_tensor_set(tensor, view.codes, 0, view.capacity);
        view.codes = static_cast<const uint8_t *>(tensor->data);
        if (!views_.emplace(tensor, view).second) throw std::runtime_error("Repeated MiMo projection: " + name);
        stats.code_bytes += ggml_nbytes(tensor);
        ++stats.matrices;
        return core::wrap_tensor(tensor, core::TensorShape::from_dims({rows, columns}), GGML_TYPE_I8);
    }

    size_t count() const noexcept override { return matrices_.size(); }

    void project(ggml_backend_t backend, const ggml_tensor & weight,
        const ggml_tensor & input, ggml_tensor & output) override {
        const auto it = views_.find(&weight);
        if (it == views_.end() || backend != backend_ || input.type != GGML_TYPE_F32 ||
            output.type != GGML_TYPE_F32 || input.ne[0] != weight.ne[0] ||
            output.ne[0] != weight.ne[1] || input.ne[1] != output.ne[1] ||
            !ggml_is_contiguous(&input) || !ggml_is_contiguous(&output)) {
            throw std::runtime_error("Invalid MiMo FP8 graph binding");
        }
        const auto & view = it->second;
        const Fp8Projection op{view, static_cast<size_t>(input.ne[1]),
            static_cast<const float *>(input.data), ggml_nbytes(&input) / sizeof(float), view.columns,
            static_cast<float *>(output.data), ggml_nbytes(&output) / sizeof(float), view.rows};
        if (reference_) {
            check_workspace(fp8_workspace_bytes(op, *reference_));
            fp8_reference(op, *reference_);
            stats.kernel = reference_;
        } else {
#ifdef AMPHION_BACKBONE_CUDA
            auto * stream = core::backend_cuda_stream(backend);
            const auto plan = fp8_cuda_plan(op);
            check_workspace(plan.workspace_bytes);
            if (plan.workspace_bytes > stats.workspace_bytes) {
                if (workspace_) ggml_backend_synchronize(backend);
                workspace_.reset(ggml_backend_alloc_buffer(backend, plan.workspace_bytes));
                if (!workspace_) throw std::runtime_error("MiMo FP8 workspace allocation failed");
                stats.workspace_bytes = plan.workspace_bytes;
            }
            void * scratch = workspace_ ? ggml_backend_buffer_get_base(workspace_.get()) : nullptr;
            const auto used = fp8_cuda(op, scratch, stats.workspace_bytes, stream);
            stats.kernel = used.kernel;
#else
            throw std::runtime_error("MiMo requires CUDA FP8 support");
#endif
        }
        ++stats.launches;
    }

    ProjectionStats stats;

private:
    void check_workspace(size_t bytes) const {
        if (bytes > limit_) throw std::runtime_error("Insufficient MiMo FP8 workspace");
    }

    ggml_backend_t backend_;
    std::optional<Fp8Kernel> reference_;
    size_t limit_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_{nullptr, ggml_free};
    Buffer storage_{nullptr, ggml_backend_buffer_free};
    Buffer workspace_{nullptr, ggml_backend_buffer_free};
    std::map<std::string, Matrix> matrices_;
    std::unordered_map<const ggml_tensor *, Fp8View> views_;
};

Backbone::Backbone(const Bundle & bundle, core::ExecutionContext & execution, int64_t capacity)
    : Backbone(bundle.tensors.thinker, execution, capacity, std::nullopt, std::numeric_limits<size_t>::max()) {}

Backbone Backbone::synthetic(const TensorTable & tensors, core::ExecutionContext & execution,
    Fp8Kernel reference, size_t workspace_limit) {
    return Backbone(tensors, execution, 256, reference, workspace_limit);
}

Backbone::Backbone(const TensorTable & tensors, core::ExecutionContext & execution, int64_t capacity,
    std::optional<Fp8Kernel> reference, size_t workspace_limit) {
    const bool cuda = execution.backend_type() == core::BackendType::Cuda;
    if (!cuda && (!reference || execution.backend_type() != core::BackendType::Cpu)) {
        throw std::runtime_error("MiMo FP8 requires CUDA");
    }
#ifndef AMPHION_BACKBONE_CUDA
    if (cuda) throw std::runtime_error("MiMo requires CUDA FP8 support");
#endif
    if (capacity <= 0 || capacity > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("Invalid MiMo cache capacity");
    }
    modules::Qwen35DecoderConfig config;
    config.weight_prefix = "model.language_model";
    config.lm_head_prefix = "lm_head";
    config.decode_cache_steps = capacity;
    config.lazy_decode_cache = true;
    config.vocab_size = 248320;
    std::shared_ptr<const assets::TensorSource> source;
    if (reference) {
        config.layers = 4;
        config.vocab_size = 17;
        config.hidden_size = config.head_dim = 64;
        config.heads = config.kv_heads = 1;
        config.intermediate_size = 128;
        config.linear_key_head_dim = config.linear_value_head_dim = 64;
        config.linear_num_key_heads = 1;
        config.linear_num_value_heads = 2;
        source = assets::open_tensor_source(tensors.at("lm_head.weight").source);
    } else {
        detail::validate_thinker(tensors);
        const auto root = tensors.at("lm_head.weight").source.parent_path();
        source = assets::open_indexed_tensor_source(root / "model.safetensors.index.json", root);
    }
    vocab_size_ = config.vocab_size;
    if (cuda) reference.reset();
    projections_ = std::make_shared<Projections>(tensors, execution, config, reference, workspace_limit);
    config.layer_projections = projections_;
    runtime_ = std::make_unique<modules::Qwen35DecoderRuntime>(source, config, execution,
        128ull << 20, 4ull << 20, assets::TensorStorageType::BF16);
    if (projections_->stats.matrices != projections_->count()) throw std::runtime_error("Unbound MiMo FP8 matrix");
}

std::vector<float> Backbone::token_embeddings(const std::vector<int32_t> & tokens) {
    for (int32_t token : tokens) {
        if (token < 0 || token >= vocab_size_) throw std::runtime_error("MiMo token outside vocabulary");
    }
    return runtime_->token_embedding(tokens);
}

std::unique_ptr<modules::Qwen35DecoderRuntime::DecodeSession> Backbone::create_session(int64_t capacity) {
    return runtime_->create_independent_decode_session(capacity);
}

std::vector<float> Backbone::logits(const std::vector<float> & hidden) {
    return runtime_->lm_head(hidden);
}

ProjectionStats Backbone::stats() const {
    return projections_->stats;
}

}  // namespace engine::community_models::amphionlive
