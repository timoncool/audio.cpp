#pragma once

#include "engine/community_models/amphionlive/assets.h"
#include "engine/community_models/amphionlive/fp8.h"
#include "engine/framework/modules/transformers/qwen35_decoder_runtime.h"

namespace engine::community_models::amphionlive {

struct ProjectionStats {
    size_t matrices = 0;
    size_t code_bytes = 0;
    size_t weight_buffer_bytes = 0;
    size_t workspace_bytes = 0;
    size_t launches = 0;
    std::optional<Fp8Kernel> kernel;
};

// Execution must outlive the backbone and all its sessions. Calls are serialized.
class Backbone {
public:
    static constexpr int32_t eos_token_id = 248044;
    Backbone(const Bundle & bundle, core::ExecutionContext & execution, int64_t capacity);
    std::vector<float> token_embeddings(const std::vector<int32_t> & tokens);
    std::unique_ptr<modules::Qwen35DecoderRuntime::DecodeSession> create_session(int64_t capacity);
    std::vector<float> logits(const std::vector<float> & hidden);
    ProjectionStats stats() const;

    // Fixed four-layer fixture only. Production never selects CPU reference kernels.
    static Backbone synthetic(const TensorTable & tensors, core::ExecutionContext & execution,
        Fp8Kernel reference, size_t workspace_limit);

private:
    Backbone(const TensorTable & tensors, core::ExecutionContext & execution, int64_t capacity,
        std::optional<Fp8Kernel> reference, size_t workspace_limit);
    class Projections;
    std::shared_ptr<Projections> projections_;
    std::unique_ptr<modules::Qwen35DecoderRuntime> runtime_;
    int64_t vocab_size_;
};

}  // namespace engine::community_models::amphionlive
