#pragma once

#include "engine/community_models/amphionlive/backbone.h"
#include "engine/community_models/amphionlive/perception.h"

#include <array>
#include <functional>

namespace engine::community_models::amphionlive {

struct FusionTokens {
    static constexpr int32_t pad = 248044;
    static constexpr int32_t im_start = 248045;
    static constexpr int32_t im_end = 248046;
    static constexpr int32_t tool_call = 248058;
    static constexpr int32_t tool_call_end = 248059;
    static constexpr int32_t tool_response = 248066;
    static constexpr int32_t tool_response_end = 248067;
};

struct FusionResult {
    int64_t frame;
    int64_t user_frame;
    bool closed;
    std::vector<float> window;
    std::vector<float> logits;
    std::array<float, 5> control;
    float yield_logit;
    float yield_probability;
};

namespace detail {
struct FusionWeights;
struct FusionDecoder {
    using Session = modules::Qwen35DecoderRuntime::DecodeSession;
    std::function<std::unique_ptr<Session>(int64_t)> create_session;
    std::function<std::vector<float>(const std::vector<int32_t> &)> token_embeddings;
    std::function<std::vector<float>(const std::vector<float> &)> logits;
};
}  // namespace detail

class FusionStream {
public:
    ~FusionStream();
    // Origin labels the caller's leading PCM silence block (user frame -1).
    void reset(int64_t origin = 0);
    void prefill(const std::vector<int32_t> & tokens);
    void mark_consumed();
    FusionResult step(const PerceptionFrame & input, int32_t previous = FusionTokens::pad);
    int64_t frames() const noexcept;

private:
    friend class Fusion;
    class Impl;
    explicit FusionStream(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Serialize calls sharing an ExecutionContext. Context outlives Backbone,
// which must outlive Fusion and every stream created from it.
class Fusion {
public:
    Fusion(const Bundle & bundle, Backbone & backbone);
    std::unique_ptr<FusionStream> create_stream(int64_t capacity, int64_t origin = 0) const;
    static Fusion synthetic(const Bundle & bundle, detail::FusionDecoder decoder);

private:
    Fusion(const Bundle & bundle, detail::FusionDecoder decoder, bool miniature);
    std::shared_ptr<const detail::FusionWeights> weights_;
    detail::FusionDecoder decoder_;
};

}  // namespace engine::community_models::amphionlive
