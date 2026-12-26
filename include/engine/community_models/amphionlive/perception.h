#pragma once

#include "engine/community_models/amphionlive/assets.h"
#include "engine/models/nemotron_asr/encoder.h"

#include <unordered_map>

namespace engine::community_models::amphionlive {

struct PerceptionFrame {
    static constexpr int64_t samples = 1280;
    static constexpr int64_t width = 1024;
    int64_t start_sample;
    int64_t valid_samples;
    std::vector<float> hidden;
};

namespace detail {

std::unordered_map<std::string, std::string> perception_routes(
    const Bundle & bundle, const io::SafeTensorIndex & index);
std::shared_ptr<const models::nemotron_asr::NemotronWeights> bind_perception_encoder(
    const models::nemotron_asr::NemotronASRAssets & model, core::ExecutionContext & context);

class PerceptionStream {
public:
    PerceptionStream(std::shared_ptr<const models::nemotron_asr::NemotronASRAssets> assets,
                     std::shared_ptr<const models::nemotron_asr::NemotronWeights> weights,
                     core::ExecutionContext & context);

    // Empty input does not advance time. A discontinuity requires reset(new_origin).
    std::vector<PerceptionFrame> push(const runtime::AudioChunk & audio);
    std::vector<PerceptionFrame> finish();
    void reset(int64_t start_sample = 0);

private:
    void encode_pair(std::vector<PerceptionFrame> & frames);

    models::nemotron_asr::NemotronFrontend frontend_;
    models::nemotron_asr::NemotronFastConformerEncoderRuntime encoder_;
    models::nemotron_asr::NemotronEncoderStreamState state_;
    std::vector<float> waveform_;
    int64_t received_end_ = 0;
    int64_t pair_start_ = 0;
    bool finished_ = false;
};

}  // namespace detail

// The execution context must outlive the stream.
class Perception final : public detail::PerceptionStream {
public:
    Perception(std::shared_ptr<const Bundle> bundle, core::ExecutionContext & context);

private:
    Perception(core::ExecutionContext & context, std::shared_ptr<const models::nemotron_asr::NemotronASRAssets> model);
};

}  // namespace engine::community_models::amphionlive
