#pragma once
#include "engine/community_models/mat_tts_v3/weights.h"
#include <atomic>
#include <string_view>

namespace engine::sampling { struct TorchCudaSamplingPolicy; }
namespace engine::mat_tts_v3 {
class device;
struct acoustic_prompt {
    std::vector<float> header, flow;
};
struct context {
    const weights & model;
    int threads;
    const std::atomic_bool * cancelled = nullptr;
    device * gpu = nullptr;
    const sampling::TorchCudaSamplingPolicy * cuda_sampling = nullptr;
    const acoustic_prompt * reference = nullptr;
    void check() const;
};

struct semantic {
    std::array<float,384> cls;
    std::vector<float> tokens;
};

enum class attention { release_mask, contextual };
semantic encode(const context &, const std::vector<int> & phones, const std::vector<int> & previous,
                attention mode);
using emotion = std::array<float,17>;
emotion condition(std::string_view mood, std::string_view style, float strength);
using prosody = std::array<float,385>;
prosody predict(const context &, const std::vector<int> & phones,
                const std::array<float,384> & cls, const emotion & options,
                const prosody & noise, float guidance);
} // namespace engine::mat_tts_v3
