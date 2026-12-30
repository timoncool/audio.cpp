#pragma once

#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/session.h"

namespace engine::models::sava {

struct ScoreBlock {
    int64_t first_turn = 0;
    int64_t first_speech = 0;
    std::vector<float> turn;
    std::vector<float> speech;
};

// Transport extension. A caller draining the scores between uploads keeps
// memory bounded, while a file request gets both complete tracks at finalize.
class ScoredTurnStream : public runtime::IStreamingVoiceTaskSession {
public:
    virtual io::json::Value take_scores() = 0;
    virtual int64_t input_samples() const = 0;
};

std::shared_ptr<runtime::IVoiceModelLoader> make_sava_loader();

}  // namespace engine::models::sava
