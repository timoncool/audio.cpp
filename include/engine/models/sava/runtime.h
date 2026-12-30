#pragma once

#include "engine/framework/core/execution_context.h"

#include <filesystem>
#include <memory>

namespace engine::models::sava {

struct Frame {
    float speech;
    float turn;
};

class Runtime {
public:
    static constexpr int frame_samples = 640;

    Runtime(const std::filesystem::path & gguf, core::ExecutionContext & execution);
    ~Runtime();

    void reset();
    // Speech judges the frame lookahead_frames() steps back; turn is current.
    Frame step(const float * pcm);
    int lookahead_frames() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::sava
