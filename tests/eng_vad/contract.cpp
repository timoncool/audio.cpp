#include "../../app/server/runtime.h"

#include <cmath>
#include <iostream>
#include <limits>

using minitts::server::VadFrames;
using namespace engine::runtime;

void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

// Contract input at the model/server boundary, not an inference reference.
StreamEvent frame(float probability) {
    StreamEvent event;
    auto & artifact = event.output_artifacts.emplace_back();
    artifact.id = "silero_vad.probabilities.f32";
    artifact.meta = {{"sample_rate", "16000"}, {"hop_samples", "512"}, {"valid_samples", "512"}};
    artifact.payload.resize(sizeof(float));
    std::memcpy(artifact.payload.data(), &probability, sizeof(float));
    return event;
}

void verify(const std::vector<float> & pcm, const std::vector<float> & expected,
            const std::vector<size_t> & cuts) {
    VadFrames frames;
    std::vector<float> scores;
    size_t position = 0;
    size_t index = 0;
    auto inspect = [&](const AudioChunk & chunk) {
        check(chunk.start_sample == index * 512 && chunk.samples.size() == 512 &&
              chunk.sample_rate == 16000 && chunk.channels == 1, "frame clock");
        for (size_t i = 0; i < 512; ++i) {
            const size_t offset = index * 512 + i;
            check(chunk.samples[i] == (offset < pcm.size() ? pcm[offset] : 0.f), "PCM boundary or padding");
        }
        return frame(expected.at(index++));
    };
    for (auto end : cuts) {
        auto batch = frames.append({pcm.begin() + position, pcm.begin() + end}, false, inspect);
        scores.insert(scores.end(), batch.begin(), batch.end());
        check(scores.size() == end / 512 && frames.pending.start_sample == end / 512 * 512, "early padding");
        position = end;
    }
    auto tail = frames.append({pcm.begin() + position, pcm.end()}, true, inspect);
    scores.insert(scores.end(), tail.begin(), tail.end());
    check(scores == expected && frames.pending.start_sample == pcm.size(), "lost samples or probabilities");
    check(frames.append({}, true, inspect).empty(), "duplicate flush");
}

int main() try {
    verify(std::vector<float>(1024), {0.f, 0.003f}, {1, 511, 513, 1024});
    verify({0.1f}, {0.12f}, {});
    std::vector<float> pcm(2567);
    for (size_t i = 0; i < pcm.size(); ++i) {
        if (i < 1024 || i >= 1536) pcm[i] = std::sin(i * (i < 1024 ? 0.067 : 0.13));
    }
    const std::vector<float> scores{0.49f, 0.9f, 0.01f, 0.51f, 1.f, 0.375f};
    verify(pcm, scores, {});
    verify(pcm, scores, {3, 517, 1023, 1521, 2049, 2567});
    VadFrames first, second;
    auto inspect = [](const AudioChunk & chunk) {
        check(chunk.start_sample == 0 && chunk.samples.front() == 0.2f, "cross-stream contamination");
        return frame(0.45f);
    };
    first.append({0.9f}, false, inspect);
    second.append({0.2f}, false, inspect);
    first = VadFrames{};
    first.append({0.2f}, true, inspect);
    second.append({}, true, inspect);
    for (float value : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
        try {
            VadFrames{}.append({0.f}, true, [value](const AudioChunk &) { return frame(value); });
        } catch (const std::runtime_error &) {
            continue;
        }
        throw std::runtime_error("invalid probability accepted");
    }
    std::cout << "VAD frame contract: silence, two tones, pause, odd splits, flush and reset OK\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
