#define ENG_DIAR_CONTRACT
#include "../../src/models/nemotron_3_diar/session.cpp"

#include <iostream>

using namespace engine::models::nemotron_3_diar;

void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

int main() try {
    engine::runtime::TaskRequest request;
    auto cancelled = std::make_shared<std::atomic_bool>(false);
    request.cancel_flag = cancelled;
    constexpr uint64_t model = 17, preset = 3;
    // Fixed frame scores, not model inference. Split inside the overlap, mid-frame.
    const std::vector<float> scores = {0.9F, 0, 0.8F, 0.7F, 0.9F, 0.8F, 0, 0.9F, 0, 0};
    const auto split = scores.begin() + 5;
    const auto snapshot = save_replay(model, preset, {scores.begin(), split});
    auto reject = [&](const auto & bytes, uint64_t expected_model, uint64_t expected_preset) {
        try {
            restore_replay(bytes, expected_model, expected_preset, request);
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error("invalid checkpoint accepted");
    };
    reject(snapshot, model + 1, preset);
    reject(snapshot, model, preset + 1);
    for (size_t i = 0; i < snapshot.size(); ++i) {
        auto corrupt = snapshot;
        corrupt[i] ^= std::byte{1};
        reject(corrupt, model, preset);
    }
    reject(std::vector<std::byte>(snapshot.begin(), snapshot.end() - 1), model, preset);
    *cancelled = true;
    try {
        restore_replay(snapshot, model, preset, request);
        throw std::runtime_error("cancel ignored");
    } catch (const engine::runtime::TaskCancelled &) {
        *cancelled = false;
    }
    struct {
        float threshold = 0.5F;
        int64_t pad_frames = 0;
        int64_t min_frames = 0;
    } config;
    const auto whole = decode_activity(scores, 5, config, true, 2);
    require(whole.size() == 2 && whole[0].speaker_id == "speaker_0" && whole[1].speaker_id == "speaker_1",
            "speaker identity lost");
    require(whole[0].span.start_sample == 0 && whole[0].span.end_sample == 480 &&
            whole[1].span.start_sample == 160 && whole[1].span.end_sample == 640, "overlap lost");
    for (int attempt = 0; attempt < 2; ++attempt) {
        auto prefix = restore_replay(snapshot, model, preset, request);
        require(prefix.sample_rate == 16000 && prefix.channels == 1, "wrong replay format");
        require(decode_activity(prefix.samples, 2, config, false, 2).empty(), "open turn emitted early");
        prefix.samples.insert(prefix.samples.end(), split, scores.end());
        require(prefix.samples == scores, "replay changed samples");
        const auto resumed = decode_activity(prefix.samples, 5, config, true, 2);
        require(resumed.size() == whole.size(), "speaker count changed");
        for (size_t i = 0; i < whole.size(); ++i) {
            require(resumed[i].speaker_id == whole[i].speaker_id &&
                    resumed[i].span.start_sample == whole[i].span.start_sample &&
                    resumed[i].span.end_sample == whole[i].span.end_sample &&
                    resumed[i].confidence == whole[i].confidence, "turn changed after restore");
        }
    }
    std::cout << "Two overlapping speakers, checkpoint integrity, cancellation and retry OK (no inference)\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
