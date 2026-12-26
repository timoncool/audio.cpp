#pragma once

#include "engine/community_models/amphionlive/assets.h"
#include "engine/models/dots_tts/audio_features.h"
#include "engine/models/dots_tts/flow.h"
#include "engine/models/dots_tts/tokenizer.h"

#include <deque>
#include <string_view>

namespace engine::community_models::amphionlive {

std::shared_ptr<const models::dots_tts::DotsAssets> load_talker_assets(std::shared_ptr<const Bundle> bundle);

class Talker {
public:
    Talker();
    ~Talker();
    Talker(const Talker &) = delete;
    Talker & operator=(const Talker &) = delete;

    void open(std::shared_ptr<const Bundle> bundle, core::BackendConfig backend);
    void begin_reply(uint64_t seed);
    void push_text(std::string_view delta, bool end_of_text = false);
    // No patch means waiting for more text or finished(). Patches are in vocoder space.
    std::optional<models::dots_tts::DotsLatentMatrix> next_patch();
    bool finished() const;
    const std::vector<models::dots_tts::DotsLatentMatrix> & previous_latents() const;
    void cancel();
    void close() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace detail {

std::shared_ptr<const assets::TensorSource> bind_talker_weights(const Bundle & bundle, const std::string & file);
std::shared_ptr<const assets::TensorSource> read_talker_stats(const Bundle & bundle, int64_t dims);
models::dots_tts::DotsPreparedReferenceAudio prepare_talker_voice(
    const Bundle & bundle, int64_t samples_per_patch, float max_seconds);

class TalkerText {
public:
    std::vector<std::string> push(std::string_view delta, bool end_of_text);
    void enqueue(const models::dots_tts::DotsTokenizer & tokenizer, int64_t vocabulary,
                 std::string_view delta, bool end_of_text);
    std::optional<int32_t> pop();
    size_t pending() const noexcept { return pending_.size(); }
    bool ended() const noexcept { return ended_; }
    bool silent() const noexcept { return ended_ && !emitted_; }

private:
    std::deque<int32_t> pending_;
    std::string utf8_;
    std::string word_;
    std::string tag_;
    std::string hidden_until_;
    bool quoted_ = false;
    bool escaped_ = false;
    bool space_ = false;
    bool emitted_ = false;
    bool ended_ = false;
};

class TalkerHistory {
public:
    TalkerHistory(const models::dots_tts::DotsConfig & config, std::vector<float> speaker,
                  std::vector<float> null_hidden);
    void begin(uint64_t seed, uint64_t offset);
    void append_hidden(std::vector<float> hidden);
    void append_projection(std::vector<float> projection);
    models::dots_tts::DotsFlowDecodeRequest request();
    void commit(models::dots_tts::DotsLatentMatrix patch, uint64_t blocks);
    const std::vector<models::dots_tts::DotsLatentMatrix> & previous() const { return previous_; }
    void cancel();

private:
    int64_t width_;
    int64_t frames_;
    int64_t dims_;
    std::vector<float> speaker_;
    std::vector<float> null_hidden_;
    std::vector<float> sequence_;
    std::vector<float> cfg_;
    std::vector<models::dots_tts::DotsLatentMatrix> previous_;
    std::optional<models::dots_tts::DotsFlowDecodeState> state_;
    uint64_t seed_ = 0;
    uint64_t offset_ = 0;
};

}  // namespace detail
}  // namespace engine::community_models::amphionlive
