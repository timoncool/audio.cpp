#pragma once

#include "engine/community_models/amphionlive/talker.h"
#include "engine/models/dots_tts/audio_vae.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace engine::community_models::amphionlive {

namespace detail {

constexpr int64_t patch_frames = 4;
constexpr int64_t latent_width = 128;
constexpr int64_t frame_samples = 1920;
constexpr int64_t patch_samples = patch_frames * frame_samples;
constexpr int64_t lookahead_samples = 2 * frame_samples;

void validate_vocoder_profile(const models::dots_tts::DotsConfig & config);
void validate_vocoder_weights(const assets::TensorSource & weights);
void validate_vocoder_patch(const models::dots_tts::DotsLatentMatrix & patch);
void validate_vocoder_audio(const models::dots_tts::DotsDecodedAudio & audio, int64_t expected);

template<class PatchSource, class Decoder>
class VocoderStream {
public:
    PatchSource talker;
    Decoder vae;

    void begin_reply(uint64_t seed) {
        if (state_) throw std::runtime_error("AmphionLive Vocoder: reply already active");
        finished_ = false;
        emitted_ = 0;
        try {
            talker.begin_reply(seed);
            state_.emplace(vae.create_stream_state(patch_frames));
        } catch (...) {
            cancel();
            throw;
        }
    }

    void push_text(std::string_view delta, bool end_of_text) {
        if (!state_) throw std::runtime_error("AmphionLive Vocoder: no active reply");
        try {
            talker.push_text(delta, end_of_text);
        } catch (...) {
            cancel();
            throw;
        }
    }

    models::dots_tts::DotsDecodedAudio next_audio() {
        models::dots_tts::DotsDecodedAudio audio{{}, LocalProfile::output_rate};
        if (finished_) return audio;
        if (!state_) throw std::runtime_error("AmphionLive Vocoder: no active reply");
        try {
            if (!talker.finished()) {
                if (const auto patch = talker.next_patch()) {
                    validate_vocoder_patch(*patch);
                    audio = vae.stream_step(patch->values, patch->frames, *state_);
                    validate_vocoder_audio(audio, emitted_ ? patch_samples : patch_samples - lookahead_samples);
                    emitted_ += static_cast<int64_t>(audio.samples.size());
                    return audio;
                }
                if (!talker.finished()) return audio;
            }
            // The terminal patch can set finished() while still yielding stable audio.
            if (emitted_) {
                audio = vae.flush_stream(*state_);
                validate_vocoder_audio(audio, lookahead_samples);
                emitted_ += static_cast<int64_t>(audio.samples.size());
            }
            state_.reset();
            finished_ = true;
            return audio;
        } catch (...) {
            cancel();
            throw;
        }
    }

    bool finished() const {
        if (!state_ && !finished_) throw std::runtime_error("AmphionLive Vocoder: no active reply");
        return finished_;
    }

    int64_t emitted_samples() const noexcept { return emitted_; }

    void cancel() {
        state_.reset();
        emitted_ = 0;
        finished_ = false;
        talker.cancel();
    }

private:
    using State = decltype(std::declval<Decoder &>().create_stream_state(patch_frames));
    std::optional<State> state_;
    int64_t emitted_ = 0;
    bool finished_ = false;
};

}  // namespace detail

class Vocoder {
public:
    void open(std::shared_ptr<const Bundle> bundle, core::BackendConfig backend);
    void begin_reply(uint64_t seed);
    void push_text(std::string_view delta, bool end_of_text = false);
    // Pull through finished(), including the separate tail. Empty before then means waiting for text.
    models::dots_tts::DotsDecodedAudio next_audio();
    bool finished() const;
    int64_t emitted_samples() const;
    void cancel();
    void close() noexcept;

private:
    using Stream = detail::VocoderStream<Talker, models::dots_tts::DotsAudioVAEComponent>;
    Stream & stream() const;
    std::unique_ptr<Stream> stream_;
};

}  // namespace engine::community_models::amphionlive
