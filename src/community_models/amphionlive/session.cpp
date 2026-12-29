#include "engine/community_models/amphionlive/session.h"
#include "engine/community_models/amphionlive/vocoder.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/tokenizers/llama_bpe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <limits>
#include <mutex>
#include <set>
#include <utility>
#ifdef _WIN32
#include <cstdio>
#include <share.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <linux/fs.h>
#include <linux/magic.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

namespace engine::community_models::amphionlive {
void detail::validate_talker_inventory(const Manifest & manifest) {
    const auto & files = manifest.talker.files;
    if (std::filesystem::u8path(manifest.voice.reference.path).extension() != ".wav")
        throw runtime::InvalidRequestError("AmphionLive: Talker requires a pinned WAV reference");
    if (files.count("llm_config.json") + files.count("llm_config/config.json") != 1)
        throw runtime::InvalidRequestError("AmphionLive: missing or ambiguous Talker LLM configuration");
    std::optional<std::string> tokenizer;
    for (const std::string prefix : {"", "tokenizer/", "llm_config/"}) {
        if (!files.count(prefix + "tokenizer.json")) continue;
        if (tokenizer) throw runtime::InvalidRequestError("AmphionLive: ambiguous Talker tokenizer");
        tokenizer = prefix;
    }
    if (!tokenizer) throw runtime::InvalidRequestError("AmphionLive: missing Talker tokenizer.json");
    for (const auto * name : {"tokenizer_config.json", "vocab.json", "merges.txt"}) {
        if (!files.count(*tokenizer + name))
            throw runtime::InvalidRequestError(std::string("AmphionLive: missing Talker ") + *tokenizer + name);
    }
}

void detail::validate_talker_reference(const std::filesystem::path & path, float max_seconds) {
    auto voice = audio::read_wav_f32(path);
    if (voice.sample_rate != LocalProfile::input_rate || voice.channels != LocalProfile::input_channels ||
        !std::all_of(voice.samples.begin(), voice.samples.end(), [](float x) { return std::isfinite(x); }) ||
        std::none_of(voice.samples.begin(), voice.samples.end(), [](float x) { return x != 0; }))
        throw runtime::InvalidRequestError("AmphionLive: expected non-silent finite mono 16 kHz WAV reference");
    if (!std::isfinite(max_seconds) || max_seconds <= 0 ||
        max_seconds * LocalProfile::input_rate >= static_cast<float>(std::numeric_limits<int64_t>::max()))
        throw runtime::InvalidRequestError("AmphionLive: invalid speaker reference duration");
    // CAMPPlus checks its window after truncation, trimming and the 16->48->16 kHz round trip.
    const auto prepared = models::dots_tts::prepare_dots_reference_audio(
        {voice.sample_rate, voice.channels, std::move(voice.samples)}, LocalProfile::output_rate,
        patch_samples, max_seconds);
    if (prepared.speaker_fbank.frames <= 0 || prepared.speaker_fbank.dims != 80 ||
        prepared.waveform_vocoder_rate.empty() || prepared.waveform_vocoder_rate.size() / patch_samples >= 512)
        throw runtime::InvalidRequestError("AmphionLive: invalid speaker features or reference patch count");
}

#ifdef __linux__
bool detail::immutable_filesystem(long type) {
    // A read-only bind mount alone does not exclude writes through another mount.
    return type == SQUASHFS_MAGIC || type == 0xE0F5E1E2UL; // EROFS_SUPER_MAGIC_V1
}

std::function<void()> detail::pin_members(const std::vector<std::filesystem::path> & paths) {
    namespace fs = std::filesystem;
    struct Pins {
        int changes = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
        std::vector<int> files;
        std::vector<timespec> changed;
        std::vector<bool> leased;
        ~Pins() {
            for (int fd : files) ::close(fd);
            if (changes >= 0) ::close(changes);
        }
    };
    auto pins = std::make_shared<Pins>();
    pins->files.reserve(paths.size());
    std::set<fs::path> directories;
    for (const auto & path : paths) {
        if (fs::canonical(path) != path) throw std::runtime_error("AmphionLive: aliased installation member");
        for (auto dir = path.parent_path(); dir != dir.root_path(); dir = dir.parent_path())
            directories.insert(dir);
    }
    // Watch ancestors before resolving members. Keep events unread: a move,
    // write, lost watch or queue overflow invalidates this lease permanently.
    for (const auto & dir : directories) {
        if (::inotify_add_watch(pins->changes, dir.c_str(),
                                IN_MOVE_SELF | IN_DELETE_SELF | IN_ONLYDIR | IN_DONT_FOLLOW) < 0)
            throw std::runtime_error("AmphionLive: cannot watch installation directory");
    }
    for (const auto & path : paths) {
        if (::inotify_add_watch(pins->changes, path.c_str(), IN_MOVE_SELF | IN_DELETE_SELF | IN_MODIFY |
                                IN_ATTRIB | IN_CLOSE_WRITE | IN_DONT_FOLLOW) < 0)
            throw std::runtime_error("AmphionLive: cannot watch installation member");
        const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) throw std::runtime_error("AmphionLive: cannot pin installation member");
        pins->files.push_back(fd);
        struct stat info{};
        if (::fstat(fd, &info)) throw std::runtime_error("AmphionLive: cannot inspect pinned member");
        // A writable MAP_SHARED can dirty bytes without any inotify event.
        // Acquire the read lease before hashing: existing writers (including
        // mappings) exclude it, and a subsequent break invalidates the lease.
        bool verity = false;
#ifdef FS_VERITY_FL
        int flags = 0;
        verity = ::ioctl(fd, FS_IOC_GETFLAGS, &flags) == 0 && (flags & FS_VERITY_FL);
#endif
        struct statfs volume{};
        const bool immutable = verity || (::fstatfs(fd, &volume) == 0 && immutable_filesystem(volume.f_type));
        if (!immutable && (::fcntl(fd, F_SETSIG, SIGURG) < 0 || ::fcntl(fd, F_SETLEASE, F_RDLCK) < 0))
            throw std::runtime_error("AmphionLive: require fs-verity, SquashFS, EROFS or a read lease (owner or CAP_LEASE, no writers)");
        pins->leased.push_back(!immutable);
        pins->changed.push_back(info.st_ctim);
    }
    auto check = [pins, paths] {
        for (size_t i = 0; i < paths.size(); ++i) {
            struct stat held{}, named{};
            if ((pins->leased[i] && ::fcntl(pins->files[i], F_GETLEASE) != F_RDLCK) ||
                ::fstat(pins->files[i], &held) || ::lstat(paths[i].c_str(), &named) ||
                !S_ISREG(held.st_mode) || held.st_nlink != 1 ||
                held.st_ctim.tv_sec != pins->changed[i].tv_sec || held.st_ctim.tv_nsec != pins->changed[i].tv_nsec ||
                held.st_dev != named.st_dev || held.st_ino != named.st_ino)
                throw std::runtime_error("AmphionLive: installation identity changed");
        }
        pollfd event{pins->changes, POLLIN, 0};
        if (::poll(&event, 1, 0) != 0) throw std::runtime_error("AmphionLive: installation changed");
    };
    check();
    return check;
}
#endif

namespace {

using namespace std::chrono_literals;
using runtime::InvalidRequestError;
using runtime::StreamEvent;
constexpr int64_t hop = PerceptionFrame::samples;
constexpr int64_t prime_samples = SessionExecution::prime_frames * hop;
constexpr int64_t lag_samples = SessionExecution::lag_frames * hop;
constexpr int64_t capacity = SessionExecution::capacity;
constexpr int64_t max_samples = capacity * hop - lag_samples;

struct Verified {
    std::shared_ptr<const Bundle> bundle;
    std::function<void()> check;
    detail::OpenBundle acquire = detail::exclusive_streams([model = bundle, validate = check] {
        validate();
        return model;
    });

    const std::shared_ptr<const Bundle> & checked(const runtime::TaskRequest & request) const {
        runtime::throw_if_cancelled(request);
        check();
        return bundle;
    }
};

class CudaStages final : public detail::Stages {
    core::ExecutionContext execution_;
    Perception perception_;
    Backbone backbone_;
    Fusion fusion_;
    std::unique_ptr<FusionStream> stream_;
    tokenizers::LlamaBpeTokenizer tokenizer_;
    Vocoder speech_;

public:
    static core::ExecutionContext checked(core::BackendConfig backend) {
        core::ExecutionContext context(backend);
        detail::confirm_device(backend, context);
        return context;
    }

    CudaStages(const Verified & lease, core::BackendConfig backend, const runtime::TaskRequest & request)
        : execution_(checked(backend)),
          perception_(lease.checked(request), execution_),
          backbone_(*lease.checked(request), execution_, capacity),
          fusion_(*lease.checked(request), backbone_),
          tokenizer_((lease.checked(request), tokenizers::LlamaBpeTokenizerSpec{
              {}, {}, lease.bundle->manifest.descriptor.parent_path() / std::filesystem::u8path(lease.bundle->manifest.thinker.root) / "tokenizer_config.json",
              lease.bundle->manifest.descriptor.parent_path() / std::filesystem::u8path(lease.bundle->manifest.thinker.root) / "tokenizer.json",
              tokenizers::LlamaBpePreTokenizer::Qwen35})) {
        speech_.open(lease.checked(request), backend);
        lease.check();
    }

    SessionExecution execution() const override { return {execution_.config(), backbone_.stats()}; }
    void reset() override {
        perception_.reset();
        stream_ = fusion_.create_stream(capacity);
    }
    std::vector<PerceptionFrame> push(const runtime::AudioChunk & chunk) override { return perception_.push(chunk); }
    std::vector<PerceptionFrame> finish() override { return perception_.finish(); }
    FusionResult step(const PerceptionFrame & frame, int32_t previous) override {
        return stream_->step(frame, previous);
    }
    void consumed() override { stream_->mark_consumed(); }
    std::string decode(int32_t token) override { return tokenizer_.decode({token}); }
    std::vector<int32_t> encode(const std::string & result) override { return tokenizer_.encode(result, false); }
    void begin_reply(uint64_t seed) override { speech_.begin_reply(seed); }
    void text(std::string_view bytes, bool end) override { speech_.push_text(bytes, end); }
    runtime::AudioBuffer pull() override {
        auto audio = speech_.next_audio();
        if (audio.sample_rate != LocalProfile::output_rate)
            throw std::runtime_error("AmphionLive: wrong vocoder sample rate");
        return {LocalProfile::output_rate, 1, std::move(audio.samples)};
    }
    bool finished() const override { return speech_.finished(); }
    void cancel() override { speech_.cancel(); }
};

std::atomic<int64_t> generation{0};

std::string local_session_id(int64_t epoch) {
    auto id = std::to_string(epoch);
    return std::string(64 - id.size(), '0') + id;
}

class Stream {
    std::shared_ptr<const Bundle> bundle_;
    std::unique_ptr<detail::Stages> stages_;
    const SessionObserver & observer_;
    runtime::TaskRequest request_;
    Turns turns_;
    int64_t received_ = 0;
    int64_t frames_ = 0;
    int64_t reply_ = 0;
    int32_t previous_ = FusionTokens::pad;
    bool speaking_ = false;
    bool ending_ = false;
    bool muted_ = false;
    bool consume_next_ = false;
    bool fusion_open_ = false;
    bool awaiting_playback_ = false;
    int64_t tail_frame_ = 0;
    // Synthesis can run ahead of playback by at most the session frame budget.
    // Commands for older audio advance the wire sequence, not Turns' sequence.
    std::deque<PlaybackSpan> playback_;
    int64_t turn_seq_ = 0;
    TurnKey interrupted_;
    static constexpr size_t envelope_limit = 8192;
    std::string envelope_;
    bool envelope_complete_ = false;
    bool waiting_ = false;
    std::optional<Turns::Clock::time_point> delivered_at_;
    int64_t delivery_frame_ = 0;
    bool eof_ = false;
    int64_t next_patch_ = 0;
    int64_t patches_ = 0;
    std::deque<int32_t> feedback_;
    std::deque<int32_t> predictions_;
    std::optional<std::string> delayed_;
    std::string speech_bytes_;
    int64_t published_ = 0;
    int64_t played_ = 0;

    std::string next_id() const {
        if (reply_ >= capacity) throw InvalidRequestError("AmphionLive: reply budget exhausted");
        return "r" + std::to_string(reply_ + 1);
    }
    std::string call_id() const { return "call-" + std::to_string(key.epoch) + "-" + key.reply_id; }

    void retire_audio() {
        if (played_ < published_) playback_.push_back({key, base, published_, played_});
        base += published_;
        published_ = played_ = 0;
        awaiting_playback_ = false;
    }

    void begin(bool resumed = false, bool speech = true) {
        retire_audio();
        key.reply_id = next_id();
        if (!resumed) turns_.start_reply(key.reply_id);
        ++reply_;
        if (speech) {
            check_cancelled();
            stages_->begin_reply(reply_);
            if (observer_.begin_reply) observer_.begin_reply(key, reply_);
            check_cancelled();
            speaking_ = true;
            next_patch_ = frames_ + Bundle::speech_delay_frames;
        }
    }

    void collect(StreamEvent & out, bool yielded = false) {
        auto events = turns_.take_events();
        if (yielded && key.reply_id.empty())
            events.push_back({playback_.empty() ? key : playback_.front().key, 0, Yield{false}});
        for (auto & event : events) {
            // Turns closes a pending call with ToolRejected instead of Yield.
            if (yielded && std::holds_alternative<ToolRejected>(event.payload)) event.payload = Yield{false};
            if (std::holds_alternative<ReplyDone>(event.payload) && event.source.reply_id == key.reply_id) {
                waiting_ = false;
                retire_audio();
                key.reply_id.clear();
            }
            auto delta = event.stream_event();
            if (!delta) continue;
            if (!out.partial_text) out.partial_text.emplace();
            if (delta->partial_text) out.partial_text->text += delta->partial_text->text;
            for (auto & artifact : delta->output_artifacts) {
                if (eof_) terminal_artifacts.push_back(artifact);
                out.output_artifacts.push_back(std::move(artifact));
            }
        }
    }

    void cancel_reply() {
        if (speaking_) stages_->cancel();
        speaking_ = ending_ = waiting_ = false;
        envelope_.clear();
        envelope_complete_ = false;
        delayed_.reset();
        speech_bytes_.clear();
        feedback_.clear();
        predictions_.clear();
        awaiting_playback_ = false;
        previous_ = FusionTokens::pad;
        consume_next_ = true;
    }

    // Turns measures time relative to delivery, not envelope completion.
    // While a chunk is still being assembled its call has age zero.
    Turns::Clock::time_point response_clock() const {
        if (!waiting_ || !delivered_at_) return {};
        return Turns::Clock::time_point(stages_->now() - *delivered_at_);
    }

    void publish_call() {
        check_cancelled();
        // A failed admission already queued the rejection and reply boundary.
        // Leave them for collect() so previously published PCM stays playable.
        waiting_ = false;
        if (turns_.begin_call(call_id())) {
            turns_.call_fragment(envelope_);
            const auto framing = 3 + (previous_ == FusionTokens::tool_call_end ? 1 : 0);
            waiting_ = !eof_ && capacity - frames_ >= framing && capacity - delivery_frame_ >= 3;
            if (waiting_) turns_.end_call(policy, {});
            else turns_.cancel_call();
        }
        delivered_at_.reset();
        envelope_.clear();
        envelope_complete_ = false;
    }

    void pull(StreamEvent & out) {
        runtime::throw_if_cancelled(request_);
        auto audio = stages_->pull();
        check_cancelled();
        const bool finished = stages_->finished();
        if (ending_ && audio.samples.empty() && !finished)
            throw std::runtime_error("AmphionLive: stalled vocoder after text end");
        if (!audio.samples.empty()) {
            if (++patches_ > capacity) throw std::runtime_error("AmphionLive: speech budget exhausted");
            next_patch_ = frames_ + 2;
            if (audio.sample_rate != LocalProfile::output_rate || audio.channels != 1 ||
                audio.samples.size() > detail::patch_samples)
                throw std::runtime_error("AmphionLive: invalid speech patch");
        }
        if (observer_.audio) {
            observer_.audio({key, frames_ - 1, published_, audio, finished});
            check_cancelled();
        }
        if (!audio.samples.empty()) {
            turns_.published_frames(static_cast<int64_t>(audio.samples.size()));
            published_ += static_cast<int64_t>(audio.samples.size());
            if (out.audio_output) runtime::append_audio_buffer(*out.audio_output, audio);
            else out.audio_output = std::move(audio);
        }
        if (finished) {
            // Playback owns PCM, not the completed Talker's decode history.
            stages_->cancel();
            speaking_ = ending_ = false;
            if (envelope_.empty()) {
                turns_.end_audio();
                awaiting_playback_ = !eof_ && played_ < published_;
                tail_frame_ = frames_;
                if (!awaiting_playback_) turns_.eos();
            } else if (envelope_complete_) publish_call();
        }
    }

    void speech_text(std::string_view delta, bool end) {
        stages_->text(delta, end);
        if (observer_.speech_text) {
            observer_.speech_text(key, delta, end);
            check_cancelled();
        }
    }

    void flush_text() {
        if (delayed_) {
            speech_bytes_ += *delayed_;
            auto prefix = text::consume_utf8_prefix(speech_bytes_);
            if (!prefix.empty()) speech_text(prefix, false);
            delayed_.reset();
        }
    }

    void end_text() {
        flush_text();
        if (!speech_bytes_.empty()) {
            speech_text(text::repair_utf8(speech_bytes_), false);
            speech_bytes_.clear();
        }
        speech_text({}, true);
        ending_ = true;
    }

    void token(int32_t id) {
        if (!envelope_.empty()) {
            if (id == FusionTokens::pad) return;
            if (id == FusionTokens::im_end && envelope_.size() <= envelope_limit) {
                envelope_.clear();
                if (!speaking_) turns_.eos();
                return;
            }
            // Keep one excess byte for ToolError::TooLarge, then consume the rest
            // of the envelope without decoding its arguments as speech.
            if (envelope_.size() <= envelope_limit)
                envelope_.append(stages_->decode(id), 0, envelope_limit + 1 - envelope_.size());
            if (id == FusionTokens::tool_call_end || id == FusionTokens::im_end) {
                envelope_complete_ = true;
                if (!speaking_) publish_call();
            }
        } else if (id == FusionTokens::tool_call) {
            // Turns::begin_call closes audio. Keep service bytes separate until
            // the VAE has actually published its final lookahead samples.
            if (!speaking_) begin(false, false);
            else if (!ending_) end_text();
            envelope_ = "<tool_call>";
        } else if (id == FusionTokens::im_start) {
            if (!speaking_) begin();
        } else if (id == FusionTokens::im_end || id == FusionTokens::pad) {
            if (speaking_ && !ending_) end_text();
            // Feedback may end without another Talker turn. ReplyDone moves
            // only the unacknowledged audio into the playback queue.
            else if (id == FusionTokens::im_end && !speaking_ && !key.reply_id.empty()) turns_.eos();
        } else if (id < FusionTokens::pad) {
            if (!speaking_) begin();
            delayed_ = stages_->decode(id);
            turns_.text_delta(*delayed_);
        }
    }

    void deliver_predictions() {
        if (awaiting_playback_ && !eof_ && (frames_ - 1) / 2 == (tail_frame_ - 1) / 2) return;
        while (!predictions_.empty() && !waiting_ && !envelope_complete_) {
            runtime::throw_if_cancelled(request_);
            const auto id = predictions_.front();
            if (ending_ && envelope_.empty() && id != FusionTokens::tool_call) break;
            predictions_.pop_front();
            flush_text();
            token(id);
        }
    }

    void listen(PerceptionFrame frame, StreamEvent & out) {
        runtime::throw_if_cancelled(request_);
        frame.start_sample -= prime_samples;
        if (frame.start_sample != frames_ * hop || frame.valid_samples <= 0 || frame.valid_samples > hop)
            throw std::runtime_error("AmphionLive: invalid encoder clock");
        auto input = turns_.before_frame(response_clock());
        collect(out);
        if (input.result) {
            waiting_ = false;
            awaiting_playback_ = played_ < published_;
            tail_frame_ = frames_;
        }
        const bool injecting = !feedback_.empty();
        if (injecting) {
            previous_ = feedback_.front();
            feedback_.pop_front();
        }
        // A terminal partial frame or a full context cannot accept a marker.
        const bool consumed = consume_next_;
        const bool reopening = consumed && previous_ == FusionTokens::im_start;
        if (consume_next_) {
            stages_->consumed();
            check_cancelled();
            consume_next_ = false;
        }
        const auto input_token = reopening ? FusionTokens::pad : previous_;
        auto result = stages_->step(frame, input_token);
        check_cancelled();
        // FusionResult::closed describes just this embedding. A pad does
        // not close the reply opened by im_start.
        fusion_open_ = !consumed && input_token != FusionTokens::im_end &&
                       (fusion_open_ || input_token == FusionTokens::im_start);
        if (result.frame != frames_ || result.user_frame != frames_ - SessionExecution::lag_frames)
            throw std::runtime_error("AmphionLive: invalid fusion clock");
        if (observer_.frame) {
            observer_.frame({frame, input_token, consumed, result, stages_->execution()});
            check_cancelled();
        }
        ++frames_;
        previous_ = FusionTokens::pad;
        if (muted_) return;
        if (frames_ == 1) {
            // The lag slot can open the first real slot, but is not user speech.
            if (result.logits.empty()) throw std::runtime_error("AmphionLive: empty prediction");
            if (std::max_element(result.logits.begin(), result.logits.end()) - result.logits.begin() ==
                FusionTokens::im_start)
                previous_ = FusionTokens::im_start;
            return;
        }
        if ((speaking_ || awaiting_playback_ || input.hold || injecting || !envelope_.empty() ||
             !playback_.empty() || !predictions_.empty()) &&
            result.yield_probability >= .5f) {
            cancel_reply();
            if (!key.reply_id.empty()) turns_.yield(false);
            collect(out, true);
            if (!playback_.empty()) {
                base = playback_.front().base;
                played_ = playback_.front().played;
                playback_.clear();
            }
            published_ = played_;
            cut = base + played_;
            out.audio_output.reset();
            return;
        }
        if (reopening) {
            // The consumed slot still hears yield. Only a surviving resume
            // supplies im_start on the next frame instead of these logits.
            previous_ = FusionTokens::im_start;
            ++next_patch_;
            return;
        }
        if (input.hold || !feedback_.empty()) return;
        // The service boundary belongs to the thinker clock, even when the
        // preceding speech hasn't finished or the terminator is still queued.
        if (!envelope_complete_ && (predictions_.empty() || predictions_.back() != FusionTokens::tool_call_end)) {
            flush_text();
            if (result.logits.empty()) throw std::runtime_error("AmphionLive: empty prediction");
            previous_ = static_cast<int32_t>(std::max_element(result.logits.begin(), result.logits.end()) -
                                             result.logits.begin());
            // Both consumed and im_end occupy open slots but close the next embedding.
            if ((consumed || (result.closed && !fusion_open_) || input_token == FusionTokens::im_end) &&
                (previous_ < FusionTokens::pad || previous_ == FusionTokens::tool_call ||
                 previous_ == FusionTokens::im_end))
                previous_ = FusionTokens::pad;
            if (previous_ != FusionTokens::pad || !envelope_.empty() ||
                (!fusion_open_ && (!predictions_.empty() || (!ending_ && !awaiting_playback_))))
                predictions_.push_back(previous_);
        }
        deliver_predictions();
        if (speaking_ && frames_ >= next_patch_) {
            pull(out);
        }
        collect(out);
    }

public:
    TurnKey key;
    std::vector<runtime::VoiceArtifact> terminal_artifacts;
    int64_t seq = 0;
    int64_t base = 0;
    std::optional<int64_t> cut;
    ToolPolicy policy;

    Stream(std::shared_ptr<const Bundle> bundle, std::unique_ptr<detail::Stages> stages, const runtime::TaskRequest & request,
           int64_t epoch, const SessionObserver & observer)
        : bundle_(std::move(bundle)), stages_(std::move(stages)), observer_(observer), request_(request),
          turns_(*bundle_, local_session_id(epoch), epoch, 30s), key{local_session_id(epoch), epoch, {}} {}

    StreamEvent start() {
        check_cancelled();
        stages_->reset();
        // Keep the encoder's actual attention, convolution and waveform caches,
        // but hide the 38 private pairs from both fusion and the microphone.
        for (int64_t offset = 0; offset < prime_samples; offset += 2 * hop) {
            runtime::throw_if_cancelled(request_);
            auto pair = stages_->push({16000, 1, offset, std::vector<float>(2 * hop)});
            check_cancelled();
            if (pair.size() != 2 || pair[0].start_sample != offset || pair[1].start_sample != offset + hop ||
                pair[0].valid_samples != hop || pair[1].valid_samples != hop)
                throw std::runtime_error("AmphionLive: invalid encoder prime");
        }
        auto lag = stages_->push({16000, 1, prime_samples, std::vector<float>(lag_samples)});
        check_cancelled();
        if (!lag.empty())
            throw std::runtime_error("AmphionLive: unexpected lag output");
        if (observer_.started) {
            observer_.started(key.epoch, stages_->execution());
            check_cancelled();
        }
        return {};
    }

    void check_cancelled() const { runtime::throw_if_cancelled(request_); }
    bool cancelled() const {
        return request_.cancel_flag && request_.cancel_flag->load(std::memory_order_relaxed);
    }

    void expect_delivery(int64_t end_sample) {
        // Perception commits pairs, including the leading lag block.
        delivery_frame_ = 2 * ((end_sample + lag_samples) / (2 * hop));
    }

    void retract_cancelled(std::vector<runtime::VoiceArtifact> & artifacts) const {
        artifacts.erase(std::remove_if(artifacts.begin(), artifacts.end(), [&](const auto & artifact) {
            return artifact.id == "studio.duplex.v1.tool_call" &&
                   (!waiting_ || capacity - frames_ < 3 || artifact.meta.at("call_id") != call_id());
        }), artifacts.end());
    }

    void prepare_delivery(StreamEvent & event) {
        retract_cancelled(event.output_artifacts);
        if (waiting_ && !delivered_at_ && std::any_of(event.output_artifacts.begin(), event.output_artifacts.end(),
                [](const auto & artifact) { return artifact.id == "studio.duplex.v1.tool_call"; }))
            delivered_at_ = stages_->now();
        check_cancelled();
    }

    StreamEvent advance(std::vector<float> samples) {
        check_cancelled();
        StreamEvent out;
        if (samples.size() > static_cast<size_t>(max_samples - received_))
            throw InvalidRequestError("AmphionLive: input exceeds context");
        const auto start = prime_samples + lag_samples + received_;
        received_ += static_cast<int64_t>(samples.size());
        for (auto & frame : stages_->push({16000, 1, start, std::move(samples)}))
            listen(std::move(frame), out);
        check_cancelled();
        return out;
    }

    std::optional<StreamEvent> drain() {
        runtime::throw_if_cancelled(request_);
        StreamEvent out;
        if (!eof_) {
            eof_ = true;
            auto tail = stages_->finish();
            check_cancelled();
            for (auto & frame : tail) listen(std::move(frame), out);
            // Feedback requires real hearing slots; EOF is not silent PCM.
            if (!feedback_.empty())
                throw InvalidRequestError("AmphionLive: input ended before tool feedback reached fusion");
            retract_cancelled(out.output_artifacts);
            retract_cancelled(terminal_artifacts);
            if (awaiting_playback_) {
                turns_.eos();
                // Retire the key before replaying the next reply's queue.
                collect(out);
            }
            deliver_predictions();
            if (speaking_ && !ending_) end_text();
            collect(out);
            return out;
        }
        if (!predictions_.empty() && !waiting_ && !speaking_) {
            deliver_predictions();
            if (speaking_ && !ending_) end_text();
            collect(out);
            return out;
        }
        if (speaking_) {
            pull(out);
            collect(out);
            return out;
        }
        turns_.end_session();
        collect(out);
        return std::nullopt;
    }

    const TurnKey & playback_key() const {
        if (muted_) return interrupted_;
        return playback_.empty() ? key : playback_.front().key;
    }

    std::vector<PlaybackSpan> pending_playback() const {
        std::vector<PlaybackSpan> spans(playback_.begin(), playback_.end());
        if (!muted_ && !key.reply_id.empty() && published_ > played_)
            spans.push_back({key, base, published_, played_});
        return spans;
    }

    bool matches(const TurnCommand & command) const {
        const auto & target = playback_key();
        return !target.reply_id.empty() && command.seq == seq + 1 && command.target.session_id == target.session_id &&
               command.target.epoch == target.epoch && command.target.reply_id == target.reply_id;
    }

    ControlStatus progress(const TurnCommand & command, int64_t played, bool interrupt) {
        check_cancelled();
        if (muted_ || !matches(command)) return ControlStatus::Stale;
        if (!playback_.empty()) {
            auto & head = playback_.front();
            if (played < head.played || played > head.published || (!interrupt && played == head.played))
                return ControlStatus::InvalidCursor;
            if (!interrupt) {
                head.played = played;
                if (played == head.published) playback_.pop_front();
                ++seq;
                return ControlStatus::Accepted;
            }
        }
        if (!key.reply_id.empty()) {
            TurnCommand local{key, turn_seq_ + 1};
            auto status = interrupt ? turns_.interrupt_output(local, playback_.empty() ? played : played_)
                                    : turns_.played_frames(local, played);
            if (status != ControlStatus::Accepted) return status;
            ++turn_seq_;
        }
        ++seq;
        played_ = played;
        if (interrupt) {
            interrupted_ = command.target;
            if (!playback_.empty()) base = playback_.front().base;
            playback_.clear();
            published_ = played;
            muted_ = true;
            cancel_reply();
            turns_.take_events();
        } else if (awaiting_playback_ && played_ == published_) {
            awaiting_playback_ = false;
            if (feedback_.empty()) {
                turns_.eos();
                turns_.take_events();
                key.reply_id.clear();
            }
        }
        return ControlStatus::Accepted;
    }

    ControlStatus interrupt_at(int64_t cursor) {
        check_cancelled();
        if (muted_ || playback_key().reply_id.empty()) return ControlStatus::Stale;
        const int64_t confirmed = playback_.empty() ? base + played_ : playback_.front().base + playback_.front().played;
        if (cursor < confirmed || cursor > base + published_) return ControlStatus::InvalidCursor;
        // An absolute cursor acknowledges all earlier spans in the same command.
        while (!playback_.empty() && cursor > playback_.front().base + playback_.front().published)
            playback_.pop_front();
        const int64_t start = playback_.empty() ? base : playback_.front().base;
        return progress({playback_key(), seq + 1}, cursor - start, true);
    }

    ControlStatus resume(const TurnCommand & command) {
        check_cancelled();
        if (!muted_ || !matches(command) || reply_ >= capacity) return ControlStatus::Stale;
        const bool suspended = !key.reply_id.empty();
        if (suspended) {
            auto status = turns_.resume_output({key, turn_seq_ + 1}, next_id());
            if (status != ControlStatus::Accepted) return status;
            ++turn_seq_;
        }
        ++seq;
        muted_ = false;
        begin(suspended);
        previous_ = FusionTokens::im_start;
        return ControlStatus::Accepted;
    }

    void result(const chat::DuplexToolResult & value) {
        check_cancelled();
        const auto submitted = response_clock();
        if (!waiting_ || !delivered_at_ || !feedback_.empty() || value.call_id != call_id() || value.result.size() > 4096 ||
            value.result.find('\0') != std::string::npos || text::repair_utf8(value.result) != value.result)
            throw InvalidRequestError("AmphionLive: stale or invalid tool result");
        const auto ids = stages_->encode(value.result);
        check_cancelled();
        std::deque<int32_t> response;
        if (previous_ == FusionTokens::tool_call_end) response.push_back(previous_);
        if (response.size() + ids.size() + 3 > static_cast<size_t>(capacity - frames_))
            throw InvalidRequestError("AmphionLive: tool response exceeds context");
        response.push_back(FusionTokens::im_start);
        response.push_back(FusionTokens::tool_response);
        response.insert(response.end(), ids.begin(), ids.end());
        response.push_back(FusionTokens::tool_response_end);
        check_cancelled();
        const auto status = turns_.tool_result({key, turn_seq_ + 1}, value, submitted);
        if (status == ControlStatus::TimedOut) {
            // Expiration closes the turn synchronously. Transfer its outstanding
            // PCM to playback before the next control, without waiting for input.
            StreamEvent closed;
            collect(closed);
            throw InvalidRequestError("AmphionLive: tool result timed out");
        }
        if (status != ControlStatus::Accepted)
            throw InvalidRequestError("AmphionLive: stale or invalid tool result");
        feedback_.swap(response);
        ++turn_seq_;
        ++seq;
    }
};

class Binding final : public chat::TaskSession {
public:
    std::weak_ptr<Stream> active;
    SessionObserver observer;

    Binding(detail::OpenBundle verify, detail::BindStages open) {
        bind_chat(ModelEntry::family, [this, verify, open](const runtime::TaskRequest & request, chat::HistoryMode mode) {
            if (mode != chat::HistoryMode::Request || request.audio_input || request.text_input || request.voice ||
                !request.input_artifacts.empty() || !request.options.empty() || !request.option_arrays.empty())
                throw InvalidRequestError("AmphionLive: streaming PCM only, no request options");
            runtime::throw_if_cancelled(request);
            chat::UserTurn turn;
            turn.output_sample_rate = LocalProfile::output_rate;
            turn.max_audio_seconds = double(max_samples) / LocalProfile::input_rate;
            turn.duplex = [this, verify, open, request] {
                auto bundle = verify();
                runtime::throw_if_cancelled(request);
                auto stages = open(bundle, request);
                runtime::throw_if_cancelled(request);
                auto stream = std::make_shared<Stream>(bundle, std::move(stages), request, ++generation, observer);
                active = stream;
                chat::DuplexPcmSource source;
                source.input_rate = LocalProfile::input_rate;
                source.start = [stream] { return stream->start(); };
                source.advance = [stream](std::vector<float> pcm) { return stream->advance(std::move(pcm)); };
                source.drain = [stream] {
                    auto delta = stream->drain();
                    stream->check_cancelled();
                    return delta;
                };
                return std::make_unique<chat::Duplex>(std::move(source));
            };
            return turn;
        }, {runtime::StreamingInputKind::AudioChunks, runtime::StreamingOutputKind::FinalResult, hop, .08});
    }

    std::string family() const override { return ModelEntry::family; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::SpeechToSpeech; }
    runtime::RunMode run_mode() const override { return runtime::RunMode::Streaming; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        if (request.text || request.voice || !request.options.empty() || !request.option_arrays.empty() ||
            (request.audio && (request.audio->sample_rate != LocalProfile::input_rate || request.audio->channels != 1 ||
                               request.audio->max_input_samples < 0 || request.audio->max_input_samples > max_samples)))
            throw InvalidRequestError("AmphionLive: expected mono 16000 Hz PCM without options");
    }
};

// TaskSession owns execution and publication. The outer streaming-only interface
// checks the original clock before Duplex can discard offsets or resample PCM.
class LiveSession final : public Session, private Conversation {
    Binding binding_;
    bool has_sink_ = false;
    int64_t offset_ = 0;
    int64_t published_ = 0;

    std::shared_ptr<Stream> active() const {
        auto stream = binding_.active.lock();
        if (!stream) throw InvalidRequestError("AmphionLive: no active stream");
        return stream;
    }

public:
    LiveSession(detail::OpenBundle verify, detail::BindStages open)
        : binding_(std::move(verify), std::move(open)) {}
    std::string family() const override { return binding_.family(); }
    runtime::VoiceTaskKind task_kind() const override { return binding_.task_kind(); }
    runtime::RunMode run_mode() const override { return binding_.run_mode(); }
    runtime::StreamingPolicy streaming_policy() const override { return binding_.streaming_policy(); }
    void prepare(const runtime::SessionPreparationRequest & request) override { binding_.prepare(request); }
    Conversation & conversation() override { return *this; }
    bool duplex_active() const override { return !binding_.active.expired(); }
    void set_observer(SessionObserver observer) override {
        if (duplex_active()) throw InvalidRequestError("AmphionLive: cannot change observer during a stream");
        binding_.observer = std::move(observer);
    }
    chat::DuplexProfile duplex_profile() const override { return chat::DuplexProfile::Unsupported; }
    void set_stream_event_sink(runtime::StreamEventCallback sink) override {
        has_sink_ = static_cast<bool>(sink);
        binding_.set_stream_event_sink(std::move(sink));
        if (!has_sink_) {
            auto stream = binding_.active.lock();
            if (stream && stream->cancelled()) reset();
        }
    }
    void reset() override { binding_.reset(); }
    void start_stream(const runtime::TaskRequest & request) override {
        runtime::throw_if_cancelled(request);
        if (request.audio_input) {
            const auto & input = *request.audio_input;
            if (input.sample_rate != LocalProfile::input_rate || input.channels != LocalProfile::input_channels ||
                input.samples.size() > static_cast<size_t>(max_samples) ||
                !std::all_of(input.samples.begin(), input.samples.end(), [](float x) { return std::isfinite(x); }))
                throw InvalidRequestError("AmphionLive: expected finite mono 16000 Hz input");
        }
        // The runner sends the recording again as chunks. Do not retain or
        // feed that PCM twice, including the format-only live input buffer.
        runtime::TaskRequest control;
        control.cancel_flag = request.cancel_flag;
        if (request.text_input || request.voice || !request.input_artifacts.empty() ||
            !request.options.empty() || !request.option_arrays.empty())
            throw InvalidRequestError("AmphionLive: streaming PCM only, no request options");
        offset_ = published_ = 0;
        try {
            binding_.start_stream(control);
            runtime::throw_if_cancelled(control);
        } catch (...) {
            reset();
            throw;
        }
    }
    StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        if (chunk.sample_rate != LocalProfile::input_rate || chunk.channels != 1 || chunk.start_sample != offset_ ||
            chunk.samples.size() > static_cast<size_t>(max_samples - offset_) ||
            !std::all_of(chunk.samples.begin(), chunk.samples.end(), [](float x) { return std::isfinite(x); }))
            throw InvalidRequestError("AmphionLive: expected contiguous finite mono 16000 Hz PCM");
        try {
            auto stream = active();
            StreamEvent event;
            if (chunk.samples.empty()) {
                stream->check_cancelled();
                return event;
            }
            // Commit each cut before a later pair can publish new speech,
            // even when the caller supplies a whole recording at once.
            stream->expect_delivery(offset_ + static_cast<int64_t>(chunk.samples.size()));
            auto first = chunk.samples.begin();
            while (first != chunk.samples.end()) {
                const auto last = first + std::min<int64_t>(2 * hop, chunk.samples.end() - first);
                auto delta = binding_.process_audio_chunk({chunk.sample_rate, 1, offset_, std::vector<float>(first, last)});
                offset_ += last - first;
                first = last;
                if (stream->cut) {
                    if (*stream->cut < 0 || *stream->cut > published_)
                        throw std::logic_error("AmphionLive: cut outside published audio");
                    binding_.conversation().interrupt_output(*stream->cut);
                    binding_.conversation().resume_output();
                    if (event.audio_output) {
                        auto & samples = event.audio_output->samples;
                        const auto dropped = static_cast<size_t>(published_ - *stream->cut);
                        if (dropped >= samples.size()) event.audio_output.reset();
                        else samples.resize(samples.size() - dropped);
                    }
                    published_ = *stream->cut;
                    stream->cut.reset();
                }
                if (delta.audio_output) {
                    published_ += static_cast<int64_t>(delta.audio_output->samples.size());
                    if (event.audio_output) runtime::append_audio_buffer(*event.audio_output, *delta.audio_output);
                    else event.audio_output = std::move(delta.audio_output);
                }
                if (delta.partial_text) {
                    if (!event.partial_text) event.partial_text.emplace();
                    event.partial_text->text += delta.partial_text->text;
                }
                for (auto & artifact : delta.output_artifacts)
                    event.output_artifacts.push_back(std::move(artifact));
            }
            stream->prepare_delivery(event);
            return event;
        } catch (...) {
            reset();
            throw;
        }
    }
    runtime::TaskResult finish_stream() override {
        try {
            auto stream = active();
            auto result = binding_.finish_stream();
            stream->check_cancelled();
            if (!has_sink_) result.output_artifacts = std::move(stream->terminal_artifacts);
            if (stream->cut) {
                const auto available = result.audio_output ? result.audio_output->samples.size() : 0;
                if (*stream->cut < 0 || *stream->cut > published_ || static_cast<uint64_t>(published_) > available)
                    throw std::logic_error("AmphionLive: final cut outside retained audio");
                if (result.audio_output) {
                    auto & samples = result.audio_output->samples;
                    samples.erase(samples.begin() + *stream->cut, samples.begin() + published_);
                }
            }
            // Duplex drops its retained buffer when a cut keeps zero frames.
            if (!result.audio_output) result.audio_output = runtime::AudioBuffer{LocalProfile::output_rate, 1, {}};
            return result;
        } catch (...) {
            reset();
            throw;
        }
    }
    runtime::TaskResult finalize() override { return finish_stream(); }
    TurnKey current_turn() const override { return active()->playback_key(); }
    std::vector<PlaybackSpan> pending_playback() const override { return active()->pending_playback(); }
    void grant_tools(ToolPolicy policy) override { active()->policy = std::move(policy); }
    void accept_tool_result(const chat::DuplexToolResult & result) override {
        try {
            active()->result(result);
        } catch (const InvalidRequestError &) {
            throw;
        } catch (...) {
            reset();
            throw;
        }
    }
    ControlStatus played_frames(const TurnCommand & cmd, int64_t played) override {
        try {
            auto stream = active();
            const auto status = stream->progress(cmd, played, false);
            stream->check_cancelled();
            return status;
        } catch (...) {
            reset();
            throw;
        }
    }
    void interrupt_output(int64_t cursor) override {
        if (interrupt(nullptr, cursor) != ControlStatus::Accepted)
            throw InvalidRequestError("AmphionLive: invalid conversation interruption");
    }
    ControlStatus interrupt_output(const TurnCommand & cmd, int64_t played) override {
        return interrupt(&cmd, played);
    }
    ControlStatus interrupt(const TurnCommand * cmd, int64_t played) {
        try {
            auto stream = active();
            const auto status = cmd ? stream->progress(*cmd, played, true) : stream->interrupt_at(played);
            if (status == ControlStatus::Accepted) {
                published_ = cmd ? stream->base + played : played;
                binding_.conversation().interrupt_output(published_);
            }
            return status;
        } catch (...) {
            reset();
            throw;
        }
    }
    void resume_output() override {
        if (resume(nullptr) != ControlStatus::Accepted)
            throw InvalidRequestError("AmphionLive: invalid conversation resumption");
    }
    ControlStatus resume_output(const TurnCommand & cmd) override { return resume(&cmd); }
    ControlStatus resume(const TurnCommand * cmd) {
        try {
            auto stream = active();
            const auto status = cmd ? stream->resume(*cmd) : stream->resume({stream->playback_key(), stream->seq + 1});
            if (status == ControlStatus::Accepted) binding_.conversation().resume_output();
            return status;
        } catch (...) {
            reset();
            throw;
        }
    }
};

struct Installation {
    ModelEntry installed;
    TrustedPackage trust;
    mutable std::mutex lease_mutex;
    mutable std::weak_ptr<const Verified> active_lease;

    Installation(ModelEntry entry, TrustedPackage inventory)
        : installed(std::move(entry)), trust(std::move(inventory)) {}

    std::shared_ptr<const Verified> open() const {
        std::lock_guard<std::mutex> lock(lease_mutex);
        if (auto current = active_lease.lock()) {
            current->check();
            return current;
        }
        auto verified = std::make_shared<Verified>(verify());
        const auto & manifest = verified->bundle->manifest;
        detail::validate_talker_inventory(manifest);
        const auto talker = load_talker_assets(verified->bundle);
        detail::validate_vocoder_profile(talker->config);
        detail::validate_vocoder_weights(*talker->vocoder_weights);
        detail::validate_talker_reference(manifest.descriptor.parent_path() /
                                          std::filesystem::u8path(manifest.voice.reference.path),
                                          talker->config.xvec_max_audio_seconds);
        verified->check();
        active_lease = verified;
        return verified;
    }

private:
    Verified verify() const {
#ifdef _WIN32
        // Readers reopen paths during upload. Hold deny-write/delete handles
        // from before hashing through the last reader of this bundle.
        struct Lease {
            std::vector<std::unique_ptr<std::FILE, decltype(&std::fclose)>> files;
            std::shared_ptr<const Bundle> bundle;
            void protect(const std::filesystem::path & path) {
                if (std::filesystem::canonical(path) != path || !std::filesystem::is_regular_file(path))
                    throw std::runtime_error("AmphionLive: invalid installation member");
                std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
                    _wfsopen(path.c_str(), L"rb", _SH_DENYWR), &std::fclose);
                if (!file) throw std::runtime_error("AmphionLive: cannot protect installation member");
                files.push_back(std::move(file));
            }
        };
        auto lease = std::make_shared<Lease>();
        lease->protect(installed.path);
        for (const auto & pin : trust.files)
            lease->protect(installed.path.parent_path() / std::filesystem::u8path(pin.path));
        lease->bundle = load_bundle(installed.path, trust);
        return {std::shared_ptr<const Bundle>(lease, lease->bundle.get()), [] {}};
#elif defined(__linux__)
        std::vector<std::filesystem::path> paths{installed.path};
        for (const auto & pin : trust.files)
            paths.push_back(installed.path.parent_path() / std::filesystem::u8path(pin.path));
        auto check = detail::pin_members(paths);
        auto bundle = load_bundle(installed.path, trust);
        check();
        return {std::move(bundle), std::move(check)};
#else
        throw std::runtime_error("AmphionLive: protected package access unavailable on this platform");
#endif
    }
};
std::mutex owner_mutex;
std::shared_ptr<const Installation> owner;

struct Assets {
    struct Resources {
        std::filesystem::path descriptor;
        std::filesystem::path model_root() const { return descriptor.parent_path(); }
    } resources;
    std::shared_ptr<const Installation> installation;
};

bool permitted(const std::filesystem::path & path) {
    std::lock_guard<std::mutex> lock(owner_mutex);
    return owner && path == owner->installed.path && std::filesystem::is_regular_file(path) &&
           !std::filesystem::is_symlink(path) && std::filesystem::canonical(path) == path;
}

class Loader final : public runtime::IVoiceModelLoader {
    std::shared_ptr<runtime::IVoiceModelLoader> spec_;
    std::function<PackageBinding()> provider_;
public:
    Loader(std::shared_ptr<runtime::IVoiceModelLoader> spec, std::function<PackageBinding()> provider)
        : spec_(std::move(spec)), provider_(std::move(provider)) {}
    std::string family() const override { return ModelEntry::family; }
    runtime::CapabilitySet advertised_capabilities() const override { return spec_->advertised_capabilities(); }
    bool can_load(const runtime::ModelLoadRequest & request) const override {
        if ((request.family_hint && *request.family_hint != family()) || request.model_spec_override ||
            request.config_id || request.weight_id || !request.options.empty() || !request.model_path.is_absolute() ||
            request.model_path.filename() != "amphionlive.bundle.json") return false;
        if (provider_) {
            static std::once_flag installed;
            std::call_once(installed, [&] { bind_amphionlive_package(provider_()); });
        }
        return permitted(request.model_path);
    }
    runtime::ModelResourcePlan model_resources(const std::filesystem::path & path,
            const std::unordered_map<std::string, std::string> & options) const override {
        runtime::ModelLoadRequest request;
        request.model_path = path;
        if (!options.empty() || !can_load(request))
            throw InvalidRequestError("AmphionLive: expected installed descriptor without session options");
        std::shared_ptr<const Installation> installation;
        {
            std::lock_guard<std::mutex> lock(owner_mutex);
            installation = owner;
        }
        const auto manifest = detail::read_manifest(path, installation->trust);
        detail::validate_payload_pins(manifest);
        detail::validate_talker_inventory(manifest);
        return detail::resident_plan(installation->trust);
    }
    runtime::ModelInspection inspect(const runtime::ModelLoadRequest & request) const override {
        if (!can_load(request)) throw InvalidRequestError("AmphionLive: unbound descriptor or load options");
        return spec_->inspect(request);
    }
    std::unique_ptr<runtime::ILoadedVoiceModel> load(const runtime::ModelLoadRequest & request) const override {
        if (!can_load(request)) throw InvalidRequestError("AmphionLive: unbound descriptor or load options");
        return spec_->load(request);
    }
};

}  // namespace

runtime::ModelResourcePlan detail::resident_plan(const TrustedPackage & trust) {
    runtime::ModelResourcePlan plan;
    for (const auto & pin : trust.files) {
        if (std::filesystem::u8path(pin.path).extension() != ".safetensors") continue;
        if (pin.bytes > (std::numeric_limits<size_t>::max)() - plan.resident_bytes)
            throw std::overflow_error("AmphionLive: package residency overflow");
        plan.resident_bytes += static_cast<size_t>(pin.bytes);
    }
    if (!plan.resident_bytes) throw InvalidRequestError("AmphionLive: missing resident weights");
    return plan;
}

void bind_amphionlive_package(PackageBinding binding) {
    auto installed = parse_model_entry(binding.configured, binding.installed);
    auto & trust = binding.trust;
    if (installed.id.empty() || installed.path != std::filesystem::canonical(installed.path))
        throw InvalidRequestError("AmphionLive: expected installed id and canonical descriptor");
    detail::read_manifest(installed.path, trust);
    std::lock_guard<std::mutex> lock(owner_mutex);
    if (owner) throw std::logic_error("AmphionLive: package already bound");
    owner = std::make_shared<Installation>(std::move(installed), std::move(trust));
}

void detail::probe_fp8(int device, void * storage,
                       const std::function<Fp8CudaPlan(const Fp8Projection &)> & plan) {
    // Planning checks image availability and device pointers without launching
    // a projection. SM86 selects different images for GEMV and GEMM.
    auto * bytes = static_cast<uint8_t *>(storage);
    for (size_t batch : {1u, 4u}) {
        const Fp8Projection op{{bytes, 256, 16, 16, 16, 1.f}, batch,
                               reinterpret_cast<const float *>(bytes + 256), 64, 16,
                               reinterpret_cast<float *>(bytes + 512), 64, 16};
        if (plan(op).device != device)
            throw std::runtime_error("AmphionLive: FP8 planner selected a different CUDA device");
    }
}

void detail::confirm_device(const core::BackendConfig & requested, const core::ExecutionContext & context) {
    if (requested.type != core::BackendType::Cuda || requested.device < 0 ||
        context.backend_type() != core::BackendType::Cuda ||
        core::backend_type(context.backend()) != core::BackendType::Cuda)
        throw std::runtime_error("AmphionLive: backend did not initialize as CUDA");
    const auto device = ggml_backend_get_device(context.backend());
    const auto registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    const auto index = static_cast<size_t>(requested.device);
    if (!registry || std::string_view(ggml_backend_reg_name(registry)) != "CUDA" ||
        index >= ggml_backend_reg_dev_count(registry) || ggml_backend_reg_dev_get(registry, index) != device)
        throw std::runtime_error("AmphionLive: requested CUDA device not initialized");
#if (defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)) || defined(ENGINE_HAS_CUDA_ISTFT)
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> storage(
        ggml_backend_alloc_buffer(context.backend(), fp8_probe_bytes), &ggml_backend_buffer_free);
    if (!storage || !ggml_backend_buffer_get_base(storage.get()) || !core::backend_cuda_stream(context.backend()))
        throw std::runtime_error("AmphionLive: FP8 admission requires CUDA storage and stream");
    probe_fp8(requested.device, ggml_backend_buffer_get_base(storage.get()), fp8_cuda_plan);
#else
    throw std::runtime_error("AmphionLive: CUDA FP8 planner not compiled");
#endif
}

detail::OpenBundle detail::exclusive_streams(OpenBundle verify) {
    // These components own both weights and mutable inference state. Do not
    // allocate a second weight set or share mutable caches across streams.
    auto busy = std::make_shared<std::atomic<bool>>(false);
    return [busy, verify = std::move(verify)] {
        auto bundle = verify();
        if (busy->exchange(true)) throw std::runtime_error("AmphionLive: installation already streaming");
        const auto * ptr = bundle.get();
        return std::shared_ptr<const Bundle>(ptr, [busy, bundle = std::move(bundle)](const Bundle *) {
            busy->store(false);
        });
    };
}

void detail::validate_profile(const runtime::TaskSpec & task, const runtime::SessionOptions & options) {
    if (task.task != runtime::VoiceTaskKind::SpeechToSpeech || task.mode != runtime::RunMode::Streaming ||
        !options.options.empty() || options.backend.type != core::BackendType::Cuda || options.backend.device < 0)
        throw InvalidRequestError("AmphionLive: requires streaming S2S, explicit CUDA and no session options");
#if !defined(ENGINE_HAS_CUDA_ISTFT) && (!defined(GGML_USE_CUDA) || defined(GGML_USE_HIP))
    throw std::runtime_error("AmphionLive: CUDA not compiled");
#endif
}

std::unique_ptr<Session> detail::bind_session(std::shared_ptr<const Bundle> bundle, OpenStages open) {
    return bind_session([bundle] { return bundle; }, [open](auto, const auto &) { return open(); });
}

std::unique_ptr<Session> detail::bind_session(OpenBundle verify, BindStages open) {
    return std::make_unique<LiveSession>(std::move(verify), std::move(open));
}

std::shared_ptr<runtime::IVoiceModelLoader> make_amphionlive_loader() {
#ifdef AUDIOCPP_AMPHIONLIVE_OWNER
    return detail::make_loader(installed_amphionlive_package);
#else
    return detail::make_loader({});
#endif
}

std::shared_ptr<runtime::IVoiceModelLoader> detail::make_loader(std::function<PackageBinding()> provider) {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = ModelEntry::family;
    config.reads_file = permitted;
    config.load_assets = [](const std::filesystem::path & path) {
        if (!permitted(path)) throw InvalidRequestError("AmphionLive: descriptor not installed");
        std::shared_ptr<const Installation> binding;
        {
            std::lock_guard<std::mutex> lock(owner_mutex);
            binding = owner;
        }
        detail::validate_talker_inventory(detail::read_manifest(path, binding->trust));
        return std::make_shared<Assets>(Assets{{path}, std::move(binding)});
    };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const Assets> assets, auto) {
        detail::validate_profile(task, options);
        // Hash once before accepting requests. The lease, not just metadata,
        // must survive every reopen, including restarts of this task session.
        auto verified = assets->installation->open();
        (void)CudaStages::checked(options.backend);
        return detail::bind_session(verified->acquire,
                                    [verified, backend = options.backend](std::shared_ptr<const Bundle>,
                                                                 const runtime::TaskRequest & request) {
            return std::make_unique<CudaStages>(*verified, backend, request);
        });
    };
    return std::make_shared<Loader>(runtime::make_spec_backed_voice_loader(std::move(config)), std::move(provider));
}

}  // namespace engine::community_models::amphionlive
