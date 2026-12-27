#include "engine/community_models/amphionlive/session.h"
#include "engine/community_models/amphionlive/vocoder.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/tokenizers/llama_bpe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <mutex>
#include <utility>
#ifdef _WIN32
#include <cstdio>
#include <share.h>
#elif defined(__linux__)
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace engine::community_models::amphionlive {
#ifdef __linux__
void detail::snapshot_member(const std::filesystem::path & source, const std::filesystem::path & target) {
    namespace fs = std::filesystem;
    if (fs::canonical(source) != source || !fs::is_regular_file(source))
        throw std::runtime_error("AmphionLive: invalid snapshot member");
    fs::create_directories(target.parent_path());
    struct File {
        int fd;
        ~File() { if (fd >= 0) ::close(fd); }
    };
    File input{::open(source.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)};
    struct stat info{};
    if (input.fd < 0 || ::fstat(input.fd, &info) || !S_ISREG(info.st_mode) || info.st_nlink != 1)
        throw std::runtime_error("AmphionLive: invalid or aliased snapshot source");
    File output{::open(target.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0400)};
    if (output.fd < 0 || ::ioctl(output.fd, FICLONE, input.fd) != 0)
        throw std::system_error(errno, std::generic_category(), "AmphionLive: cannot snapshot pinned member");
}
#endif

namespace {

using namespace std::chrono_literals;
using runtime::InvalidRequestError;
using runtime::StreamEvent;
constexpr int64_t hop = PerceptionFrame::samples;
constexpr int64_t prime_samples = 76 * hop;
constexpr int64_t capacity = 4096;
constexpr int64_t max_samples = (capacity - 1) * hop;

class CudaStages final : public detail::Stages {
    core::ExecutionContext execution_;
    Perception perception_;
    Backbone backbone_;
    Fusion fusion_;
    std::unique_ptr<FusionStream> stream_;
    tokenizers::LlamaBpeTokenizer tokenizer_;
    Vocoder speech_;

    static core::ExecutionContext checked(core::BackendConfig backend) {
        core::ExecutionContext context(backend);
        if (context.backend_type() != core::BackendType::Cuda ||
            core::backend_type(context.backend()) != core::BackendType::Cuda)
            throw std::runtime_error("AmphionLive: backend did not initialize as CUDA");
        return context;
    }

public:
    CudaStages(std::shared_ptr<const Bundle> bundle, core::BackendConfig backend)
        : execution_(checked(backend)), perception_(bundle, execution_), backbone_(*bundle, execution_, capacity),
          fusion_(*bundle, backbone_),
          tokenizer_(tokenizers::LlamaBpeTokenizerSpec{
              {}, {}, bundle->manifest.descriptor.parent_path() / std::filesystem::u8path(bundle->manifest.thinker.root) / "tokenizer_config.json",
              bundle->manifest.descriptor.parent_path() / std::filesystem::u8path(bundle->manifest.thinker.root) / "tokenizer.json",
              tokenizers::LlamaBpePreTokenizer::Qwen35}) {
        speech_.open(bundle, backend);
    }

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
    bool awaiting_playback_ = false;
    int64_t tail_frame_ = 0;
    struct Playback {
        TurnKey key;
        int64_t base;
        int64_t published;
        int64_t played;
    };
    // Synthesis can run ahead of playback by at most the session frame budget.
    // Commands for older audio advance the wire sequence, not Turns' sequence.
    std::deque<Playback> playback_;
    int64_t turn_seq_ = 0;
    TurnKey interrupted_;
    std::string envelope_;
    bool envelope_complete_ = false;
    bool waiting_ = false;
    bool result_pending_ = false;
    bool eof_ = false;
    int64_t next_patch_ = 0;
    int64_t patches_ = 0;
    std::deque<int32_t> feedback_;
    std::deque<int32_t> predictions_;
    std::optional<std::string> delayed_;
    int64_t published_ = 0;
    int64_t played_ = 0;

    std::string next_id() const { return "r" + std::to_string(reply_ + 1); }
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
            stages_->begin_reply(reply_);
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
        feedback_.clear();
        result_pending_ = false;
        predictions_.clear();
        awaiting_playback_ = false;
        previous_ = FusionTokens::pad;
        consume_next_ = true;
    }

    void publish_call() {
        if (!turns_.begin_call(call_id()))
            throw std::runtime_error("AmphionLive: tool call limit or invalid id");
        turns_.call_fragment(envelope_);
        turns_.end_call(policy, Turns::Clock::now());
        envelope_.clear();
        envelope_complete_ = false;
        waiting_ = true;
    }

    void pull(StreamEvent & out) {
        runtime::throw_if_cancelled(request_);
        if (++patches_ > capacity) throw std::runtime_error("AmphionLive: speech budget exhausted");
        auto audio = stages_->pull();
        if (ending_ && audio.samples.empty() && !stages_->finished())
            throw std::runtime_error("AmphionLive: stalled vocoder after text end");
        if (!audio.samples.empty()) {
            if (audio.sample_rate != LocalProfile::output_rate || audio.channels != 1 ||
                audio.samples.size() > detail::patch_samples)
                throw std::runtime_error("AmphionLive: invalid speech patch");
            turns_.published_frames(static_cast<int64_t>(audio.samples.size()));
            published_ += static_cast<int64_t>(audio.samples.size());
            if (out.audio_output) runtime::append_audio_buffer(*out.audio_output, audio);
            else out.audio_output = std::move(audio);
        }
        if (stages_->finished()) {
            speaking_ = ending_ = false;
            if (envelope_.empty()) {
                turns_.end_audio();
                awaiting_playback_ = !eof_ && played_ < published_;
                tail_frame_ = frames_;
                if (!awaiting_playback_) turns_.eos();
            } else if (envelope_complete_) publish_call();
        }
    }

    void flush_text() {
        if (delayed_) {
            stages_->text(*delayed_, false);
            delayed_.reset();
        }
    }

    void end_text() {
        flush_text();
        stages_->text({}, true);
        ending_ = true;
    }

    void token(int32_t id) {
        if (!envelope_.empty()) {
            if (id == FusionTokens::im_end || id == FusionTokens::pad) {
                envelope_.clear();
                if (!speaking_) turns_.eos();
                return;
            }
            envelope_ += stages_->decode(id);
            if (envelope_.size() > 8192) throw std::runtime_error("AmphionLive: oversized tool envelope");
            if (id == FusionTokens::tool_call_end) {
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
        auto input = turns_.before_frame(Turns::Clock::now());
        collect(out);
        if (input.result) {
            result_pending_ = false;
            waiting_ = false;
            awaiting_playback_ = played_ < published_;
            tail_frame_ = frames_;
            auto ids = stages_->encode(input.result->result);
            if (ids.size() + 3 > static_cast<size_t>(capacity - frames_))
                throw std::runtime_error("AmphionLive: tool response exceeds context");
            feedback_.push_back(FusionTokens::im_start);
            feedback_.push_back(FusionTokens::tool_response);
            feedback_.insert(feedback_.end(), ids.begin(), ids.end());
            feedback_.push_back(FusionTokens::tool_response_end);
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
            consume_next_ = false;
        }
        const auto input_token = reopening ? FusionTokens::pad : previous_;
        auto result = stages_->step(frame, input_token);
        if (result.frame != frames_ || result.user_frame != frames_ - 1)
            throw std::runtime_error("AmphionLive: invalid fusion clock");
        ++frames_;
        if (reopening) {
            // The consumed embedding owns this slot. Feed im_start on the
            // following frame, without synthesizing the marker's prediction.
            ++next_patch_;
            return;
        }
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
        if (input.hold || !feedback_.empty()) return;
        flush_text();
        if (result.logits.empty()) throw std::runtime_error("AmphionLive: empty prediction");
        previous_ = static_cast<int32_t>(std::max_element(result.logits.begin(), result.logits.end()) -
                                         result.logits.begin());
        // Both consumed and im_end occupy open slots but close the next embedding.
        // A closed slot can predict im_start, not an unconditioned text delta.
        if ((consumed || result.closed || input_token == FusionTokens::im_end) && previous_ < FusionTokens::pad)
            previous_ = FusionTokens::pad;
        if (previous_ != FusionTokens::pad || !predictions_.empty() ||
            (!ending_ && !awaiting_playback_) || !envelope_.empty())
            predictions_.push_back(previous_);
        deliver_predictions();
        if (speaking_ && frames_ >= next_patch_) {
            next_patch_ += 2;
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
           int64_t epoch)
        : bundle_(std::move(bundle)), stages_(std::move(stages)), request_(request),
          turns_(*bundle_, local_session_id(epoch), epoch, 30s), key{local_session_id(epoch), epoch, {}} {}

    StreamEvent start() {
        stages_->reset();
        // Keep the encoder's actual attention, convolution and waveform caches,
        // but hide the 38 private pairs from both fusion and the microphone.
        for (int64_t offset = 0; offset < prime_samples; offset += 2 * hop) {
            runtime::throw_if_cancelled(request_);
            auto pair = stages_->push({16000, 1, offset, std::vector<float>(2 * hop)});
            if (pair.size() != 2 || pair[0].start_sample != offset || pair[1].start_sample != offset + hop)
                throw std::runtime_error("AmphionLive: invalid encoder prime");
        }
        if (!stages_->push({16000, 1, prime_samples, std::vector<float>(hop)}).empty())
            throw std::runtime_error("AmphionLive: unexpected lag output");
        return {};
    }

    void check_cancelled() const { runtime::throw_if_cancelled(request_); }

    void retract_cancelled(std::vector<runtime::VoiceArtifact> & artifacts) const {
        artifacts.erase(std::remove_if(artifacts.begin(), artifacts.end(), [&](const auto & artifact) {
            return artifact.id == "studio.duplex.v1.tool_call" &&
                   (!waiting_ || artifact.meta.at("call_id") != call_id());
        }), artifacts.end());
    }

    StreamEvent advance(std::vector<float> samples) {
        check_cancelled();
        StreamEvent out;
        if (samples.size() > static_cast<size_t>(max_samples - received_))
            throw InvalidRequestError("AmphionLive: input exceeds context");
        const auto start = prime_samples + hop + received_;
        received_ += static_cast<int64_t>(samples.size());
        for (auto & frame : stages_->push({16000, 1, start, std::move(samples)}))
            listen(std::move(frame), out);
        return out;
    }

    std::optional<StreamEvent> drain() {
        runtime::throw_if_cancelled(request_);
        StreamEvent out;
        if (!eof_) {
            eof_ = true;
            for (auto & frame : stages_->finish()) listen(std::move(frame), out);
            // Feedback requires real hearing slots; EOF is not silent PCM.
            if (result_pending_ || !feedback_.empty())
                throw InvalidRequestError("AmphionLive: input ended before tool feedback reached fusion");
            retract_cancelled(out.output_artifacts);
            retract_cancelled(terminal_artifacts);
            if (awaiting_playback_) {
                awaiting_playback_ = false;
                turns_.eos();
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

    bool matches(const TurnCommand & command) const {
        const auto & target = playback_key();
        return !target.reply_id.empty() && command.seq == seq + 1 && command.target.session_id == target.session_id &&
               command.target.epoch == target.epoch && command.target.reply_id == target.reply_id;
    }

    ControlStatus progress(const TurnCommand & command, int64_t played, bool interrupt) {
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

    ControlStatus resume(const TurnCommand & command) {
        if (!muted_ || !matches(command)) return ControlStatus::Stale;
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
        if (!waiting_ || turns_.tool_result({key, turn_seq_ + 1}, value, Turns::Clock::now()) != ControlStatus::Accepted)
            throw InvalidRequestError("AmphionLive: stale or invalid tool result");
        result_pending_ = true;
        ++turn_seq_;
        ++seq;
    }
};

class Binding final : public chat::TaskSession {
public:
    std::weak_ptr<Stream> active;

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
                auto stream = std::make_shared<Stream>(bundle, open(bundle), request, ++generation);
                active = stream;
                chat::DuplexPcmSource source;
                source.input_rate = LocalProfile::input_rate;
                source.start = [stream] { return stream->start(); };
                source.advance = [stream](std::vector<float> pcm) { return stream->advance(std::move(pcm)); };
                source.drain = [stream] { return stream->drain(); };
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
class LiveSession final : public Session {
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
    chat::Session & conversation() override { return binding_.conversation(); }
    chat::DuplexProfile duplex_profile() const override { return chat::DuplexProfile::Unsupported; }
    void set_stream_event_sink(runtime::StreamEventCallback sink) override {
        has_sink_ = static_cast<bool>(sink);
        binding_.set_stream_event_sink(std::move(sink));
    }
    void reset() override { binding_.reset(); }
    void start_stream(const runtime::TaskRequest & request) override {
        offset_ = published_ = 0;
        binding_.start_stream(request);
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
            auto first = chunk.samples.begin();
            while (first != chunk.samples.end()) {
                const auto last = first + std::min<int64_t>(2 * hop, chunk.samples.end() - first);
                auto delta = binding_.process_audio_chunk({chunk.sample_rate, 1, offset_, std::vector<float>(first, last)});
                offset_ += last - first;
                first = last;
                if (stream->cut) {
                    if (*stream->cut < 0 || *stream->cut > published_)
                        throw std::logic_error("AmphionLive: cut outside published audio");
                    conversation().interrupt_output(*stream->cut);
                    conversation().resume_output();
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
            stream->retract_cancelled(event.output_artifacts);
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
            return result;
        } catch (...) {
            reset();
            throw;
        }
    }
    runtime::TaskResult finalize() override { return finish_stream(); }
    TurnKey current_turn() const override { return active()->playback_key(); }
    void grant_tools(ToolPolicy policy) override { active()->policy = std::move(policy); }
    void accept_tool_result(const chat::DuplexToolResult & result) override { active()->result(result); }
    ControlStatus played_frames(const TurnCommand & cmd, int64_t played) override {
        return active()->progress(cmd, played, false);
    }
    ControlStatus interrupt_output(const TurnCommand & cmd, int64_t played) override {
        try {
            auto stream = active();
            const auto status = stream->progress(cmd, played, true);
            if (status == ControlStatus::Accepted) {
                published_ = stream->base + played;
                conversation().interrupt_output(published_);
            }
            return status;
        } catch (...) {
            reset();
            throw;
        }
    }
    ControlStatus resume_output(const TurnCommand & cmd) override {
        try {
            const auto status = active()->resume(cmd);
            if (status == ControlStatus::Accepted) conversation().resume_output();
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

    std::shared_ptr<const Bundle> open() const {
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
        return std::shared_ptr<const Bundle>(lease, lease->bundle.get());
#elif defined(__linux__)
        // A POSIX read handle does not prevent writes or replacement. Hash
        // and open only private copy-on-write extents, never the live paths.
        namespace fs = std::filesystem;
        struct Snapshot {
            std::string root;
            std::shared_ptr<const Bundle> bundle;

            Snapshot() : root((fs::canonical(fs::temp_directory_path()) / "amphion-XXXXXX").string()) {
                if (!::mkdtemp(root.data()))
                    throw std::system_error(errno, std::generic_category(), "AmphionLive: private snapshot");
            }
            ~Snapshot() {
                std::error_code error;
                fs::remove_all(root, error);
                if (error) std::fprintf(stderr, "AmphionLive: snapshot cleanup failed (%d)\n", error.value());
            }
        };
        auto snapshot = std::make_shared<Snapshot>();
        const auto base = installed.path.parent_path();
        const auto descriptor = fs::path(snapshot->root) / installed.path.filename();
        detail::snapshot_member(installed.path, descriptor);
        // Validate the complete inventory and relative paths before creating members.
        detail::read_manifest(descriptor, trust);
        for (const auto & pin : trust.files) {
            const auto relative = fs::u8path(pin.path);
            detail::snapshot_member(base / relative, descriptor.parent_path() / relative);
        }
        snapshot->bundle = load_bundle(descriptor, trust);
        return std::shared_ptr<const Bundle>(snapshot, snapshot->bundle.get());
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
public:
    explicit Loader(std::shared_ptr<runtime::IVoiceModelLoader> spec) : spec_(std::move(spec)) {}
    std::string family() const override { return ModelEntry::family; }
    runtime::CapabilitySet advertised_capabilities() const override { return spec_->advertised_capabilities(); }
    bool can_load(const runtime::ModelLoadRequest & request) const override {
        return (!request.family_hint || *request.family_hint == family()) && !request.model_spec_override &&
               !request.config_id && !request.weight_id && request.options.empty() && permitted(request.model_path);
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

void bind_amphionlive_package(ModelEntry installed, TrustedPackage trust) {
    if (installed.id.empty() || installed.path != std::filesystem::canonical(installed.path))
        throw InvalidRequestError("AmphionLive: expected installed id and canonical descriptor");
    detail::read_manifest(installed.path, trust);
    std::lock_guard<std::mutex> lock(owner_mutex);
    if (owner) throw std::logic_error("AmphionLive: package already bound");
    owner = std::make_shared<Installation>(Installation{std::move(installed), std::move(trust)});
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
    return bind_session([bundle] { return bundle; }, [open](std::shared_ptr<const Bundle>) { return open(); });
}

std::unique_ptr<Session> detail::bind_session(OpenBundle verify, BindStages open) {
    return std::make_unique<LiveSession>(std::move(verify), std::move(open));
}

std::shared_ptr<runtime::IVoiceModelLoader> make_amphionlive_loader() {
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
        detail::read_manifest(path, binding->trust);
        return std::make_shared<Assets>(Assets{{path}, std::move(binding)});
    };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const Assets> assets, auto) {
        detail::validate_profile(task, options);
        return detail::bind_session([owner = assets->installation] { return owner->open(); },
                                    [backend = options.backend](std::shared_ptr<const Bundle> bundle) {
            return std::make_unique<CudaStages>(std::move(bundle), backend);
        });
    };
    return std::make_shared<Loader>(runtime::make_spec_backed_voice_loader(std::move(config)));
}

}  // namespace engine::community_models::amphionlive
