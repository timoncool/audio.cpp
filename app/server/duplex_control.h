#pragma once

#include "server_protocol.h"
#include "../common/base64.h"
#include "../streaming/pcm_source.h"
#include "engine/framework/chat/session.h"
#include "engine/framework/runtime/errors.h"

#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <future>
#include <mutex>
#include <thread>
#include <unordered_set>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#endif

namespace minitts::server {

inline constexpr char duplex_protocol[] = "studio.duplex.v1";

inline const std::string * duplex_header(const HttpRequest & request, std::string_view lower_name) {
    const std::string * value = nullptr;
    for (const auto & [key, field] : request.headers) {
        if (key.size() != lower_name.size()) continue;
        size_t i = 0;
        for (; i < key.size(); ++i) {
            const char c = key[i];
            if ((c >= 'A' && c <= 'Z' ? c + 32 : c) != lower_name[i]) break;
        }
        if (i != key.size()) continue;
        if (value || field.empty() || field.find(',') != std::string::npos)
            throw engine::runtime::InvalidRequestError("expected one nonempty duplex header");
        value = &field;
    }
    return value;
}

inline bool duplex_requested(const HttpRequest & request, const std::string & format,
                             app::PcmSampleFormat pcm, int channels, int rate) {
    const auto * protocol = duplex_header(request, "x-studio-duplex-protocol");
    if (!protocol) return false;
    if (*protocol != duplex_protocol || format != "sse" || pcm != app::PcmSampleFormat::S16LE ||
        channels != 1 || rate != 24000 || duplex_header(request, "x-studio-duplex-token")) {
        throw engine::runtime::InvalidRequestError("studio.duplex.v1 requires SSE and 24000 Hz mono s16le");
    }
    return true;
}

namespace duplex {

inline std::string random_hex() {
    std::array<unsigned char, 32> bytes;
#ifdef _WIN32
    if (BCryptGenRandom(nullptr, bytes.data(), static_cast<ULONG>(bytes.size()), BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0)
        throw std::runtime_error("duplex system randomness unavailable");
#else
    std::ifstream random("/dev/urandom", std::ios::binary);
    if (!random.read(reinterpret_cast<char *>(bytes.data()), bytes.size()))
        throw std::runtime_error("duplex system randomness unavailable");
#endif
    constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    for (unsigned char b : bytes) {
        hex += digits[b >> 4];
        hex += digits[b & 15];
    }
    return hex;
}

struct Command {
    std::string session_id;
    int64_t epoch;
    std::string reply_id;
    int64_t seq;
    std::string op;
    int64_t played = 0;
    engine::chat::DuplexToolResult tool;
};

inline Command parse_command(const std::string & body) {
    using engine::runtime::InvalidRequestError;
    // Flat object only. Detect duplicate keys even if the JSON reader collapses them.
    size_t fields = 0;
    bool quoted = false;
    for (size_t i = 0; i < body.size(); ++i) {
        if (quoted && body[i] == '\\') ++i;
        else if (body[i] == '"') quoted = !quoted;
        else if (!quoted && body[i] == ':') ++fields;
        else if (!quoted && (body[i] == '[' || (body[i] == '{' && fields)))
            throw InvalidRequestError("nested control");
    }
    const auto json = parse_request_body(body);
    auto number = [&](const char * key) {
        const double value = json.require(key).as_number();
        if (!(value >= 0 && value <= 9007199254740991.0) || std::floor(value) != value)
            throw InvalidRequestError("invalid control counter");
        return static_cast<int64_t>(value);
    };
    Command command;
    command.session_id = json.require("session_id").as_string();
    command.epoch = number("epoch");
    command.reply_id = json.require("reply_id").as_string();
    command.seq = number("seq");
    command.op = json.require("op").as_string();
    size_t expected = 5;
    if (command.op == "played_frames" || command.op == "interrupt_output") {
        command.played = number("played_frames");
        ++expected;
    } else if (command.op == "tool_result") {
        command.tool.call_id = json.require("call_id").as_string();
        command.tool.result = json.require("result").as_string();
        if (command.tool.call_id.empty() || command.tool.call_id.size() > 128 || command.tool.result.size() > 4096)
            throw InvalidRequestError("invalid tool result");
        expected += 2;
    } else if (command.op != "resume_output") {
        throw InvalidRequestError("unknown control");
    }
    if (fields != expected || json.as_object().size() != expected || !command.seq || !command.epoch ||
        command.session_id.size() != 64 || command.reply_id.empty() || command.reply_id.size() > 32)
        throw InvalidRequestError("invalid control fields");
    return command;
}

inline HttpResponse rejected(int status, const char * reason) {
    return error_response(status, reason, "control.rejected");
}

// Only the owner touches these counters, the active chat and the stream sink.
class Replies {
public:
    explicit Replies(bool return_text) : return_text_(return_text) {}

    void start(const std::string & id, int64_t epoch, engine::chat::IDuplexToolResults * tools) {
        tools_ = tools;
        events.push_back("{\"type\":\"session.started\",\"session_id\":" + json_quote(id) +
                         ",\"epoch\":" + std::to_string(epoch) + "}");
        event("reply.started");
    }

    void publish(const engine::runtime::StreamEvent & delta) {
        if (muted_ || finished_) return;
        if (return_text_ && delta.partial_text && !delta.partial_text->text.empty()) {
            event("speech.text.delta", ",\"delta\":" + json_quote(delta.partial_text->text));
        }
        if (delta.audio_output && !delta.audio_output->samples.empty()) {
            const auto & audio = *delta.audio_output;
            if (audio.channels != 1 || audio.sample_rate != 24000 ||
                audio.samples.size() > static_cast<size_t>(INT64_MAX - retained_))
                throw std::runtime_error("invalid duplex output format or length");
            if (!first_audio_) first_audio_ = elapsed_ms(started_);
            event("speech.audio.delta", ",\"frame_index\":" + std::to_string(retained_ - base_) +
                ",\"audio\":" + json_quote(app::base64_encode(encode_pcm16_samples(audio))));
            retained_ += static_cast<int64_t>(audio.samples.size());
        }
        if (tools_) {
            for (const auto & artifact : delta.output_artifacts) {
                if (artifact.kind != engine::runtime::ArtifactKind::Custom) continue;
                if (artifact.id == "studio.duplex.v1.yield") {
                    event("yield");
                } else if (artifact.id == "studio.duplex.v1.tool_call") {
                    const auto & id = artifact.meta.at("call_id");
                    if (id.empty() || id.size() > 128 || calls_.size() >= 128 || !calls_.insert(id).second ||
                        artifact.payload.size() > 4096 || !pending_call_.empty())
                        throw std::runtime_error("invalid duplex tool call");
                    pending_call_ = id;
                    const std::string args(artifact.payload.empty() ? "" :
                        reinterpret_cast<const char *>(artifact.payload.data()), artifact.payload.size());
                    event("tool_call", ",\"call_id\":" + json_quote(id) +
                          ",\"name\":" + json_quote(artifact.meta.at("name")) + ",\"arguments\":" + json_quote(args));
                }
            }
        }
        if (delta.is_final) {
            end_reply("final");
            finished_ = true;
        }
    }

    HttpResponse apply(const Command & command, engine::chat::Session & chat) {
        if (finished_ || command.seq != next_control_ || command.reply_id != reply_)
            return rejected(409, "stale reply or control sequence");
        if (command.op == "resume_output") {
            if (!muted_) return rejected(409, "output is not interrupted");
            chat.resume_output();
            base_ = retained_;
            played_ = 0;
            muted_ = false;
            reply_ = "r" + std::to_string(++segment_);
            event("reply.started");
        } else if (muted_) {
            return rejected(409, "reply interrupted");
        } else if (command.op == "tool_result") {
            if (!tools_ || pending_call_ != command.tool.call_id)
                return rejected(409, "unsupported or stale tool result");
            tools_->accept_tool_result(command.tool);
            pending_call_.clear();
        } else {
            // retained_ includes the earlier replies' audible prefix. Test by
            // subtraction before adding the wire count, even on a partial cut.
            if (command.played > retained_ - base_ || command.played < played_ ||
                (command.op == "played_frames" && command.played == played_))
                return rejected(409, "invalid played prefix");
            if (command.op == "interrupt_output") {
                if (events.size() >= 64) return rejected(429, "too many pending reply boundaries");
                const auto cut = base_ + command.played;
                chat.interrupt_output(cut);
                retained_ = cut;
                muted_ = true;
                end_reply("interrupted");
            }
            played_ = command.played;
        }
        ++next_control_;
        return json_response("{\"type\":\"control.ack\",\"seq\":" + std::to_string(command.seq) +
            ",\"op\":" + json_quote(command.op) + ",\"reply_id\":" + json_quote(reply_) +
            (command.op == "tool_result" ? ",\"call_id\":" + json_quote(command.tool.call_id) : "") +
            ",\"played_frames\":" + std::to_string(played_) + "}");
    }

    void finish(const engine::runtime::TaskResult & result, double input_end) {
        if (!muted_ && !finished_) end_reply("eof");
        if (return_text_ && result.text_output)
            events.push_back("{\"type\":\"speech.text.done\",\"text\":" + json_quote(result.text_output->text) + "}");
        events.push_back("{\"type\":\"speech.audio.done\",\"timing\":" +
            (first_audio_ ? live_speech_timing_json(*first_audio_, input_end) : "null") + "}");
    }

    std::vector<std::string> events;
    int64_t input_frames = 0;
    const ServerClock::time_point started_ = ServerClock::now();

private:
    void event(const char * type, const std::string & fields = {}) {
        events.push_back("{\"type\":" + json_quote(type) + ",\"reply_id\":" + json_quote(reply_) +
            ",\"seq\":" + std::to_string(++seq_) + ",\"input_frame\":" + std::to_string(input_frames) +
            ",\"opening\":" + (input_frames == 0 ? "true" : "false") +
            ",\"sample_rate\":24000" + fields + "}");
    }

    void end_reply(const char * reason) {
        pending_call_.clear();
        event("audio.end", ",\"frames\":" + std::to_string(retained_ - base_));
        event("reply.done", ",\"reason\":" + json_quote(reason));
    }

    bool return_text_;
    engine::chat::IDuplexToolResults * tools_ = nullptr;
    std::optional<double> first_audio_;
    std::unordered_set<std::string> calls_;
    std::string pending_call_;
    std::string reply_ = "r1";
    int64_t segment_ = 1;
    int64_t seq_ = 0;
    int64_t next_control_ = 1;
    int64_t base_ = 0;
    int64_t retained_ = 0;
    int64_t played_ = 0;
    bool muted_ = false;
    bool finished_ = false;
};

struct Pending {
    Command command;
    std::promise<HttpResponse> response;
};

// The registry never contains the lease, the writer, or a borrowed session.
// One control and one PCM hop at most can be outstanding.
struct Mailbox {
    const std::string id = random_hex();
    const std::string token = random_hex();
    const int64_t epoch;
    explicit Mailbox(int64_t generation) : epoch(generation) {}

    std::mutex mutex;
    std::condition_variable changed;
    enum class Phase { Starting, Output, Reading, Input, Done, Cancelled };
    Phase phase = Phase::Starting;
    bool eof = false;
    bool tools = false;
    bool applying = false;
    std::exception_ptr error;
    std::vector<float> samples;
    std::vector<std::string> output;
    std::shared_ptr<Pending> pending;

    void close(std::exception_ptr failure = nullptr) {
        std::lock_guard<std::mutex> lock(mutex);
        if (failure) error = failure;
        phase = Phase::Cancelled;
        if (pending) {
            pending->response.set_value(rejected(409, "session closed"));
            pending.reset();
        }
        changed.notify_all();
    }

    HttpResponse submit(Command command, const std::string & secret) {
        unsigned difference = 0;
        for (size_t i = 0; i < token.size(); ++i)
            difference |= static_cast<unsigned>(secret[i] ^ token[i]);
        if (difference || epoch != command.epoch) return rejected(403, "invalid session credentials");
        auto item = std::make_shared<Pending>();
        item->command = std::move(command);
        auto result = item->response.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (eof || phase == Phase::Cancelled || phase == Phase::Done) return rejected(409, "session closed");
            if (applying || pending) return rejected(429, "control busy");
            pending = item;
            changed.notify_all();
        }
        if (result.wait_for(std::chrono::seconds(5)) == std::future_status::timeout) {
            std::lock_guard<std::mutex> lock(mutex);
            if (pending == item) {
                pending.reset();
                return rejected(503, "control timed out");
            }
        }
        return result.get();
    }

    void wait_output(std::unique_lock<std::mutex> & lock) {
        changed.wait(lock, [&] { return phase == Phase::Output || phase == Phase::Done || phase == Phase::Cancelled; });
        if (error) std::rethrow_exception(error);
        if (phase == Phase::Cancelled) throw std::runtime_error("duplex stream cancelled");
    }

    void run(engine::runtime::IStreamingVoiceTaskSession & session,
             const engine::runtime::TaskRequest & request, bool return_text) {
        using namespace engine;
        auto * opt = dynamic_cast<chat::IDuplexControl *>(&session);
        auto * conversation = dynamic_cast<chat::IConversationSession *>(&session);
        const auto profile = opt ? opt->duplex_profile() : chat::DuplexProfile::Unsupported;
        const auto policy = session.streaming_policy();
        auto * receiver = dynamic_cast<chat::IDuplexToolResults *>(&session);
        tools = profile == chat::DuplexProfile::InteractiveTools && receiver && session.family() != "haru";
        if (!conversation || (!tools && !(profile == chat::DuplexProfile::Haru4B && session.family() == "haru")) ||
            session.run_mode() != runtime::RunMode::Streaming || session.task_kind() != runtime::VoiceTaskKind::SpeechToSpeech ||
            policy.input != runtime::StreamingInputKind::AudioChunks || policy.output != runtime::StreamingOutputKind::FinalResult ||
            policy.preferred_audio_chunk_samples != 3200 || policy.preferred_audio_chunk_seconds != 3200.0 / 24000) {
            throw runtime::InvalidRequestError("model does not support studio.duplex.v1");
        }

        Replies replies(return_text);
        session.prepare(runtime::build_preparation_request(request));
        replies.start(id, epoch, tools ? receiver : nullptr);
        session.set_stream_event_sink([&](const runtime::StreamEvent & event) { replies.publish(event); });
        try {
            session.start_stream(request);
            auto & chat_session = conversation->conversation();
            if (!chat_session.duplex_active())
                throw runtime::InvalidRequestError("model did not start duplex chat");
            serve(session, chat_session, replies);
            session.set_stream_event_sink(nullptr);
            if (!eof) session.reset();
        } catch (...) {
            session.set_stream_event_sink(nullptr);
            session.reset();
            throw;
        }
    }

    void serve(engine::runtime::IStreamingVoiceTaskSession & session, engine::chat::Session & chat,
               Replies & replies) {
        std::unique_lock<std::mutex> lock(mutex);
        while (phase != Phase::Cancelled) {
            output.swap(replies.events);
            phase = Phase::Output;
            changed.notify_all();
            for (;;) {
                changed.wait(lock, [&] {
                    return phase == Phase::Cancelled || phase == Phase::Input || (phase == Phase::Reading && pending);
                });
                if (phase == Phase::Cancelled) return;
                if (!pending) break;
                auto item = std::move(pending);
                applying = true;
                lock.unlock();
                try {
                    auto response = replies.apply(item->command, chat);
                    lock.lock();
                    applying = false;
                    item->response.set_value(std::move(response));
                } catch (...) {
                    item->response.set_value(rejected(500, "control failed"));
                    throw;
                }
            }
            auto input = std::move(samples);
            const bool last = eof;
            lock.unlock();
            const double input_end = last ? elapsed_ms(replies.started_) : 0;
            if (!input.empty()) {
                const auto offset = replies.input_frames;
                replies.input_frames += static_cast<int64_t>(input.size());
                replies.publish(session.process_audio_chunk({24000, 1, offset, std::move(input)}));
            }
            if (last) replies.finish(session.finish_stream(), input_end);
            lock.lock();
            if (last && phase != Phase::Cancelled) {
                output.swap(replies.events);
                phase = Phase::Done;
                changed.notify_all();
                return;
            }
        }
    }

    // Keep socket I/O (including the transport's thread-local send timeout) on
    // the original connection thread. No owner lock spans a read or write.
    void stream(std::istream & pcm, HttpStreamWriter & writer) {
        auto audio = app::make_pcm_chunk_stream(pcm, {24000, 1}, app::PcmSampleFormat::S16LE);
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            wait_output(lock);
            std::vector<std::string> batch;
            batch.swap(output);
            const bool done = phase == Phase::Done;
            lock.unlock();
            for (const auto & line : batch) write_sse(writer, line);
            if (done) {
                write_sse_done(writer);
                return;
            }
            lock.lock();
            phase = Phase::Reading;
            changed.notify_all();
            lock.unlock();
            std::vector<float> input;
            const bool more = audio.read(3200, input);
            if (pcm.bad()) throw std::runtime_error("duplex PCM read failed");
            lock.lock();
            if (error) std::rethrow_exception(error);
            samples = std::move(input);
            eof = !more;
            phase = Phase::Input;
            changed.notify_all();
        }
    }
};

struct Owner {
    std::shared_ptr<Mailbox> box;
    std::thread worker;
    std::atomic<bool> consumed{false};

    void stop() {
        box->close();
        if (worker.joinable()) worker.join();
    }
    ~Owner() { stop(); }
};

} // namespace duplex

class DuplexRegistry {
public:
    template<class WithSession>
    HttpResponse open(std::istream & pcm, engine::runtime::TaskRequest request, bool return_text,
                      WithSession with_session) {
        auto box = std::make_shared<duplex::Mailbox>(++epoch_);
        auto owner = std::make_shared<duplex::Owner>();
        owner->box = box;
        // In particular the serial timed_mutex must be acquired and destroyed
        // on the same thread, even when the HTTP response is abandoned.
        owner->worker = std::thread([box, request = std::move(request), return_text,
                                     with_session = std::move(with_session)] {
            try {
                with_session([&](engine::runtime::IStreamingVoiceTaskSession & session) {
                    box->run(session, request, return_text);
                });
            } catch (...) {
                box->close(std::current_exception());
            }
        });
        {
            std::unique_lock<std::mutex> lock(box->mutex);
            box->wait_output(lock);
        }
        auto response = sse_response([this, owner, &pcm](HttpStreamWriter & writer) {
            if (owner->consumed.exchange(true)) throw std::logic_error("duplex stream already consumed");
            auto & mailbox = *owner->box;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!active_.emplace(mailbox.id, owner->box).second)
                    throw std::runtime_error("duplicate duplex session");
            }
            try {
                mailbox.stream(pcm, writer);
            } catch (...) {
                remove(mailbox.id);
                owner->stop();
                throw;
            }
            remove(mailbox.id);
            owner->stop();
        });
        response.headers["Cache-Control"] = "no-store";
        response.headers["X-Studio-Duplex-Protocol"] = duplex_protocol;
        response.headers["X-Studio-Duplex-Token"] = box->token;
        response.headers["X-Studio-Duplex-Input-Rate"] = "24000";
        response.headers["X-Studio-Duplex-Output-Rate"] = "24000";
        response.headers["X-Studio-Duplex-Capabilities"] = box->tools
            ? "played_frames,interrupt_output,resume_output,tool_result,yield,tool_call"
            : "played_frames,interrupt_output,resume_output";
        return response;
    }

    HttpResponse control(const HttpRequest & request) {
        if (!request.query.empty() || request.body_stream || request.body.size() > 8192)
            return duplex::rejected(400, "expected bounded JSON control without query");
        const auto * secret = duplex_header(request, "x-studio-duplex-token");
        if (!secret || secret->size() != 64) return duplex::rejected(403, "invalid session credentials");
        const auto * type = duplex_header(request, "content-type");
        if (!type || type->substr(0, type->find(';')) != "application/json")
            return duplex::rejected(400, "expected application/json");
        duplex::Command command;
        try {
            command = duplex::parse_command(request.body);
        } catch (const std::runtime_error &) {
            return duplex::rejected(400, "invalid control JSON");
        }
        std::shared_ptr<duplex::Mailbox> box;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = active_.find(command.session_id);
            if (it == active_.end()) return duplex::rejected(403, "invalid session credentials");
            box = it->second;
        }
        return box->submit(std::move(command), *secret);
    }

private:
    void remove(const std::string & id) {
        std::lock_guard<std::mutex> lock(mutex_);
        active_.erase(id);
    }
    std::atomic<int64_t> epoch_{0};
    std::mutex mutex_;
    std::unordered_map<std::string, std::shared_ptr<duplex::Mailbox>> active_;
};

} // namespace minitts::server
