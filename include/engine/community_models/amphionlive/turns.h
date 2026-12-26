#pragma once

#include "engine/community_models/amphionlive/assets.h"
#include "engine/framework/chat/session.h"

#include <chrono>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <variant>

namespace engine::community_models::amphionlive {

struct TurnKey {
    std::string session_id;
    int64_t epoch;
    std::string reply_id;
};

struct TurnCommand {
    TurnKey target;
    int64_t seq;
};

enum class ControlStatus { Accepted, Stale, InvalidCursor, InvalidResult, TimedOut };
enum class DoneReason { Eos, Yield, NextReply, ToolRejected, SessionEnd, Interrupted };
enum class ToolError {
    InvalidId, RepeatedId, CallLimit, Busy, Malformed, Incomplete, TooLarge,
    DuplicateParameter, NotGranted, InvalidArguments, Cancelled, Timeout
};

struct ReplyStarted {};
struct TextDelta { std::string text; };
struct AudioEnd { int64_t frames; };
struct Yield { bool complete; };
struct ToolCall {
    std::string call_id;
    std::string name;
    std::string arguments;
};
struct ToolRejected { std::string call_id; ToolError error; };
struct ReplyDone { DoneReason reason; };

using TurnPayload = std::variant<ReplyStarted, TextDelta, AudioEnd, Yield, ToolCall, ToolRejected, ReplyDone>;

struct TurnEvent {
    TurnKey source;
    int64_t seq;
    TurnPayload payload;

    // The transport owns its own reply boundaries and sequence numbers.
    std::optional<runtime::StreamEvent> stream_event() const;
};

enum class ArgumentType { String, Integer, Boolean, Number };
struct ToolParameter {
    ArgumentType type;
    size_t max_bytes = 4096;
    bool required = true;
};
using ToolSchema = std::map<std::string, ToolParameter>;
using ToolPolicy = std::map<std::string, ToolSchema>;

struct FrameInput {
    bool hold = false;
    std::optional<chat::DuplexToolResult> result;
};

// One serialized session. A hold suspends reply generation, not microphone input.
class Turns final {
public:
    using Clock = std::chrono::steady_clock;
    Turns(const Bundle & bundle, std::string session_id, int64_t epoch, std::chrono::milliseconds timeout);
    Turns(const Turns &) = delete;
    Turns & operator=(const Turns &) = delete;

    void start_reply(std::string reply_id);
    void text_delta(std::string_view bytes);
    void published_frames(int64_t count);
    void end_audio();
    void yield(bool complete);
    void eos();
    void end_session();

    // Only the dedicated service channel can start an envelope. Its boundary
    // and the host's *current* grant are both required before publication.
    [[nodiscard]] bool begin_call(std::string call_id);
    void call_fragment(std::string_view bytes);
    void end_call(const ToolPolicy & current, Clock::time_point now);
    void cancel_call();

    ControlStatus played_frames(const TurnCommand & command, int64_t played);
    ControlStatus interrupt_output(const TurnCommand & command, int64_t played);
    ControlStatus resume_output(const TurnCommand & command, std::string next_reply_id);
    ControlStatus tool_result(const TurnCommand & command, chat::DuplexToolResult result, Clock::time_point now);
    [[nodiscard]] FrameInput before_frame(Clock::time_point now);
    std::vector<TurnEvent> take_events();

private:
    struct Call {
        enum class Stage { Open, Function, ParameterOrEnd, Value, Close, Complete };
        Stage stage = Stage::Open;
        std::string id;
        std::string tag;
        std::string name;
        std::string key;
        std::map<std::string, std::string> parameters;
        size_t bytes = 0;
        std::optional<ToolError> error;
        std::optional<Clock::time_point> waiting_since;
        std::optional<chat::DuplexToolResult> result;

        void consume_tag();
        std::optional<ToolError> arguments(const ToolPolicy & current, std::string & json) const;
    };

    struct Reply {
        std::string pending_text;
        int64_t published = 0;
        int64_t played = 0;
        bool audio_ended = false;
        std::optional<Call> call;
    };

    void emit(TurnPayload payload);
    void open_reply(std::string reply_id);
    void finish(DoneReason reason);
    void reject(ToolError error);
    bool matches(const TurnCommand & command) const;
    bool expire(Clock::time_point now);

    TurnKey key_;
    std::chrono::milliseconds timeout_;
    int64_t event_seq_ = 0;
    int64_t command_seq_ = 0;
    bool closed_ = false;
    bool interrupted_ = false;
    std::optional<Reply> reply_;
    std::set<std::string> replies_;
    std::set<std::string> calls_;
    std::vector<TurnEvent> events_;
};

}  // namespace engine::community_models::amphionlive
