#include "engine/community_models/amphionlive/turns.h"

#include "engine/framework/text/codepoints.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace engine::community_models::amphionlive {
namespace {

constexpr int64_t max_counter = 9007199254740991;
constexpr size_t max_payload = 4096;
constexpr size_t max_envelope = 8192;
using io::json::Value;

bool valid_string(std::string_view value) {
    return value.find('\0') == std::string_view::npos && text::repair_utf8(value) == value;
}

bool identifier(std::string_view name) {
    auto initial = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
    };
    return !name.empty() && initial(name.front()) &&
        std::all_of(name.begin() + 1, name.end(), [&](char c) {
            return initial(c) || (c >= '0' && c <= '9') || c == '-';
        });
}

std::optional<Value> typed_value(const ToolParameter & parameter, const std::string & raw) {
    if (raw.size() > parameter.max_bytes || !valid_string(raw)) return std::nullopt;
    if (parameter.type == ArgumentType::String) return Value::make_string(raw);
    if (parameter.type == ArgumentType::Boolean) {
        if (raw == "true") return Value::make_bool(true);
        if (raw == "false") return Value::make_bool(false);
        return std::nullopt;
    }

    if (raw.empty()) return std::nullopt;
    const size_t first = raw.front() == '-' ? 1 : 0;
    if (first == raw.size() || raw[first] < '0' || raw[first] > '9') return std::nullopt;
    if (raw[first] == '0' && first + 1 < raw.size() && raw[first + 1] >= '0' && raw[first + 1] <= '9')
        return std::nullopt;
    const char * end = raw.data() + raw.size();
    if (parameter.type == ArgumentType::Integer) {
        int64_t number;
        const auto parsed = std::from_chars(raw.data(), end, number);
        if (parsed.ec != std::errc{} || parsed.ptr != end || number < -max_counter || number > max_counter)
            return std::nullopt;
        return Value::make_number(static_cast<double>(number));
    }
    if (parameter.type != ArgumentType::Number || raw.back() == '.' || raw.find(".e") != std::string::npos ||
        raw.find(".E") != std::string::npos) return std::nullopt;
    // Floating-point from_chars needs macOS 26. Parse with a fixed decimal point.
    std::istringstream stream(raw);
    stream.imbue(std::locale::classic());
    double number;
    if (!(stream >> std::noskipws >> number) || !stream.eof() || !std::isfinite(number))
        return std::nullopt;
    // Some stream implementations silently round underflow to zero.
    if (number == 0 && raw.find_first_of("123456789") < raw.find_first_of("eE"))
        return std::nullopt;
    return Value::make_number(number);
}

}  // namespace

std::optional<runtime::StreamEvent> TurnEvent::stream_event() const {
    runtime::StreamEvent event;
    if (const auto * delta = std::get_if<TextDelta>(&payload)) {
        event.partial_text = runtime::Transcript{delta->text, ""};
    } else if (const auto * boundary = std::get_if<Yield>(&payload)) {
        event.output_artifacts.push_back(runtime::make_text_artifact(runtime::ArtifactKind::Custom,
            "studio.duplex.v1.yield", "", {{"complete", boundary->complete ? "true" : "false"}}));
    } else if (const auto * call = std::get_if<ToolCall>(&payload)) {
        event.output_artifacts.push_back(runtime::make_text_artifact(runtime::ArtifactKind::Custom,
            "studio.duplex.v1.tool_call", call->arguments, {{"call_id", call->call_id}, {"name", call->name}}));
    } else {
        return std::nullopt;
    }
    return event;
}

Turns::Turns(const Bundle & bundle, std::string session_id, int64_t epoch, std::chrono::milliseconds timeout)
    : key_{std::move(session_id), epoch, {}}, timeout_(timeout) {
    const auto & manifest = bundle.manifest;
    if (!Bundle::fused_call_after_reply || manifest.thinker.root.empty() ||
        manifest.frontend_contract.path != manifest.thinker.root + "/frontend_contract_v5_1.json")
        throw std::invalid_argument("AmphionLive requires the fused v5.1 frontend");
    if (key_.session_id.size() != 64 || !valid_string(key_.session_id) || epoch <= 0 || epoch > max_counter ||
        timeout.count() <= 0)
        throw std::invalid_argument("invalid AmphionLive session or tool timeout");
}

void Turns::emit(TurnPayload payload) {
    if (event_seq_ == max_counter) throw std::overflow_error("AmphionLive event sequence exhausted");
    events_.push_back({key_, ++event_seq_, std::move(payload)});
}

std::vector<TurnEvent> Turns::take_events() {
    return std::exchange(events_, {});
}

void Turns::start_reply(std::string reply_id) {
    if (interrupted_) throw std::logic_error("AmphionLive output interrupted");
    open_reply(std::move(reply_id));
}

void Turns::open_reply(std::string reply_id) {
    if (closed_) throw std::logic_error("AmphionLive session closed");
    if (reply_id.empty() || reply_id.size() > 32 || !valid_string(reply_id) || !replies_.insert(reply_id).second)
        throw std::invalid_argument("invalid or repeated AmphionLive reply id");
    if (reply_) finish(DoneReason::NextReply);
    key_.reply_id = std::move(reply_id);
    reply_.emplace();
    emit(ReplyStarted{});
}

void Turns::text_delta(std::string_view bytes) {
    if (!reply_ || reply_->audio_ended) throw std::logic_error("no open AmphionLive speech channel");
    reply_->pending_text.append(bytes);
    auto delta = text::consume_utf8_prefix(reply_->pending_text);
    if (!delta.empty()) emit(TextDelta{std::move(delta)});
}

void Turns::published_frames(int64_t count) {
    if (!reply_ || reply_->audio_ended) throw std::logic_error("no open AmphionLive audio");
    if (count < 0 || count > max_counter - reply_->published)
        throw std::invalid_argument("invalid AmphionLive output frame count");
    reply_->published += count;
}

void Turns::end_audio() {
    if (!reply_) throw std::logic_error("no active AmphionLive reply");
    if (reply_->audio_ended) return;
    if (!reply_->pending_text.empty()) {
        emit(TextDelta{text::repair_utf8(reply_->pending_text)});
        reply_->pending_text.clear();
    }
    emit(AudioEnd{reply_->published});
    reply_->audio_ended = true;
}

void Turns::finish(DoneReason reason) {
    end_audio();
    if (reply_->call) emit(ToolRejected{reply_->call->id, ToolError::Cancelled});
    emit(ReplyDone{reason});
    reply_.reset();
}

void Turns::reject(ToolError error) {
    emit(ToolRejected{reply_->call->id, error});
    reply_->call.reset();
    finish(DoneReason::ToolRejected);
}

void Turns::yield(bool complete) {
    end_audio();
    if (reply_->call) return cancel_call();
    emit(Yield{complete});
    finish(DoneReason::Yield);
}

void Turns::eos() {
    if (!reply_) throw std::logic_error("no active AmphionLive reply");
    if (reply_->call) return cancel_call();
    finish(DoneReason::Eos);
}

void Turns::end_session() {
    if (reply_) finish(DoneReason::SessionEnd);
    closed_ = true;
}

bool Turns::begin_call(std::string call_id) {
    end_audio();
    const bool valid_id = !call_id.empty() && call_id.size() <= 128 && valid_string(call_id);
    if (reply_->call) {
        if (!valid_id) call_id.clear();
        emit(ToolRejected{std::move(call_id), ToolError::Busy});
        return false;
    }
    auto & call = reply_->call.emplace();
    if (!valid_id) {
        reject(ToolError::InvalidId);
        return false;
    }
    call.id = std::move(call_id);
    const bool repeated = calls_.count(call.id) != 0;
    if (repeated || calls_.size() >= 128) {
        reject(repeated ? ToolError::RepeatedId : ToolError::CallLimit);
        return false;
    }
    calls_.insert(call.id);
    return true;
}

void Turns::Call::consume_tag() {
    auto attribute = [&](std::string_view prefix, std::string & target) {
        if (tag.compare(0, prefix.size(), prefix) != 0) return false;
        target = tag.substr(prefix.size(), tag.size() - prefix.size() - 1);
        return identifier(target);
    };
    if (stage == Stage::Open && tag == "<tool_call>") {
        stage = Stage::Function;
    } else if (stage == Stage::Function && attribute("<function=", name)) {
        stage = Stage::ParameterOrEnd;
    } else if (stage == Stage::ParameterOrEnd && attribute("<parameter=", key)) {
        if (!parameters.emplace(key, "").second) error = ToolError::DuplicateParameter;
        stage = Stage::Value;
    } else if (stage == Stage::Value && tag == "</parameter>") {
        stage = Stage::ParameterOrEnd;
    } else if (stage == Stage::ParameterOrEnd && tag == "</function>") {
        stage = Stage::Close;
    } else if (stage == Stage::Close && tag == "</tool_call>") {
        stage = Stage::Complete;
    } else {
        error = ToolError::Malformed;
    }
    tag.clear();
}

void Turns::call_fragment(std::string_view bytes) {
    if (!reply_ || !reply_->call || reply_->call->waiting_since)
        throw std::logic_error("no open AmphionLive tool envelope");
    auto & call = *reply_->call;
    if (call.error) return;
    if (bytes.size() > max_envelope - call.bytes) {
        call.error = ToolError::TooLarge;
        return;
    }
    call.bytes += bytes.size();
    for (char c : bytes) {
        if (!call.tag.empty() || c == '<') {
            call.tag += c;
            if (c == '>') call.consume_tag();
        } else if (call.stage == Call::Stage::Value) {
            call.parameters.at(call.key) += c;
        } else if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
            call.error = ToolError::Malformed;
        }
        if (call.error) return;
    }
}

std::optional<ToolError> Turns::Call::arguments(const ToolPolicy & current, std::string & json) const {
    if (error) return error;
    if (stage != Stage::Complete || !tag.empty()) return ToolError::Incomplete;
    const auto grant = current.find(name);
    if (grant == current.end()) return ToolError::NotGranted;
    const auto & schema = grant->second;
    Value::Object object;
    for (const auto & [field, raw] : parameters) {
        const auto spec = schema.find(field);
        if (spec == schema.end()) return ToolError::InvalidArguments;
        auto value = typed_value(spec->second, raw);
        if (!value) return ToolError::InvalidArguments;
        object.emplace(field, std::move(*value));
    }
    for (const auto & [field, spec] : schema) {
        if (spec.required && !object.count(field)) return ToolError::InvalidArguments;
    }
    json = io::json::stringify(Value::make_object(std::move(object)));
    if (json.size() > max_payload) return ToolError::TooLarge;
    return std::nullopt;
}

void Turns::end_call(const ToolPolicy & current, Clock::time_point now) {
    if (!reply_ || !reply_->call || reply_->call->waiting_since)
        throw std::logic_error("no open AmphionLive tool envelope");
    auto & call = *reply_->call;
    std::string arguments;
    if (auto error = call.arguments(current, arguments)) return reject(*error);
    emit(ToolCall{call.id, call.name, std::move(arguments)});
    call.waiting_since = now;
}

void Turns::cancel_call() {
    if (!reply_ || !reply_->call) throw std::logic_error("no active AmphionLive tool call");
    const auto & call = *reply_->call;
    reject(call.waiting_since ? ToolError::Cancelled : call.error.value_or(ToolError::Incomplete));
}

bool Turns::matches(const TurnCommand & command) const {
    return !closed_ && command.target.session_id == key_.session_id && command.target.epoch == key_.epoch &&
        command.target.reply_id == key_.reply_id && command.seq == command_seq_ + 1 && command.seq <= max_counter;
}

ControlStatus Turns::played_frames(const TurnCommand & command, int64_t played) {
    if (!reply_ || !matches(command)) return ControlStatus::Stale;
    if (played <= reply_->played || played > reply_->published) return ControlStatus::InvalidCursor;
    reply_->played = played;
    ++command_seq_;
    return ControlStatus::Accepted;
}

ControlStatus Turns::interrupt_output(const TurnCommand & command, int64_t played) {
    if (!reply_ || !matches(command)) return ControlStatus::Stale;
    if (played < reply_->played || played > reply_->published) return ControlStatus::InvalidCursor;
    reply_->published = played;
    ++command_seq_;
    finish(DoneReason::Interrupted);
    interrupted_ = true;
    return ControlStatus::Accepted;
}

ControlStatus Turns::resume_output(const TurnCommand & command, std::string next_reply_id) {
    if (!interrupted_ || !matches(command)) return ControlStatus::Stale;
    open_reply(std::move(next_reply_id));
    interrupted_ = false;
    ++command_seq_;
    return ControlStatus::Accepted;
}

bool Turns::expire(Clock::time_point now) {
    const auto & call = *reply_->call;
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - *call.waiting_since) < timeout_) return false;
    reject(ToolError::Timeout);
    return true;
}

ControlStatus Turns::tool_result(const TurnCommand & command, chat::DuplexToolResult result, Clock::time_point now) {
    if (!reply_ || !matches(command) || !reply_->call || !reply_->call->waiting_since || reply_->call->result ||
        reply_->call->id != result.call_id) return ControlStatus::Stale;
    if (expire(now)) return ControlStatus::TimedOut;
    if (result.result.size() > max_payload || !valid_string(result.result)) return ControlStatus::InvalidResult;
    reply_->call->result = std::move(result);
    ++command_seq_;
    return ControlStatus::Accepted;
}

FrameInput Turns::before_frame(Clock::time_point now) {
    if (closed_) throw std::logic_error("AmphionLive session closed");
    if (!reply_ || !reply_->call || !reply_->call->waiting_since) return {};
    if (!reply_->call->result) return {!expire(now), std::nullopt};
    FrameInput input{false, std::move(reply_->call->result)};
    reply_->call.reset();
    return input;
}

}  // namespace engine::community_models::amphionlive
