#include "engine/community_models/amphionlive/turns.h"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

using namespace engine::community_models::amphionlive;
using namespace std::chrono_literals;
namespace runtime = engine::runtime;
namespace json = engine::io::json;

const std::string session_id(64, 'a');
const Turns::Clock::time_point now{};
const ToolPolicy status_grant{{"studio_status", {}}};
const std::string status_call = "<tool_call><function=studio_status></function></tool_call>";

Bundle bundle() {
    Bundle value{};
    value.manifest.thinker.root = "thinker";
    value.manifest.frontend_contract.path = "thinker/frontend_contract_v5_1.json";
    return value;
}

TurnCommand command(int64_t seq, std::string reply = "r1") {
    return {{session_id, 7, std::move(reply)}, seq};
}

void require(bool condition, const std::string & scenario) {
    if (!condition) throw std::runtime_error(scenario);
}

template<class Function>
void invalid(Function operation, const std::string & scenario) {
    try {
        operation();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error(scenario);
}

template<class Payload>
const Payload & event(const TurnEvent & item, int64_t seq, const std::string & reply = "r1") {
    const auto * payload = std::get_if<Payload>(&item.payload);
    require(item.source.session_id == session_id && item.source.epoch == 7 &&
            item.source.reply_id == reply && item.seq == seq && payload,
            "unexpected event or correlation at seq " + std::to_string(seq));
    return *payload;
}

void status(Turns & turns, const std::string & id) {
    require(turns.begin_call(id), "status envelope opens");
    turns.call_fragment(status_call);
    turns.end_call(status_grant, now);
}

void reply_lifecycle() {
    for (const std::string speech : {"Aя界", "studio_status"}) {
        for (size_t split = 0; split <= speech.size(); ++split) {
            Turns turns(bundle(), session_id, 7, 20ms);
            const auto idle = turns.before_frame(now);
            require(!idle.hold && !idle.result && turns.take_events().empty(), "frame before first reply");
            turns.start_reply("r1");
            turns.text_delta(speech.substr(0, split));
            turns.text_delta(speech.substr(split));
            turns.published_frames(80);
            turns.published_frames(20);
            turns.end_audio();
            turns.yield(false);
            turns.start_reply("r2");
            turns.eos();
            turns.start_reply("r3");
            turns.end_session();
            const auto events = turns.take_events();
            size_t index = 0;
            event<ReplyStarted>(events.at(index), 1);
            ++index;
            std::string heard;
            while (std::holds_alternative<TextDelta>(events.at(index).payload)) {
                const auto & delta = event<TextDelta>(events.at(index), index + 1);
                const auto out = events.at(index).stream_event();
                require(out && out->partial_text && out->partial_text->text == delta.text &&
                        out->output_artifacts.empty() && !out->is_final, "speech only on text channel");
                heard += delta.text;
                require(heard == "A" || heard == "Aя" || heard == speech ||
                        (speech == "studio_status" && speech.find(heard) == 0), "publish no partial code point");
                ++index;
            }
            require(heard == speech, "audible deltas match original text");
            require(event<AudioEnd>(events.at(index), index + 1).frames == 100, "audio ends at published length");
            ++index;
            require(!event<Yield>(events.at(index), index + 1).complete, "incomplete yield");
            const auto out = events.at(index).stream_event();
            require(out && !out->partial_text && !out->is_final && out->output_artifacts.size() == 1,
                    "yield is not speech or session completion");
            const auto & artifact = out->output_artifacts.front();
            require(artifact.kind == runtime::ArtifactKind::Custom && artifact.id == "studio.duplex.v1.yield" &&
                    artifact.meta.at("complete") == "false" && artifact.payload.empty(), "yield wire fixture");
            ++index;
            require(event<ReplyDone>(events.at(index), index + 1).reason == DoneReason::Yield, "yield reason");
            ++index;
            event<ReplyStarted>(events.at(index), index + 1, "r2");
            require(event<AudioEnd>(events.at(index + 1), index + 2, "r2").frames == 0, "new reply cursor");
            require(event<ReplyDone>(events.at(index + 2), index + 3, "r2").reason == DoneReason::Eos, "eos");
            event<ReplyStarted>(events.at(index + 3), index + 4, "r3");
            event<AudioEnd>(events.at(index + 4), index + 5, "r3");
            require(event<ReplyDone>(events.at(index + 5), index + 6, "r3").reason == DoneReason::SessionEnd &&
                    events.size() == index + 6, "session end once");
        }
    }
}

void fused_splits() {
    const std::string envelope = "<tool_call>\n<function=inspect>\n<parameter=city>東京</parameter>"
        "<parameter=count>-2</parameter><parameter=active>true</parameter>"
        "<parameter=ratio>2.5e-1</parameter>\n</function>\n</tool_call>";
    const ToolPolicy grant{{"inspect", {{"city", {ArgumentType::String, 6}}, {"count", {ArgumentType::Integer}},
        {"active", {ArgumentType::Boolean}}, {"ratio", {ArgumentType::Number}}}}};
    for (size_t split = 0; split <= envelope.size(); ++split) {
        Turns turns(bundle(), session_id, 7, 20ms);
        turns.start_reply("r1");
        turns.text_delta("Checking");
        turns.published_frames(17);
        turns.end_audio();
        require(turns.begin_call("c"), "open separate fused call");
        turns.call_fragment(envelope.substr(0, split));
        const auto speech = turns.take_events();
        require(speech.size() == 3, "no partial call publication");
        event<ReplyStarted>(speech.at(0), 1);
        require(event<TextDelta>(speech.at(1), 2).text == "Checking" &&
                event<AudioEnd>(speech.at(2), 3).frames == 17, "audible answer precedes envelope");
        turns.call_fragment(envelope.substr(split));
        require(turns.take_events().empty(), "wait for service boundary even after closing tag");
        turns.end_call(grant, now);
        const auto events = turns.take_events();
        require(events.size() == 1, "exactly one call");
        const auto & call = event<ToolCall>(events.at(0), 4);
        require(call.name == "inspect" && call.call_id == "c", "function and id");
        const auto out = events.at(0).stream_event();
        require(out && !out->partial_text && !out->audio_output && out->output_artifacts.size() == 1,
                "tool is not speech");
        const auto & artifact = out->output_artifacts.front();
        require(artifact.kind == runtime::ArtifactKind::Custom && artifact.id == "studio.duplex.v1.tool_call" &&
                artifact.meta.at("call_id") == "c" && artifact.meta.at("name") == "inspect", "tool wire fixture");
        const std::string bytes(reinterpret_cast<const char *>(artifact.payload.data()), artifact.payload.size());
        const auto object = json::parse(bytes);
        require(object.as_object().size() == 4 && object.require("city").as_string() == "東京" &&
                object.require("count").as_i64() == -2 && object.require("active").as_bool() &&
                object.require("ratio").as_number() == 0.25, "typed arguments after split " + std::to_string(split));
    }
}

void current_grant() {
    Turns turns(bundle(), session_id, 7, 20ms);
    turns.start_reply("r1");
    status(turns, "a");
    const auto allowed = turns.take_events();
    require(allowed.size() == 3 && event<ToolCall>(allowed.at(2), 3).arguments == "{}", "explicit status grant");
    require(turns.tool_result(command(1), {"a", "synthetic"}, now) == ControlStatus::Accepted, "first fake result");
    require(turns.before_frame(now).result.value().result == "synthetic", "first result delivered");
    require(turns.begin_call("b"), "open second call");
    turns.call_fragment(status_call);
    turns.end_call({}, now);
    const auto denied = turns.take_events();
    require(denied.size() == 2 && event<ToolRejected>(denied.at(0), 4).error == ToolError::NotGranted &&
            event<ReplyDone>(denied.at(1), 5).reason == DoneReason::ToolRejected, "previous grant not retained");
    require(turns.tool_result(command(2), {"b", "ignored"}, now) == ControlStatus::Stale &&
            !turns.before_frame(now).result, "ungranted result refused");
    turns.start_reply("r2");
    require(!turns.begin_call("a"), "used ID remains spent across replies");
    const auto repeated = turns.take_events();
    require(event<ToolRejected>(repeated.at(2), 8, "r2").error == ToolError::RepeatedId, "duplicate rejected");
}

void malformed_envelopes() {
    const ToolPolicy grant{{"check", {{"n", {ArgumentType::Integer, 20}}}}, {"studio_status", {}},
                           {"decimal", {{"n", {ArgumentType::Number, 20}}}}};
    const std::string open = "<tool_call><function=check>";
    const std::string close = "</function></tool_call>";
    const std::string field = "<parameter=n>5</parameter>";
    auto rejected = [&](const std::string & input, ToolError expected, const std::string & scenario) {
        Turns turns(bundle(), session_id, 7, 20ms);
        turns.start_reply("r1");
        require(turns.begin_call("a"), scenario);
        for (char c : input) turns.call_fragment(std::string_view(&c, 1));
        turns.end_call(grant, now);
        const auto events = turns.take_events();
        require(events.size() == 4 && event<ToolRejected>(events.at(2), 3).error == expected &&
                event<ReplyDone>(events.at(3), 4).reason == DoneReason::ToolRejected, scenario);
        for (const auto & item : events) require(!item.stream_event(), scenario + ": leaked service data");
        const auto frame = turns.before_frame(now);
        require(!frame.result && !frame.hold, scenario + ": no residual execution");
    };
    for (size_t i = 0; i < status_call.size(); ++i)
        rejected(status_call.substr(0, i), ToolError::Incomplete, "truncated envelope at " + std::to_string(i));
    rejected("say " + status_call, ToolError::Malformed, "leading speech");
    rejected(status_call + " speak", ToolError::Malformed, "trailing speech");
    rejected(status_call + status_call, ToolError::Malformed, "two envelopes");
    rejected("<tool_call><function=a.b>" + close, ToolError::Malformed, "invalid function name");
    rejected(open + "<parameter=bad key>5</parameter>" + close, ToolError::Malformed, "invalid key");
    rejected(open + field + field + close, ToolError::DuplicateParameter, "repeated argument");
    rejected(open + close, ToolError::InvalidArguments, "missing required argument");
    rejected(open + "<parameter=n></parameter>" + close, ToolError::InvalidArguments, "empty integer");
    rejected(open + "<parameter=n>true</parameter>" + close, ToolError::InvalidArguments, "wrong type");
    rejected(open + "<parameter=n>1.5</parameter>" + close, ToolError::InvalidArguments, "fractional integer");
    for (const std::string value : {"1.5 ", "1,5", "1e999", "1e-999", "1e", "0x1"})
        rejected("<tool_call><function=decimal><parameter=n>" + value + "</parameter>" + close,
                 ToolError::InvalidArguments, "invalid decimal: " + value);
    rejected(open + "<parameter=n>9007199254740992</parameter>" + close, ToolError::InvalidArguments, "unsafe integer");
    rejected(open + "<parameter=n>\x80</parameter>" + close, ToolError::InvalidArguments, "broken UTF-8");
    rejected("<tool_call><function=studio_status>" + field + close, ToolError::InvalidArguments, "unexpected argument");
    rejected("<tool_call><function=delegate>" + close, ToolError::NotGranted, "no prompt delegate");
    rejected("<tool_call><function=memory>" + close, ToolError::NotGranted, "no prompt memory");
    rejected("<tool_call><function=Studio_status>" + close, ToolError::NotGranted, "exact case");
    rejected(status_call + std::string(8192, ' '), ToolError::TooLarge, "bounded envelope");
}

void playback_controls() {
    Turns turns(bundle(), session_id, 7, 20ms);
    turns.start_reply("r1");
    turns.published_frames(25);
    auto foreign = command(1);
    foreign.target.session_id[0] = 'b';
    auto old = command(1);
    --old.target.epoch;
    for (const auto & bad : {foreign, old, command(1, "r2"), command(0), command(2)}) {
        require(turns.played_frames(bad, 10) == ControlStatus::Stale &&
                turns.interrupt_output(bad, 10) == ControlStatus::Stale, "reject stale playback");
    }
    require(turns.played_frames(command(1), 26) == ControlStatus::InvalidCursor &&
            turns.played_frames(command(1), 10) == ControlStatus::Accepted, "played cursor bounded by output");
    require(turns.played_frames(command(1), 11) == ControlStatus::Stale &&
            turns.played_frames(command(2), 10) == ControlStatus::InvalidCursor &&
            turns.interrupt_output(command(2), 9) == ControlStatus::InvalidCursor &&
            turns.interrupt_output(command(2), 26) == ControlStatus::InvalidCursor, "no rewind or replay");
    require(turns.interrupt_output(command(2), 10) == ControlStatus::Accepted, "interrupt at last cursor");
    const auto events = turns.take_events();
    require(events.size() == 3 && event<AudioEnd>(events.at(1), 2).frames == 10 &&
            event<ReplyDone>(events.at(2), 3).reason == DoneReason::Interrupted, "retain only played frames");
    require(turns.resume_output(command(3, "r2"), "r2") == ControlStatus::Stale &&
            turns.resume_output(command(3), "r2") == ControlStatus::Accepted, "resume targets interrupted reply");
    turns.published_frames(2);
    require(turns.played_frames(command(4), 1) == ControlStatus::Stale &&
            turns.played_frames(command(4, "r2"), 1) == ControlStatus::Accepted, "fresh cursor after resume");
    status(turns, "call");
    require(turns.interrupt_output(command(5, "r2"), 2) == ControlStatus::Accepted &&
            turns.tool_result(command(6, "r2"), {"call", "late"}, now) == ControlStatus::Stale,
            "interruption cancels pending result");
    const auto interrupted = turns.take_events();
    require(interrupted.size() == 5 && event<ToolRejected>(interrupted.at(3), 7, "r2").error == ToolError::Cancelled &&
            event<ReplyDone>(interrupted.at(4), 8, "r2").reason == DoneReason::Interrupted, "no second audio end");
}

void result_correlation() {
    Turns turns(bundle(), session_id, 7, 20ms);
    turns.start_reply("r1");
    status(turns, "c");
    require(!turns.begin_call("d"), "one pending call at a time");
    const auto busy = turns.take_events();
    require(event<ToolRejected>(busy.at(3), 4).error == ToolError::Busy, "second call denied");
    auto stale = command(1);
    stale.target.epoch = 6;
    auto foreign = command(1);
    foreign.target.session_id[2] = 'f';
    for (const auto & bad : {foreign, stale, command(1, "r2"), command(0), command(2)})
        require(turns.tool_result(bad, {"c", "no"}, now + 30ms) == ControlStatus::Stale, "stale must not expire");
    require(turns.tool_result(command(1), {"d", "no"}, now) == ControlStatus::Stale, "wrong call");
    require(turns.tool_result(command(1), {"c", std::string(4097, 'x')}, now) == ControlStatus::InvalidResult &&
            turns.tool_result(command(1), {"c", "\xc0"}, now) == ControlStatus::InvalidResult, "bad result");
    require(turns.before_frame(now + 18ms).hold && turns.take_events().empty(), "rejected results keep hold");
    const std::string result(4096, 'y');
    require(turns.tool_result(command(1), {"c", result}, now + 19ms) == ControlStatus::Accepted &&
            turns.tool_result(command(2), {"c", "again"}, now + 19ms) == ControlStatus::Stale, "one result");
    const auto first = turns.before_frame(now + 22ms);
    require(!first.hold && first.result && first.result->call_id == "c" && first.result->result == result,
            "accepted before timeout, delivered before next frame");
    const auto second = turns.before_frame(now + 23ms);
    require(!second.hold && !second.result && turns.take_events().empty(), "consume once without speaking result");
    turns.yield(true);
    const auto events = turns.take_events();
    require(event<Yield>(events.at(0), 5).complete && event<ReplyDone>(events.at(1), 6).reason == DoneReason::Yield,
            "complete yield after tool");
}

void pending_boundaries() {
    for (bool result_first : {false, true}) {
        Turns turns(bundle(), session_id, 7, 20ms);
        turns.start_reply("r1");
        status(turns, "c");
        if (result_first)
            require(turns.tool_result(command(1), {"c", "late"}, now + 20ms) == ControlStatus::TimedOut,
                    "timeout checked on receipt");
        const auto frame = turns.before_frame(now + 20ms);
        require(!frame.hold && !frame.result, "timeout releases generation");
        const auto events = turns.take_events();
        require(events.size() == 5 && event<ToolRejected>(events.at(3), 4).error == ToolError::Timeout &&
                event<ReplyDone>(events.at(4), 5).reason == DoneReason::ToolRejected, "timeout once at deadline");
        require(turns.tool_result(command(1), {"c", "late"}, now + 21ms) == ControlStatus::Stale,
                "cannot revive expired call");
    }
    Turns turns(bundle(), session_id, 7, 20ms);
    turns.start_reply("r1");
    status(turns, "a");
    turns.start_reply("r2");
    turns.text_delta("Next");
    const auto next = turns.take_events();
    require(event<ToolRejected>(next.at(3), 4).error == ToolError::Cancelled &&
            event<ReplyDone>(next.at(4), 5).reason == DoneReason::NextReply, "new phrase cancels pending call");
    event<ReplyStarted>(next.at(5), 6, "r2");
    require(event<TextDelta>(next.at(6), 7, "r2").text == "Next" &&
            turns.tool_result(command(1), {"a", "old"}, now) == ControlStatus::Stale, "old result isolated");
    status(turns, "b");
    turns.cancel_call();
    const auto cancelled = turns.take_events();
    require(event<ToolRejected>(cancelled.at(2), 10, "r2").error == ToolError::Cancelled &&
            turns.tool_result(command(1, "r2"), {"b", "late"}, now) == ControlStatus::Stale, "explicit cancel");
    turns.start_reply("r3");
    require(turns.begin_call("c"), "partial call starts");
    turns.call_fragment("<tool_call><func");
    turns.eos();
    const auto truncated = turns.take_events();
    require(event<ToolRejected>(truncated.at(2), 14, "r3").error == ToolError::Incomplete &&
            event<ReplyDone>(truncated.at(3), 15, "r3").reason == DoneReason::ToolRejected, "EOF in header");
}

void protocol_limits() {
    auto wrong = bundle();
    wrong.manifest.frontend_contract.path = "thinker/frontend_contract_v5_0.json";
    invalid([&] { Turns turns(wrong, session_id, 7, 20ms); }, "wrong contract");
    invalid([&] { Turns turns(bundle(), session_id, 0, 20ms); }, "zero epoch");
    invalid([&] { Turns turns(bundle(), session_id.substr(1), 7, 20ms); }, "short session id");
    invalid([&] { Turns turns(bundle(), session_id, 7, 0ms); }, "unbounded hold");
    Turns turns(bundle(), session_id, 7, 20ms);
    invalid([&] { turns.start_reply(""); }, "empty reply id");
    invalid([&] { turns.start_reply(std::string(33, 'r')); }, "long reply id");
    turns.start_reply("r1");
    for (int i = 1; i <= 128; ++i) {
        const auto id = i == 1 ? std::string(128, 'c') : std::to_string(i);
        status(turns, id);
        require(turns.tool_result(command(i), {id, "ok"}, now) == ControlStatus::Accepted &&
                turns.before_frame(now).result.value().call_id == id, "within session ID budget");
    }
    require(!turns.begin_call("extra"), "129th ID denied");
    const auto events = turns.take_events();
    require(events.size() == 132 && event<ToolRejected>(events.at(130), 131).error == ToolError::CallLimit,
            "session ID budget");
    for (size_t length : {0, 129}) {
        Turns invalid_id(bundle(), session_id, 7, 20ms);
        invalid_id.start_reply(std::string(32, 'r'));
        require(!invalid_id.begin_call(std::string(length, 'c')), "out-of-range call ID");
        const auto denied = invalid_id.take_events();
        require(event<ToolRejected>(denied.at(2), 3, std::string(32, 'r')).error == ToolError::InvalidId,
                "invalid ID event");
    }
    for (size_t length : {4088, 4089}) {
        Turns limit(bundle(), session_id, 7, 20ms);
        limit.start_reply("r1");
        require(limit.begin_call("c"), "payload limit call");
        limit.call_fragment("<tool_call><function=f><parameter=x>" + std::string(length, 'x') +
                            "</parameter></function></tool_call>");
        limit.end_call({{"f", {{"x", {ArgumentType::String}}}}}, now);
        const auto output = limit.take_events();
        if (length == 4088)
            require(event<ToolCall>(output.at(2), 3).arguments.size() == 4096, "exact wire payload limit");
        else
            require(event<ToolRejected>(output.at(2), 3).error == ToolError::TooLarge, "JSON overhead counts");
    }
}

}  // namespace

int main() {
    const std::pair<const char *, void (*)()> tests[] = {
        {"reply_lifecycle", reply_lifecycle}, {"fused_splits", fused_splits}, {"current_grant", current_grant},
        {"malformed_envelopes", malformed_envelopes}, {"playback_controls", playback_controls},
        {"result_correlation", result_correlation}, {"pending_boundaries", pending_boundaries},
        {"protocol_limits", protocol_limits},
    };
    for (const auto & [name, test] : tests) {
        try {
            test();
            std::cout << "amphion_turns_test: " << name << " ok\n";
        } catch (const std::exception & error) {
            std::cerr << "amphion_turns_test: " << name << ": " << error.what() << '\n';
            return 1;
        }
    }
    return 0;
}
