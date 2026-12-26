#include "parallel_runtime.h"
#include "runtime.h"
#include "../common/base64.h"
#include "engine/framework/chat/session.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <future>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace srv = minitts::server;
namespace rt = engine::runtime;
namespace chat = engine::chat;
namespace json = engine::io::json;
using namespace std::chrono_literals;

namespace minitts::server {

class ServerRuntimeTestAccess {
public:
    template<class State>
    static void install(State & state, std::unique_ptr<rt::IStreamingVoiceTaskSession> session) {
        ServerModelConfig config;
        config.id = "haru";
        config.family = session->family();
        config.path = "unused";
        config.mode = "streaming";
        config.task = "s2s";
        config.slots = 1;
        auto model = state.make_model(std::move(config));
        if constexpr (std::is_same_v<State, ServerState>) {
            model->streaming = session.get();
            model->session = std::move(session);
        } else {
            model->sessions = std::make_unique<rt::VoiceTaskSessionPool>(std::move(session), 1);
            model->parallel_resident.store(true);
            model->parallel_capacity.store(1);
        }
        model->loaded.store(true);
        state.model_index_.emplace("haru", state.models_.size());
        state.models_.push_back(std::move(model));
    }
};

} // namespace minitts::server

namespace {

void require(bool ok, const std::string & scenario) {
    if (!ok) throw std::runtime_error(scenario);
}

struct Trace {
    int starts = 0;
    bool silent = false;
    bool first_voice = false;
    bool tools = false;
    bool final = false;
    std::vector<float> inputs;
    std::vector<float> retained;
    std::vector<chat::DuplexToolResult> results;
};

rt::StreamEvent sound(float value) {
    rt::StreamEvent event;
    event.audio_output = rt::AudioBuffer{24000, 1, std::vector<float>(3200, value)};
    return event;
}

class Source : public chat::TaskSession {
public:
    explicit Source(Trace & trace, int hop = 3200, bool offline = false) : trace_(trace), offline_(offline) {
        bind_chat("synthetic", [this](const rt::TaskRequest &, chat::HistoryMode) {
            chat::UserTurn turn;
            turn.output_sample_rate = 24000;
            turn.duplex = [this] {
                chat::DuplexPcmSource source;
                source.input_rate = 24000;
                source.frame_samples = 3200;
                source.start = [this] {
                    ++trace_.starts;
                    trace_.inputs.clear();
                    if (trace_.silent || trace_.tools) return rt::StreamEvent{};
                    auto event = sound(0.125f);
                    event.partial_text = rt::Transcript{"opening", ""};
                    return event;
                };
                source.advance = [this](std::vector<float> frame) {
                    require(frame.size() == 3200, "hop size changed");
                    const float previous = trace_.inputs.empty() ? 0 : trace_.inputs.back();
                    trace_.inputs.push_back(frame.front());
                    if (trace_.silent || trace_.tools || (trace_.inputs.size() == 1 && !trace_.first_voice && !trace_.final))
                        return rt::StreamEvent{};
                    auto event = sound(previous + frame.front());
                    event.is_final = trace_.final;
                    return event;
                };
                return std::make_unique<chat::Duplex>(std::move(source));
            };
            return turn;
        }, {rt::StreamingInputKind::AudioChunks, rt::StreamingOutputKind::FinalResult, hop, hop / 24000.0});
    }
    std::string family() const override { return trace_.tools ? "test_tools" : "haru"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::SpeechToSpeech; }
    rt::RunMode run_mode() const override { return offline_ ? rt::RunMode::Offline : rt::RunMode::Streaming; }
    void prepare(const rt::SessionPreparationRequest &) override {}

private:
    Trace & trace_;
    bool offline_;
};

class OptIn final : public Source, public chat::IDuplexControl {
public:
    explicit OptIn(Trace & trace, int hop = 3200, bool offline = false, bool iq = false)
        : Source(trace, hop, offline), iq_(iq) {}
    chat::DuplexProfile duplex_profile() const override {
        return iq_ ? chat::DuplexProfile::Unsupported : chat::DuplexProfile::Haru4B;
    }
private:
    bool iq_;
};

// Observe the actual finalized samples, which are deliberately not replayed
// over SSE. All chat operations still go through the same TaskSession.
class Observed final : public rt::IStreamingVoiceTaskSession, public chat::IConversationSession,
                       public chat::IDuplexControl, public chat::IDuplexToolResults {
public:
    explicit Observed(Trace & trace) : trace_(trace), source_(trace) {}
    std::string family() const override { return source_.family(); }
    rt::VoiceTaskKind task_kind() const override { return source_.task_kind(); }
    rt::RunMode run_mode() const override { return source_.run_mode(); }
    rt::StreamingPolicy streaming_policy() const override { return source_.streaming_policy(); }
    void prepare(const rt::SessionPreparationRequest & request) override { source_.prepare(request); }
    void start_stream(const rt::TaskRequest & request) override { source_.start_stream(request); }
    void set_stream_event_sink(rt::StreamEventCallback sink) override { source_.set_stream_event_sink(std::move(sink)); }
    void reset() override { source_.reset(); }
    rt::StreamEvent process_audio_chunk(const rt::AudioChunk & chunk) override {
        auto event = source_.process_audio_chunk(chunk);
        if (trace_.tools && trace_.inputs.size() == 1) {
            event.output_artifacts.push_back(rt::make_text_artifact(rt::ArtifactKind::Custom, "private", "hidden"));
            event.output_artifacts.push_back(rt::make_text_artifact(rt::ArtifactKind::Custom,
                "studio.duplex.v1.tool_call", "{}", {{"call_id", "c1"}, {"name", "probe"}}));
            event.output_artifacts.push_back(rt::make_text_artifact(rt::ArtifactKind::Custom, "studio.duplex.v1.yield", ""));
        }
        return event;
    }
    rt::TaskResult finalize() override {
        auto result = source_.finish_stream();
        if (result.audio_output) trace_.retained = result.audio_output->samples;
        return result;
    }
    chat::Session & conversation() override { return source_.conversation(); }
    chat::DuplexProfile duplex_profile() const override {
        return trace_.tools ? chat::DuplexProfile::InteractiveTools : source_.duplex_profile();
    }
    void accept_tool_result(const chat::DuplexToolResult & result) override {
        trace_.results.push_back(result);
    }
private:
    Trace & trace_;
    OptIn source_;
};

class Plain final : public rt::IStreamingVoiceTaskSession {
public:
    std::string family() const override { return "haru"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::SpeechToSpeech; }
    rt::RunMode run_mode() const override { return rt::RunMode::Streaming; }
    void prepare(const rt::SessionPreparationRequest &) override {}
    void reset() override {}
    rt::StreamEvent process_audio_chunk(const rt::AudioChunk &) override { return {}; }
    rt::TaskResult finalize() override { return {}; }
};

class Pcm : public std::streambuf {
public:
    void wait_read(int count) {
        std::unique_lock<std::mutex> lock(mutex_);
        require(changed_.wait_for(lock, 5s, [&] { return reads_ >= count; }), "owner failed to reach PCM read " + std::to_string(count));
    }
    void send(int marker) {
        std::lock_guard<std::mutex> lock(mutex_);
        marker_ = marker;
        changed_.notify_all();
    }
    void close(bool disconnect = false) {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        disconnected_ = disconnect;
        changed_.notify_all();
    }

private:
    std::streamsize xsgetn(char * target, std::streamsize n) override {
        std::unique_lock<std::mutex> lock(mutex_);
        ++reads_;
        changed_.notify_all();
        require(changed_.wait_for(lock, 10s, [&] { return marker_ || closed_; }), "test PCM producer stalled");
        if (disconnected_) throw std::runtime_error("broken PCM");
        if (closed_) return 0;
        require(n == 6400, "unexpected PCM read length");
        for (int i = 0; i < n; i += 2) {
            target[i] = static_cast<char>(*marker_ & 255);
            target[i + 1] = static_cast<char>(*marker_ >> 8);
        }
        marker_.reset();
        return n;
    }
    std::mutex mutex_;
    std::condition_variable changed_;
    std::optional<int> marker_;
    int reads_ = 0;
    bool closed_ = false;
    bool disconnected_ = false;
};

class Writer : public srv::HttpStreamWriter {
public:
    void write(std::string_view bytes) override {
        if (drop) throw std::runtime_error("broken SSE");
        wire.append(bytes);
        if (bytes == "data: [DONE]\n\n") {
            done = true;
            return;
        }
        require(!done && bytes.substr(0, 6) == "data: ", "bad SSE frame");
        events.push_back(json::parse(bytes.substr(6)));
    }
    std::vector<json::Value> of(const std::string & type) const {
        std::vector<json::Value> matches;
        for (const auto & event : events)
            if (event.require("type").as_string() == type) matches.push_back(event);
        return matches;
    }
    std::string wire;
    std::vector<json::Value> events;
    bool done = false;
    bool drop = false;
};

srv::HttpRequest live(std::istream & input) {
    srv::HttpRequest request;
    request.method = "POST";
    request.path = "/v1/audio/speech/live";
    request.query = "model=haru&sample_rate=24000&return_text=true";
    request.headers["x-studio-duplex-protocol"] = "studio.duplex.v1";
    request.body_stream = &input;
    return request;
}

struct Running {
    srv::IHttpHandler & server;
    Pcm pcm;
    std::istream input{&pcm};
    Writer writer;
    srv::HttpResponse response;
    std::future<void> stream;
    std::string token;
    std::string id;
    int64_t epoch = 0;
    int reads = 1;

    explicit Running(srv::IHttpHandler & state, bool tools = false) : server(state) {
        input.exceptions(std::ios::badbit);
        response = server.handle(live(input));
        require(response.status == 200 && response.stream_body, "negotiation failed: " + response.body);
        const auto & headers = response.headers;
        token = headers.at("X-Studio-Duplex-Token");
        require(token.size() == 64 && headers.at("Cache-Control") == "no-store" &&
                headers.at("X-Studio-Duplex-Protocol") == "studio.duplex.v1" &&
                headers.at("X-Studio-Duplex-Input-Rate") == "24000" &&
                headers.at("X-Studio-Duplex-Output-Rate") == "24000", "missing negotiated headers");
        require(headers.at("X-Studio-Duplex-Capabilities") == (tools ?
            "played_frames,interrupt_output,resume_output,tool_result,yield,tool_call" :
            "played_frames,interrupt_output,resume_output"), "wrong capability grant");
    }

    void start() {
        stream = std::async(std::launch::async, [&] { response.stream_body(writer); });
        pcm.wait_read(reads);
        const auto & first = writer.events.at(0);
        require(first.require("type").as_string() == "session.started" && first.as_object().size() == 3,
                "session metadata exposed extra fields");
        id = first.require("session_id").as_string();
        epoch = first.require("epoch").as_i64();
        require(!id.empty() && epoch > 0 && writer.events.at(1).require("reply_id").as_string() == "r1",
                "wrong initial session or reply");
    }

    void send(int marker) {
        pcm.send(marker);
        pcm.wait_read(++reads);
    }

    void finish(bool disconnect = false) {
        pcm.close(disconnect);
        require(stream.wait_for(5s) == std::future_status::ready, "PCM shutdown deadlock");
        stream.get();
        require(writer.done && writer.wire.find(token) == std::string::npos, "missing DONE or secret in SSE");
    }

    ~Running() {
        pcm.close();
        if (stream.valid()) stream.wait();
    }

    srv::HttpRequest control(int seq, std::string op, std::string fields, std::string reply = "r1") const {
        srv::HttpRequest request;
        request.method = "POST";
        request.path = "/v1/audio/speech/live/control";
        request.headers["content-type"] = "application/json";
        request.headers["x-studio-duplex-token"] = token;
        request.body = "{\"session_id\":\"" + id + "\",\"epoch\":" + std::to_string(epoch) +
            ",\"reply_id\":\"" + reply + "\",\"seq\":" + std::to_string(seq) + ",\"op\":\"" + op + "\"" + fields + "}";
        return request;
    }

    void check(const srv::HttpRequest & request, int status, const std::string & scenario,
               std::string reply = "r1", int played = 0) {
        const auto result = server.handle(request);
        require(result.status == status && result.body.find(token) == std::string::npos,
                scenario + ": unexpected control status " + std::to_string(result.status));
        const auto body = json::parse(result.body);
        if (status == 200) {
            const auto sent = json::parse(request.body);
            require(body.require("type").as_string() == "control.ack" &&
                    body.require("seq").as_i64() == sent.require("seq").as_i64() &&
                    body.require("op").as_string() == sent.require("op").as_string() &&
                    (!sent.find("call_id") || body.require("call_id").as_string() == sent.require("call_id").as_string()) &&
                    body.require("reply_id").as_string() == reply && body.require("played_frames").as_i64() == played,
                    scenario + ": incorrect acknowledgement");
        } else {
            require(body.find("error") != nullptr, scenario + ": missing rejection");
        }
    }
};

std::string count_field(int count) {
    return ",\"played_frames\":" + std::to_string(count);
}

void require_audio(const json::Value & delta, int sample, int offset, bool opening) {
    const auto bytes = minitts::app::base64_decode(delta.require("audio").as_string());
    require(bytes.size() == 6400 && delta.require("frame_index").as_i64() == offset &&
            delta.require("sample_rate").as_i64() == 24000 && delta.require("opening").as_bool() == opening,
            "wrong frame offset, opening, rate or length");
    for (size_t i = 0; i < bytes.size(); i += 2)
        if (bytes[i] + 256 * bytes[i + 1] != sample) throw std::runtime_error("unexpected PCM marker or revived tail");
}

void credentials(Running & run) {
    auto request = run.control(1, "played_frames", count_field(2100));
    request.headers.erase("x-studio-duplex-token");
    run.check(request, 403, "missing secret");
    request.headers["x-studio-duplex-token"] = "";
    run.check(request, 400, "empty secret");
    request.headers["x-studio-duplex-token"] = std::string(64, 'x');
    run.check(request, 403, "foreign secret");
    request.headers["X-Studio-Duplex-Token"] = run.token;
    run.check(request, 400, "duplicate secret");
    request = run.control(1, "played_frames", count_field(2100));
    request.body.replace(request.body.find(run.id), run.id.size(), std::string(64, 'x'));
    run.check(request, 403, "wrong session");
    ++run.epoch;
    run.check(run.control(1, "played_frames", count_field(1)), 403, "wrong epoch");
    --run.epoch;
    request.body.assign(8193, ' ');
    run.check(request, 400, "oversized control");
    run.check(run.control(1, "played_frames", ",\"played_frames\":9223372036854775808"), 400, "overflow");
    run.check(run.control(1, "played_frames", count_field(-1)), 400, "negative count");
    run.check(run.control(1, "played_frames", count_field(3201)), 409, "unpublished count");
    run.check(run.control(2, "played_frames", count_field(1)), 409, "sequence gap");
    run.check(run.control(1, "tool_result", ",\"call_id\":\"c1\",\"result\":\"ok\""), 409, "Haru tools");
}

void two_cuts(srv::IHttpHandler & state, Trace & trace, int second) {
    Running run(state);
    run.start();
    run.send(2048);
    auto audio = run.writer.of("speech.audio.delta");
    require(audio.size() == 1 && audio.front().require("input_frame").as_i64() == 0, "opening mistaken for microphone");
    require_audio(audio.front(), 4096, 0, true);
    credentials(run);
    auto played = run.control(1, "played_frames", count_field(2100));
    run.check(played, 200, "first played prefix", "r1", 2100);
    run.check(played, 409, "replay");
    run.check(run.control(2, "played_frames", count_field(2100)), 409, "repeated prefix");
    run.check(run.control(2, "interrupt_output", count_field(2099)), 409, "regression");
    run.check(run.control(2, "interrupt_output", count_field(2100)), 200, "first cut", "r1", 2100);
    run.check(run.control(3, "played_frames", count_field(2200)), 409, "muted tail");
    run.send(second);
    require(trace.inputs == std::vector<float>{0.0625f, second / 32768.0f} && trace.starts > 0 &&
            run.writer.of("speech.audio.delta").size() == 1 && !run.writer.done, "muted microphone did not advance");
    require(run.writer.of("audio.end").at(0).require("frames").as_i64() == 2100, "first cut was not applied");
    run.check(run.control(3, "resume_output", ""), 200, "resume", "r2");
    run.send(4096);
    audio = run.writer.of("speech.audio.delta");
    require(audio.size() == 2 && audio.back().require("reply_id").as_string() == "r2" &&
            audio.back().require("input_frame").as_i64() == 9600, "missing resumed audio before EOF");
    require_audio(audio.back(), second + 4096, 0, false);
    run.check(run.control(4, "played_frames", count_field(470)), 409, "stale reply");
    run.check(run.control(4, "played_frames", count_field(470), "r2"), 200, "reply-local count", "r2", 470);
    run.check(run.control(5, "interrupt_output", count_field(470), "r2"), 200, "second cut", "r2", 470);
    run.send(1024);
    require(run.writer.of("speech.audio.delta").size() == 2 && run.writer.of("reply.done").size() == 2 &&
            run.writer.of("audio.end").at(1).require("frames").as_i64() == 470 && !run.writer.done,
            "second interruption or EOF confused");
    run.finish();
    run.check(played, 403, "closed credentials");
    require(run.writer.of("yield").empty() && run.writer.of("tool_call").empty() &&
            run.writer.of("session.started").size() == 1 && run.writer.of("reply.started").size() == 2,
            "invented model boundaries or restarted chat");
    int64_t seq = 0;
    for (const auto & event : run.writer.events)
        if (event.find("reply_id")) require(event.require("seq").as_i64() == ++seq, "nonconsecutive SSE seq");
}

template<class State>
void playback(const srv::ServerConfig & config) {
    Trace trace;
    State observed(config, std::filesystem::current_path());
    srv::ServerRuntimeTestAccess::install(observed, std::make_unique<Observed>(trace));
    two_cuts(observed, trace, 8192);
    std::vector<float> expected(2100, 0.125f);
    expected.resize(2570, 0.375f);
    require(trace.retained == expected && trace.starts == 1, "retained samples differ at cuts 2100 and 2570");

    Trace direct;
    State state(config, std::filesystem::current_path());
    auto source = std::make_unique<OptIn>(direct);
    auto & conversation = source->conversation();
    srv::ServerRuntimeTestAccess::install(state, std::move(source));
    direct.first_voice = true;
    for (int second : {8192, 0}) {
        Running run(state);
        run.start();
        run.send(2048);
        auto audio = run.writer.of("speech.audio.delta");
        require(audio.size() == 2 && audio[1].require("input_frame").as_i64() == 3200, "first microphone response");
        require_audio(audio[0], 4096, 0, true);
        require_audio(audio[1], 2048, 3200, false);
        run.check(run.control(1, "played_frames", count_field(5300)), 200, "opening plus played voice", "r1", 5300);
        run.check(run.control(2, "interrupt_output", count_field(5300)), 200, "barge-in before EOF", "r1", 5300);
        run.send(second);
        require(run.writer.of("speech.audio.delta").size() == 2 &&
                direct.inputs == std::vector<float>{0.0625f, second / 32768.0f}, "muted second input");
        run.check(run.control(3, "resume_output", ""), 200, "resume after muted input", "r2");
        run.send(4096);
        audio = run.writer.of("speech.audio.delta");
        require(audio.size() == 3 && audio[2].require("reply_id").as_string() == "r2" && !run.writer.done,
                "resumed backlog or no real-time audio");
        require_audio(audio[2], second + 4096, 0, false);
        run.finish();
    }
    require(direct.starts == 2, "resume restarted the source");

    Running dropped(state);
    dropped.start();
    dropped.send(1024);
    bool failed = false;
    try {
        dropped.finish(true);
    } catch (const std::runtime_error & ex) {
        failed = std::string(ex.what()) == "broken PCM";
    }
    require(failed && !dropped.writer.done && !conversation.duplex_active(), "disconnect became clean EOF or leaked active chat");
    dropped.check(dropped.control(1, "played_frames", count_field(1)), 403, "disconnected credentials");

    Running retry(state);
    require(retry.token != dropped.token, "token reused");
    retry.start();
    auto request = retry.control(1, "played_frames", count_field(1));
    request.headers["x-studio-duplex-token"] = dropped.token;
    retry.check(request, 403, "old token on new session");
    retry.check(retry.control(1, "played_frames", count_field(1)), 200, "reset after disconnect", "r1", 1);
    retry.finish();

    direct.silent = true;
    Running silence(state);
    silence.start();
    silence.send(0);
    silence.finish();
    require(silence.writer.of("speech.audio.delta").empty() &&
            silence.writer.of("speech.audio.done").at(0).require("timing").is_null(), "silent transfer failed");
    direct.silent = false;
    direct.final = true;
    Running last(state);
    last.start();
    last.send(4096);
    require(!last.writer.done && last.writer.of("reply.done").at(0).require("reason").as_string() == "final",
            "model final is not EOF");
    last.check(last.control(1, "played_frames", count_field(1)), 409, "late played count");
    last.finish();
    require(last.writer.of("reply.done").size() == 1, "duplicated final boundary");

    std::istringstream pcm(std::string(6400, '\0'));
    auto legacy = live(pcm);
    legacy.headers.clear();
    auto response = state.handle(legacy);
    require(response.status == 200 && response.stream_body && !response.headers.count("X-Studio-Duplex-Token") &&
            !response.headers.count("X-Studio-Duplex-Protocol"), "legacy credentials");
    Writer writer;
    response.stream_body(writer);
    response.stream_body = {};
    require(writer.done && writer.events.size() == 5 && writer.events[0].require("delta").as_string() == "opening" &&
            writer.events[1].as_object().size() == 2 && writer.events[2].as_object().size() == 2 &&
            writer.events[3].require("type").as_string() == "speech.text.done" &&
            writer.events[4].require("type").as_string() == "speech.audio.done", "legacy SSE changed");
}

template<class State>
void tool_roundtrip(const srv::ServerConfig & config) {
    Trace trace;
    trace.tools = true;
    State state(config, std::filesystem::current_path());
    srv::ServerRuntimeTestAccess::install(state, std::make_unique<Observed>(trace));
    Running run(state, true);
    run.start();
    run.send(1024);
    require(run.writer.of("tool_call").at(0).require("call_id").as_string() == "c1" &&
            run.writer.of("yield").size() == 1 && run.writer.wire.find("hidden") == std::string::npos, "tool-only event");
    run.check(run.control(1, "tool_result", ",\"call_id\":\"bad\",\"result\":\"ok\""), 409, "wrong call");
    require(trace.results.empty(), "foreign tool result delivered");
    const std::string fields = ",\"call_id\":\"c1\",\"result\":\"ok\"";
    run.check(run.control(1, "tool_result", fields), 200, "tool result");
    require(trace.results.size() == 1 && trace.results.front().call_id == "c1" && trace.results.front().result == "ok",
            "result not delivered while PCM stalled");
    run.check(run.control(2, "tool_result", fields), 409, "stale call");
    run.finish();
    require(trace.results.size() == 1, "duplicate result reached receiver");
}

template<class State>
void races(const srv::ServerConfig & config) {
    Trace trace;
    State state(config, std::filesystem::current_path());
    srv::ServerRuntimeTestAccess::install(state, std::make_unique<OptIn>(trace));
    {
        Running abandoned(state);
    }
    {
        Running broken(state);
        broken.writer.drop = true;
        bool failed = false;
        try {
            broken.response.stream_body(broken.writer);
        } catch (const std::runtime_error & ex) {
            failed = std::string(ex.what()) == "broken SSE";
        }
        require(failed, "failed SSE write ignored");
    }
    Running run(state);
    run.start();
    auto command = run.control(1, "interrupt_output", count_field(123));
    std::promise<void> gate;
    auto start = gate.get_future().share();
    auto race = std::async(std::launch::async, [&] {
        start.wait();
        return state.handle(command);
    });
    gate.set_value();
    run.finish();
    require(race.wait_for(5s) == std::future_status::ready, "control/EOF deadlock");
    const int status = race.get().status;
    require(status == 200 || status == 403 || status == 409, "unexpected race status");
    const auto end = run.writer.of("audio.end");
    require(end.size() == 1 && end[0].require("frames").as_i64() == (status == 200 ? 123 : 3200),
            "control acknowledged without taking effect before EOF");
    run.check(command, 403, "replay after race");
}

template<class State>
void verify(const char * label) {
    srv::ServerConfig config;
    config.ui_enabled = false;
    config.backend = engine::core::BackendType::Cpu;
    config.busy_timeout_ms = 1000;
    Trace trace;
    auto incompatible = [&](std::unique_ptr<rt::IStreamingVoiceTaskSession> session, const char * scenario,
                            std::string extra = "", std::string protocol = "studio.duplex.v1") {
        State state(config, std::filesystem::current_path());
        srv::ServerRuntimeTestAccess::install(state, std::move(session));
        std::istringstream input;
        auto request = live(input);
        request.query = "model=haru&sample_rate=24000" + extra;
        request.headers["x-studio-duplex-protocol"] = protocol;
        const auto result = state.handle(request);
        require(result.status == 400 && !result.stream_body && !result.headers.count("X-Studio-Duplex-Token") &&
                !result.headers.count("X-Studio-Duplex-Capabilities"), scenario);
    };
    incompatible(std::make_unique<Plain>(), "ordinary s2s");
    incompatible(std::make_unique<Source>(trace), "unmarked chat");
    incompatible(std::make_unique<OptIn>(trace, 3200, true), "offline");
    incompatible(std::make_unique<OptIn>(trace, 1600), "wrong hop");
    incompatible(std::make_unique<OptIn>(trace, 3200, false, true), "IQ");
    incompatible(std::make_unique<OptIn>(trace), "raw output", "&stream_format=audio");
    incompatible(std::make_unique<OptIn>(trace), "protocol mismatch", "", "studio.duplex.v2");
    require(trace.starts == 0, "incompatible session started");
    playback<State>(config);
    tool_roundtrip<State>(config);
    races<State>(config);
    std::cout << label << ": negotiation, playback, tools, close and races passed\n";
}

} // namespace

int main() {
    try {
        json::enable_serialized_json_parsing();
        verify<srv::ServerState>("ServerState");
        verify<srv::ParallelServerState>("ParallelServerState");
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "server_duplex_control_test failed: " << ex.what() << '\n';
        return 1;
    }
}
