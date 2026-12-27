#include "engine/community_models/amphionlive/session.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace engine;
namespace amph = community_models::amphionlive;
using Tokens = amph::FusionTokens;
constexpr int64_t hop = 1280;

void require(bool ok, const char * scenario) {
    if (!ok) throw std::runtime_error(scenario);
}

template<class Error, class Action>
void rejects(Action action, const char * scenario) {
    try {
        action();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error(scenario);
}

struct Trace {
    int live = 0;
    int ends = 0;
    int cancels = 0;
    int consumed = 0;
    bool oom = false;
    bool tool = false;
    bool speech_before_tool = false;
    bool consecutive = false;
    std::vector<float> states;
    std::vector<int32_t> previous;
    std::vector<int64_t> pulls;
};

struct Tiny : amph::detail::Stages {
    Trace & trace;
    std::deque<float> pcm;
    int64_t position = 0;
    int64_t clock = 0;
    bool terminal = false;
    float state = 0;
    float pending = 0;
    bool ended = false;
    bool flushed = false;

    explicit Tiny(Trace & t) : trace(t) { ++trace.live; }
    ~Tiny() override { --trace.live; }

    void reset() override {
        trace.states.clear();
        trace.previous.clear();
        trace.pulls.clear();
        state = 1;
    }

    amph::PerceptionFrame frame() {
        const auto count = std::min<int64_t>(hop, static_cast<int64_t>(pcm.size()));
        const float value = std::accumulate(pcm.begin(), pcm.begin() + count, 0.f);
        pcm.erase(pcm.begin(), pcm.begin() + count);
        state += 1 + value;
        position += count;
        return {position - count, count, {state, value}};
    }

    std::vector<amph::PerceptionFrame> push(const runtime::AudioChunk & chunk) override {
        require(chunk.start_sample == position + static_cast<int64_t>(pcm.size()), "private PCM discontinuity");
        pcm.insert(pcm.end(), chunk.samples.begin(), chunk.samples.end());
        std::vector<amph::PerceptionFrame> out;
        while (pcm.size() >= 2 * hop) {
            out.push_back(frame());
            out.push_back(frame());
            if (trace.oom && position == 4 * hop) throw std::bad_alloc();
        }
        return out;
    }

    std::vector<amph::PerceptionFrame> finish() override {
        ++trace.ends;
        std::vector<amph::PerceptionFrame> out;
        while (!pcm.empty()) out.push_back(frame());
        return out;
    }

    amph::FusionResult step(const amph::PerceptionFrame & input, int32_t previous) override {
        require(input.start_sample == clock * hop, "public time shifted");
        require(!terminal, "fusion stepped after terminal frame");
        terminal = input.valid_samples < hop || clock == 4095;
        trace.states.push_back(input.hidden.at(0));
        trace.previous.push_back(previous);
        amph::FusionResult output{};
        output.frame = clock++;
        output.user_frame = output.frame - 1;
        const float value = input.hidden.at(1);
        int32_t id = value > 0 ? (value > .5f ? 2 : 1) : Tokens::pad;
        if (trace.consecutive && output.frame == 2) id = Tokens::im_end;
        if (trace.consecutive && output.frame == 3) id = Tokens::im_start;
        if (trace.tool) {
            const auto start = trace.speech_before_tool ? 2 : 1;
            if (output.frame == start) id = Tokens::tool_call;
            if (output.frame == start + 1) id = 3;
            if (output.frame == start + 2) id = Tokens::tool_call_end;
            if (previous == Tokens::tool_response_end) id = Tokens::im_start;
            if (previous == Tokens::im_start) id = 2;
        }
        output.logits.resize(id + 1);
        output.logits[id] = 1;
        output.yield_probability = value < 0 ? 1.f : 0.f;
        return output;
    }

    void consumed() override {
        require(!terminal, "consumed marker after terminal frame");
        ++trace.consumed;
    }
    std::string decode(int32_t id) override {
        if (id == Tokens::tool_call_end) return "</tool_call>";
        if (id == 3) return "<function=ping></function>";
        return id == 1 ? "a" : "b";
    }
    std::vector<int32_t> encode(const std::string & result) override {
        require(result == "ok", "tool payload changed");
        return {11};
    }
    void begin_reply(uint64_t) override {
        pending = 0;
        ended = flushed = false;
    }
    void text(std::string_view bytes, bool end) override {
        require(!ended, "speech text after EOS");
        if (!bytes.empty()) pending += bytes == "a" ? .25f : .75f;
        ended = end;
    }
    runtime::AudioBuffer pull() override {
        if (trace.oom) throw std::bad_alloc();
        trace.pulls.push_back(clock);
        runtime::AudioBuffer out{48000, 1, {}};
        if (pending) {
            out.samples = {pending, pending};
            pending = 0;
        } else if (ended) {
            require(!flushed, "double flush");
            out.samples = {.125f};
            flushed = true;
        }
        return out;
    }
    bool finished() const override { return flushed; }
    void cancel() override { ++trace.cancels; }
};

std::shared_ptr<amph::Bundle> test_bundle() {
    auto bundle = std::make_shared<amph::Bundle>();
    bundle->manifest.thinker.root = "thinker";
    bundle->manifest.frontend_contract.path = "thinker/frontend_contract_v5_1.json";
    return bundle;
}

std::unique_ptr<amph::Session> session(Trace & trace) {
    return amph::detail::bind_session(test_bundle(), [&trace] { return std::make_unique<Tiny>(trace); });
}

runtime::AudioChunk blocks(int64_t index, std::initializer_list<float> impulses) {
    runtime::AudioChunk chunk{16000, 1, index * hop, std::vector<float>(hop * impulses.size())};
    size_t start = 0;
    for (float value : impulses) {
        chunk.samples[start] = value;
        start += hop;
    }
    return chunk;
}

namespace asr = models::nemotron_asr;

// One conformer layer. Channel 4 depends on the previous frame, including
// during silence. A cold encoder therefore cannot match the primed reference.
void encoder_prime() {
    core::ExecutionContext context(core::BackendConfig{core::BackendType::Cpu, 0, 1});
    auto model = std::make_shared<asr::NemotronASRAssets>();
    auto & config = model->config;
    config.encoder.layers = 1;
    config.encoder.intermediate_size = 16;
    config.num_prompts = 2;
    config.prompt_intermediate_size = 4;
    config.decoder_hidden_size = 2;
    auto weights = std::make_shared<asr::NemotronWeights>();
    weights->store = std::make_shared<core::BackendWeightStore>(
        context.backend(), core::BackendType::Cpu, "prime", 1024 * 1024);
    auto tensor = [&](std::initializer_list<int64_t> dims, size_t index = 0, float value = 0.f) {
        auto shape = core::TensorShape::from_dims(dims);
        std::vector<float> data(static_cast<size_t>(shape.num_elements()));
        data.at(index) = value;
        return weights->store->make_f32(shape, std::move(data));
    };
    auto & encoder = weights->encoder;
    auto & sub = encoder.subsampling;
    sub.conv_in = {tensor({256, 1, 3, 3}, 8, 1), tensor({256}, 0, 16)};
    sub.layers.resize(2);
    for (auto & layer : sub.layers) {
        layer.depthwise = {tensor({256, 1, 3, 3}, 8, 1), tensor({256})};
        layer.pointwise = {tensor({256, 256, 1, 1}, 0, 1), tensor({256})};
    }
    sub.linear = {tensor({1024, 4352}, 1, 1), tensor({1024}, 1, 1)};
    encoder.layers.resize(1);
    auto & layer = encoder.layers.front();
    modules::NormWeights norm{
        weights->store->make_f32(core::TensorShape::from_dims({1024}), std::vector<float>(1024, 1.f)),
        tensor({1024})};
    layer.norm_feed_forward1 = layer.norm_feed_forward2 = layer.norm_out = norm;
    layer.norm_self_att = layer.norm_conv = layer.conv_norm = norm;
    layer.ff1_linear1.weight = layer.ff2_linear1.weight = tensor({16, 1024});
    layer.ff1_linear2.weight = layer.ff2_linear2.weight = tensor({1024, 16});
    auto & att = layer.self_attn.attention;
    att.q_weight = att.k_weight = att.v_weight = att.out_weight = tensor({1024, 1024});
    layer.self_attn.pos_weight = att.q_weight;
    layer.self_attn.pos_bias_u = layer.self_attn.pos_bias_v = tensor({8, 128});
    layer.conv_pointwise1.weight = tensor({2048, 1024}, 1, 1);
    layer.conv_depthwise.weight = tensor({1024, 1, 9}, 7, 1);
    layer.conv_pointwise2.weight = tensor({1024, 1024}, 4 * 1024, 1.f / 32);
    encoder.prompt_linear1 = {tensor({4, 1026}, 4, 1), tensor({4}, 0, 40)};
    encoder.prompt_linear2 = {tensor({1024, 4}, 0, 1), tensor({1024})};
    encoder.encoder_projector = {tensor({2, 1024}, 0, 1), tensor({2})};
    weights->store->upload();

    struct Hearing final : Tiny {
        amph::detail::PerceptionStream & encoder;
        Hearing(Trace & trace, amph::detail::PerceptionStream & source) : Tiny(trace), encoder(source) {}
        void reset() override { Tiny::reset(); encoder.reset(); }
        std::vector<amph::PerceptionFrame> push(const runtime::AudioChunk & chunk) override {
            return encoder.push(chunk);
        }
        std::vector<amph::PerceptionFrame> finish() override { return encoder.finish(); }
        amph::FusionResult step(const amph::PerceptionFrame & input, int32_t previous) override {
            return Tiny::step({input.start_sample, input.valid_samples, {input.hidden.at(4), 0}}, previous);
        }
    };

    Trace t;
    amph::detail::PerceptionStream stream(model, weights, context);
    auto s = amph::detail::bind_session(test_bundle(), [&] { return std::make_unique<Hearing>(t, stream); });
    asr::NemotronFastConformerEncoderRuntime offline(model, weights, context, 128 * 1024 * 1024);
    asr::NemotronFrontend frontend(model);
    for (float impulse : {1.f, 0.f, 1.f}) {
        auto input = blocks(0, {impulse, 0, 0});
        std::vector<float> full(77 * hop);
        full.insert(full.end(), input.samples.begin(), input.samples.end());
        auto features = frontend.extract_waveform(full, true);
        require(features.frames >= 79 * 8 + 1, "short offline feature matrix");
        features.frames = features.valid_frames = 79 * 8 + 1;
        features.values.resize(static_cast<size_t>(features.frames * features.feature_dim));
        auto reference = offline.encode(features, 0, 1);
        require(reference.valid_frames == 80 && reference.values.at(152) > reference.values.at(0) + 1,
                "offline convolution did not distinguish cold and primed state");
        s->start_stream({});
        for (size_t i = 0; i < input.samples.size(); i += 317) {
            auto end = std::min(i + 317, input.samples.size());
            s->process_audio_chunk({16000, 1, static_cast<int64_t>(i),
                std::vector<float>(input.samples.begin() + i, input.samples.begin() + end)});
        }
        s->finish_stream();
        require(t.states.size() == 4, "prime exposed private frames");
        for (size_t i = 0; i < t.states.size(); ++i)
            require(std::abs(t.states[i] + 40 - reference.values.at(2 * (76 + i))) < .005f,
                    "offline and primed encoder differ after start or source change");
    }
}

void profile() {
    auto loader = amph::make_amphionlive_loader();
    auto contract = runtime::require_model_contract(amph::ModelEntry::family);
    auto tasks = loader->advertised_capabilities().supported_tasks;
    require(tasks.size() == 1 && tasks[0].task == runtime::VoiceTaskKind::SpeechToSpeech &&
            tasks[0].modes == std::vector<runtime::RunMode>{runtime::RunMode::Streaming} &&
            contract->load_option_keys.empty() && contract->session_option_keys.empty() &&
            contract->request_option_keys.empty(), "incorrect model contract");
    runtime::ModelLoadRequest request;
    request.model_path = "amphionlive.bundle.json";
    require(!loader->can_load(request), "trusted descriptor inferred from filename");
    rejects<runtime::InvalidRequestError>([&] { loader->load(request); }, "unbound descriptor loaded");
    rejects<runtime::InvalidRequestError>([&] {
        amph::detail::validate_profile({tasks.front().task, tasks.front().modes.front()}, {});
    }, "CPU session accepted");
    Trace t;
    auto s = session(t);
    runtime::TaskRequest invalid;
    require(s->duplex_profile() == chat::DuplexProfile::Unsupported &&
            s->streaming_policy().preferred_audio_chunk_samples == hop,
            "native session advertised incompatible 24 kHz transport");
    invalid.option_arrays["voice_ref"] = {"x"};
    rejects<runtime::InvalidRequestError>([&] { s->start_stream(invalid); }, "request options accepted");
    require(t.live == 0, "allocated before validation");
    s->start_stream({});
    rejects<runtime::InvalidRequestError>([&] { s->process_audio_chunk({24000, 1, 0, {0}}); },
                                          "transport rate silently accepted");
    rejects<runtime::InvalidRequestError>([&] { s->process_audio_chunk({16000, 2, 0, {0, 0}}); },
                                          "stereo silently mixed");
    s->reset();
    require(!t.live, "reset leaked execution");
}

void clocks() {
    Trace t;
    auto s = session(t);
    auto input = blocks(0, {0, 0, .25f, .75f, .25f});
    input.samples.push_back(0);
    for (size_t stride : {input.samples.size(), size_t(1280), size_t(251)}) {
        s->start_stream({});
        require(t.states.empty(), "opening counted as input");
        rejects<runtime::InvalidRequestError>([&] { s->process_audio_chunk(blocks(1, {0})); }, "reordered PCM accepted");
        for (size_t i = 0; i < input.samples.size(); i += stride) {
            const auto end = std::min(input.samples.size(), i + stride);
            auto event = s->process_audio_chunk({16000, 1, static_cast<int64_t>(i),
                std::vector<float>(input.samples.begin() + i, input.samples.begin() + end)});
            if (end <= 2 * hop)
                require(!event.is_final && !event.audio_output && !event.partial_text, "silence treated as EOF or speech");
        }
        auto result = s->finish_stream();
        require(t.states == std::vector<float>{78, 79, 80, 81.25f, 83, 84.25f, 85.25f},
                "offline recurrence versus private prime, lag and incremental state");
        require(result.text_output && result.text_output->text == "aba", "late input not heard");
        require(result.audio_output && result.audio_output->sample_rate == 48000 &&
                result.audio_output->samples == std::vector<float>{.25f, .25f, 1.f, 1.f, .125f},
                "speech delay, patch chronology or drain");
        require(t.pulls == std::vector<int64_t>{5, 7, 7} && !t.live, "80/160 ms cadence or lifetime");
        rejects<runtime::InvalidRequestError>([&] { s->finish_stream(); }, "double EOF");
    }
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.75f}));
    s->reset();
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {0}));
    require(t.states == std::vector<float>{78, 79}, "reset leaked previous source");
    auto quiet = s->finish_stream();
    require(quiet.audio_output && quiet.audio_output->samples.empty() && t.ends == 4, "silence drain");
}

void empty_chunk_cancel() {
    Trace t;
    auto s = session(t);
    auto flag = std::make_shared<std::atomic<bool>>(false);
    runtime::TaskRequest request;
    request.cancel_flag = flag;
    s->start_stream(request);
    s->process_audio_chunk(blocks(0, {.25f}));
    const runtime::AudioChunk empty{16000, 1, hop, {}};
    auto event = s->process_audio_chunk(empty);
    require(!event.is_final && !event.audio_output && !event.partial_text && event.output_artifacts.empty() &&
            t.states == std::vector<float>{78, 79.25f} && t.pulls.empty() && !t.ends && t.live == 1,
            "empty chunk advanced time, published output or closed input");
    flag->store(true);
    rejects<runtime::TaskCancelled>([&] { s->process_audio_chunk(empty); }, "empty chunk ignored cancellation");
    require(!s->conversation().duplex_active() && !t.live && !t.ends && t.pulls.empty(),
            "empty cancellation drained or retained execution");
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.75f}));
    auto result = s->finish_stream();
    require(t.states == std::vector<float>{78, 79.75f} && t.ends == 1 && !t.live &&
            result.text_output && result.text_output->text == "b",
            "restart after empty cancellation did not start at zero");
}

void playback() {
    Trace t;
    auto s = session(t);
    s->start_stream({});
    auto event = s->process_audio_chunk(blocks(0, {.25f, .75f, .25f}));
    require(event.audio_output && event.audio_output->samples.size() == 2, "no prefix to play");
    auto key = s->current_turn();
    using Status = amph::ControlStatus;
    require(s->played_frames({key, 1}, 3) == Status::InvalidCursor &&
            s->played_frames({key, 1}, 1) == Status::Accepted &&
            s->interrupt_output({key, 2}, 1) == Status::Accepted, "playback cursor");
    auto muted = s->process_audio_chunk(blocks(3, {.75f, .75f}));
    require(!muted.audio_output && !muted.partial_text && t.states.size() == 6 && t.cancels == 1,
            "barge-in stopped hearing or leaked tail");
    require(s->resume_output({key, 3}) == Status::Accepted &&
            s->played_frames({key, 4}, 1) == Status::Stale, "stale command after resume");
    s->process_audio_chunk(blocks(5, {.75f, .25f}));
    auto yielded = s->process_audio_chunk(blocks(7, {-.5f, 0}));
    require(yielded.output_artifacts.size() == 1 && yielded.output_artifacts[0].id == "studio.duplex.v1.yield" &&
            t.consumed == 2 && t.states.size() == 10, "yield did not cancel speech");
    auto result = s->finish_stream();
    require(result.audio_output && result.audio_output->samples == std::vector<float>{.25f},
            "played prefix not retained exactly");

    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.25f, .75f, .25f}));
    require(s->played_frames({s->current_turn(), 1}, 1) == Status::Accepted, "EOF prefix rejected");
    s->process_audio_chunk(blocks(3, {-.5f}));
    auto tail = s->finish_stream();
    require(tail.audio_output && tail.audio_output->samples == std::vector<float>{.25f},
            "yield on last buffered frame did not trim to played prefix");
}

void delayed_playback() {
    using Status = amph::ControlStatus;
    for (int played : {0, 1, 3}) {
        Trace t;
        t.consecutive = true;
        auto s = session(t);
        s->start_stream({});
        auto first = s->process_audio_chunk(blocks(0, {.25f, 0, 0, .75f, 0}));
        require(first.audio_output && first.audio_output->samples == std::vector<float>{.25f, .25f, .125f} &&
                t.previous == std::vector<int32_t>{Tokens::pad, Tokens::pad, 1, Tokens::im_end, Tokens::im_start, 2},
                "draining speech lost thinker history or mixed replies");
        auto key = s->current_turn();
        require(key.reply_id == "r1", "synthesis completion retired unplayed reply");
        if (played) {
            require(s->played_frames({key, 1}, played) == Status::Accepted, "late playback feedback rejected");
            if (played == 1) {
                require(s->interrupt_output({key, 2}, 1) == Status::Accepted, "late interruption rejected");
                auto cut = s->finish_stream();
                require(cut.audio_output && cut.audio_output->samples == std::vector<float>{.25f},
                        "late interruption retained unplayed speech");
                continue;
            }
            auto next = s->process_audio_chunk(blocks(5, {0, 0}));
            require(next.partial_text && next.partial_text->text == "b" && s->current_turn().reply_id == "r2",
                    "ack did not release pending reply");
        } else {
            runtime::IStreamingVoiceTaskSession & plain = *s;
            auto next = plain.process_audio_chunk(blocks(5, {0, 0}));
            require(next.partial_text && next.partial_text->text == "b" && next.audio_output &&
                    next.audio_output->samples == std::vector<float>{.75f, .75f} && !next.is_final,
                    "plain streaming blocked the second reply until EOF");
        }
        auto result = s->finish_stream();
        require(result.text_output && result.text_output->text == "ab" && result.audio_output &&
                result.audio_output->samples == std::vector<float>{.25f, .25f, .125f, .75f, .75f, .125f},
                "queued reply lost at playback boundary or EOF");
    }
}

void queued_playback() {
    using Status = amph::ControlStatus;
    for (bool acknowledge : {false, true}) {
        Trace t;
        t.consecutive = true;
        auto s = session(t);
        s->start_stream({});
        auto both = s->process_audio_chunk(blocks(0, {.25f, 0, 0, .75f, 0, 0, 0}));
        require(both.audio_output && both.audio_output->samples ==
                std::vector<float>{.25f, .25f, .125f, .75f, .75f}, "second reply blocked without feedback");
        auto first = s->current_turn();
        require(first.reply_id == "r1", "first reply retired before first feedback");
        require(s->played_frames({first, 1}, 4) == Status::InvalidCursor, "cursor crossed reply boundary");
        if (acknowledge) {
            require(s->played_frames({first, 1}, 3) == Status::Accepted, "queued acknowledgement rejected");
            auto second = s->current_turn();
            require(second.reply_id == "r2" && s->interrupt_output({first, 2}, 1) == Status::Stale &&
                    s->interrupt_output({second, 2}, 1) == Status::Accepted, "queued control sequence mismatch");
        } else {
            require(s->interrupt_output({first, 1}, 1) == Status::Accepted &&
                    s->resume_output({first, 2}) == Status::Accepted, "late first cut or resume rejected");
            require(s->current_turn().reply_id == "r3", "resume reused cancelled reply");
            require(s->interrupt_output({s->current_turn(), 3}, 0) == Status::Accepted, "resumed cut rejected");
        }
        auto result = s->finish_stream();
        const auto expected = acknowledge ? std::vector<float>{.25f, .25f, .125f, .75f} : std::vector<float>{.25f};
        require(result.audio_output && result.audio_output->samples == expected, "queued cut kept unplayed audio");
    }
}

void terminal_yield() {
    for (bool restart : {false, true}) {
        Trace t;
        auto s = session(t);
        std::vector<float> sink;
        s->set_stream_event_sink([&](const runtime::StreamEvent & e) {
            if (e.audio_output) sink.insert(sink.end(), e.audio_output->samples.begin(), e.audio_output->samples.end());
        });
        s->start_stream({});
        s->process_audio_chunk(blocks(0, {.25f, .25f, .25f}));
        require(s->played_frames({s->current_turn(), 1}, 1) == amph::ControlStatus::Accepted,
                "terminal yield prefix rejected");
        auto tail = blocks(3, {-.5f});
        if (restart) tail.samples.push_back(.75f);
        else tail.samples.resize(1);
        s->process_audio_chunk(tail);
        auto result = s->finish_stream();
        const auto suffix = restart ? std::vector<float>{.75f, .75f, .125f} : std::vector<float>{};
        std::vector<float> expected{.25f};
        expected.insert(expected.end(), suffix.begin(), suffix.end());
        require(result.audio_output && result.audio_output->samples == expected && sink == suffix &&
                t.consumed == (restart ? 1 : 0), "terminal yield cut crossed into next reply or marked final frame");
    }

    Trace t;
    auto s = session(t);
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.25f, .25f, .25f}));
    require(s->played_frames({s->current_turn(), 1}, 1) == amph::ControlStatus::Accepted,
            "context boundary prefix rejected");
    auto pair = blocks(3, {.25f, .25f});
    for (int64_t i = 3; i < 4093; i += 2) {
        pair.start_sample = i * hop;
        s->process_audio_chunk(pair);
    }
    auto last = s->process_audio_chunk(blocks(4093, {.25f, -.5f}));
    auto result = s->finish_stream();
    require(t.states.size() == 4096 && !t.consumed && last.output_artifacts.size() == 1 &&
            result.audio_output && result.audio_output->samples == std::vector<float>{.25f},
            "yield on last context position lost prefix or marked exhausted fusion");
}

void tool_wait_yield() {
    Trace t;
    t.tool = t.speech_before_tool = true;
    auto s = session(t);
    s->start_stream({});
    s->grant_tools({{"ping", {}}});
    auto call = s->process_audio_chunk(blocks(0, {.25f, 0, 0, 0, 0}));
    require(call.audio_output && call.audio_output->samples == std::vector<float>{.25f, .25f, .125f} &&
            call.output_artifacts.size() == 1 && call.output_artifacts.front().meta.at("name") == "ping",
            "missing speech tail before tool hold");
    const auto id = call.output_artifacts.front().meta.at("call_id");
    require(s->played_frames({s->current_turn(), 1}, 1) == amph::ControlStatus::Accepted,
            "tool wait refused played prefix");
    auto cut = s->process_audio_chunk(blocks(5, {-.5f, 0}));
    require(cut.output_artifacts.size() == 1 && cut.output_artifacts.front().id == "studio.duplex.v1.yield" &&
            t.consumed == 1 && t.states.size() == 8, "tool hold suppressed yield or stopped listening");
    rejects<runtime::InvalidRequestError>([&] { s->accept_tool_result({id, "ok"}); },
                                          "cancelled call accepted a late result");
    auto result = s->finish_stream();
    require(result.audio_output && result.audio_output->samples == std::vector<float>{.25f},
            "tool hold retained unplayed tail");
}

void tool_playback_boundaries() {
    for (bool speech : {false, true}) {
        Trace t;
        t.tool = true;
        t.speech_before_tool = speech;
        auto s = session(t);
        s->start_stream({});
        s->grant_tools({{"ping", {}}});
        auto call = s->process_audio_chunk(blocks(0, {.25f, 0, 0, 0, 0}));
        const auto id = call.output_artifacts.at(0).meta.at("call_id");
        if (speech)
            require(s->played_frames({s->current_turn(), 1}, 3) == amph::ControlStatus::Accepted,
                    "full tool prefix rejected");
        auto yielded = s->process_audio_chunk(blocks(5, {-.5f, 0}));
        require(yielded.output_artifacts.size() == 1 &&
                yielded.output_artifacts.front().id == "studio.duplex.v1.yield", "silent tool hold suppressed yield");
        rejects<runtime::InvalidRequestError>([&] { s->accept_tool_result({id, "ok"}); },
                                              "yielded tool resumed with late result");
        s->finish_stream();
    }
    for (bool interrupt : {false, true}) {
        Trace t;
        t.tool = t.speech_before_tool = true;
        auto s = session(t);
        s->start_stream({});
        s->grant_tools({{"ping", {}}});
        auto call = s->process_audio_chunk(blocks(0, {.25f, 0, 0, 0, 0}));
        auto key = s->current_turn();
        s->accept_tool_result({call.output_artifacts.at(0).meta.at("call_id"), "ok"});
        s->process_audio_chunk(blocks(5, {0, 0}));
        require(s->current_turn().reply_id == key.reply_id &&
                s->played_frames({key, 2}, 1) == amph::ControlStatus::Accepted,
                "tool result retired unplayed prefix during injection");
        if (interrupt) {
            require(s->interrupt_output({key, 3}, 1) == amph::ControlStatus::Accepted,
                    "manual interruption during feedback rejected");
        } else {
            auto yielded = s->process_audio_chunk(blocks(7, {-.5f, 0}));
            require(yielded.output_artifacts.at(0).id == "studio.duplex.v1.yield",
                    "yield during feedback suppressed");
        }
        auto result = s->finish_stream();
        require(result.audio_output && result.audio_output->samples == std::vector<float>{.25f},
                "fast tool result made speech irrevocable");
    }
}

void terminal_artifacts() {
    for (bool tool : {false, true}) {
        for (bool with_sink : {false, true}) {
            Trace t;
            t.tool = tool;
            auto s = session(t);
            std::vector<runtime::VoiceArtifact> events;
            if (with_sink) s->set_stream_event_sink([&](const runtime::StreamEvent & event) {
                events.insert(events.end(), event.output_artifacts.begin(), event.output_artifacts.end());
            });
            s->start_stream({});
            s->grant_tools({{"ping", {}}});
            auto input = tool ? blocks(0, {0, 0, 0}) : blocks(0, {.25f, 0, -.5f});
            input.samples.resize(2 * hop + 1);
            auto delta = s->process_audio_chunk(input);
            require(delta.output_artifacts.empty() && events.empty(), "terminal control published too early");
            auto result = s->finish_stream();
            const auto & artifacts = with_sink ? events : result.output_artifacts;
            require(artifacts.size() == 1 && (!with_sink || result.output_artifacts.empty()) &&
                    artifacts.front().id == (tool ? "studio.duplex.v1.tool_call" : "studio.duplex.v1.yield"),
                    "terminal control missing or duplicated");
            if (tool) require(artifacts.front().meta.at("name") == "ping", "terminal tool payload lost");
        }
    }
}

void tools_and_rollback() {
    Trace t;
    auto s = session(t);
    t.oom = true;
    rejects<std::bad_alloc>([&] { s->start_stream({}); }, "prime OOM swallowed");
    require(!t.live && !s->conversation().duplex_active(), "partial load leaked");
    t.oom = false;
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.25f, .25f, .25f}));
    t.oom = true;
    rejects<std::bad_alloc>([&] { s->process_audio_chunk(blocks(3, {.75f, .75f})); }, "speech OOM swallowed");
    require(!t.live && !s->conversation().duplex_active(), "speech OOM retained stale audio or stages");
    t.oom = false;
    t.tool = true;
    for (bool cancel : {true, false}) {
        auto flag = std::make_shared<std::atomic<bool>>(false);
        runtime::TaskRequest request;
        request.cancel_flag = flag;
        s->start_stream(request);
        s->grant_tools({{"ping", {}}});
        auto call = s->process_audio_chunk(blocks(0, {0, 0, 0}));
        require(call.output_artifacts.size() == 1 && call.output_artifacts.front().meta.at("name") == "ping",
                "missing granted tool envelope");
        s->process_audio_chunk(blocks(3, {.25f, .25f}));
        require(t.states.size() == 6 && t.pulls.empty(), "waiting stopped input or generated speech");
        if (cancel) {
            flag->store(true);
            rejects<runtime::TaskCancelled>([&] { s->finish_stream(); }, "cancel blocked on result");
        } else {
            rejects<runtime::InvalidRequestError>([&] { s->accept_tool_result({"bad", "ok"}); }, "uncorrelated result");
            s->accept_tool_result({call.output_artifacts.front().meta.at("call_id"), "ok"});
            s->process_audio_chunk(blocks(5, {0, 0, 0, 0}));
            require(t.previous.at(6) == Tokens::im_start && t.previous.at(7) == Tokens::tool_response &&
                    t.previous.at(8) == 11 && t.previous.at(9) == Tokens::tool_response_end,
                    "tool result not fed into fusion");
            auto resumed = s->process_audio_chunk(blocks(9, {0, 0}));
            require(t.previous.at(10) == Tokens::im_start && t.previous.at(11) == 2 &&
                    resumed.partial_text && resumed.partial_text->text == "b",
                    "prediction at tool response terminator was lost");
            auto result = s->finish_stream();
            require(result.audio_output && result.audio_output->samples == std::vector<float>{.75f, .75f, .125f},
                    "tool continuation not synthesized");
        }
        require(!t.live, "stages survived request");
    }
}

}  // namespace

int main() {
    try {
        profile();
        std::cout << "passed: profile\n";
        encoder_prime();
        std::cout << "passed: encoder_prime\n";
        clocks();
        std::cout << "passed: clocks\n";
        empty_chunk_cancel();
        std::cout << "passed: empty_chunk_cancel\n";
        playback();
        std::cout << "passed: playback\n";
        delayed_playback();
        std::cout << "passed: delayed_playback\n";
        queued_playback();
        std::cout << "passed: queued_playback\n";
        terminal_yield();
        std::cout << "passed: terminal_yield\n";
        tool_wait_yield();
        std::cout << "passed: tool_wait_yield\n";
        tool_playback_boundaries();
        std::cout << "passed: tool_playback_boundaries\n";
        terminal_artifacts();
        std::cout << "passed: terminal_artifacts\n";
        tools_and_rollback();
        std::cout << "passed: tools_and_rollback\n";
    } catch (const std::exception & e) {
        std::cerr << "amphion_session_test: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
