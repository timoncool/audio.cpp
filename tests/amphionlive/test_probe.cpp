#include "probe_contract.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>

namespace probe {
using namespace engine;
using Tokens = amph::FusionTokens;

class Comparison {
    Reference & ref;
    Report & report;
    bool synthetic;
    int64_t epoch = 0, received = 0, cursor = 0, patches = 0;
    uint64_t reply = 0;
    bool ended = false, flushed = false;

    // Ordered rows: kind, microphone end (16 kHz), last fusion frame, then
    // kind-specific integers and, for text, the digest of the exact UTF-8 bytes.
    void event(const std::string & kind, std::initializer_list<int64_t> fields,
               std::optional<std::string_view> text = std::nullopt) {
        const auto & events = ref.manifest.require("events").as_array();
        const auto index = static_cast<size_t>(report.events);
        const auto scenario = "timeline " + kind + " at " + std::to_string(index);
        check(index < events.size(), scenario);
        const auto & row = events[index].as_array();
        check(row.size() == 3 + fields.size() + text.has_value() && row[0].as_string() == kind &&
              row[1].as_number() == received && row[2].as_number() == report.frames - 1, scenario);
        size_t i = 3;
        for (auto value : fields) check(row[i++].as_number() == value, scenario);
        if (text) check(row.back().as_string() == digest(*text), scenario);
        ++report.events;
    }

    void execution(const Execution & view, bool step) {
        if (synthetic) {
            check(view.backend.type == core::BackendType::Cpu && !view.projections.kernel, "self-test backend");
            return;
        }
        check(view.backend.type == core::BackendType::Cuda && view.backend.device == 0, "wrong backend");
        report.cuda = true;
        const auto & p = view.projections;
        check(p.matrices && p.code_bytes && p.weight_buffer_bytes >= p.code_bytes, "missing FP8 upload");
        if (step) {
            check(p.kernel && (p.kernel == amph::Fp8Kernel::WeightOnlyF32 ||
                               p.kernel == amph::Fp8Kernel::DynamicE4M3Mma) &&
                  p.launches > report.load.launches && p.matrices == report.load.matrices &&
                  p.code_bytes == report.load.code_bytes && p.weight_buffer_bytes == report.load.weight_buffer_bytes &&
                  (!report.load.kernel || p.kernel == report.load.kernel), "inconsistent FP8 execution");
        }
        report.load = p;
    }

    void frame(const amph::FrameObservation & view) {
        execution(view.execution, true);
        const auto i = report.frames;
        const auto & p = view.perception;
        const auto & f = view.fusion;
        const auto remaining = hop + static_cast<int64_t>(ref.input.size()) - i * hop;
        check(epoch && i < ref.frames && p.start_sample == i * hop && p.valid_samples == std::min(hop, remaining) &&
              f.frame == i && f.user_frame == i - Execution::lag_frames, "frame clock");
        check(p.hidden.size() == amph::PerceptionFrame::width && f.window.size() == amph::PerceptionFrame::width &&
              f.logits.size() == vocabulary && view.input_token >= 0 && view.input_token < vocabulary &&
              f.yield_probability >= 0 && f.yield_probability <= 1, "frame shape or range");
        ref.compare("hidden", p.hidden.data(), p.hidden.size());
        ref.compare("window", f.window.data(), f.window.size());
        ref.compare("logits", f.logits.data(), f.logits.size());
        ref.compare("control", f.control.data(), f.control.size());
        const float scores[]{f.yield_logit, f.yield_probability};
        ref.compare("yield", scores, 2);
        ++report.frames;
        event("frame", {p.start_sample, p.valid_samples, f.user_frame, view.input_token,
                        view.consumed, f.closed, std::max_element(f.logits.begin(), f.logits.end()) - f.logits.begin()});
    }

    void turn(const amph::TurnKey & key) const {
        check(reply && key.epoch == epoch && key.reply_id == "r" + std::to_string(reply) && !flushed,
              "reply identity or late output");
    }

    void audio(const amph::AudioObservation & view) {
        turn(view.turn);
        const auto & a = view.audio;
        const auto n = static_cast<int64_t>(a.samples.size());
        check(view.frame == report.frames - 1 && view.start_sample == cursor &&
              a.sample_rate == Profile::output_rate && a.channels == 1, "audio clock");
        if (view.finished) {
            check(ended && n == (cursor ? lookahead : 0), "AudioVAE tail");
            flushed = true;
            if (n) ++report.tails;
        } else if (n) {
            check(n == (cursor ? patch : patch - lookahead), "AudioVAE patch");
            ++patches;
        }
        event("audio", {static_cast<int64_t>(reply), cursor, n, view.finished});
        if (n) {
            ref.compare("pcm", a.samples.data(), n);
            published.insert(published.end(), a.samples.begin(), a.samples.end());
        }
        cursor += n;
    }

    void artifacts(const std::vector<runtime::VoiceArtifact> & items) {
        for (const auto & item : items) {
            check(item.kind == runtime::ArtifactKind::Custom && item.id == "studio.duplex.v1.yield" &&
                  item.payload.empty() && item.meta.at("complete") == "false", "unexpected control");
            event("yield", {});
        }
    }

public:
    Comparison(Reference & reference, bool fixture)
        : ref(reference), report(reference.report), synthetic(fixture) {}

    amph::SessionObserver observer() {
        amph::SessionObserver observer;
        observer.started = [this](int64_t id, const Execution & e) {
            execution(e, false);
            check(!epoch && id > 0, "stream epoch");
            epoch = id;
            event("start", {});
        };
        observer.frame = [this](const auto & view) { frame(view); };
        observer.begin_reply = [this](const amph::TurnKey & key, uint64_t seed) {
            check(seed > reply && seed <= Execution::capacity, "reply order");
            if (!reply) {
                report.seed = seed;
                check(seed == ref.seed, "initial seed");
            }
            reply = seed;
            cursor = 0;
            ended = flushed = false;
            turn(key);
            event("begin", {static_cast<int64_t>(seed)});
        };
        observer.speech_text = [this](const amph::TurnKey & key, std::string_view delta, bool end) {
            turn(key);
            check(!ended && (end || !delta.empty()), "Talker text boundary");
            event("text", {static_cast<int64_t>(reply), end}, delta);
            ended = end;
        };
        observer.audio = [this](const auto & view) { audio(view); };
        return observer;
    }

    void run(amph::Session & session) {
        check(session.streaming_policy().preferred_audio_chunk_samples == hop, "stream hop");
        auto cancelled = std::make_shared<std::atomic<bool>>(false);
        runtime::TaskRequest request;
        request.cancel_flag = cancelled;
        amph::SessionObserver cancellation;
        int64_t next = 0;
        cancellation.frame = [&](const amph::FrameObservation & view) {
            check(!cancelled->load() && view.fusion.frame == next++, "cancel frame order");
            if (view.fusion.frame == ref.cancel_frame) cancelled->store(true);
        };
        cancellation.audio = [&](const auto &) { check(!cancelled->load(), "audio after cancellation"); };
        session.set_observer(std::move(cancellation));
        const auto samples = static_cast<int64_t>(ref.input.size());
        auto chunk = [&](int64_t offset) {
            auto end = std::min(samples, offset + hop);
            return runtime::AudioChunk{Profile::input_rate, 1, offset,
                std::vector<float>(ref.input.begin() + offset, ref.input.begin() + end)};
        };
        session.start_stream(request);
        try {
            for (int64_t i = 0; i < samples; i += hop) {
                session.process_audio_chunk(chunk(i));
                check(!cancelled->load(), "cancelled chunk published");
            }
            session.finish_stream();
            throw Failure("missing cancellation");
        } catch (const runtime::TaskCancelled &) {
            check(cancelled->load() && next == ref.cancel_frame + 1 && !session.conversation().duplex_active(),
                  "cancellation boundary");
            ++report.cancelled;
        }

        session.set_observer(observer());
        session.start_stream({});
        for (int64_t i = 0; i < samples; i += hop) {
            received = std::min(samples, i + hop);
            const auto delta = session.process_audio_chunk(chunk(i));
            const auto n = delta.audio_output ? static_cast<int64_t>(delta.audio_output->samples.size()) : 0;
            event("delta", {n, delta.is_final, delta.partial_text.has_value()},
                  delta.partial_text ? std::string_view(delta.partial_text->text) : std::string_view{});
            if (delta.audio_output) {
                check(delta.audio_output->sample_rate == Profile::output_rate && delta.audio_output->channels == 1 &&
                      n > 0 && n <= static_cast<int64_t>(published.size()) &&
                      std::equal(delta.audio_output->samples.begin(), delta.audio_output->samples.end(),
                                 published.end() - n), "published PCM");
            }
            published.clear();
            artifacts(delta.output_artifacts);
        }
        const auto result = session.finish_stream();
        session.set_observer({});
        check(!session.conversation().duplex_active() && result.audio_output &&
              result.audio_output->sample_rate == Profile::output_rate && result.audio_output->channels == 1 &&
              !result.audio_output->samples.empty(), "missing retained audio");
        const auto & pcm = result.audio_output->samples;
        event("finish", {static_cast<int64_t>(pcm.size()), result.text_output.has_value()},
              result.text_output ? std::string_view(result.text_output->text) : std::string_view{});
        artifacts(result.output_artifacts);
        ref.compare("retained", pcm.data(), pcm.size());
        check(report.frames == ref.frames && report.seed && report.tails && report.cancelled == 1 &&
              report.events == static_cast<int64_t>(ref.manifest.require("events").as_array().size()),
              "incomplete timeline");
        check(patches == ref.latent_count(), "latent patch count");
        ref.complete();
    }

private:
    std::vector<float> published;
};

void full(const fs::path & bundle, const fs::path & reference, Report & report) {
    check(fs::is_directory(bundle), "missing bundle root");
    const auto root = fs::canonical(bundle);
    check(fs::is_regular_file(root / "amphionlive.bundle.json"), "missing installed descriptor or weights");
    check(fs::is_directory(reference) && !fs::equivalent(root, reference), "missing or identical reference root");
    runtime::ModelLoadRequest request;
    request.model_path = member(root, "amphionlive.bundle.json");
    request.family_hint = amph::ModelEntry::family;
    const auto descriptor = document(request.model_path);
    report.descriptor = digest(descriptor);
    report.phase = "invalid reference metadata or safetensors";
    Reference ref(fs::canonical(reference), report.descriptor, false, report);
    report.phase = "invalid descriptor or installation pins";
    const auto package = json::parse(descriptor);
    for (const auto * role : {"perception", "thinker", "talker"}) {
        const auto revision = json::require_string(package.require("revisions"), role);
        check(hex_id(revision, 40), "invalid package revision");
        report.revisions.emplace(role, revision);
    }
    auto loader = amph::make_amphionlive_loader();
    check(loader->can_load(request), "unbound installation");
    check(loader->model_resources(request.model_path, {}).resident_bytes > 0, "missing installed weights");
    const auto model = loader->load(request);
    check(model && model->metadata().family == amph::ModelEntry::family, "loader family");
    runtime::SessionOptions options;
    options.backend.type = core::BackendType::Cuda;
    options.backend.device = 0;
    report.phase = "weight validation or CUDA admission failed";
    const auto task = model->create_task_session({runtime::VoiceTaskKind::SpeechToSpeech, runtime::RunMode::Streaming},
                                                 options);
    auto * session = dynamic_cast<amph::Session *>(task.get());
    check(session && session->family() == amph::ModelEntry::family, "missing native session");
    check(digest(document(request.model_path)) == report.descriptor, "descriptor changed before lease");
    report.phase = "session execution or timeline decoding failed";
    Comparison comparison(ref, false);
    comparison.run(*session);
}

void write_report(const fs::path & path, const std::string & content) {
    check(!path.filename().empty() && path.relative_path().string().find(':') == std::string::npos,
          "invalid report name");
#ifdef _WIN32
    auto * file = _wfopen(path.c_str(), L"wbx");
#else
    auto * file = std::fopen(path.c_str(), "wbx");
#endif
    check(file != nullptr, "report must be a new file");
    const auto count = std::fwrite(content.data(), 1, content.size(), file);
    const auto closed = std::fclose(file);
    check(count == content.size() && !closed, "report write");
}

template<class Action>
void rejects(const std::string & expected, Action action) {
    try {
        action();
    } catch (const std::runtime_error & error) {
        check(error.what() == expected, "unexpected rejection: expected " + expected + ", got " + error.what());
        return;
    }
    throw Failure("accepted invalid case: " + expected);
}

// A finite CPU fixture for the real LiveSession. The oracle below is written
// independently, never by recording this session's observer.
class FixtureStages final : public amph::detail::Stages {
    Reference * intermediate;
    int64_t start = 0, index = 0;
    std::vector<float> buffered;
    int pulls = 0;
    bool ended = false;

    amph::PerceptionFrame take() {
        const auto count = std::min<int64_t>(hop, buffered.size());
        std::vector<float> hidden(amph::PerceptionFrame::width, buffered.front());
        buffered.erase(buffered.begin(), buffered.begin() + count);
        start += count;
        return {start - count, count, std::move(hidden)};
    }

public:
    explicit FixtureStages(Reference * channels) : intermediate(channels) {}
    Execution execution() const override { return {core::BackendConfig{core::BackendType::Cpu, 0, 1}, {}}; }
    void reset() override {
        start = index = pulls = 0;
        ended = false;
        buffered.clear();
    }
    std::vector<amph::PerceptionFrame> push(const runtime::AudioChunk & chunk) override {
        check(chunk.start_sample == start + static_cast<int64_t>(buffered.size()), "fixture encoder clock");
        buffered.insert(buffered.end(), chunk.samples.begin(), chunk.samples.end());
        if (buffered.size() < 2 * hop) return {};
        return {take(), take()};
    }
    std::vector<amph::PerceptionFrame> finish() override {
        check(buffered.size() == 1, "fixture partial frame");
        return {take()};
    }
    amph::FusionResult step(const amph::PerceptionFrame & frame, int32_t previous) override {
        const float sample = frame.hidden.front();
        if (intermediate) {
            const std::vector<uint8_t> weights(4096, 0x40);
            std::vector<float> projection(4096);
            amph::fp8_reference({{weights.data(), weights.size(), 4096, 1, 1, 1.f},
                                 1, &sample, 1, 1, projection.data(), projection.size(), 4096},
                                amph::Fp8Kernel::WeightOnlyF32);
            intermediate->compare("projection", projection.data(), projection.size());
            for (auto & x : projection) x += 1;
            intermediate->compare("fused", projection.data(), projection.size());
        }
        amph::FusionResult f{};
        f.frame = index++;
        f.user_frame = f.frame - 1;
        f.closed = previous == Tokens::pad;
        f.window.assign(frame.hidden.size(), sample + 1);
        f.logits.resize(vocabulary);
        const int32_t predictions[]{Tokens::im_start, 1, Tokens::im_end};
        check(f.frame < 3, "fixture extra frame");
        f.logits[predictions[f.frame]] = 2;
        f.control[0] = sample;
        f.yield_probability = .5f;
        if (f.frame == 2) {
            f.yield_logit = -1;
            f.yield_probability = 1.f / (1.f + std::exp(1.f));
        }
        return f;
    }
    void consumed() override { throw Failure("unexpected consumed"); }
    std::string decode(int32_t id) override {
        check(id == 1, "fixture token");
        return "a";
    }
    std::vector<int32_t> encode(const std::string &) override { throw Failure("unexpected tool"); }
    void begin_reply(uint64_t seed) override { check(seed == 1, "fixture seed"); }
    void text(std::string_view, bool end) override { ended = end; }
    runtime::AudioBuffer pull() override {
        check(ended && pulls < 2, "fixture drain");
        if (intermediate && !pulls) {
            models::dots_tts::DotsLatentMatrix latent{std::vector<float>(4 * 128, .125f), 4, 128};
            amph::detail::validate_vocoder_patch(latent);
            intermediate->compare("latent", latent.values.data(), latent.values.size());
        }
        ++pulls;
        return {48000, 1, std::vector<float>(lookahead, pulls == 1 ? .25f : -.25f)};
    }
    bool finished() const override { return pulls == 2; }
    void cancel() override { ended = false; }
};

std::vector<io::SafeTensorWriteEntry> fixture_tensors() {
    std::vector<io::SafeTensorWriteEntry> entries;
    auto add = [&](std::string name, std::vector<int64_t> dims, const std::vector<float> & values) {
        const auto * bytes = reinterpret_cast<const unsigned char *>(values.data());
        entries.push_back({std::move(name), "F32", std::move(dims),
                           std::vector<unsigned char>(bytes, bytes + values.size() * sizeof(float))});
    };
    std::vector<float> input(1281);
    input.front() = .25f;
    input.back() = -.5f;
    add("input", {1281}, input);
    auto rows = [&](const char * name, int64_t width, std::initializer_list<float> levels) {
        std::vector<float> values;
        for (auto level : levels) values.insert(values.end(), width, level);
        add(name, {3, width}, values);
    };
    rows("hidden", 1024, {0, .25f, -.5f});
    rows("projection", 4096, {0, .5f, -1});
    rows("fused", 4096, {1, 1.5f, 0});
    rows("window", 1024, {1, 1.25f, .5f});
    std::vector<float> logits(3 * 248320);
    logits[248045] = logits[248320 + 1] = logits[2 * 248320 + 248046] = 2;
    add("logits", {3, 248320}, logits);
    add("control", {3, 5}, {0,0,0,0,0, .25f,0,0,0,0, -.5f,0,0,0,0});
    add("yield", {3, 2}, {0,.5f, 0,.5f, -1,.26894142f});
    add("latent", {1, 4, 128}, std::vector<float>(512, .125f));
    std::vector<float> pcm(3840, .25f);
    pcm.resize(7680, -.25f);
    add("pcm", {7680}, pcm);
    add("retained", {7680}, pcm);
    return entries;
}

const char timeline[] = R"([
    ["start",0,-1],
    ["frame",1280,0,0,1280,-1,248044,0,1,248045],
    ["frame",1280,1,1280,1280,0,248045,0,0,1],
    ["begin",1280,1,1],
    ["delta",1280,1,0,0,1,"ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"],
    ["delta",1281,1,0,0,0,"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"],
    ["frame",1281,2,2560,1,1,1,0,0,248046],
    ["text",1281,2,1,0,"ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"],
    ["text",1281,2,1,1,"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"],
    ["audio",1281,2,1,0,3840,0],
    ["audio",1281,2,1,3840,3840,1],
    ["finish",1281,2,7680,1,"ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"]
])";

struct Fixture {
    fs::path root, reference;
    std::string descriptor = digest("{}");

    Fixture() {
        root = fs::temp_directory_path() /
            ("amphion-probe-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        check(fs::create_directory(root), "fixture directory");
        root = fs::canonical(root);
        reference = root / "oracle";
        check(fs::create_directory(reference), "fixture reference");
    }
    ~Fixture() {
        std::error_code error;
        fs::remove_all(root, error);
        if (error) std::cerr << "fixture cleanup failed\n";
    }

    void write(const std::vector<io::SafeTensorWriteEntry> & entries, const std::string & events = timeline) {
        auto encoded = io::encode_safetensors(entries);
        const std::string_view bytes(reinterpret_cast<const char *>(encoded.data()), encoded.size());
        std::ofstream file(reference / "reference.safetensors", std::ios::binary);
        file.write(bytes.data(), bytes.size());
        file.close();
        check(file.good(), "fixture tensors");
        std::ofstream meta(reference / "reference.json", std::ios::binary);
        meta << R"({"schema":"amphionlive.probe/1","source":"synthetic","frontend":"5.1",)"
             << R"("source_revision":"0123456789abcdef0123456789abcdef01234567",)"
             << R"("input_rate":16000,"output_rate":48000,"header_frames":0,"seed":1,"cancel_frame":1,)"
             << R"("atol":0.00001,"rtol":0.0001,"descriptor_sha256":")" << descriptor
             << R"(","tensors_sha256":")" << digest(bytes) << R"(","events":)" << events << '}';
        meta.close();
        check(meta.good(), "fixture metadata");
    }

    Report compare(bool include_intermediates) const {
        Report report;
        Reference ref(reference, descriptor, true, report);
        auto bundle = std::make_shared<amph::Bundle>();
        bundle->manifest.thinker.root = "thinker";
        bundle->manifest.frontend_contract.path = "thinker/frontend_contract_v5_1.json";
        auto session = amph::detail::bind_session(bundle, [&] {
            return std::make_unique<FixtureStages>(include_intermediates && report.cancelled ? &ref : nullptr);
        });
        Comparison comparison(ref, true);
        comparison.run(*session);
        return report;
    }
};

void self_test() {
    Fixture fixture;
    const auto entries = fixture_tensors();
    fixture.write(entries);
    rejects("incomplete comparison: fused latent projection", [&] { fixture.compare(false); });
    const auto report = fixture.compare(true);
    check(report.frames == 3 && report.events == 12 && report.tails == 1 && report.cancelled == 1 &&
          report.metrics.at("logits").points == 744960 && report.metrics.at("pcm").points == 7680 &&
          report.metrics.at("latent").points == 512, "empty comparison");
    std::cout << "self-test: session_clock_cancel_tail, complete_vs_partial\n";

    auto events = json::parse(timeline).as_array();
    std::swap(events[2], events[3]);
    fixture.write(entries, json::stringify(json::Value::make_array(events)));
    rejects("timeline frame at 2", [&] { fixture.compare(true); });
    std::swap(events[2], events[3]);
    events[10] = json::parse(R"(["audio",1281,2,1,3839,3840,1])");
    fixture.write(entries, json::stringify(json::Value::make_array(events)));
    rejects("timeline audio at 10", [&] { fixture.compare(true); });
    fixture.write(entries, "[]");
    rejects("empty timeline", [&] { fixture.compare(true); });
    std::cout << "self-test: order_timestamp_empty\n";

    auto invalid = entries;
    invalid.back().shape = {2, 3840};
    fixture.write(invalid);
    rejects("shape or dtype retained", [&] { fixture.compare(true); });
    invalid.pop_back();
    fixture.write(invalid);
    rejects("missing extent retained", [&] { fixture.compare(true); });
    invalid = entries;
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(invalid.back().data.data(), &nan, sizeof(nan));
    fixture.write(invalid);
    rejects("nonfinite reference tensor", [&] { fixture.compare(true); });
    fixture.write(entries);
    {
        Report stats;
        Reference ref(fixture.reference, fixture.descriptor, true, stats);
        const float within[]{.25003f, .24997f};
        ref.compare("pcm", within, 2);
        check(stats.metrics.at("pcm").absolute > stats.atol && stats.metrics.at("pcm").relative > 0,
              "relative tolerance not exercised");
        const float outside = .25004f;
        rejects("tolerance pcm at 2", [&] { ref.compare("pcm", &outside, 1); });
        rejects("nonfinite actual pcm", [&] { ref.compare("pcm", &nan, 1); });
        rejects("index pcm", [&] { ref.read("pcm", 7680, 1); });
        Comparison real(ref, false);
        auto observer = real.observer();
        rejects("wrong backend", [&] { observer.started(1, Execution{}); });
    }
    std::cout << "self-test: shape_finite_tolerance_backend\n";

    Report result;
    rejects("missing installed descriptor or weights", [&] { full(fixture.root, fixture.reference, result); });
    rejects("invalid member name", [&] { member(fixture.reference, "../input"); });
    const auto path = fixture.root / "amphionlive.bundle.json";
    write_report(path, "{}");
    rejects("report must be a new file", [&] { write_report(path, "overwritten"); });
    check(document(path) == "{}", "input overwritten");
    rejects("missing or identical reference root", [&] { full(fixture.root, fixture.root, result); });
    rejects("reference provenance", [&] { full(fixture.root, fixture.reference, result); });
    auto loader = amph::detail::make_loader([&] {
        auto configured = json::parse(R"({"id":"fixture","family":"amphionlive_9b_fp8","task":"s2s",)"
                                      R"("mode":"streaming","path":)" + json::stringify_string(path.generic_u8string()) + "}");
        return amph::PackageBinding{{"fixture", path}, {{{"voice.wav", 1, digest("x")}}, "voice.wav"},
                                    std::move(configured)};
    });
    runtime::ModelLoadRequest request;
    request.model_path = path;
    rejects("AmphionLive: empty JSON object", [&] { loader->load(request); });
    {
        std::ofstream corrupt(fixture.reference / "reference.safetensors", std::ios::binary | std::ios::app);
        corrupt.write("abcd", 4);
    }
    rejects("tensor digest", [&] { fixture.compare(true); });
    const auto failed = json::parse(result.format("reference provenance"));
    check(!failed.require("verified").as_bool() && failed.require("first_error").as_string() == "reference provenance",
          "failure report");
    std::cout << "self-test: provenance_no_clobber_corrupt_package\n";
}
}  // namespace probe

int main(int argc, char ** argv) {
    try {
        if (argc == 1) {
            probe::self_test();
            return 0;
        }
        probe::check(argc == 7 && std::string_view(argv[1]) == "--bundle" &&
                     std::string_view(argv[3]) == "--reference" && std::string_view(argv[5]) == "--report",
                     "usage: amphion_probe_test --bundle ROOT --reference ROOT --report NEW_FILE");
        probe::Report report;
        std::string error;
        try {
            probe::full(std::filesystem::u8path(argv[2]), std::filesystem::u8path(argv[4]), report);
        } catch (const probe::Failure & failure) {
            error = failure.what();
        } catch (const std::exception &) {
            // Loader and parser exceptions may contain local paths, text or tensor names.
            error = report.phase;
        }
        probe::write_report(std::filesystem::u8path(argv[6]), report.format(error));
        if (!error.empty()) throw probe::Failure(error);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "amphion_probe_test: " << error.what() << '\n';
        return 1;
    }
}
