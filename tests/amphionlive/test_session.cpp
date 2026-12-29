#include "engine/community_models/amphionlive/session.h"
#include "engine/community_models/amphionlive/talker.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/io/sha256.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#ifdef __linux__
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <numeric>
#include <new>
#include <stdexcept>

// One-shot fault in the test executable, disarmed before stack unwinding.
static thread_local int allocations_before_failure = -1;

void * operator new(std::size_t size) {
    if (allocations_before_failure >= 0 && allocations_before_failure-- == 0)
        throw std::bad_alloc();
    if (auto * memory = std::malloc(size ? size : 1)) return memory;
    throw std::bad_alloc();
}

void operator delete(void * memory) noexcept { std::free(memory); }
void operator delete(void * memory, std::size_t) noexcept { std::free(memory); }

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
    int begins = 0;
    int ends = 0;
    int cancels = 0;
    int consumed = 0;
    bool oom = false;
    bool tool = false;
    bool speech_before_tool = false;
    int tool_start = 1;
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

    amph::SessionExecution execution() const override {
        return {core::BackendConfig{core::BackendType::Cpu, 0, 1}, {}};
    }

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
            const auto start = trace.speech_before_tool ? 2 : trace.tool_start;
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
        if (id == 4) return "<function=ping>";
        if (id == 5) return "</function>";
        return id == 1 ? "a" : "b";
    }
    std::vector<int32_t> encode(const std::string & result) override {
        if (result == "large") return {11, 12, 13};
        require(result == "ok", "tool payload changed");
        return {11};
    }
    void begin_reply(uint64_t) override {
        ++trace.begins;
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

void talker_inventory() {
    for (const std::string prefix : {"", "tokenizer/", "llm_config/"}) {
        amph::Manifest manifest{};
        manifest.voice.reference.path = "voice/ref.wav";
        auto & files = manifest.talker.files;
        files["llm_config.json"] = {};
        for (const auto * name : {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"})
            files[prefix + name] = {};
        amph::detail::validate_talker_inventory(manifest);
        for (const auto & member : files) {
            auto incomplete = manifest;
            incomplete.talker.files.erase(member.first);
            rejects<runtime::InvalidRequestError>([&] { amph::detail::validate_talker_inventory(incomplete); },
                                                 "incomplete Talker inventory admitted");
        }
        files["llm_config/config.json"] = {};
        rejects<runtime::InvalidRequestError>([&] { amph::detail::validate_talker_inventory(manifest); },
                                             "ambiguous LLM config admitted");
        files.erase("llm_config.json");
        amph::detail::validate_talker_inventory(manifest);
        manifest.voice.reference.path = "voice/ref.flac";
        rejects<runtime::InvalidRequestError>([&] { amph::detail::validate_talker_inventory(manifest); },
                                             "FLAC Talker reference admitted");
        manifest.voice.reference.path = "voice/ref.wav";
        files[prefix.empty() ? "tokenizer/tokenizer.json" : "tokenizer.json"] = {};
        rejects<runtime::InvalidRequestError>([&] { amph::detail::validate_talker_inventory(manifest); },
                                             "ambiguous tokenizer admitted");
    }
}

void verify_each_start() {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() /
        ("amph-pin-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(root), "pin fixture collision");
    const auto path = root / "tokenizer.json";
    struct Cleanup {
        fs::path member;
        ~Cleanup() {
            for (const auto & item : {member, member.parent_path()}) {
                std::error_code error;
                fs::remove(item, error);
                if (error) std::cerr << "pin fixture cleanup: " << error.message() << '\n';
            }
        }
    } cleanup{path};
    auto write = [&](const std::string & bytes) {
        std::ofstream file(path, std::ios::binary);
        file << bytes;
        file.close();
        require(file.good(), "pin fixture write");
    };
    const std::string original = "{\"token\":1}";
    io::Sha256 owner;
    owner.update(original);
    const auto pin = owner.hex();
    write(original);
#ifdef __linux__
    require(amph::detail::immutable_filesystem(SQUASHFS_MAGIC) &&
            amph::detail::immutable_filesystem(0xE0F5E1E2UL) &&
            !amph::detail::immutable_filesystem(EXT4_SUPER_MAGIC),
            "read-only filesystem confused with mutable storage");
    fs::permissions(path, fs::perms::owner_read | fs::perms::group_read | fs::perms::others_read);
    amph::detail::pin_members({fs::canonical(path)})();
    fs::permissions(path, fs::perms::owner_read | fs::perms::owner_write);
    const int writer = ::open(path.c_str(), O_RDWR);
    require(writer >= 0, "cannot open writable pin fixture");
    auto mapping = ::mmap(nullptr, original.size(), PROT_READ | PROT_WRITE, MAP_SHARED, writer, 0);
    ::close(writer);
    require(mapping != MAP_FAILED, "cannot map writable pin fixture");
    rejects<std::runtime_error>([&] { amph::detail::pin_members({fs::canonical(path)}); },
                                "existing shared writer admitted");
    ::munmap(mapping, original.size());
    auto stable = amph::detail::pin_members({fs::canonical(path)});
    stable();
    require(fs::hard_link_count(path) == 1 && std::distance(fs::directory_iterator(root),
            fs::directory_iterator{}) == 1, "pinning duplicated model data");
    const int attempt = ::open(path.c_str(), O_WRONLY | O_NONBLOCK);
    if (attempt >= 0) ::close(attempt);
    require(attempt < 0, "leased member opened for writing");
    rejects<std::runtime_error>(stable, "broken read lease remained trusted");
    stable = {};
    auto unchanged = amph::detail::pin_members({fs::canonical(path)});
    const auto moved = fs::path(root.string() + "-moved");
    fs::rename(root, moved);
    fs::rename(moved, root);
    rejects<std::runtime_error>(unchanged, "replaced then restored namespace remained trusted");
    rejects<std::runtime_error>(unchanged, "restart consumed lease invalidation");
    unchanged = {};
#endif
    Trace t;
    int opened = 0;
    auto s = amph::detail::bind_session([&] {
        std::ifstream file(path, std::ios::binary);
        std::string bytes;
        require(bool(std::getline(file, bytes)), "pin fixture read");
        io::Sha256 hash;
        hash.update(bytes);
        if (hash.hex() != pin) throw runtime::InvalidRequestError("tokenizer changed");
        return test_bundle();
    }, [&](std::shared_ptr<const amph::Bundle>, const runtime::TaskRequest &) {
        ++opened;
        return std::make_unique<Tiny>(t);
    });
    for (int i = 0; i < 2; ++i) {
        write("{\"token\":2}");
        rejects<runtime::InvalidRequestError>([&] { s->start_stream({}); }, "stale validation reused");
        require(!t.live && opened == i && !s->conversation().duplex_active(), "opened stages before pin check");
        write(original);
        s->start_stream({});
        require(t.live == 1 && opened == i + 1, "verified restart failed");
        s->reset();
    }
    for (size_t count : {2u, 399u, 400u, 401u}) {
        std::vector<float> samples(count, .25f);
        audio::write_pcm16_wav(path, 16000, 1, samples);
        if (count < 400)
            rejects<std::runtime_error>([&] { amph::detail::validate_talker_reference(path, 10.f); },
                                        "short CAMPPlus window admitted");
        else
            amph::detail::validate_talker_reference(path, 10.f);
    }
    rejects<std::runtime_error>([&] { amph::detail::validate_talker_reference(path, .02499f); },
                                "truncated reference below one CAMPPlus window admitted");
    amph::detail::validate_talker_reference(path, .025f);
    for (int rate : {16000, 24000}) {
        audio::write_pcm16_wav(path, rate, 1, {rate == 16000 ? 0.f : .25f, 0.f});
        rejects<runtime::InvalidRequestError>([&] { amph::detail::validate_talker_reference(path, 10.f); },
                                             "silent or wrong-rate WAV admitted");
    }
}

void fp8_admission() {
    alignas(float) uint8_t storage[amph::detail::fp8_probe_bytes]{};
    for (int sm : {86, 89, 120}) {
        std::vector<size_t> batches;
        amph::detail::probe_fp8(2, storage, [&](const amph::Fp8Projection & op) {
            batches.push_back(op.batch);
            auto kernel = sm == 86 ? amph::Fp8Kernel::WeightOnlyF32 : amph::Fp8Kernel::DynamicE4M3Mma;
            return amph::Fp8CudaPlan{2, sm, kernel, amph::fp8_workspace_bytes(op, kernel)};
        });
        require(batches == std::vector<size_t>{1, 4}, "FP8 admission skipped a kernel image");
    }
    for (size_t failure : {1u, 4u}) {
        rejects<std::runtime_error>([&] {
            amph::detail::probe_fp8(2, storage, [&](const amph::Fp8Projection & op) {
                if (op.batch == failure) throw std::runtime_error("unsupported architecture or missing image");
                return amph::Fp8CudaPlan{2, 86, amph::Fp8Kernel::WeightOnlyF32, 0};
            });
        }, "planner failure ignored during admission");
    }
    rejects<std::runtime_error>([&] {
        amph::detail::probe_fp8(2, storage, [](const amph::Fp8Projection &) {
            return amph::Fp8CudaPlan{0, 89, amph::Fp8Kernel::DynamicE4M3Mma, 20};
        });
    }, "FP8 admission accepted a different device");
}

void exclusive_execution() {
    Trace t;
    auto acquire = amph::detail::exclusive_streams([bundle = test_bundle()] { return bundle; });
    int uploads = 0;
    auto open = [&](std::shared_ptr<const amph::Bundle>, const runtime::TaskRequest &) {
        ++uploads;
        return std::make_unique<Tiny>(t);
    };
    auto first = amph::detail::bind_session(acquire, open);
    auto second = amph::detail::bind_session(acquire, open);
    first->start_stream({});
    rejects<std::runtime_error>([&] { second->start_stream({}); }, "duplicate weight allocation accepted");
    require(t.live == 1 && uploads == 1 && first->conversation().duplex_active(),
            "busy admission disturbed the owner or uploaded twice");
    first->reset();
    t.oom = true;
    rejects<std::bad_alloc>([&] { second->start_stream({}); }, "prime failure was not propagated");
    t.oom = false;
    first->start_stream({});
    first->finish_stream();
    second->start_stream({});
    require(uploads == 4 && t.live == 1, "exclusive execution leaked after OOM or EOF");
    second->reset();
    require(!t.live, "exclusive execution survived reset");
}

void startup_cancellation() {
    Trace trace;
    auto flag = std::make_shared<std::atomic<bool>>(false);
    runtime::TaskRequest request;
    request.cancel_flag = flag;
    int opens = 0;
    int cancel_at = 0;
    auto s = amph::detail::bind_session([&] {
        if (cancel_at == 0) flag->store(true);
        return test_bundle();
    }, [&](std::shared_ptr<const amph::Bundle>, const runtime::TaskRequest & current) {
        ++opens;
        auto stage = std::make_unique<Tiny>(trace);
        require(current.cancel_flag == flag, "startup lost cancellation source");
        if (cancel_at == 1) flag->store(true);
        return stage;
    });
    for (; cancel_at < 2; ++cancel_at) {
        flag->store(false);
        rejects<runtime::TaskCancelled>([&] { s->start_stream(request); }, "cancelled startup succeeded");
        require(opens == cancel_at && trace.live == 0 && !s->conversation().duplex_active(),
                "cancelled startup allocated later stages or leaked state");
    }
    flag->store(false);
    s->start_stream(request);
    require(trace.live == 1 && opens == 2, "restart after startup cancellation failed");
    s->reset();
}

void final_prime_cancellation() {
    struct Prime final : Tiny {
        std::atomic<bool> & flag;
        int stop;
        int & pushes;
        Prime(Trace & trace, std::atomic<bool> & cancel, int stop, int & count)
            : Tiny(trace), flag(cancel), stop(stop), pushes(count) {}
        std::vector<amph::PerceptionFrame> push(const runtime::AudioChunk & chunk) override {
            auto frames = Tiny::push(chunk);
            if (++pushes == stop) flag.store(true);
            return frames;
        }
        std::vector<amph::PerceptionFrame> finish() override {
            auto frames = Tiny::finish();
            flag.store(true);
            return frames;
        }
        void text(std::string_view bytes, bool end) override {
            require(!flag.load(), "cancelled encoder flush reached Talker");
            Tiny::text(bytes, end);
        }
    };
    Trace t;
    auto flag = std::make_shared<std::atomic<bool>>(false);
    runtime::TaskRequest request;
    request.cancel_flag = flag;
    auto acquire = amph::detail::exclusive_streams([bundle = test_bundle()] { return bundle; });
    int stop = 0;
    int pushes = 0;
    auto open = [&](std::shared_ptr<const amph::Bundle>, const runtime::TaskRequest &) {
        pushes = 0;
        return std::make_unique<Prime>(t, *flag, stop, pushes);
    };
    auto s = amph::detail::bind_session(acquire, open);
    auto other = amph::detail::bind_session(acquire, open);
    for (int boundary : {38, 39}) {
        stop = boundary;
        rejects<runtime::TaskCancelled>([&] { s->start_stream(request); }, "cancelled prime committed");
        require(pushes == boundary && !t.live && !t.ends && !s->conversation().duplex_active(),
                "prime cancellation ran another push or retained execution");
        flag->store(false);
        stop = 0;
        other->start_stream(request);
        require(pushes == 39 && t.live == 1, "prime cancellation retained exclusive lease");
        other->reset();
    }
    s->start_stream(request);
    s->process_audio_chunk(blocks(0, {.25f}));
    require(t.states.size() == 2, "restart inherited cancelled prime");
    rejects<runtime::TaskCancelled>([&] { s->finish_stream(); }, "cancelled encoder flush succeeded");
    require(!t.live && t.ends == 1 && !s->conversation().duplex_active(), "cancelled flush retained execution");

    struct ShortPrime final : Tiny {
        using Tiny::Tiny;
        std::vector<amph::PerceptionFrame> push(const runtime::AudioChunk & chunk) override {
            auto pair = Tiny::push(chunk);
            if (chunk.start_sample == 74 * hop) --pair.at(1).valid_samples;
            return pair;
        }
    };
    auto incomplete = amph::detail::bind_session(test_bundle(), [&] { return std::make_unique<ShortPrime>(t); });
    rejects<std::runtime_error>([&] { incomplete->start_stream({}); }, "short final prime frame accepted");
    require(!t.live && t.states.empty(), "incomplete prime reached fusion or leaked its encoder");
}

void tool_protocol_limits() {
    struct Padded final : Tiny {
        size_t bytes;
        Padded(Trace & t, size_t size) : Tiny(t), bytes(size) {}
        std::string decode(int32_t id) override {
            auto fragment = Tiny::decode(id);
            if (id == 3) fragment.resize(bytes - std::strlen("<tool_call></tool_call>"), ' ');
            return fragment;
        }
    };
    for (size_t bytes : {8192, 8193, 32768}) {
        Trace t;
        t.tool = t.speech_before_tool = true;
        auto s = amph::detail::bind_session(test_bundle(), [&] { return std::make_unique<Padded>(t, bytes); });
        s->start_stream({});
        s->grant_tools({{"ping", {}}});
        auto call = s->process_audio_chunk(blocks(0, {.25f, 0, 0, 0, 0}));
        require(call.output_artifacts.size() == (bytes == 8192 ? 1 : 0) &&
                call.audio_output && call.audio_output->samples == std::vector<float>{.25f, .25f, .125f},
                "envelope size boundary changed dispatch or lost speech");
        if (bytes > 8192) {
            const auto key = s->current_turn();
            require(s->played_frames({key, 1}, 3) == amph::ControlStatus::Accepted &&
                    s->current_turn().reply_id.empty(), "oversized call left a pending reply");
            auto next = s->process_audio_chunk(blocks(5, {.75f, .75f}));
            require(next.audio_output && next.audio_output->samples == std::vector<float>{.75f, .75f} &&
                    s->current_turn().epoch == key.epoch && t.states.size() == 8,
                    "oversized call stopped microphone or synthesis");
        }
        s->finish_stream();
    }

    Trace t;
    t.tool = true;
    auto s = session(t);
    s->start_stream({});
    // Denied calls also reserve their IDs. Grant the last available slot
    // and keep that grant in force for the first over-budget call.
    for (int i = 0; i < 128; ++i) {
        t.tool_start = 4 * i + 1;
        if (i == 127) s->grant_tools({{"ping", {}}});
        auto call = s->process_audio_chunk(i == 0 ? blocks(0, {0, 0, 0}) : blocks(4 * i - 1, {0, 0, 0, 0}));
        require(call.output_artifacts.size() == (i == 127 ? 1 : 0), "wrong last permitted call");
    }
    const auto epoch = s->current_turn().epoch;
    auto yielded = s->process_audio_chunk(blocks(511, {-.5f, 0}));
    require(yielded.output_artifacts.at(0).id == "studio.duplex.v1.yield", "last permitted call not active");
    t.tool_start = 515;
    auto rejected = s->process_audio_chunk(blocks(513, {.25f, 0, 0, 0}));
    require(rejected.output_artifacts.empty() && rejected.audio_output &&
            rejected.audio_output->samples == std::vector<float>{.25f, .25f, .125f} &&
            s->played_frames({s->current_turn(), 1}, 3) == amph::ControlStatus::Accepted &&
            s->current_turn().reply_id.empty(), "call limit lost playback or left a waiting call");
    auto next = s->process_audio_chunk(blocks(517, {.75f, .75f}));
    require(next.audio_output && next.audio_output->samples == std::vector<float>{.75f, .75f} &&
            t.states.size() == 520 && s->current_turn().epoch == epoch, "call limit terminated microphone");
    s->finish_stream();
}

void fusion_protocol() {
    namespace fs = std::filesystem;
    using Row = std::vector<float>;
    using Decoder = amph::detail::FusionDecoder;
    auto bundle = test_bundle();
    const auto root = fs::temp_directory_path() /
        ("amph-session-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(root), "fusion fixture collision");
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            for (const auto & path : {root / "thinker/audio_proj.safetensors", root / "thinker/heads.safetensors",
                                     root / "thinker", root}) {
                std::error_code error;
                fs::remove(path, error);
                if (error) std::cerr << "fusion fixture cleanup: " << error.message() << '\n';
            }
        }
    } cleanup{root};
    require(fs::create_directory(root / "thinker"), "fusion fixture directory");
    bundle->manifest.descriptor = fs::canonical(root) / "amphionlive.bundle.json";
    std::vector<io::SafeTensorWriteEntry> entries;
    auto put = [&](const std::string & name, std::vector<int64_t> shape, float first = 0.f) {
        size_t bytes = sizeof(float);
        for (auto dim : shape) bytes *= dim;
        std::vector<unsigned char> data(bytes);
        std::memcpy(data.data(), &first, sizeof(first));
        entries.push_back({name, "F32", std::move(shape), std::move(data)});
    };
    auto linear = [&](const std::string & name, int out, int in, float bias = 0.f) {
        put(name + ".weight", {out, in});
        put(name + ".bias", {out}, bias);
    };
    auto norm = [&](const std::string & name, int width = 2) {
        put(name + ".weight", {width});
        put(name + ".bias", {width});
    };
    auto write = [&](const std::string & file, amph::TensorTable & table) {
        const auto path = bundle->manifest.descriptor.parent_path() / "thinker" / file;
        io::write_safetensors_file(path, entries);
        entries.clear();
        bundle->manifest.thinker.files[file] = {"thinker/" + file, fs::file_size(path), std::string(64, 'a')};
        const auto index = io::load_safetensors_index(path);
        for (const auto & [name, info] : index.tensors)
            table.emplace(name, amph::Tensor{info, path, index.header_bytes, std::nullopt});
    };
    norm("norm");
    linear("fc1", 2, 2);
    linear("fc2", 2, 2);
    write("audio_proj.safetensors", bundle->tensors.audio_proj);
    for (auto name : {"carrier", "user", "up"}) put(std::string("fusion.") + name + "_proj.weight", {2, 2});
    put("fusion.open_user_scale", {});
    put("fusion.residual_scale", {});
    put("fusion.window_pad", {2});
    norm("fusion.norm");
    linear("control_head", 5, 2);
    put("control_embedding.weight", {5, 2});
    const std::string y = "audio_yield_head.";
    put(y + "null_hidden", {2});
    for (auto name : {"audio_proj", "thinker_proj"}) {
        norm(y + name + ".0");
        linear(y + name + ".1", 2, 2);
    }
    norm(y + "readout.0", 4);
    linear(y + "readout.1", 2, 4);
    linear(y + "readout.3", 1, 2, -1.f);
    for (int count : {2, 4}) {
        for (int i = 0; i < count; ++i) {
            const auto p = (count == 2 ? "fusion.window_transformer." : y + "layers.") + std::to_string(i) + ".";
            norm(p + "norm1");
            norm(p + "norm2");
            linear(p + "qkv", 6, 2);
            linear(p + "out_proj", 2, 2);
            linear(p + "linear1", 8, 2);
            linear(p + "linear2", 2, 8);
            put(p + "relative_bias", {1, 1 + 36 / count});
        }
    }
    write("heads.safetensors", bundle->tensors.heads);

    struct Cache final : Decoder::Session {
        int64_t steps = 0;
        void reset() override { steps = 0; }
        int64_t valid_steps() const noexcept override { return steps; }
        modules::Qwen35DecoderForwardResult prefill_embeddings(const Row &, int64_t) override {
            throw std::runtime_error("unexpected session prefill");
        }
        Row run_embedding_step(const Row & input) override { ++steps; return input; }
    };
    std::vector<int32_t> embedded;
    std::vector<int32_t> script{1, 2, Tokens::im_start, 1, Tokens::im_end, 2, 1,
                                Tokens::im_start, 2, Tokens::im_end, 1, Tokens::pad};
    size_t index = 0;
    auto fusion = amph::Fusion::synthetic(*bundle, {
        [](int64_t) { return std::make_unique<Cache>(); },
        [&](const std::vector<int32_t> & ids) {
            embedded.push_back(ids.at(0));
            return Row{static_cast<float>(ids.at(0)), 1.f};
        },
        [&](const Row &) {
            Row scores(248320);
            scores.at(script.at(index++)) = 1.f;
            return scores;
        }
    });
    struct Fused final : Tiny {
        std::unique_ptr<amph::FusionStream> stream;
        int extra;
        Fused(Trace & t, amph::Fusion & model, int delay) : Tiny(t), stream(model.create_stream(32)), extra(delay) {}
        amph::FusionResult step(const amph::PerceptionFrame & frame, int32_t previous) override {
            ++clock;
            auto result = stream->step(frame, previous);
            if (frame.hidden.at(1) < 0) result.yield_probability = 1.f;
            return result;
        }
        void consumed() override { stream->mark_consumed(); }
        runtime::AudioBuffer pull() override {
            if (ended && !pending && extra > 0) {
                --extra;
                return {48000, 1, {.5f}};
            }
            return Tiny::pull();
        }
    };
    Trace t;
    int delay = 0;
    auto s = amph::detail::bind_session(bundle, [&] { return std::make_unique<Fused>(t, fusion, delay); });
    size_t observed = 0;
    amph::SessionObserver probe;
    probe.frame = [&](const amph::FrameObservation & view) {
        const auto & result = view.fusion;
        require(result.frame == static_cast<int64_t>(observed) &&
                result.logits.size() == 248320 && result.logits.at(script.at(observed)) == 1.f &&
                result.window == Row{0.f, 0.f} && result.control == std::array<float, 5>{} &&
                result.yield_logit == -1.f && std::abs(result.yield_probability - .26894142f) < 1.e-6f,
                "probe lost fusion window, raw logits, control or yield before token filtering");
        ++observed;
    };
    s->set_observer(std::move(probe));
    s->start_stream({});
    auto closed = s->process_audio_chunk(blocks(0, {0}));
    require(!closed.partial_text && !closed.audio_output && embedded.empty(), "closed fusion spoke ordinary logits");
    s->process_audio_chunk(blocks(1, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
    auto result = s->finish_stream();
    require(observed == script.size(), "missing fusion observations");
    s->set_observer({});
    require(embedded == std::vector<int32_t>{Tokens::im_start, 1, Tokens::im_end, Tokens::im_start, 2, Tokens::im_end}
            && result.text_output && result.text_output->text == "ab" && result.audio_output &&
            result.audio_output->samples == Row{.25f, .25f, .125f, .75f, .75f, .125f},
            "speech diverged from actual fusion embeddings across im_end and reopen");

    // The first im_end closes Fusion before the Talker tail is ready.
    // Exercise EOF before and after that tail, with and without playback feedback.
    for (int extra : {0, 1}) {
        for (int acknowledged : {0, 1, 3}) {
            script = {Tokens::im_start, 1, Tokens::im_end, Tokens::im_end, Tokens::pad, Tokens::pad};
            delay = extra;
            index = 0;
            embedded.clear();
            const auto starts = t.begins;
            const auto releases = t.cancels;
            s->start_stream({});
            auto delta = s->process_audio_chunk(blocks(0, {0, 0, 0, 0, 0}));
            Row expected{.25f, .25f, extra ? .5f : .125f};
            require(delta.audio_output && delta.audio_output->samples == expected &&
                    embedded == std::vector<int32_t>{Tokens::im_start, 1, Tokens::im_end},
                    "closed channel embedded a repeated terminator or delayed the tail");
            if (acknowledged)
                require(s->played_frames({s->current_turn(), 1}, acknowledged) == amph::ControlStatus::Accepted,
                        "repeated terminator lost playback control");
            if (extra) expected.push_back(.125f);
            result = s->finish_stream();
            require(t.begins == starts + 1 && t.cancels == releases + 1 &&
                    result.text_output && result.text_output->text == "a" &&
                    result.audio_output && result.audio_output->samples == expected,
                    "repeated terminator closed a reply twice or lost retained speech at EOF");
        }
    }
    delay = 0;

    script = {Tokens::im_start, 1, Tokens::im_end, Tokens::im_end, Tokens::im_start, 2};
    index = 0;
    embedded.clear();
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {0, 0, 0, 0, 0}));
    result = s->finish_stream();
    require(result.text_output && result.text_output->text == "ab" && result.audio_output &&
            result.audio_output->samples == Row{.25f, .25f, .125f, .75f, .75f, .125f},
            "EOF replay lost the queued reply after a repeated terminator");

    script = {Tokens::pad, Tokens::tool_call, Tokens::im_start, 1, Tokens::im_end, Tokens::pad};
    index = 0;
    embedded.clear();
    s->start_stream({});
    s->grant_tools({{"ping", {}}});
    auto stray = s->process_audio_chunk(blocks(0, {0}));
    require(stray.output_artifacts.empty() && s->current_turn().reply_id.empty(),
            "closed fusion prediction opened a tool envelope");
    auto speech = s->process_audio_chunk(blocks(1, {0, 0, 0, 0}));
    result = s->finish_stream();
    require(embedded == std::vector<int32_t>{Tokens::im_start, 1, Tokens::im_end} &&
            speech.output_artifacts.empty() && result.text_output && result.text_output->text == "a" &&
            result.audio_output && result.audio_output->samples == Row{.25f, .25f, .125f},
            "stray tool marker swallowed the next open reply");

    script = {Tokens::pad, Tokens::im_start, 1, 2, Tokens::im_end, Tokens::pad};
    index = 0;
    embedded.clear();
    s->start_stream({});
    auto first_patch = s->process_audio_chunk(blocks(0, {0, 0, 0}));
    require(first_patch.audio_output && first_patch.audio_output->samples == Row{.25f, .25f} &&
            t.pulls == std::vector<int64_t>{3, 4}, "empty pull postponed first available speech");
    s->process_audio_chunk(blocks(3, {0, 0}));
    result = s->finish_stream();
    require(result.audio_output && result.audio_output->samples == Row{.25f, .25f, .75f, .75f, .125f} &&
            t.pulls.at(2) == 6, "patch cadence was not anchored to first available text");

    script = {Tokens::im_start, 1, Tokens::pad, 2, Tokens::im_end, Tokens::pad};
    index = 0;
    embedded.clear();
    s->start_stream({});
    auto paused = s->process_audio_chunk(blocks(0, {0, 0, 0, 0, 0}));
    require(s->current_turn().reply_id == "r1" && s->pending_playback().size() == 1 &&
            paused.partial_text && paused.partial_text->text == "ab" &&
            embedded == std::vector<int32_t>{Tokens::im_start, 1, 2, Tokens::im_end},
            "open fusion reply lost continuation across pad");
    result = s->finish_stream();
    require(result.audio_output && result.audio_output->samples == Row{.25f, .25f, .75f, .75f, .125f},
            "padding drained the talker before continuation");

    for (bool granted : {false, true}) {
        script = {Tokens::im_start, Tokens::tool_call, 4, Tokens::pad, 5, Tokens::tool_call_end};
        index = 0;
        embedded.clear();
        s->start_stream({});
        if (granted) s->grant_tools({{"ping", {}}});
        auto service = s->process_audio_chunk(blocks(0, {0, 0, 0, 0, 0}));
        require(embedded == std::vector<int32_t>{Tokens::im_start, Tokens::tool_call, 4, 5} &&
                (!service.partial_text || service.partial_text->text.empty()) && !service.audio_output &&
                service.output_artifacts.size() == (granted ? 1 : 0) &&
                (!granted || service.output_artifacts.front().meta.at("name") == "ping"),
                "padding exposed tool bytes or lost the service boundary");
        auto final = s->finish_stream();
        require((!final.text_output || final.text_output->text.empty()) &&
                (!final.audio_output || final.audio_output->samples.empty()), "tool fragments reached speech at EOF");
    }

    for (int played : {0, 1, 3}) {
        // A pad inside an open channel still permits a tool-only call.
        script = {Tokens::im_start, played ? 1 : Tokens::pad, Tokens::tool_call, 3, Tokens::tool_call_end,
                  Tokens::pad, Tokens::pad, Tokens::pad, Tokens::pad, Tokens::im_end,
                  Tokens::im_start, 2, Tokens::im_end, Tokens::pad};
        index = 0;
        embedded.clear();
        s->start_stream({});
        s->grant_tools({{"ping", {}}});
        auto service = s->process_audio_chunk(blocks(0, {0, 0, 0, 0, 0}));
        const auto old = s->current_turn();
        require(service.output_artifacts.size() == 1 && old.reply_id == "r1" &&
                (played ? service.audio_output && service.audio_output->samples == Row{.25f, .25f, .125f}
                        : !service.audio_output), "invalid tool feedback playback fixture");
        int64_t seq = 1;
        if (played)
            require(s->played_frames({old, seq++}, played) == amph::ControlStatus::Accepted,
                    "tool speech acknowledgement failed");
        s->accept_tool_result({service.output_artifacts.front().meta.at("call_id"), "ok"});
        ++seq;
        auto terminal = s->process_audio_chunk(blocks(5, {0, 0, 0, 0}));
        require(embedded.back() == Tokens::tool_response_end && !terminal.audio_output &&
                terminal.output_artifacts.empty(), "tool response did not terminate silently");
        if (played == 1) {
            auto spans = s->pending_playback();
            require(spans.size() == 1 && spans.front().played == 1 && spans.front().published == 3 &&
                    s->interrupt_output({old, seq}, 1) == amph::ControlStatus::Accepted,
                    "terminal feedback lost unplayed speech");
            result = s->finish_stream();
            require(result.audio_output && result.audio_output->samples == Row{.25f},
                    "terminal feedback cut lost the played prefix");
        } else {
            require(s->pending_playback().empty() && s->current_turn().reply_id.empty() &&
                    s->interrupt_output({old, seq}, played) == amph::ControlStatus::Stale,
                    "silent tool completion left a stale interruption target");
            auto next = s->process_audio_chunk(blocks(9, {0, 0, 0, 0}));
            require(next.audio_output && next.audio_output->samples == Row{.75f, .75f} &&
                    s->current_turn().reply_id == "r2", "completed call muted the next reply");
            result = s->finish_stream();
            const Row expected = played ? Row{.25f, .25f, .125f, .75f, .75f, .125f} : Row{.75f, .75f, .125f};
            require(result.audio_output && result.audio_output->samples == expected,
                    "silent tool completion changed retained playback");
        }
    }

    script = {Tokens::im_start, 1, Tokens::tool_call, 3, Tokens::tool_call_end, Tokens::pad,
              Tokens::pad, Tokens::pad, Tokens::pad, Tokens::im_end, Tokens::im_end,
              Tokens::im_start, 2, Tokens::im_end};
    index = 0;
    embedded.clear();
    s->start_stream({});
    s->grant_tools({{"ping", {}}});
    auto service_prefix = s->process_audio_chunk(blocks(0, {0, 0, 0, 0, 0}));
    auto service_key = s->current_turn();
    require(s->played_frames({service_key, 1}, 1) == amph::ControlStatus::Accepted, "missing tool prefix");
    s->accept_tool_result({service_prefix.output_artifacts.at(0).meta.at("call_id"), "ok"});
    s->process_audio_chunk(blocks(5, {0, 0, 0, 0, 0, 0, 0, 0}));
    auto spans = s->pending_playback();
    require(spans.size() == 2 && spans.front().played == 1 && spans.back().base == 3 &&
            s->played_frames({service_key, 3}, 3) == amph::ControlStatus::Accepted &&
            s->current_turn().reply_id == "r2", "repeated tool terminator lost the outstanding playback span");
    result = s->finish_stream();
    require(result.text_output && result.text_output->text == "ab" && result.audio_output &&
            result.audio_output->samples == Row{.25f, .25f, .125f, .75f, .75f, .125f},
            "repeated tool terminator changed speech across feedback and EOF");

    script = {Tokens::im_start, 1, Tokens::tool_call, 3, Tokens::tool_call_end, Tokens::im_start, 1,
              Tokens::im_end, Tokens::pad, Tokens::pad, Tokens::pad, Tokens::pad, Tokens::pad,
              Tokens::im_start, 2, Tokens::im_end};
    index = 0;
    embedded.clear();
    delay = 2;
    s->start_stream({});
    s->grant_tools({{"ping", {}}});
    auto call = s->process_audio_chunk(blocks(0, {0, 0, 0, 0, 0, 0, 0, 0, 0}));
    require(call.partial_text && call.partial_text->text == "a" && call.output_artifacts.size() == 1 &&
            embedded == std::vector<int32_t>{Tokens::im_start, 1, Tokens::tool_call, 3, Tokens::tool_call_end},
            "speculative continuation entered fusion during delayed speech");
    s->accept_tool_result({call.output_artifacts.front().meta.at("call_id"), "ok"});
    auto feedback = s->process_audio_chunk(blocks(9, {0, 0, 0, 0}));
    require((!feedback.partial_text || feedback.partial_text->text.empty()) && !feedback.audio_output &&
            embedded == std::vector<int32_t>{Tokens::im_start, 1, Tokens::tool_call, 3, Tokens::tool_call_end,
                Tokens::im_start, Tokens::tool_response, 11, Tokens::tool_response_end},
            "speech resumed before correlated feedback reached fusion");
    s->process_audio_chunk(blocks(13, {0, 0}));
    result = s->finish_stream();
    require(result.text_output && result.text_output->text == "ab" && result.audio_output &&
            result.audio_output->samples == Row{.25f, .25f, .5f, .5f, .125f, .75f, .75f, .125f},
            "continuation did not originate after tool feedback");

    script = {Tokens::im_start, 1, 1, 1, 2, 1, Tokens::im_end, Tokens::pad};
    delay = 0;
    index = 0;
    embedded.clear();
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {0, 0, 0}));
    const auto key = s->current_turn();
    require(s->interrupt_output({key, 1}, 1) == amph::ControlStatus::Accepted &&
            s->resume_output({key, 2}) == amph::ControlStatus::Accepted, "immediate resume rejected");
    auto resumed = s->process_audio_chunk(blocks(3, {0, 0, 0, 0}));
    result = s->finish_stream();
    require(embedded == std::vector<int32_t>{Tokens::im_start, 1, 1, Tokens::im_start, 1, Tokens::im_end} &&
            resumed.partial_text && resumed.partial_text->text == "a" && result.audio_output &&
            result.audio_output->samples == Row{.25f, .25f, .25f, .125f},
            "consumed embedding swallowed immediate resume or generated text");

    for (bool buffered_eof : {false, true}) {
        script = {Tokens::im_start, 1, 1, 1, 2, 1, Tokens::im_end, Tokens::pad};
        index = 0;
        embedded.clear();
        s->start_stream({});
        s->process_audio_chunk(blocks(0, {0, 0, 0}));
        auto original = s->current_turn();
        require(s->interrupt_output({original, 1}, 1) == amph::ControlStatus::Accepted &&
                s->resume_output({original, 2}) == amph::ControlStatus::Accepted,
                "yield fixture did not resume immediately");
        const auto pulls = t.pulls.size();
        const auto cancels = t.cancels;
        auto event = s->process_audio_chunk(buffered_eof ? blocks(3, {-.5f}) : blocks(3, {-.5f, 0, 0, 0}));
        result = s->finish_stream();
        const auto & artifacts = buffered_eof ? result.output_artifacts : event.output_artifacts;
        require(artifacts.size() == 1 && artifacts.front().id == "studio.duplex.v1.yield" &&
                t.cancels == cancels + 1 && t.pulls.size() == pulls &&
                embedded == std::vector<int32_t>{Tokens::im_start, 1, 1} &&
                !event.audio_output && result.audio_output && result.audio_output->samples == Row{.25f},
                "one-frame yield on resume was ignored or leaked cancelled speech");
    }

    script = {Tokens::im_start, 1, 1, 1, 2, 2, 2, Tokens::im_start, 1, Tokens::im_end};
    index = 0;
    embedded.clear();
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {0, 0, 0}));
    require(s->played_frames({s->current_turn(), 1}, 1) == amph::ControlStatus::Accepted,
            "automatic yield prefix rejected");
    auto cut = s->process_audio_chunk(blocks(3, {-.5f, 0, 0, 0, 0, 0}));
    result = s->finish_stream();
    require(embedded == std::vector<int32_t>{Tokens::im_start, 1, 1, 1, Tokens::im_start, 1} &&
            cut.output_artifacts.size() == 1 && cut.output_artifacts.front().id == "studio.duplex.v1.yield" &&
            cut.partial_text && cut.partial_text->text == "a" && result.audio_output &&
            result.audio_output->samples == Row{.25f, .25f, .25f, .125f},
            "consumed control spoke before im_start or cut removed the reopened reply");
}

namespace asr = models::nemotron_asr;

// One conformer layer. Channel 4 depends on the previous frame, including
// during silence. A cold encoder therefore cannot match the primed reference.
void encoder_prime() {
    core::ExecutionContext context(core::BackendConfig{core::BackendType::Cpu, 0, 1});
    rejects<std::runtime_error>([&] {
        amph::detail::confirm_device(core::BackendConfig{core::BackendType::Cuda, 0, 1}, context);
    }, "CPU execution admitted as CUDA");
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
        int64_t & received;
        Hearing(Trace & trace, amph::detail::PerceptionStream & source, int64_t & count)
            : Tiny(trace), encoder(source), received(count) {}
        void reset() override { Tiny::reset(); encoder.reset(); received = 0; }
        std::vector<amph::PerceptionFrame> push(const runtime::AudioChunk & chunk) override {
            require(chunk.start_sample == received, "encoder input origin or continuity changed");
            received += static_cast<int64_t>(chunk.samples.size());
            return encoder.push(chunk);
        }
        std::vector<amph::PerceptionFrame> finish() override { return encoder.finish(); }
        amph::FusionResult step(const amph::PerceptionFrame & input, int32_t previous) override {
            return Tiny::step({input.start_sample, input.valid_samples, {input.hidden.at(4), 0}}, previous);
        }
    };

    Trace t;
    int64_t received = 0;
    amph::detail::PerceptionStream stream(model, weights, context);
    auto s = amph::detail::bind_session(test_bundle(), [&] { return std::make_unique<Hearing>(t, stream, received); });
    std::vector<float> observed;
    amph::SessionObserver probe;
    probe.started = [&](int64_t, const amph::SessionExecution &) { observed.clear(); };
    probe.frame = [&](const amph::FrameObservation & view) {
        require(view.perception.hidden.size() == 1024, "probe did not receive the raw encoder tensor");
        observed.push_back(view.perception.hidden.at(4));
    };
    s->set_observer(std::move(probe));
    asr::NemotronFastConformerEncoderRuntime offline(model, weights, context, 128 * 1024 * 1024);
    asr::NemotronFrontend frontend(model);
    auto compare_source = [&](float impulse) {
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
        require(received == (76 + 1) * hop && t.states.empty(), "expected 76 private frames and one lag block");
        for (size_t i = 0; i < input.samples.size(); i += 317) {
            auto end = std::min(i + 317, input.samples.size());
            s->process_audio_chunk({16000, 1, static_cast<int64_t>(i),
                std::vector<float>(input.samples.begin() + i, input.samples.begin() + end)});
            require(t.states.size() == 2 * ((hop + end) / (2 * hop)),
                    "old PCM tail or extra lag shifted incremental encoder output");
        }
        s->finish_stream();
        require(t.states.size() == 4 && observed == t.states, "probe and fusion saw different primed frames");
        for (size_t i = 0; i < t.states.size(); ++i)
            require(std::abs(t.states[i] + 40 - reference.values.at(2 * (76 + i))) < .005f,
                    "offline and primed encoder differ after start or source change");
    };
    for (float impulse : {1.f, 0.f, 1.f}) compare_source(impulse);

    s->start_stream({});
    auto old = blocks(0, {1.f});
    old.samples.resize(hop + 317, .75f);
    s->process_audio_chunk(old);
    require(t.states.size() == 2 && received == 78 * hop + 317,
            "source switch did not leave a partial block after the first encoder pair");
    s->reset();
    require(!s->conversation().duplex_active() && !t.live && t.states.size() == 2,
            "reset drained the abandoned PCM tail or kept the source active");
    compare_source(0.f);
}

void profile() {
    amph::TrustedPackage inventory;
    inventory.files = {{"thinker/model.safetensors", 5000000000ULL, {}},
                       {"perception/model.safetensors", 2000000000ULL, {}},
                       {"talker/model.safetensors", 4000000000ULL, {}}, {"voice.wav", 1000, {}}};
    require(amph::detail::resident_plan(inventory).resident_bytes == 11000000000ULL,
            "memory plan missed a stage, counted voice or truncated weights");
    rejects<runtime::InvalidRequestError>([] { amph::detail::resident_plan({}); }, "empty model priced as zero");
    const auto spec = model_spec::load_spec(model_spec::default_contract_spec_path(amph::ModelEntry::family));
    require(spec.require("schema_version").as_i64() == 1 && spec.require("capabilities").as_object().empty() &&
            !spec.require("ui").require("docs").as_array().empty(), "invalid production schema or invented capability");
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

void lazy_installation() {
    int calls = 0;
    const auto path = std::filesystem::temp_directory_path().root_path() / "amphionlive.bundle.json";
    auto loader = amph::detail::make_loader([&] {
        ++calls;
        auto entry = io::json::parse(R"({"id":"alias","family":"amphionlive_9b_fp8","task":"s2s","mode":"streaming","path":")" +
                                     path.generic_string() + "\"}");
        return amph::PackageBinding{{"installed", path}, {}, std::move(entry)};
    });
    runtime::ModelLoadRequest request;
    request.model_path = path;
    request.family_hint = "haru";
    require(!loader->can_load(request) && !loader->advertised_capabilities().supported_tasks.empty() && !calls,
            "unrelated model selection opened AmphionLive");
    request.family_hint = amph::ModelEntry::family;
    try {
        loader->inspect(request);
        throw std::runtime_error("unauthorized catalog alias accepted");
    } catch (const std::runtime_error & error) {
        require(calls == 1 && std::string(error.what()) == "AmphionLive: ModelEntry does not match local installation",
                "catalog ID mismatch did not stop selection before file access");
    }
}

void streaming_input() {
    Trace t;
    auto s = session(t);
    auto chunk = blocks(0, {.25f, 0, 0});
    runtime::TaskRequest request;
    for (bool buffered : {false, true}) {
        request.audio_input = runtime::AudioBuffer{16000, 1, {}};
        if (buffered) request.audio_input->samples = chunk.samples;
        s->prepare(runtime::build_preparation_request(request));
        s->start_stream(request);
        require(t.states.empty(), "input recording was processed before the first chunk");
        s->process_audio_chunk(chunk);
        auto result = s->finish_stream();
        require(t.states.size() == 4 && result.text_output && result.text_output->text == "a" &&
                result.audio_output && result.audio_output->sample_rate == 48000 &&
                result.audio_output->samples == std::vector<float>{.25f, .25f, .125f},
                "streaming recording was repeated or lost");
    }
    for (const auto & input : {runtime::AudioBuffer{24000, 1, {}}, runtime::AudioBuffer{16000, 2, {0, 0}}}) {
        request.audio_input = input;
        rejects<runtime::InvalidRequestError>([&] { s->start_stream(request); }, "invalid stream format accepted");
    }
}

void utf8_tail() {
    struct Split final : Tiny {
        amph::detail::TalkerText frontend;
        int index = 0;
        std::string & spoken;
        Split(Trace & trace, std::string & text) : Tiny(trace), spoken(text) {}
        std::string decode(int32_t) override {
            if (++index == 1) return "a";
            return index == 2 ? "\xE2\x82" : "\xAC";
        }
        void text(std::string_view bytes, bool end) override {
            frontend.push(bytes, end);
            spoken.append(bytes);
            Tiny::text(bytes, end);
        }
    };
    for (bool complete : {false, true}) {
        Trace t;
        std::string spoken;
        auto s = amph::detail::bind_session(test_bundle(), [&] { return std::make_unique<Split>(t, spoken); });
        s->start_stream({});
        s->process_audio_chunk(complete ? blocks(0, {.25f, .25f, .25f}) : blocks(0, {.25f, .25f}));
        auto result = s->finish_stream();
        const std::string expected = complete ? "a\xE2\x82\xAC" : "a\xEF\xBF\xBD";
        require(spoken == expected && result.text_output && result.text_output->text == expected &&
                result.audio_output && result.audio_output->samples == std::vector<float>{.25f, .25f, .75f, .75f, .125f},
                "split UTF-8 lost speech or diverged from Turns");
    }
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

void session_observer() {
    Trace t;
    auto s = session(t);
    int64_t epoch = 0;
    std::vector<float> states, samples;
    std::vector<int32_t> tokens;
    std::vector<int64_t> offsets;
    std::string text;
    int replies = 0, endings = 0, tails = 0;
    amph::SessionObserver probe;
    probe.started = [&](int64_t id, const amph::SessionExecution & execution) {
        require(id > 0 && !epoch && execution.backend.type == core::BackendType::Cpu &&
                !execution.projections.kernel && !execution.projections.launches &&
                execution.prime_frames == 76 && execution.lag_frames == 1 && execution.capacity == 4096,
                "probe reported wrong backend or clocks");
        epoch = id;
    };
    probe.frame = [&](const amph::FrameObservation & view) {
        const auto frame = static_cast<int64_t>(states.size());
        require(epoch && view.perception.start_sample == frame * hop && view.perception.valid_samples == hop &&
                view.fusion.frame == frame && view.fusion.user_frame == frame - 1 && !view.consumed,
                "private prime escaped or lag moved in probe");
        states.push_back(view.perception.hidden.at(0));
        tokens.push_back(view.input_token);
    };
    probe.begin_reply = [&](const amph::TurnKey & turn, uint64_t seed) {
        require(turn.epoch == epoch && turn.reply_id == "r1" && seed == 1, "probe lost Talker seed or key");
        ++replies;
    };
    probe.speech_text = [&](const amph::TurnKey & turn, std::string_view delta, bool end) {
        require(turn.epoch == epoch && !endings && states.size() == 4, "wrong Talker delay or text after end");
        text += delta;
        if (end) ++endings;
    };
    probe.audio = [&](const amph::AudioObservation & view) {
        require(view.turn.epoch == epoch && view.turn.reply_id == "r1" && view.frame == 3 &&
                view.audio.sample_rate == 48000 && !tails, "wrong speech clock or audio after flush");
        offsets.push_back(view.start_sample);
        samples.insert(samples.end(), view.audio.samples.begin(), view.audio.samples.end());
        if (view.finished) ++tails;
    };
    s->set_observer(std::move(probe));
    s->start_stream({});
    rejects<runtime::InvalidRequestError>([&] { s->set_observer({}); }, "probe replaced during execution");
    s->process_audio_chunk(blocks(0, {0, .25f, .75f}));
    const auto result = s->finish_stream();
    require(states == std::vector<float>{78, 79, 80.25f, 82} &&
            tokens == std::vector<int32_t>{Tokens::pad, Tokens::pad, Tokens::pad, 1},
            "observed states or actual decoder inputs changed");
    require(replies == 1 && endings == 1 && tails == 1 && text == "ab" &&
            offsets == std::vector<int64_t>{0, 2, 4} &&
            samples == std::vector<float>{.25f, .25f, .75f, .75f, .125f} &&
            result.audio_output && result.audio_output->samples == samples && !t.live,
            "probe changed output or missed a delayed patch or tail");

    amph::SessionObserver failing;
    failing.frame = [](const amph::FrameObservation &) { throw std::bad_alloc(); };
    s->set_observer(std::move(failing));
    s->start_stream({});
    rejects<std::bad_alloc>([&] { s->process_audio_chunk(blocks(0, {1})); }, "probe OOM swallowed");
    require(!t.live && !s->conversation().duplex_active(), "observer failure retained stream");
    s->set_observer({});
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.75f}));
    const auto next = s->finish_stream();
    require(next.audio_output && next.audio_output->samples == std::vector<float>{.75f, .75f, .125f} &&
            !t.live, "observer failure contaminated next session");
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

void zero_cut_format() {
    Trace t;
    auto s = session(t);
    for (bool manual : {true, false}) {
        for (bool before_patch : {true, false}) {
            s->start_stream({});
            auto event = s->process_audio_chunk(before_patch ? blocks(0, {.25f}) : blocks(0, {.25f, .25f, .25f}));
            require(bool(event.audio_output) != before_patch, "incorrect cut fixture");
            if (manual) {
                s->conversation().interrupt_output(0);
            } else {
                auto cut = s->process_audio_chunk(blocks(before_patch ? 1 : 3, {-.5f, 0}));
                require(cut.output_artifacts.at(0).id == "studio.duplex.v1.yield", "missing zero-frame yield");
            }
            auto result = s->finish_stream();
            require(result.audio_output && result.audio_output->sample_rate == 48000 &&
                    result.audio_output->channels == 1 && result.audio_output->samples.empty(),
                    "zero-frame cut dropped output format or retained discarded speech");
        }
    }
}

void io_failure_cleanup() {
    Trace t;
    auto acquire = amph::detail::exclusive_streams([bundle = test_bundle()] { return bundle; });
    auto open = [&](std::shared_ptr<const amph::Bundle>, const runtime::TaskRequest &) {
        return std::make_unique<Tiny>(t);
    };
    auto s = amph::detail::bind_session(acquire, open);
    auto other = amph::detail::bind_session(acquire, open);
    s->set_stream_event_sink([](const runtime::StreamEvent & event) {
        if (event.audio_output) throw std::ios_base::failure("output disconnected");
    });
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.25f}));
    rejects<std::ios_base::failure>([&] { s->finish_stream(); }, "sink failure not propagated");
    require(!t.live && !s->conversation().duplex_active(), "failed drain retained execution");
    other->start_stream({});
    other->reset();

    // A reader failure outside the session requires the runner to reset it.
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.25f}));
    s->set_stream_event_sink(nullptr);
    require(t.live == 1, "ordinary unsubscription aborted input");
    runtime::IStreamingVoiceTaskSession & task = *s;
    task.reset();
    other->start_stream({});
    require(t.live == 1, "explicit abort did not release the lease");
    other->reset();
}

void disconnect_cleanup() {
    Trace t;
    auto s = session(t);
    for (bool with_sink : {false, true}) {
        runtime::TaskRequest request;
        auto cancel = std::make_shared<std::atomic<bool>>(false);
        request.cancel_flag = cancel;
        if (with_sink) s->set_stream_event_sink([](const runtime::StreamEvent &) {});
        s->start_stream(request);
        auto event = s->process_audio_chunk(blocks(0, {.25f, .25f, .25f}));
        require(t.live == 1 && event.audio_output, "disconnect fixture not streaming");
        s->set_stream_event_sink(nullptr);
        require(t.live == 1 && s->conversation().duplex_active(), "callback removal cancelled active input");
        auto next = s->process_audio_chunk(blocks(3, {.25f, .25f}));
        require(next.audio_output && next.audio_output->samples == std::vector<float>{.5f, .5f},
                "callback removal lost returned audio");
        if (with_sink) {
            cancel->store(true);
            s->set_stream_event_sink(nullptr);
        } else {
            s->reset();
        }
        require(!t.live && !s->conversation().duplex_active() && !t.ends, "cancellation retained stages or drained input");
        rejects<runtime::InvalidRequestError>([&] { s->process_audio_chunk(blocks(5, {0})); },
                                               "disconnected stream still accepted PCM");
    }
}

void control_limits() {
    using Status = amph::ControlStatus;
    Trace t;
    auto s = session(t);
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.25f}));
    int64_t seq = 0;
    for (int i = 1; i <= 4096; ++i) {
        auto key = s->current_turn();
        require(s->interrupt_output({key, ++seq}, 0) == Status::Accepted, "zero prefix rejected");
        auto status = s->resume_output({key, ++seq});
        require(status == (i == 4096 ? Status::Stale : Status::Accepted), "unbounded zero-length resumes");
    }
    require(t.cancels == 4096 && t.states.size() == 2, "control budget advanced hearing or allocated extra speech");
    s->reset();
    t.tool = true;
    t.tool_start = 4093;
    s->start_stream({});
    s->grant_tools({{"ping", {}}});
    auto input = blocks(0, {});
    input.samples.resize(4095 * hop);
    auto last = s->process_audio_chunk(input);
    require(t.states.size() == 4096 && t.previous.back() == 3 && last.output_artifacts.empty(),
            "exhausted context exposed executable tool");
    require(s->finish_stream().output_artifacts.empty(), "exhausted tool escaped through drain");
    t.tool_start = 4087;
    s->start_stream({});
    s->grant_tools({{"ping", {}}});
    require(s->process_audio_chunk(input).output_artifacts.empty(),
            "large chunk exposed a call without response capacity at delivery");
    s->finish_stream();
    s->start_stream({});
    s->grant_tools({{"ping", {}}});
    input.samples.resize(4089 * hop);
    auto call = s->process_audio_chunk(input);
    const auto id = call.output_artifacts.at(0).meta.at("call_id");
    rejects<runtime::InvalidRequestError>([&] { s->accept_tool_result({id, "large"}); },
                                         "oversized feedback acknowledged");
    s->accept_tool_result({id, "ok"});
    s->process_audio_chunk(blocks(4089, {0, 0, 0, 0, 0, 0}));
    require(t.previous.at(4090) == Tokens::tool_call_end && t.previous.at(4094) == Tokens::tool_response_end,
            "oversized feedback consumed command or damaged retry");
    s->finish_stream();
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
        require(t.cancels == 1, "completed synthesis retained caches while awaiting playback");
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

void conversation_playback() {
    using Status = amph::ControlStatus;
    Trace t;
    auto s = session(t);
    auto & conversation = s->conversation();
    runtime::IStreamingVoiceTaskSession & task = *s;
    require(!dynamic_cast<chat::IConversationSession *>(&task), "raw chat controls bypass playback state");
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.25f, .75f, .25f}));
    auto old = s->current_turn();
    const auto pulls = t.pulls.size();
    conversation.interrupt_output(1);
    auto muted = s->process_audio_chunk(blocks(3, {.75f, .75f}));
    require(t.cancels == 1 && t.pulls.size() == pulls && t.states.size() == 6 &&
            !muted.audio_output && !muted.partial_text, "conversation cut left Talker running");
    conversation.resume_output();
    auto fresh = s->current_turn();
    require(t.begins == 2 && fresh.reply_id != old.reply_id &&
            s->interrupt_output({old, 3}, 0) == Status::Stale, "conversation resumed old reply");
    auto delta = s->process_audio_chunk(blocks(5, {.75f, .25f}));
    require(delta.audio_output && delta.audio_output->samples == std::vector<float>{.75f, .75f} &&
            s->pending_playback().at(0).base == 1 &&
            s->interrupt_output({fresh, 3}, 1) == Status::Accepted, "conversation resume cursor mismatch");
    auto result = s->finish_stream();
    require(result.audio_output && result.audio_output->samples == std::vector<float>{.25f, .75f},
            "conversation retained cancelled tail");

    t.consecutive = true;
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.25f, 0, 0, .75f, 0, 0, 0}));
    require(s->played_frames({s->current_turn(), 1}, 1) == Status::Accepted, "prefix not acknowledged");
    rejects<runtime::InvalidRequestError>([&] { conversation.interrupt_output(0); }, "rewound played prefix");
    rejects<runtime::InvalidRequestError>([&] { conversation.interrupt_output(6); }, "cut beyond publication");
    conversation.interrupt_output(4);
    require(s->current_turn().reply_id == "r2" &&
            s->resume_output({s->current_turn(), 3}) == Status::Accepted, "absolute cut targeted wrong span");
    conversation.interrupt_output(4);
    result = s->finish_stream();
    require(result.audio_output && result.audio_output->samples == std::vector<float>{.25f, .25f, .125f, .75f},
            "conversation cut crossed queued reply boundary incorrectly");

    auto flag = std::make_shared<std::atomic<bool>>(false);
    runtime::TaskRequest request;
    request.cancel_flag = flag;
    t.consecutive = false;
    s->start_stream(request);
    s->process_audio_chunk(blocks(0, {.25f, .75f, .25f}));
    conversation.interrupt_output(1);
    const auto starts = t.begins;
    flag->store(true);
    rejects<runtime::TaskCancelled>([&] { conversation.resume_output(); }, "conversation resumed cancelled request");
    require(!t.live && !conversation.duplex_active() && t.begins == starts, "conversation retained cancelled stream");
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
        auto spans = s->pending_playback();
        require(spans.size() == 2 && spans[0].key.reply_id == "r1" && spans[1].key.reply_id == "r2" &&
                spans[0].base == 0 && spans[0].published == 3 && spans[1].base == spans[0].published &&
                spans[1].published == 2 && spans[1].played == 0, "missing playback boundaries");
        auto first = spans.front().key;
        require(first.reply_id == "r1" && s->current_turn().reply_id == first.reply_id,
                "first reply retired before first feedback");
        require(s->played_frames({first, 1}, 4) == Status::InvalidCursor, "cursor crossed reply boundary");
        if (acknowledge) {
            require(s->played_frames({first, 1}, spans.front().published) == Status::Accepted,
                    "queued acknowledgement rejected");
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

void acknowledged_yield() {
    Trace t;
    t.consecutive = true;
    auto s = session(t);
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.25f, 0, 0, .75f, 0}));
    require(s->played_frames({s->current_turn(), 1}, 3) == amph::ControlStatus::Accepted,
            "full acknowledgement rejected before yield");
    auto cut = s->process_audio_chunk(blocks(5, {-.5f, 0}));
    auto result = s->finish_stream();
    require(cut.output_artifacts.size() == 1 && cut.output_artifacts.front().id == "studio.duplex.v1.yield" &&
            t.consumed == 1 && result.text_output && result.text_output->text == "a" &&
            result.audio_output && result.audio_output->samples == std::vector<float>{.25f, .25f, .125f},
            "yield after full acknowledgement delivered pending predictions");
}

void terminal_yield() {
    for (bool consumed_tail : {false, true}) {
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
        if (consumed_tail) tail.samples.push_back(.75f);
        else tail.samples.resize(1);
        s->process_audio_chunk(tail);
        auto result = s->finish_stream();
        require(result.audio_output && result.audio_output->samples == std::vector<float>{.25f} && sink.empty() &&
                t.consumed == (consumed_tail ? 1 : 0), "terminal yield spoke consumed logits or marked final frame");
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

void cancelled_resume() {
    Trace t;
    auto s = session(t);
    auto flag = std::make_shared<std::atomic<bool>>(false);
    runtime::TaskRequest request;
    request.cancel_flag = flag;
    s->start_stream(request);
    s->process_audio_chunk(blocks(0, {.25f, .25f, .25f}));
    const auto key = s->current_turn();
    require(s->interrupt_output({key, 1}, 1) == amph::ControlStatus::Accepted && t.begins == 1,
            "cancelled resume fixture did not interrupt speech");
    flag->store(true);
    rejects<runtime::TaskCancelled>([&] { s->resume_output({key, 2}); }, "cancelled request resumed");
    require(t.begins == 1 && !t.live && !s->conversation().duplex_active() && !t.ends,
            "cancelled resume ran prompt prefill, drained or retained execution");
    s->start_stream({});
    s->process_audio_chunk(blocks(0, {.25f}));
    require(t.begins == 2 && s->current_turn().epoch != key.epoch, "restart after cancelled resume failed");
    s->reset();
}

void tool_submission_rollback() {
    struct Encoder final : Tiny {
        using Tiny::Tiny;
        std::vector<int32_t> encode(const std::string & result) override {
            if (result == "cancelled") throw std::logic_error("encoded cancelled result");
            if (result == "oom") throw std::bad_alloc();
            return Tiny::encode(result);
        }
    };
    Trace t;
    t.tool = t.speech_before_tool = true;
    auto acquire = amph::detail::exclusive_streams([bundle = test_bundle()] { return bundle; });
    auto open = [&](std::shared_ptr<const amph::Bundle>, const runtime::TaskRequest &) {
        return std::make_unique<Encoder>(t);
    };
    auto s = amph::detail::bind_session(acquire, open);
    auto other = amph::detail::bind_session(acquire, open);
    for (bool cancel : {true, false}) {
        auto flag = std::make_shared<std::atomic<bool>>(false);
        runtime::TaskRequest request;
        request.cancel_flag = flag;
        s->start_stream(request);
        s->grant_tools({{"ping", {}}});
        auto call = s->process_audio_chunk(blocks(0, {.25f, 0, 0, 0, 0}));
        const auto id = call.output_artifacts.at(0).meta.at("call_id");
        auto old = s->current_turn();
        require(s->played_frames({old, 1}, 1) == amph::ControlStatus::Accepted, "tool prefix rejected");
        if (cancel) {
            flag->store(true);
            rejects<runtime::TaskCancelled>([&] { s->accept_tool_result({id, "cancelled"}); },
                                            "accepted cancelled tool result");
        } else {
            rejects<std::bad_alloc>([&] { s->accept_tool_result({id, "oom"}); }, "encoding OOM swallowed");
        }
        require(!t.live && !s->conversation().duplex_active() && !t.ends, "failed submission retained execution");
        other->start_stream({});
        other->reset();
        s->start_stream({});
        s->grant_tools({{"ping", {}}});
        auto retry = s->process_audio_chunk(blocks(0, {.25f, 0, 0, 0, 0}));
        rejects<runtime::InvalidRequestError>([&] { s->accept_tool_result({id, "ok"}); }, "old call accepted");
        auto key = s->current_turn();
        require(key.epoch != old.epoch && s->played_frames({key, 1}, 1) == amph::ControlStatus::Accepted,
                "restart inherited command sequence");
        s->accept_tool_result({retry.output_artifacts.at(0).meta.at("call_id"), "ok"});
        require(s->interrupt_output({key, 3}, 1) == amph::ControlStatus::Accepted,
                "tool acceptance did not advance both control sequences once");
        s->reset();
    }
}

void playback_rollback() {
    Trace t;
    t.consecutive = true;
    auto acquire = amph::detail::exclusive_streams([bundle = test_bundle()] { return bundle; });
    auto open = [&](std::shared_ptr<const amph::Bundle>, const runtime::TaskRequest &) {
        return std::make_unique<Tiny>(t);
    };
    auto s = amph::detail::bind_session(acquire, open);
    auto other = amph::detail::bind_session(acquire, open);
    for (int fail_after : {-1, 0, 1}) {
        auto cancel = std::make_shared<std::atomic<bool>>(false);
        runtime::TaskRequest request;
        request.cancel_flag = cancel;
        s->start_stream(request);
        s->process_audio_chunk(blocks(0, {.25f, 0, 0, .75f, 0}));
        const amph::TurnCommand ack{s->current_turn(), 1};
        require(s->pending_playback().at(0).published == 3, "missing final acknowledgement fixture");
        if (fail_after < 0) {
            cancel->store(true);
            rejects<runtime::TaskCancelled>([&] { s->played_frames(ack, 3); }, "cancelled playback accepted");
        } else {
            // The local command and ReplyDone each copy the 64-byte session ID.
            rejects<std::bad_alloc>([&] {
                allocations_before_failure = fail_after;
                s->played_frames(ack, 3);
                allocations_before_failure = -1;
            }, "playback allocation failure not propagated");
        }
        require(!t.live && !s->conversation().duplex_active() && !t.ends, "failed ack retained execution");
        other->start_stream({});
        other->reset();
        s->start_stream({});
        s->process_audio_chunk(blocks(0, {.25f, 0, 0, .75f, 0}));
        require(s->played_frames(ack, 3) == amph::ControlStatus::Stale &&
                s->played_frames({s->current_turn(), 1}, 3) == amph::ControlStatus::Accepted,
                "ack rollback leaked cursor or sequence into restart");
        s->reset();
    }
}

void cancelled_synthesis() {
    struct Cancelling final : Tiny {
        std::atomic<bool> & flag;
        Cancelling(Trace & t, std::atomic<bool> & cancel) : Tiny(t), flag(cancel) {}
        runtime::AudioBuffer pull() override {
            auto patch = Tiny::pull();
            if (trace.tool ? flushed : !patch.samples.empty()) flag.store(true);
            return patch;
        }
    };
    for (bool tool : {false, true}) {
        Trace t;
        t.tool = tool;
        t.tool_start = 3;
        auto flag = std::make_shared<std::atomic<bool>>(false);
        runtime::TaskRequest request;
        request.cancel_flag = flag;
        auto s = amph::detail::bind_session(test_bundle(), [&] { return std::make_unique<Cancelling>(t, *flag); });
        int published = 0;
        s->set_stream_event_sink([&](const runtime::StreamEvent & event) {
            if (event.audio_output || !event.output_artifacts.empty()) ++published;
        });
        s->start_stream(request);
        if (tool) {
            s->grant_tools({{"ping", {}}});
            // Speech starts on frame 2; tool_call_end and the final pull coincide on frame 5.
            rejects<runtime::TaskCancelled>([&] { s->process_audio_chunk(blocks(0, {0, .25f, 0, 0, 0})); },
                                            "cancelled last pull published tool call");
            require(t.pulls.back() == 6 && !t.cancels, "cancelled tool tail committed");
        } else {
            s->process_audio_chunk(blocks(0, {.25f}));
            rejects<runtime::TaskCancelled>([&] { s->finish_stream(); }, "cancelled drain published audio");
        }
        require(!published && !t.live && !s->conversation().duplex_active(), "cancelled synthesis leaked output or stages");
    }
}

void delivery_deadline() {
    struct Slow final : Tiny {
        amph::Turns::Clock::time_point & time;
        Slow(Trace & t, amph::Turns::Clock::time_point & time) : Tiny(t), time(time) {}
        amph::Turns::Clock::time_point now() const override { return time; }
        amph::FusionResult step(const amph::PerceptionFrame & frame, int32_t previous) override {
            if (clock == 4) time += std::chrono::seconds(45);
            return Tiny::step(frame, previous);
        }
    };
    for (int seconds : {29, 30}) {
        Trace t;
        t.tool = true;
        amph::Turns::Clock::time_point time{};
        auto s = amph::detail::bind_session(test_bundle(), [&] { return std::make_unique<Slow>(t, time); });
        s->start_stream({});
        s->grant_tools({{"ping", {}}});
        auto call = s->process_audio_chunk(blocks(0, {0, 0, 0, 0, 0, 0, 0}));
        require(call.output_artifacts.size() == 1 && t.states.size() == 8, "call expired before delivery");
        const auto id = call.output_artifacts.front().meta.at("call_id");
        time += std::chrono::seconds(20);
        s->process_audio_chunk(blocks(7, {0, 0}));
        time += std::chrono::seconds(seconds - 20);
        if (seconds == 30) {
            rejects<runtime::InvalidRequestError>([&] { s->accept_tool_result({id, "ok"}); },
                                                 "another push renewed the deadline");
        } else {
            s->accept_tool_result({id, "ok"});
            s->process_audio_chunk(blocks(9, {0, 0, 0, 0}));
            require(t.previous.back() == Tokens::tool_response_end, "valid response lost after slow push");
        }
        s->finish_stream();
    }
}

void tool_timeout_playback() {
    struct Timed final : Tiny {
        amph::Turns::Clock::time_point & time;
        Timed(Trace & trace, amph::Turns::Clock::time_point & clock) : Tiny(trace), time(clock) {}
        amph::Turns::Clock::time_point now() const override { return time; }
    };
    for (bool interrupt : {false, true}) {
        Trace t;
        t.tool = t.speech_before_tool = true;
        amph::Turns::Clock::time_point time{};
        auto s = amph::detail::bind_session(test_bundle(), [&] { return std::make_unique<Timed>(t, time); });
        s->start_stream({});
        s->grant_tools({{"ping", {}}});
        auto call = s->process_audio_chunk(blocks(0, {.25f, 0, 0, 0, 0}));
        const auto id = call.output_artifacts.at(0).meta.at("call_id");
        const auto key = s->current_turn();
        time += std::chrono::seconds(30);
        rejects<runtime::InvalidRequestError>([&] { s->accept_tool_result({id, "ok"}); },
                                             "expired tool result accepted");
        require(s->played_frames({key, 1}, 1) == amph::ControlStatus::Accepted &&
                s->pending_playback().at(0).played == 1 && t.states.size() == 6,
                "timeout lost playback acknowledgement before next PCM");
        if (interrupt) {
            require(s->interrupt_output({key, 2}, 1) == amph::ControlStatus::Accepted,
                    "timeout left interruption targeting a closed turn");
        } else {
            auto cut = s->process_audio_chunk(blocks(5, {-.5f, 0}));
            require(cut.output_artifacts.at(0).id == "studio.duplex.v1.yield",
                    "timeout suppressed queued playback yield");
        }
        auto result = s->finish_stream();
        require(result.audio_output && result.audio_output->samples == std::vector<float>{.25f},
                "timeout cut did not retain the acknowledged prefix");
    }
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
    require(t.cancels == 1, "completed speech retained caches while waiting for a tool");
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

void cancelled_publication() {
    for (int scenario : {0, 1, 2}) {
        Trace t;
        t.tool = true;
        t.speech_before_tool = scenario != 0;
        auto s = session(t);
        s->start_stream({});
        s->grant_tools({{"ping", {}}});
        auto input = scenario == 0 ? blocks(0, {0, 0, 0, -.5f, 0}) : blocks(0, {.25f, 0, 0, 0, -.5f});
        if (scenario == 2) input.samples.resize(4 * hop + 1);
        auto event = s->process_audio_chunk(input);
        auto result = s->finish_stream();
        const auto & artifacts = scenario == 2 ? result.output_artifacts : event.output_artifacts;
        require(artifacts.size() == 1 && artifacts.front().id == "studio.duplex.v1.yield" &&
                (scenario == 2 ? event.output_artifacts : result.output_artifacts).empty(),
                "cancelled tool escaped within pair, chunk or EOF");
    }

    Trace t;
    t.tool = t.speech_before_tool = true;
    auto s = session(t);
    s->start_stream({});
    auto speech = s->process_audio_chunk(blocks(0, {.25f, 0, 0, 0, 0}));
    require(speech.output_artifacts.empty() && speech.audio_output && speech.audio_output->samples.size() == 3,
            "ungranted call published or missing queued speech");
    require(s->played_frames({s->current_turn(), 1}, 1) == amph::ControlStatus::Accepted,
            "retired playback cursor rejected");
    auto cut = s->process_audio_chunk(blocks(5, {-.5f, 0}));
    auto result = s->finish_stream();
    require(cut.output_artifacts.size() == 1 && cut.output_artifacts.front().id == "studio.duplex.v1.yield" &&
            result.audio_output && result.audio_output->samples == std::vector<float>{.25f},
            "queued-only yield omitted notification or retained unplayed tail");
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
            if (tool) {
                require(events.empty() && result.output_artifacts.empty(), "terminal frame exposed a closed tool");
                t.speech_before_tool = true;
                s->start_stream({});
                s->grant_tools({{"ping", {}}});
                delta = s->process_audio_chunk(blocks(0, {.25f, 0, 0, 0}));
                result = s->finish_stream();
                require(delta.output_artifacts.empty() && events.empty() && result.output_artifacts.empty() &&
                        result.audio_output && result.audio_output->samples == std::vector<float>{.25f, .25f, .125f},
                        "vocoder drain exposed a closed tool or lost speech");
            } else {
                require(artifacts.size() == 1 && (!with_sink || result.output_artifacts.empty()) &&
                        artifacts.front().id == "studio.duplex.v1.yield", "terminal yield missing or duplicated");
            }
        }
    }
}

void feedback_eof() {
    Trace t;
    t.tool = true;
    auto s = session(t);
    for (int frames = 0; frames <= 5; ++frames) {
        s->start_stream({});
        s->grant_tools({{"ping", {}}});
        auto call = s->process_audio_chunk(blocks(0, {0, 0, 0}));
        s->accept_tool_result({call.output_artifacts.at(0).meta.at("call_id"), "ok"});
        auto chunk = blocks(3, {0, 0, 0, 0, 0});
        chunk.samples.resize(frames * hop);
        s->process_audio_chunk(chunk);
        if (frames < 5)
            rejects<runtime::InvalidRequestError>([&] { s->finish_stream(); }, "EOF silently lost accepted feedback");
        else
            s->finish_stream();
        const std::vector<int32_t> expected{Tokens::tool_call_end, Tokens::im_start, Tokens::tool_response,
                                            11, Tokens::tool_response_end};
        require(!t.live && !s->conversation().duplex_active() && t.previous.size() == 4 + frames &&
                std::equal(expected.begin(), expected.begin() + frames, t.previous.begin() + 4),
                "feedback EOF fabricated frames, lost buffered PCM or leaked stages");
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
        talker_inventory();
        zero_cut_format();
        io_failure_cleanup();
        std::cout << "passed: talker_inventory, zero_cut_format, io_failure_cleanup\n";
        lazy_installation();
        std::cout << "passed: lazy_installation\n";
        streaming_input();
        std::cout << "passed: streaming_input\n";
        utf8_tail();
        std::cout << "passed: utf8_tail\n";
        verify_each_start();
        std::cout << "passed: verify_each_start\n";
        exclusive_execution();
        std::cout << "passed: exclusive_execution\n";
        fp8_admission();
        std::cout << "passed: fp8_admission\n";
        startup_cancellation();
        std::cout << "passed: startup_cancellation\n";
        final_prime_cancellation();
        std::cout << "passed: final_prime_cancellation\n";
        tool_protocol_limits();
        std::cout << "passed: tool_protocol_limits\n";
        fusion_protocol();
        std::cout << "passed: fusion_protocol\n";
        encoder_prime();
        std::cout << "passed: encoder_prime\n";
        clocks();
        std::cout << "passed: clocks\n";
        session_observer();
        std::cout << "passed: session_observer\n";
        empty_chunk_cancel();
        std::cout << "passed: empty_chunk_cancel\n";
        disconnect_cleanup();
        std::cout << "passed: disconnect_cleanup\n";
        control_limits();
        std::cout << "passed: control_limits\n";
        playback();
        std::cout << "passed: playback\n";
        conversation_playback();
        std::cout << "passed: conversation_playback\n";
        tool_submission_rollback();
        std::cout << "passed: tool_submission_rollback\n";
        delayed_playback();
        std::cout << "passed: delayed_playback\n";
        queued_playback();
        std::cout << "passed: queued_playback\n";
        acknowledged_yield();
        std::cout << "passed: acknowledged_yield\n";
        terminal_yield();
        std::cout << "passed: terminal_yield\n";
        cancelled_resume();
        std::cout << "passed: cancelled_resume\n";
        tool_timeout_playback();
        std::cout << "passed: tool_timeout_playback\n";
        delivery_deadline();
        std::cout << "passed: delivery_deadline\n";
        cancelled_synthesis();
        std::cout << "passed: cancelled_synthesis\n";
        playback_rollback();
        std::cout << "passed: playback_rollback\n";
        tool_wait_yield();
        std::cout << "passed: tool_wait_yield\n";
        tool_playback_boundaries();
        std::cout << "passed: tool_playback_boundaries\n";
        cancelled_publication();
        std::cout << "passed: cancelled_publication\n";
        terminal_artifacts();
        std::cout << "passed: terminal_artifacts\n";
        feedback_eof();
        std::cout << "passed: feedback_eof\n";
        tools_and_rollback();
        std::cout << "passed: tools_and_rollback\n";
    } catch (const std::exception & e) {
        std::cerr << "amphion_session_test: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
