#include "engine/community_models/amphionlive/vocoder.h"

#include "engine/framework/io/sha256.h"
#include "engine/framework/sampling/flow_sampler_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace amph = engine::community_models::amphionlive;
namespace dots = engine::models::dots_tts;
namespace modules = engine::modules;
namespace sampling = engine::sampling;
namespace fs = std::filesystem;
using Patch = dots::DotsLatentMatrix;
using Audio = dots::DotsDecodedAudio;
using Values = std::vector<float>;

void require(bool ok, const std::string & scenario) {
    if (!ok) throw std::runtime_error(scenario);
}

template<class Operation>
void rejects(const std::string & expected, Operation operation) {
    try {
        operation();
    } catch (const std::runtime_error & error) {
        require(std::string(error.what()).find(expected) != std::string::npos,
                "expected " + expected + ", got " + error.what());
        return;
    }
    throw std::runtime_error("did not reject: " + expected);
}

struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("amphion-vocoder-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    amph::Bundle bundle{};

    Fixture() {
        require(fs::create_directory(root), "fixture collision");
        root = fs::canonical(root);
        fs::create_directory(root / "talk");
        bundle.manifest.descriptor = root / "amphionlive.bundle.json";
        bundle.manifest.talker.root = "talk";
        bundle.manifest.talker.revision = "b7f7b77eeeef144090e1f2af59a219a538d3e6e2";
    }

    ~Fixture() {
        std::error_code error;
        fs::remove_all(root, error);
        if (error) std::cerr << "fixture cleanup: " << error.message() << '\n';
    }

    void write(const std::string & name, const std::string & data) {
        const auto path = "talk/" + name;
        std::ofstream out(root / path, std::ios::binary);
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
        out.close();
        require(out.good(), "cannot write " + path);
        engine::io::Sha256 hash;
        hash.update(data);
        bundle.manifest.talker.files[name] = {path, data.size(), hash.hex()};
    }

    void weights(float value, int64_t width = 128) {
        std::vector<unsigned char> raw(static_cast<size_t>(width) * sizeof(value));
        std::memcpy(raw.data(), &value, sizeof(value));
        const auto bytes = engine::io::encode_safetensors({{"post_proj.bias", "F32", {width}, raw}});
        write("vocoder.safetensors", {reinterpret_cast<const char *>(bytes.data()), bytes.size()});
        const auto path = root / "talk" / "vocoder.safetensors";
        const auto index = engine::io::load_safetensors_index(path);
        bundle.tensors.vocoder["post_proj.bias"] =
            {index.tensors.at("post_proj.bias"), path, index.header_bytes, std::nullopt};
    }
};

void profile_and_weights() {
    dots::DotsConfig config;
    config.patch_size = 4;
    config.latent_dim = 128;
    auto & v = config.vocoder;
    v.sample_rate = 48000;
    v.latent_dim = 128;
    v.upsample_rates = {8, 8, 5, 3, 2};
    v.upsample_kernel_sizes = {16, 16, 10, 6, 4};
    v.upsample_initial_channel = 512;
    v.downsample_rates = {2, 3, 5, 8, 8};
    v.downsample_channels = {12, 24, 48, 96, 192, 384};
    v.activation = "snakebeta";
    v.resblock = "1";
    v.resblock_kernel_sizes = {3, 7, 11};
    v.resblock_dilation_sizes.assign(3, {1, 3, 5});
    v.mi_num_layers = 1;
    auto validate = [&] { amph::detail::validate_vocoder_profile(config); };
    validate();
    config.patch_size = 2;
    rejects("4x128", validate);
    config.patch_size = 4;
    v.sample_rate = 24000;
    rejects("48000", validate);
    v.sample_rate = 48000;
    config.meanflow = dots::DotsMeanFlowConfig{true, false};
    rejects("SOAR", validate);
    config.meanflow.reset();
    v.upsample_rates[0] = 4;
    rejects("1920", validate);
    v.upsample_rates[0] = 8;
    v.downsample_rates[0] = 0;
    rejects("factor", validate);
    v.downsample_rates[0] = 2;
    v.causal = false;
    rejects("causal", validate);
    v.causal = true;
    v.upsample_kernel_sizes[0] = 15;
    rejects("kernel", validate);
    v.upsample_kernel_sizes[0] = 16;
    v.snake_logscale = false;
    rejects("profile", validate);
    v.snake_logscale = true;
    config.fm_sigma = std::numeric_limits<float>::quiet_NaN();
    rejects("parameters", validate);

    Fixture fixture;
    auto bind = [&] {
        const auto weights = amph::detail::bind_talker_weights(fixture.bundle, "vocoder.safetensors");
        amph::detail::validate_vocoder_weights(*weights);
    };
    fixture.weights(0.25F);
    bind();
    fixture.weights(0.25F, 127);
    rejects("post_proj.bias", bind);
    fixture.weights(std::numeric_limits<float>::infinity());
    rejects("non-finite vocoder weights", bind);
    fixture.bundle.manifest.talker.files.at("vocoder.safetensors").sha256.assign(64, '0');
    rejects("SHA-256", bind);
    amph::Vocoder closed;
    rejects("LocalProfile", [&] { closed.open(nullptr, {}); });
    rejects("session not open", [&] { closed.begin_reply(1); });
}

struct PatchSource {
    std::deque<Patch> queue;
    amph::detail::TalkerText text;
    uint64_t seed = 0;

    void begin_reply(uint64_t next_seed) {
        cancel();
        seed = next_seed;
    }
    void push_text(std::string_view delta, bool end) { text.push(delta, end); }
    bool finished() const { return text.ended() && queue.empty(); }
    std::optional<Patch> next_patch() {
        if (queue.empty()) return std::nullopt;
        auto patch = std::move(queue.front());
        queue.pop_front();
        return patch;
    }
    void cancel() {
        queue.clear();
        text = {};
        seed = 0;
    }
};

// A three-tap CPU probe with the same two-frame lookahead as AudioVAE.
struct Decoder {
    struct State {
        std::deque<float> frames;
        float previous = 0;
    };
    int starts = 0;
    int flushes = 0;
    std::vector<Values> inputs;
    bool corrupt_tail = false;

    State create_stream_state(int64_t frames) {
        require(frames == 4, "wrong stream chunk");
        ++starts;
        return {};
    }
    Audio drain(State & state, size_t keep) {
        Audio audio{{}, 48000};
        while (state.frames.size() > keep) {
            const float future = state.frames.size() > 2 ? state.frames[2] : 0;
            const float sample = (state.previous + 2 * state.frames.front() + future) / 64;
            audio.samples.insert(audio.samples.end(), 1920, sample);
            state.previous = state.frames.front();
            state.frames.pop_front();
        }
        return audio;
    }
    Audio stream_step(const Values & values, int64_t frames, State & state) {
        require(frames == 4 && values.size() == 512, "invalid decoder input");
        inputs.push_back(values);
        for (size_t i = 0; i < 4; ++i) state.frames.push_back(values.at(128 * i));
        return drain(state, 2);
    }
    Audio flush_stream(State & state) {
        ++flushes;
        auto audio = drain(state, 0);
        if (corrupt_tail) audio.samples.at(0) = std::numeric_limits<float>::quiet_NaN();
        return audio;
    }
};

using Stream = amph::detail::VocoderStream<PatchSource, Decoder>;

void soar_euler_cfg() {
    Fixture fixture;
    std::string mean = "1", variance = "4";
    for (int i = 1; i < 128; ++i) {
        mean += ",-2";
        variance += ",9";
    }
    fixture.write("latent_stats.json", "{\"mean\":[" + mean + "],\"var\":[" + variance + "]}");
    auto assets = std::make_shared<dots::DotsAssets>();
    assets->config.dit.hidden_size = 2;
    assets->config.patch_size = 4;
    assets->config.latent_dim = 128;
    assets->latent_stats = amph::detail::read_talker_stats(fixture.bundle, 128);
    dots::DotsLatentCodec codec(assets);
    amph::detail::TalkerHistory history(assets->config, {1, 2}, {-1, 0});
    Stream stream;
    stream.begin_reply(73);
    history.begin(stream.talker.seed, 0);
    rejects("new hidden", [&] { history.request(); });
    history.append_hidden({3, 5});
    const auto request = history.request();
    require(request.seed == 73 && request.rng_offset_blocks == 0 && request.fm_seq_len == 1 &&
            request.num_inference_steps == 10 && request.ode_method == dots::DotsOdeMethod::Euler &&
            request.guidance_scale == 1.2F && request.decode_state && request.use_cached_dit &&
            *request.speaker_condition == Values{1, 2} && *request.sequence == Values{3, 5} &&
            *request.cfg_sequence == Values{-1, 0}, "SOAR seed, CFG, speaker or solver");

    const sampling::TorchCudaSamplingPolicy host{};
    const auto noise = sampling::generate_torch_cuda_tensor_iterator_randn(
        512, request.seed, request.rng_offset_blocks, host, sampling::TorchRandnPrecision::BFloat16);
    modules::FlowSamplerRuntimeConfig config;
    config.latent_shape = {4, 128};
    config.branches = {{"velocity", 1}};
    config.update_rule = modules::FlowSamplerUpdateRule::Euler;
    const float dt = 1.0F / static_cast<float>(request.num_inference_steps);
    config.step_size = dt;
    for (int64_t step = 0; step < request.num_inference_steps; ++step) {
        const float t = static_cast<float>(step) * dt;
        config.schedule.push_back({step, t, t + dt, t, t + dt});
    }
    int evaluations = 0;
    modules::FlowSamplerSingleBranchDenoiserConfig field;
    field.sampler_mode = [](const modules::FlowSamplerStepState &) { return "flow"; };
    field.predict = [&](const modules::FlowSamplerDenoiserInput & input) {
        require(input.state.schedule.index == evaluations &&
                std::abs(input.latent.at(0) - noise.at(0) - evaluations) < 1e-5F, "Euler intermediate state");
        ++evaluations;
        const float conditional = request.sequence->front() + request.speaker_condition->front();
        const float unconditional = request.cfg_sequence->front();
        return Values(512, unconditional + (1 + request.guidance_scale) * (conditional - unconditional));
    };
    modules::FlowSamplerRuntime sampler(std::move(config), modules::make_flow_sampler_single_branch_denoiser(std::move(field)));
    sampler.run_sequence(noise);
    require(evaluations == 10 && sampler.latent().size() == 512, "Euler step count");
    Patch normalized{sampler.latent(), 4, 128};
    for (size_t i = 0; i < 512; ++i) {
        require(std::abs(normalized.values[i] - (noise[i] + 10)) < 1e-5F, "expected integrated CFG velocity 10");
    }
    engine::core::round_f32_to_bf16_in_place(normalized.values);
    history.append_projection(Values(8, 7));
    const auto blocks = sampling::torch_cuda_tensor_iterator_offset_blocks(512, host);
    history.commit(codec.denormalize(normalized), blocks);
    history.append_hidden({6, 4});
    const auto next = history.request();
    require(next.fm_seq_len == 6 && next.rng_offset_blocks == blocks && blocks > 0 &&
            next.decode_state == request.decode_state && next.sequence->at(10) == 6 &&
            next.cfg_sequence->at(10) == -1, "second SOAR unit or RNG continuation");
    stream.talker.queue.push_back(history.previous().back());
    stream.push_text("reply", true);
    require(stream.next_audio().samples.size() == 3840 && stream.vae.inputs.size() == 1, "first patch");
    const auto & input = stream.vae.inputs.front();
    for (size_t i = 0; i < 512; ++i) {
        const float expected = i % 128 == 0 ? normalized.values[i] * 2 + 1 : normalized.values[i] * 3 - 2;
        require(std::isfinite(input.at(i)) && input.at(i) == expected, "latent layout or double denormalization");
    }
    require(stream.next_audio().samples.size() == 3840 && stream.finished() && stream.emitted_samples() == 7680 &&
            stream.vae.inputs.size() == 1 && stream.vae.flushes == 1, "one-patch reply tail");
}

Patch patch(int first) {
    Patch result{Values(512), 4, 128};
    for (size_t i = 0; i < 4; ++i) result.values[128 * i] = static_cast<float>(first) + static_cast<float>(i);
    return result;
}

Values render(bool split) {
    Stream stream;
    stream.begin_reply(19);
    stream.talker.queue.push_back(patch(1));
    if (!split) stream.talker.queue.push_back(patch(5));
    stream.push_text(split ? "a " : "a b", !split);
    auto first = stream.next_audio();
    require(first.sample_rate == 48000 && first.samples.size() == 3840 && stream.emitted_samples() == 3840 &&
            !stream.finished(), "first stable interval");
    if (split) {
        require(stream.next_audio().samples.empty() && stream.next_audio().samples.empty() && !stream.finished() &&
                stream.emitted_samples() == 3840 && stream.vae.inputs.size() == 1 && stream.vae.flushes == 0,
                "text gap replayed or flushed");
        stream.talker.queue.push_back(patch(5));
        stream.push_text("b", true);
    }
    const auto second = stream.next_audio();
    require(second.samples.size() == 7680 && stream.emitted_samples() == 11520 && !stream.finished(),
            "terminal patch lost or flushed prematurely");
    const auto tail = stream.next_audio();
    require(tail.samples.size() == 3840 && stream.finished() && stream.emitted_samples() == 15360 &&
            stream.next_audio().samples.empty() && stream.vae.flushes == 1 && stream.vae.starts == 1 &&
            stream.vae.inputs == std::vector<Values>{patch(1).values, patch(5).values}, "flush or patch replay");
    rejects("no active reply", [&] { stream.push_text("late", true); });
    first.samples.insert(first.samples.end(), second.samples.begin(), second.samples.end());
    first.samples.insert(first.samples.end(), tail.samples.begin(), tail.samples.end());
    return first.samples;
}

void causal_boundaries() {
    const auto joined = render(false);
    require(joined == render(true) && joined.size() == 15360, "split changed audio");
    const Values taps{5, 9, 13, 17, 21, 25, 20, 23};
    for (size_t i = 0; i < joined.size(); ++i) {
        require(std::isfinite(joined[i]) && joined[i] == taps.at(i / 1920) / 64, "causal boundary or padding");
    }
}

void cancel_and_reset() {
    Stream interrupted, other;
    interrupted.begin_reply(8);
    other.begin_reply(9);
    interrupted.talker.queue = {patch(9), patch(13)};
    other.talker.queue = {patch(1)};
    other.push_text("other", true);
    require(interrupted.next_audio().samples.size() == 3840 && other.next_audio().samples.size() == 3840,
            "concurrent streams did not start");
    rejects("already active", [&] { interrupted.begin_reply(7); });
    interrupted.cancel();
    require(interrupted.talker.seed == 0 && interrupted.talker.queue.empty() && interrupted.emitted_samples() == 0 &&
            interrupted.vae.flushes == 0, "cancel retained seed, queue or tail");
    rejects("no active reply", [&] { interrupted.next_audio(); });
    interrupted.begin_reply(17);
    interrupted.talker.queue = {patch(1)};
    interrupted.push_text("new", true);
    require(interrupted.talker.seed == 17 && interrupted.next_audio().samples.at(0) == 5.0F / 64 &&
            interrupted.vae.starts == 2, "new reply inherited state");
    const auto tail = other.next_audio();
    require(tail.samples.size() == 3840 && tail.samples.back() == 11.0F / 64 &&
            interrupted.next_audio().samples == tail.samples && other.finished(), "cross-session cancel");
    interrupted.begin_reply(18);
    interrupted.push_text("<tool_call>hidden</tool_call>", true);
    require(interrupted.talker.text.silent() && interrupted.next_audio().samples.empty() && interrupted.finished() &&
            interrupted.emitted_samples() == 0 && interrupted.vae.flushes == 1, "silent reply emitted stale tail");
    interrupted.begin_reply(19);
    rejects("tool_call", [&] { interrupted.push_text("<tool_call>hidden", true); });
    rejects("no active reply", [&] { interrupted.next_audio(); });
}

void invalid_data() {
    Stream stream;
    auto bad = [&](Patch input, const std::string & error) {
        stream.begin_reply(1);
        stream.talker.queue.push_back(std::move(input));
        rejects(error, [&] { stream.next_audio(); });
        require(stream.vae.inputs.empty() && stream.talker.seed == 0, "invalid patch reached decoder");
    };
    bad({Values(512), 2, 256}, "shape");
    bad({Values(511), 4, 128}, "shape");
    bad({Values(513), 4, 128}, "shape");
    auto input = patch(1);
    input.values.back() = std::numeric_limits<float>::infinity();
    bad(input, "non-finite");
    input.values.back() = 0;
    input.values.front() = std::numeric_limits<float>::quiet_NaN();
    bad(input, "non-finite");
    rejects("rate", [] { amph::detail::validate_vocoder_audio({Values(3840), 24000}, 3840); });
    rejects("count", [] { amph::detail::validate_vocoder_audio({Values(3839), 48000}, 3840); });
    stream.begin_reply(2);
    stream.talker.queue.push_back(patch(1));
    stream.push_text("ok", true);
    require(stream.next_audio().samples.size() == 3840, "valid patch after invalid data");
    stream.vae.corrupt_tail = true;
    rejects("non-finite audio", [&] { stream.next_audio(); });
    rejects("no active reply", [&] { stream.next_audio(); });
    require(stream.vae.flushes == 1 && stream.emitted_samples() == 0, "corrupt tail retried");
}

}  // namespace

int main() {
    try {
        profile_and_weights();
        std::cout << "passed: profile_and_weights\n";
        soar_euler_cfg();
        std::cout << "passed: soar_euler_cfg\n";
        causal_boundaries();
        std::cout << "passed: causal_boundaries\n";
        cancel_and_reset();
        std::cout << "passed: cancel_and_reset\n";
        invalid_data();
        std::cout << "passed: invalid_data\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "amphion_vocoder_test failed: " << error.what() << '\n';
        return 1;
    }
}
