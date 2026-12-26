#include "engine/community_models/amphionlive/perception.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

namespace amph = engine::community_models::amphionlive;
namespace asr = engine::models::nemotron_asr;
namespace io = engine::io;
namespace core = engine::core;
namespace fs = std::filesystem;
using Frames = std::vector<amph::PerceptionFrame>;
using Shape = std::vector<int64_t>;

void require(bool ok, const std::string & scenario) {
    if (!ok) throw std::runtime_error(scenario);
}

template<class Operation>
void rejects(const std::string & expected, Operation operation) {
    try {
        operation();
    } catch (const std::runtime_error & e) {
        require(std::string(e.what()).find(expected) != std::string::npos,
                "expected " + expected + ", got " + e.what());
        return;
    }
    throw std::runtime_error("accepted invalid case: " + expected);
}

template<class Add>
void encoder_tensors(int layers, int intermediate, Add add) {
    add("encoder.subsampling.conv_in.weight", {256, 1, 3, 3});
    add("encoder.subsampling.conv_in.bias", {256});
    for (int i = 0; i < 2; ++i) {
        const auto p = "encoder.subsampling.layers." + std::to_string(i);
        add(p + ".depthwise_conv.weight", {256, 1, 3, 3});
        add(p + ".depthwise_conv.bias", {256});
        add(p + ".pointwise_conv.weight", {256, 256, 1, 1});
        add(p + ".pointwise_conv.bias", {256});
    }
    add("encoder.subsampling.linear.weight", {1024, 4352});
    add("encoder.subsampling.linear.bias", {1024});
    for (int i = 0; i < layers; ++i) {
        const auto p = "encoder.layers." + std::to_string(i) + ".";
        for (auto norm : {"norm_out", "norm_feed_forward2", "conv.norm", "norm_conv", "norm_self_att", "norm_feed_forward1"}) {
            add(p + norm + ".weight", {1024});
            add(p + norm + ".bias", {1024});
        }
        for (auto ff : {"feed_forward1.", "feed_forward2."}) {
            add(p + ff + "linear1.weight", {intermediate, 1024});
            add(p + ff + "linear2.weight", {1024, intermediate});
        }
        for (auto proj : {"v_proj", "k_proj", "q_proj", "relative_k_proj", "o_proj"}) {
            add(p + "self_attn." + proj + ".weight", {1024, 1024});
        }
        add(p + "self_attn.bias_v", {8, 128});
        add(p + "self_attn.bias_u", {8, 128});
        add(p + "conv.pointwise_conv1.weight", {2048, 1024, 1});
        add(p + "conv.pointwise_conv2.weight", {1024, 1024, 1});
        add(p + "conv.depthwise_conv.weight", {1024, 1, 9});
    }
}

void check_binding() {
    amph::Bundle bundle{};
    bundle.manifest.descriptor = "fixture/amphionlive.bundle.json";
    auto & role = bundle.manifest.perception;
    role.root = "perception";
    role.revision = "ea30d66debe3740a08b573244286791d423d6b3e";
    io::SafeTensorIndex index;
    index.header_bytes = 131072;
    index.source_path = "fixture/perception/model.safetensors";
    auto & table = bundle.tensors.perception;
    size_t offset = 0;
    encoder_tensors(24, 4096, [&](const std::string & name, Shape dims) {
        size_t size = sizeof(float);
        for (auto dim : dims) size *= dim;
        io::SafeTensorInfo info{name, "F32", dims, offset, offset + size};
        index.tensors.emplace(name, info);
        table.emplace(name, amph::Tensor{info, index.source_path, index.header_bytes, std::nullopt});
        offset += size;
    });
    auto & pin = role.files["model.safetensors"];
    pin = {"perception/model.safetensors", index.header_bytes + offset, std::string(64, 'a')};
    auto validate = [&] { return amph::detail::perception_routes(bundle, index); };
    require(table.size() == 636, "encoder inventory");
    const auto routes = validate();
    const std::string query = "encoder.layers.3.self_attn.q_proj.weight";
    const std::string key = "encoder.layers.3.self_attn.k_proj.weight";
    require(routes.size() == 636 && routes.at(query) == query && routes.at(key) == key, "encoder routes");
    role.revision[0] = '0';
    rejects("invalid role", validate);
    role.revision[0] = 'e';
    auto & tensor = table.at(query);
    const auto original = tensor;
    tensor.source = "fixture/talker/model.safetensors";
    rejects(query, validate);
    tensor = original;
    tensor.info.dtype = "BF16";
    rejects(query, validate);
    tensor = original;
    tensor.info.data_end = std::numeric_limits<size_t>::max();
    rejects(query, validate);
    tensor = original;
    tensor.header_bytes = std::numeric_limits<uint64_t>::max();
    rejects(query, validate);
    tensor = original;
    std::swap(tensor.info.data_begin, table.at(key).info.data_begin);
    std::swap(tensor.info.data_end, table.at(key).info.data_end);
    rejects(query, validate);
    table.at(key).info = index.tensors.at(key);
    tensor = original;
    tensor.info.name = key;
    rejects(query, validate);
    tensor = original;
    const std::string conv = "encoder.layers.23.conv.pointwise_conv1.weight";
    table.at(conv).info.shape = {2048, 1, 1024};
    rejects(conv, validate);
    table.at(conv).info = index.tensors.at(conv);
    --pin.bytes;
    rejects("encoder.layers.23.conv.depthwise_conv.weight", validate);
    ++pin.bytes;
    pin.path = "talker/model.safetensors";
    rejects("manifest entry", validate);
    pin.path = "perception/model.safetensors";
    auto missing = table.extract(query);
    missing.key() = "other." + query;
    table.insert(std::move(missing));
    rejects(query, validate);
}

struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("amphion-perception-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    core::ExecutionContext context{core::BackendConfig{core::BackendType::Cpu, 0, 1}};
    std::shared_ptr<asr::NemotronASRAssets> model = std::make_shared<asr::NemotronASRAssets>();
    std::shared_ptr<const asr::NemotronWeights> weights;

    Fixture() {
        require(fs::create_directory(root), "fixture directory collision");
        auto & config = model->config;
        config.encoder.layers = 1;
        config.encoder.intermediate_size = 16;
        config.num_prompts = 2;
        config.prompt_intermediate_size = 4;
        config.decoder_hidden_size = 2;
        std::vector<io::SafeTensorWriteEntry> entries;
        encoder_tensors(1, 16, [&](const std::string & name, Shape dims) {
            size_t size = 1;
            for (auto dim : dims) size *= dim;
            std::vector<float> values(size);
            if (name == "encoder.subsampling.conv_in.bias") values[0] = 16.f;
            if (name == "encoder.subsampling.conv_in.weight" ||
                name == "encoder.subsampling.layers.0.depthwise_conv.weight" ||
                name == "encoder.subsampling.layers.1.depthwise_conv.weight") values[8] = 1.f;
            if (name == "encoder.subsampling.layers.0.pointwise_conv.weight" ||
                name == "encoder.subsampling.layers.1.pointwise_conv.weight") values[0] = 1.f;
            if (name == "encoder.subsampling.linear.weight") values[1] = 1.f;
            if (name == "encoder.subsampling.linear.bias") values[1] = 1.f;
            if (name == "encoder.layers.0.norm_out.weight" || name == "encoder.layers.0.norm_self_att.weight" ||
                name == "encoder.layers.0.norm_conv.weight" || name == "encoder.layers.0.conv.norm.weight") {
                std::fill(values.begin(), values.end(), 1.f);
            }
            // Uniform attention over valid keys, projecting (channel 0 - channel 3) into channel 2.
            if (name == "encoder.layers.0.self_attn.v_proj.weight" ||
                name == "encoder.layers.0.conv.pointwise_conv1.weight") {
                values[0] = 1.f;
                values[3] = -1.f;
            }
            if (name == "encoder.layers.0.self_attn.o_proj.weight") values[2 * 1024] = 1.f / 32.f;
            // Channel 4 sees the previous frame only, including across a graph switch.
            if (name == "encoder.layers.0.conv.depthwise_conv.weight") values[7] = 1.f;
            if (name == "encoder.layers.0.conv.pointwise_conv2.weight") values[4 * 1024] = 1.f / 32.f;
            std::vector<unsigned char> bytes(size * sizeof(float));
            std::memcpy(bytes.data(), values.data(), bytes.size());
            entries.push_back({name, "F32", dims, std::move(bytes)});
        });
        const auto path = root / "model.safetensors";
        io::write_safetensors_file(path, entries);
        entries.clear();
        model->source = engine::assets::open_tensor_source(path);
        weights = amph::detail::bind_perception_encoder(*model, context);
    }

    ~Fixture() {
        model->source.reset();
        std::error_code error;
        fs::remove(root / "model.safetensors", error);
        if (error) std::cerr << "fixture file cleanup: " << error.message() << '\n';
        fs::remove(root, error);
        if (error) std::cerr << "fixture directory cleanup: " << error.message() << '\n';
    }
};

float silence_peak() {
    const double mean = 1.0 / 1024;
    return static_cast<float>((1 - mean) / std::sqrt(mean * (1 - mean) + 1.e-5));
}

void check_modes(Fixture & f) {
    auto projected = std::make_shared<asr::NemotronWeights>(*f.weights);
    core::BackendWeightStore store(f.context.backend(), core::BackendType::Cpu, "fixture.prompt", 1024 * 1024);
    auto linear = [&](int out, int in, size_t col, float scale, float bias, bool prompt) {
        std::vector<float> matrix(out * in);
        matrix[col] = scale;
        if (prompt) matrix[1025] = 1.f;
        std::vector<float> offsets(out);
        offsets[0] = bias;
        return engine::modules::LinearWeights{
            store.make_f32(core::TensorShape::from_dims({out, in}), std::move(matrix)),
            store.make_f32(core::TensorShape::from_dims({out}), std::move(offsets))};
    };
    projected->encoder.prompt_linear1 = linear(4, 1026, 1, 1.f, 0.f, true);
    projected->encoder.prompt_linear2 = linear(1024, 4, 0, 1.f, 0.f, false);
    projected->encoder.encoder_projector = linear(2, 1024, 0, 2.f, 3.f, false);
    store.upload();
    asr::NemotronFastConformerEncoderRuntime runtime(f.model, projected, f.context, 128 * 1024 * 1024);
    std::vector<asr::NemotronFrontendFeatures> chunks;
    for (int n : {9, 16, 16}) {
        chunks.push_back({std::vector<float>(n * 128, -17.f), n, n, 128});
    }
    chunks[1].values[7 * 128 + 8] = -8.f;
    chunks.back().valid_frames = 8;
    auto state = runtime.make_stream_state();
    std::vector<std::vector<float>> reference;
    for (const auto & chunk : chunks) {
        auto out = runtime.encode_stream_chunk(chunk, 1, 1, state);
        require(out.hidden_size == 2 && out.valid_frames == 2 && out.values.size() == 4 &&
                out.durations.empty() && state.hidden_readback_bytes == 0, "default must return only projected rows");
        reference.push_back(std::move(out.values));
    }
    require(std::abs(reference[0][0] - (2 * silence_peak() + 5)) < .005f && reference[0][1] == 0.f,
            "independent prompt/projector result");
    state = runtime.make_stream_state();
    auto hidden = runtime.make_stream_state();
    auto bad = chunks[0];
    bad.values.pop_back();
    rejects("input shape", [&] { runtime.encode_stream_chunk(bad, asr::NemotronHiddenChunk{2}, 1, hidden); });
    rejects("valid_frames", [&] { runtime.encode_stream_chunk(chunks[0], asr::NemotronHiddenChunk{3}, 1, hidden); });
    for (size_t i = 0; i < chunks.size(); ++i) {
        const int64_t valid = i == 2 ? 1 : 2;
        const auto raw = runtime.encode_stream_chunk(chunks[i], asr::NemotronHiddenChunk{valid}, 1, hidden);
        const auto out = runtime.encode_stream_chunk(chunks[i], 1, 1, state);
        require(raw.hidden_size == 1024 && raw.frames == valid && raw.valid_frames == valid &&
                raw.values.size() == static_cast<size_t>(valid * 1024), "hidden width or padded tail");
        require(hidden.hidden_readback_bytes == raw.values.size() * sizeof(float) && state.hidden_readback_bytes == 0,
                "unexpected hidden readback size");
        require(out.values == reference[i] && out.values.size() == 4 && out.hidden_size == 2,
                "default projection changed after hidden read");
        require(hidden.backend_cache_owner != state.backend_cache_owner, "shared caches between modes");
        if (i == 0) {
            require(std::abs(raw.values[1] - silence_peak()) < .002f, "pre-prompt layer norm");
            rejects("mode mismatch", [&] { runtime.encode_stream_chunk(chunks[1], 1, 1, hidden); });
            rejects("mode mismatch", [&] { runtime.encode_stream_chunk(chunks[1], asr::NemotronHiddenChunk{2}, 1, state); });
        }
    }
    require(hidden.attention_seen_frames == 5 && hidden.attention_cached_frames == 5 &&
            state.attention_seen_frames == 6, "tail advanced valid cache count incorrectly");
    rejects("padded tail", [&] { runtime.encode_stream_chunk(chunks[1], asr::NemotronHiddenChunk{2}, 1, hidden); });
}

Frames run(amph::detail::PerceptionStream & stream, const std::vector<float> & samples, size_t step) {
    Frames frames;
    auto append = [&](Frames batch) {
        for (auto & frame : batch) {
            const auto start = static_cast<int64_t>(frames.size()) * 1280;
            require(frame.start_sample == start &&
                    frame.valid_samples == std::min<int64_t>(1280, static_cast<int64_t>(samples.size()) - start) &&
                    frame.hidden.size() == 1024 &&
                    std::all_of(frame.hidden.begin(), frame.hidden.end(), [](float x) { return std::isfinite(x); }),
                    "timestamp, length or nonfinite hidden frame, step " + std::to_string(step));
            frames.push_back(std::move(frame));
        }
    };
    for (size_t start = 0; start < samples.size(); start += step) {
        const size_t end = std::min(start + step, samples.size());
        append(stream.push({16000, 1, static_cast<int64_t>(start),
                            std::vector<float>(samples.begin() + start, samples.begin() + end)}));
        require(frames.size() == 2 * (end / 2560), "right context delay at " + std::to_string(end));
    }
    append(stream.finish());
    require(frames.size() == (samples.size() + 1279) / 1280, "duplicate or missing EOF frame");
    return frames;
}

void same(const Frames & expected, const Frames & actual) {
    require(!expected.empty() && actual.size() == expected.size(), "empty or unequal frame count");
    for (size_t i = 0; i < expected.size(); ++i) {
        require(expected[i].hidden == actual[i].hidden && expected[i].start_sample == actual[i].start_sample &&
                expected[i].valid_samples == actual[i].valid_samples, "chunk boundary changed frame " + std::to_string(i));
    }
}

void check_stream(Fixture & f) {
    rejects("missing Bundle", [&] { amph::Perception invalid(nullptr, f.context); });
    std::vector<float> silence(5121);
    auto impulse = silence;
    impulse[1280] = 1.f;
    Frames quiet;
    Frames signal;
    {
        amph::detail::PerceptionStream stream(f.model, f.weights, f.context);
        quiet = run(stream, silence, 2560);
        for (const auto & frame : quiet) {
            require(std::abs(frame.hidden[1] - silence_peak()) < .002f &&
                    std::abs(frame.hidden[0] + silence_peak() / 1023) < .0001f, "silence layer norm mismatch");
        }
        stream.reset();
        signal = run(stream, impulse, 2560);
        require(signal[1].hidden[0] > 1.f && signal[0].hidden[2] > 1.f && signal[2].hidden[2] > 1.f,
                "impulse, right context or KV history missing");
        require(signal[2].hidden[4] > 1.f && signal[3].hidden[4] == signal[3].hidden[3],
                "convolution cache did not carry exactly one frame");
        const auto ratio = [](const amph::PerceptionFrame & frame) {
            return (frame.hidden[2] - frame.hidden[3]) / (frame.hidden[1] - frame.hidden[3]);
        };
        require(std::abs(ratio(signal[4]) - ratio(signal[0]) * 2.f / 5.f) < .0001f,
                "padded sixth key affected five-frame attention");
        for (size_t step : {1, 1279, 1280, 2560}) {
            stream.reset();
            same(quiet, run(stream, silence, step));
            stream.reset();
            same(signal, run(stream, impulse, step));
        }
        for (size_t length : {1, 1279, 1280, 1281, 2559, 2560, 3840, 5120}) {
            stream.reset();
            run(stream, std::vector<float>(length), 1279);
        }
        stream.reset();
        require(stream.push({16000, 1, 0, {}}).empty(), "empty push advanced time");
        rejects("non-contiguous", [&] { stream.push({16000, 1, 1, {0.f}}); });
        rejects("mono", [&] { stream.push({16000, 2, 0, {0.f, 0.f}}); });
        rejects("16000", [&] { stream.push({8000, 1, 0, {0.f}}); });
        require(stream.finish().empty(), "empty EOF emitted audio");
        rejects("EOF", [&] { stream.finish(); });
        rejects("EOF", [&] { stream.push({16000, 1, 0, {0.f}}); });
        const auto origin = std::numeric_limits<int64_t>::max() - 1;
        stream.reset(origin);
        rejects("overflow", [&] { stream.push({16000, 1, origin, {0.f, 0.f}}); });
        require(stream.push({16000, 1, origin, {0.f}}).empty(), "one sample emitted before EOF");
        auto last = stream.finish();
        require(last.size() == 1 && last[0].start_sample == origin && last[0].valid_samples == 1,
                "absolute timestamp near overflow");
    }
    amph::detail::PerceptionStream fresh(f.model, f.weights, f.context);
    same(signal, run(fresh, impulse, 1279));
}

}  // namespace

int main() {
    try {
        check_binding();
        std::cout << "passed: check_binding\n";
        Fixture fixture;
        check_modes(fixture);
        std::cout << "passed: check_modes\n";
        check_stream(fixture);
        std::cout << "passed: check_stream\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "amphion_perception_test failed: " << e.what() << '\n';
        return 1;
    }
}
