#include "engine/community_models/amphionlive/fusion.h"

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
namespace io = engine::io;
namespace fs = std::filesystem;
using Tokens = amph::FusionTokens;
using Row = std::vector<float>;
using Shape = std::vector<int64_t>;
using Session = amph::detail::FusionDecoder::Session;
constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();

void require(bool ok, const std::string & scenario) {
    if (!ok) throw std::runtime_error(scenario);
}

void near(double actual, double expected, const std::string & scenario) {
    require(std::abs(actual - expected) <= 2e-5, scenario + ": " + std::to_string(actual) +
            " expected " + std::to_string(expected));
}

template<class Operation>
void rejects(const std::string & reason, Operation operation) {
    try {
        operation();
    } catch (const std::runtime_error & e) {
        require(std::string(e.what()).find(reason) != std::string::npos,
                "expected " + reason + ", got " + e.what());
        return;
    }
    throw std::runtime_error("accepted " + reason);
}

struct Decoder {
    int created = 0;
    std::vector<Row> inputs;
    std::vector<int32_t> tokens;
    std::string fault;

    struct Cache final : Session {
        Decoder & owner;
        int64_t steps = 0;
        explicit Cache(Decoder & decoder) : owner(decoder) {}
        void reset() override { throw std::runtime_error("reused cache"); }
        int64_t valid_steps() const noexcept override { return steps; }
        engine::modules::Qwen35DecoderForwardResult prefill_embeddings(const Row &, int64_t) override {
            throw std::runtime_error("unexpected batch");
        }
        Row run_embedding_step(const Row & x) override {
            ++steps;
            owner.inputs.push_back(x);
            if (owner.fault == "decode") throw std::runtime_error("decode failure");
            if (owner.fault == "position") ++steps;
            if (owner.fault == "short") return {1};
            if (owner.fault == "hidden nan") return {nan_value, 0};
            return {2,-1};
        }
    };

    amph::detail::FusionDecoder boundary() {
        return {
            [this](int64_t) {
                ++created;
                return std::make_unique<Cache>(*this);
            },
            [this](const std::vector<int32_t> & ids) {
                require(ids.size() == 1, "token count");
                tokens.push_back(ids.front());
                if (fault == "embedding") return Row{1};
                if (ids.front() == 1) return Row{1,-1};
                return Row{2,-1};
            },
            [this](const Row & h) {
                Row logits(fault == "logits" ? 248319 : 248320);
                logits.back() = fault == "logits nan" ? nan_value : h.at(0);
                return logits;
            }
        };
    }
};

struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("fusion-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    amph::Bundle bundle{};
    Decoder decoder;
    using Entries = std::vector<io::SafeTensorWriteEntry>;
    Entries audio, heads;

    Fixture(bool attention = false, bool yield_audio = false, float bias = 0, float pad = 0,
            bool content_attention = false) {
        require(fs::create_directory(root), "fixture collision");
        root = fs::canonical(root);
        bundle.manifest.descriptor = root / "amphionlive.bundle.json";
        bundle.manifest.thinker.root = "thinker";
        require(fs::create_directory(root / "thinker"), "thinker directory");
        Entries * entries = &audio;
        auto put = [&](const std::string & name, Shape shape, const Row & data) {
            std::vector<unsigned char> bytes(data.size() * sizeof(float));
            std::memcpy(bytes.data(), data.data(), bytes.size());
            entries->push_back({name, "F32", shape, std::move(bytes)});
        };
        auto norm = [&](const std::string & name, int size = 2) {
            put(name + ".weight", {size}, Row(size, 1));
            put(name + ".bias", {size}, Row(size));
        };
        const Row identity{1,0,0,1};
        auto linear = [&](const std::string & name, int out, int in, const Row & data) {
            put(name + ".weight", {out,in}, data);
            put(name + ".bias", {out}, Row(out));
        };
        norm("norm");
        linear("fc1", 2, 2, identity);
        linear("fc2", 2, 2, yield_audio ? Row(4) : identity);
        entries = &heads;
        for (auto name : {"carrier", "user", "up"}) {
            put(std::string("fusion.") + name + "_proj.weight", {2,2}, identity);
        }
        put("fusion.open_user_scale", {}, {.5f});
        put("fusion.residual_scale", {}, {.25f});
        put("fusion.window_pad", {2}, {pad,-pad});
        norm("fusion.norm");
        put("control_embedding.weight", {5,2}, {4,-1,0,0,0,0,0,0,0,0});
        put("control_head.weight", {5,2}, {1,-1,1,0,0,1,2,1,1,2});
        put("control_head.bias", {5}, {.25f,0,0,1,1});
        const std::string y = "audio_yield_head.";
        put(y + "null_hidden", {2}, {0,1});
        norm(y + "audio_proj.0");
        linear(y + "audio_proj.1", 2, 2, identity);
        norm(y + "thinker_proj.0");
        linear(y + "thinker_proj.1", 2, 2, identity);
        norm(y + "readout.0", 4);
        linear(y + "readout.1", 2, 4, {0,0,1,0,0,0,0,0});
        put(y + "readout.3.weight", {1,2}, {yield_audio ? 1.f : 0.f, 0});
        put(y + "readout.3.bias", {1}, {-.5f});
        for (int count : {2,4}) {
            const bool enabled = count == 2 ? attention : yield_audio;
            for (int i = 0; i < count; ++i) {
                const auto p = (count == 2 ? "fusion.window_transformer." : y + "layers.") +
                               std::to_string(i) + ".";
                norm(p + "norm1");
                norm(p + "norm2");
                const bool content = content_attention && count == 2 && i == 0;
                Row qkv{0,0,0,0,0,0,0,0,1,0,0,1};
                Row first(16), second(16);
                if (content) {
                    qkv[0] = qkv[3] = qkv[4] = qkv[7] = 1;
                    first[0] = .5f;
                    second[0] = 2;
                    second[8] = -1;
                }
                linear(p + "qkv", 6, 2, qkv);
                linear(p + "out_proj", 2, 2, enabled || content ? identity : Row(4));
                linear(p + "linear1", 8, 2, first);
                linear(p + "linear2", 2, 8, second);
                Row relative(1 + 36/count);
                if (count == 2) relative.back() = bias;
                put(p + "relative_bias", {1,1 + 36/count}, relative);
            }
        }
        write("audio_proj.safetensors", audio, bundle.tensors.audio_proj);
        write("heads.safetensors", heads, bundle.tensors.heads);
    }

    void write(const std::string & name, const Entries & entries, amph::TensorTable & table) {
        const auto path = root / "thinker" / name;
        io::write_safetensors_file(path, entries);
        bundle.manifest.thinker.files[name] = {"thinker/" + name, fs::file_size(path), std::string(64, 'a')};
        const auto index = io::load_safetensors_index(path);
        table.clear();
        for (const auto & [key, info] : index.tensors) {
            table.emplace(key, amph::Tensor{info, path, index.header_bytes, std::nullopt});
        }
    }

    amph::Fusion model() { return amph::Fusion::synthetic(bundle, decoder.boundary()); }

    ~Fixture() {
        for (const auto & path : {root / "thinker/audio_proj.safetensors", root / "thinker/heads.safetensors",
                                  root / "thinker", root}) {
            std::error_code error;
            fs::remove(path, error);
            if (error) std::cerr << "cleanup: " << error.message() << '\n';
        }
    }
};

amph::PerceptionFrame frame(int64_t i, float amplitude = 1) {
    return {i * 1280, 1280, {amplitude, -amplitude}};
}

void slots_and_yield() {
    Fixture f;
    auto model = f.model();
    auto a = model.create_stream(12);
    auto b = model.create_stream(4);
    rejects("consumed", [&] { a->mark_consumed(); });
    rejects("previous", [&] { a->step(frame(0), Tokens::im_start); });
    auto first = a->step(frame(0));
    require(first.closed && first.frame == 0 && first.user_frame == -1, "leading PCM silence label");
    near(f.decoder.inputs.back()[0], 1.0913380795, "closed first");
    near(f.decoder.inputs.back()[1], -.4086544205, "closed second");
    near(first.yield_logit, 2.75, "real score");
    near(first.yield_probability, .9399133498, "real probability");
    auto opened = a->step(frame(1), Tokens::im_start);
    require(!opened.closed && opened.user_frame == 0, "first reply");
    near(f.decoder.inputs.back()[0], 2.6706693523, "open first");
    near(f.decoder.inputs.back()[1], -1.3293275228, "open second");
    near(opened.yield_logit, -1.25, "null score");
    near(opened.yield_probability, .2227001388, "null probability");
    require(opened.control == std::array<float,5>{3.25f,2,-1,4,1} && opened.logits.back() == 2,
            "raw control and real logits");
    require(b->step(frame(0,0)).closed && f.decoder.inputs.back() == Row{0,0}, "silence independent");
    require(a->step(frame(2), Tokens::pad).closed, "pad closes only this slot");
    require(!a->step(frame(3), Tokens::im_end).closed, "im_end itself open");
    require(a->step(frame(4), 7).closed, "after im_end");
    require(!a->step(frame(5), Tokens::im_start).closed, "second reply");
    a->mark_consumed();
    rejects("consumed", [&] { a->mark_consumed(); });
    rejects("start_sample", [&] { a->step(frame(7)); });
    const auto calls = f.decoder.tokens.size();
    require(!a->step(frame(6)).closed && f.decoder.tokens.size() == calls, "control not token zero");
    near(f.decoder.inputs.back()[0], 4.6706695, "consumed embedding");
    require(a->step(frame(7), 7).closed, "one consumed frame");
    a->reset();
    require(a->step(frame(0)).user_frame == -1 && b->step(frame(1)).frame == 1 && f.decoder.created == 3,
            "fresh session and independent clocks");
}

double ln(double x) { return x / std::sqrt(x*x + 1e-5); }

// Full-sequence scalar oracle for antisymmetric rows, not a streaming KV cache.
std::vector<double> batch(std::vector<double> values, int layers, double far_weight) {
    const int radius = 36/layers;
    for (int l = 0; l < layers; ++l) {
        auto before = values;
        for (int i = 0; i < static_cast<int>(values.size()); ++i) {
            double total = 0, count = 0;
            for (int j = std::max(0, i-radius); j <= i; ++j) {
                const double weight = i-j == radius ? far_weight : 1;
                total += weight * ln(before[j]);
                count += weight;
            }
            values[i] += total / count;
        }
    }
    return values;
}

void causal_window() {
    for (int weight : {1,3}) {
        Fixture f(true, false, std::log(float(weight)));
        auto model = f.model();
        auto stream = model.create_stream(40);
        auto other = model.create_stream(40);
        std::vector<double> values(76);
        values[36] = 1;
        auto expected = batch(values, 2, weight);
        stream->prefill({1});
        other->prefill({1});
        require(stream->frames() == 0, "prefill is not a frame");
        for (int t = 1; t <= 39; ++t) {
            auto step = stream->step(frame(t-1,0));
            auto changed = other->step(frame(t-1,t >= 37 ? 1.f : 0.f));
            near(step.window[0], expected[36+t], "batch window t=" + std::to_string(t));
            near(step.window[1], -expected[36+t], "negative channel");
            if (t <= 36) require(step.window == changed.window, "future suffix affected prefix");
            else require(step.window != changed.window, "suffix not observed");
            if (t == 36 && weight == 1) near(step.window[0], .0525368344, "last impulse");
            if (t == 36 && weight == 3) require(step.window[0] > .14f, "relative bias ignored");
            if (t > 36) near(step.window[0], 0, "impulse expired");
        }
        rejects("position overflow", [&] { stream->step(frame(39)); });
        stream->reset();
        near(stream->step(frame(0,0)).window[0], 0, "reset window");
        rejects("prefill", [&] { stream->prefill({1}); });
    }
    Fixture padded(true, false, 0, 1);
    auto stream = padded.model().create_stream(2);
    std::vector<double> values(36, 1);
    values.push_back(0);
    near(stream->step(frame(0,0)).window[0], batch(values, 2, 1).back(), "learned pad");
    Fixture content(false, false, 0, 0, true);
    auto single = content.model().create_stream(1);
    const auto actual = single->step(frame(0));
    const double raw = ln(1);
    const double z0 = raw * std::erfc(-raw / std::sqrt(2.));
    const double z1 = -raw * std::erfc(raw / std::sqrt(2.));
    const double v = ln((z0-z1)/2);
    const double context = v / (1 + 18 * std::exp(-std::sqrt(2.) * v * v));
    const double ff = .5 * ln((z0-z1)/2 + context);
    const double activation = .5 * ff * std::erfc(-ff / std::sqrt(2.));
    near(actual.window[0], z0 + context + 2*activation, "scaled QK, norm2 and FFN");
    near(actual.window[1], z1 - context - activation, "FFN matrix orientation");
}

void raw_audio_readout() {
    Fixture f(false, true);
    auto model = f.model();
    auto stream = model.create_stream(48);
    auto other = model.create_stream(48);
    stream->prefill({1,1,1});
    std::vector<double> values(42);
    values[0] = ln(1);
    values[2] = ln(-1);
    auto expected = batch(values, 4, 1);
    for (int t = 0; t < 42; ++t) {
        auto input = frame(t, t == 0 ? 1.f : t == 2 ? -1.f : 0.f);
        auto token = t == 1 ? Tokens::im_start : t == 2 ? Tokens::im_end : Tokens::pad;
        auto out = stream->step(input, token);
        auto plain = other->step(input, token);
        near(out.yield_logit, plain.yield_logit, "prefill excluded from yield");
        const bool closed = t != 1 && t != 2;
        const double thinker = ln(closed ? 1.5 : -.5);
        const double x = expected[t] / std::sqrt((thinker*thinker + expected[t]*expected[t])/2 + 1e-5);
        const double gelu = x * .5 * std::erfc(-x / std::sqrt(2.));
        near(out.yield_logit, (closed ? 2.75 : -1.25) + gelu, "raw audio t=" + std::to_string(t));
    }
    stream->reset();
    near(stream->step(frame(0,0)).yield_logit, 2.75, "yield reset");
    rejects("start_sample", [&] { stream->step(frame(0)); });
}

void frame_errors() {
    Fixture f;
    auto model = f.model();
    rejects("capacity", [&] { model.create_stream(0); });
    auto stream = model.create_stream(3);
    rejects("negative", [&] { stream->reset(-1); });
    rejects("position overflow", [&] { stream->prefill({1,2,3,4}); });
    rejects("invalid token", [&] { stream->prefill({1,-1}); });
    rejects("start_sample", [&] { stream->step(frame(1)); });
    for (int n : {-1,0,1281}) {
        rejects("valid_samples", [&] { stream->step({0,n,{1,-1}}); });
    }
    rejects("length", [&] { stream->step({0,1280,{1}}); });
    rejects("non-finite", [&] { stream->step(frame(0,nan_value)); });
    require(stream->frames() == 0 && f.decoder.inputs.empty(), "bad input committed");
    stream->step(frame(0));
    rejects("previous", [&] { stream->step(frame(1),248320); });
    f.decoder.fault = "embedding";
    rejects("token embedding", [&] { stream->step(frame(1),Tokens::im_start); });
    f.decoder.fault.clear();
    require(stream->step(frame(1),7).closed, "failed open committed");
    const auto origin = std::numeric_limits<int64_t>::max() - 1;
    stream->reset(origin);
    rejects("sample overflow", [&] { stream->step({origin,2,{1,-1}}); });
    require(stream->step({origin,1,{1,-1}}).frame == 0, "one-sample tail");
    rejects("after tail", [&] { stream->step(frame(1)); });
}

void decoder_errors() {
    Fixture f;
    auto stream = f.model().create_stream(4);
    for (const auto & [fault, message] : std::map<std::string,std::string>{
             {"short","length: decoder hidden"}, {"hidden nan","non-finite: decoder hidden"},
             {"position","position mismatch"}, {"decode","decode failure"},
             {"logits","length: logits"}, {"logits nan","non-finite: logits"}}) {
        stream->step(frame(0));
        f.decoder.fault = fault;
        rejects(message, [&] { stream->step(frame(1), Tokens::im_start); });
        require(stream->frames() == 1, "partial commit: " + fault);
        f.decoder.fault.clear();
        rejects("reset required", [&] { stream->step(frame(1)); });
        stream->reset();
        require(stream->frames() == 0, "reset failed");
    }
    f.decoder.fault = "decode";
    rejects("decode failure", [&] { stream->prefill({1}); });
    rejects("reset required", [&] { stream->step(frame(0)); });
    f.decoder.fault.clear();
    stream->reset();
    require(stream->step(frame(0)).closed && f.decoder.created == 8, "fresh cache after failure");
}

void binding_errors() {
    Fixture f;
    auto load = [&] { return f.model(); };
    auto & table = f.bundle.tensors.heads;
    auto & tensor = table.at("fusion.up_proj.weight");
    const auto original = tensor;
    tensor.info.dtype = "BF16";
    rejects("invalid tensor", load);
    tensor = original;
    tensor.info.shape = {4};
    rejects("invalid tensor", load);
    tensor = original;
    tensor.info.data_end = std::numeric_limits<size_t>::max();
    rejects("invalid tensor", load);
    tensor = original;
    ++tensor.header_bytes;
    rejects("invalid tensor", load);
    tensor = original;
    tensor.source = "other";
    rejects("invalid tensor", load);
    tensor = original;
    auto node = table.extract("fusion.up_proj.weight");
    node.key() = "fusion.text_rms";
    table.insert(std::move(node));
    rejects("invalid tensor", load);
    f.heads.back().shape = {10,1};
    f.write("heads.safetensors", f.heads, table);
    rejects("invalid shape", load);
    f.heads.back().shape = {1,10};
    std::memcpy(f.heads.back().data.data(), &nan_value, sizeof(float));
    f.write("heads.safetensors", f.heads, table);
    rejects("non-finite", load);
    f.heads.pop_back();
    f.write("heads.safetensors", f.heads, table);
    rejects("missing audio_yield_head.layers.3.relative_bias", load);
    f.audio.front().data.resize(sizeof(float));
    f.write("audio_proj.safetensors", f.audio, f.bundle.tensors.audio_proj);
    rejects("invalid shape or span: norm.weight", load);
}

}  // namespace

int main() {
    try {
        slots_and_yield();
        std::cout << "passed: slots_and_yield\n";
        causal_window();
        std::cout << "passed: causal_window\n";
        raw_audio_readout();
        std::cout << "passed: raw_audio_readout\n";
        frame_errors();
        std::cout << "passed: frame_errors\n";
        decoder_errors();
        std::cout << "passed: decoder_errors\n";
        binding_errors();
        std::cout << "passed: binding_errors\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "amphion_fusion_test failed: " << error.what() << '\n';
        return 1;
    }
}
