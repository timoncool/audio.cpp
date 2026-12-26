#include "engine/community_models/amphionlive/fusion.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace engine::community_models::amphionlive {
namespace {

using Row = std::vector<float>;
using Shape = std::vector<int64_t>;
constexpr size_t history_limit = 36;
constexpr int32_t vocabulary = 248320;

void check(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error("AmphionLive fusion: " + message);
}

void validate(const Row & values, size_t size, const std::string & name) {
    check(values.size() == size, "wrong length: " + name);
    check(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }),
          "non-finite: " + name);
}

struct Norm {
    Row weight, bias;

    Row operator()(const Row & x) const {
        const double mean = std::accumulate(x.begin(), x.end(), 0.0) / x.size();
        double sum = 0;
        for (float v : x) sum += (v - mean) * (v - mean);
        const double scale = 1 / std::sqrt(sum / x.size() + 1e-5);
        Row out(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            out[i] = static_cast<float>((x[i] - mean) * scale * weight[i] + bias[i]);
        }
        return out;
    }
};

struct Linear {
    Row weight, bias;

    Row operator()(const Row & x) const {
        const auto rows = static_cast<int64_t>(weight.size() / x.size());
        Row out(rows);
#ifdef _OPENMP
#pragma omp parallel for if(rows >= 1024)
#endif
        for (int64_t i = 0; i < rows; ++i) {
            const float * row = weight.data() + i * x.size();
            double sum = bias.empty() ? 0 : bias[i];
            for (size_t j = 0; j < x.size(); ++j) sum += static_cast<double>(row[j]) * x[j];
            out[i] = static_cast<float>(sum);
        }
        validate(out, rows, "linear");
        return out;
    }
};

Row gelu(Row x) {
    for (float & v : x) v = .5f * v * (1.f + std::erf(v / std::sqrt(2.f)));
    return x;
}

void add(Row & x, const Row & y, float scale = 1.f) {
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i] * scale;
}

struct Layer {
    Norm norm1, norm2;
    Linear qkv, out, first, second;
    Row relative;
};

class Reader {
public:
    Reader(const Bundle & bundle, const TensorTable & table, const std::string & file)
        : table_(table) {
        const auto & role = bundle.manifest.thinker;
        const auto it = role.files.find(file);
        check(!role.root.empty() && it != role.files.end() && it->second.path == role.root + "/" + file,
              "invalid Thinker member: " + file);
        const auto relative = std::filesystem::u8path(it->second.path);
        const auto path = bundle.manifest.descriptor.parent_path() / relative;
        check(!relative.has_root_path() && relative.lexically_normal() == relative && *relative.begin() != ".." &&
              std::filesystem::canonical(path) == path && std::filesystem::file_size(path) == it->second.bytes,
              "invalid source: " + file);
        input_.open(path, std::ios::binary);
        uint64_t length = 0;
        check(bool(input_.read(reinterpret_cast<char *>(&length), 8)) && length > 0 &&
              length <= 8 * 1024 * 1024 && length + 8 <= it->second.bytes, "invalid header: " + file);
        index_ = io::load_safetensors_index(path);
        check(index_.header_bytes == length + 8 && index_.tensors.size() == table.size(), "invalid index: " + file);
        payload_ = it->second.bytes - index_.header_bytes;
        std::vector<std::pair<size_t, size_t>> spans;
        for (const auto & [key, tensor] : table) {
            const auto & info = tensor.info;
            const auto original = index_.tensors.find(key);
            check(original != index_.tensors.end() && info.name == key && tensor.source == path &&
                  tensor.header_bytes == index_.header_bytes && !tensor.scale && info.dtype == "F32" &&
                  original->second.dtype == info.dtype && original->second.shape == info.shape &&
                  original->second.data_begin == info.data_begin && original->second.data_end == info.data_end &&
                  info.data_begin < info.data_end && info.data_end <= payload_, "invalid tensor: " + key);
            spans.emplace_back(info.data_begin, info.data_end);
        }
        std::sort(spans.begin(), spans.end());
        size_t end = 0;
        for (const auto & span : spans) {
            check(span.first == end, "gap or overlap: " + file);
            end = span.second;
        }
        check(end == payload_, "wrong payload: " + file);
    }

    Row read(const std::string & name, const Shape & shape) {
        const auto it = table_.find(name);
        check(it != table_.end(), "missing " + name);
        const auto & info = it->second.info;
        size_t bytes = sizeof(float);
        for (auto dim : shape) bytes *= dim;
        check(info.shape == shape && info.data_end - info.data_begin == bytes, "invalid shape or span: " + name);
        Row values(bytes / sizeof(float));
        input_.seekg(static_cast<std::streamoff>(index_.header_bytes + info.data_begin));
        check(bool(input_.read(reinterpret_cast<char *>(values.data()), bytes)), "short read: " + name);
        validate(values, bytes / sizeof(float), name);
        ++count_;
        return values;
    }

    Norm norm(const std::string & name, int64_t width) {
        return {read(name + ".weight", {width}), read(name + ".bias", {width})};
    }

    Linear linear(const std::string & name, int64_t out, int64_t in, bool biased = true) {
        return {read(name + ".weight", {out, in}), biased ? read(name + ".bias", {out}) : Row{}};
    }

    std::vector<Layer> layers(const std::string & prefix, int count, int64_t d, int64_t heads) {
        std::vector<Layer> result;
        for (int i = 0; i < count; ++i) {
            const auto p = prefix + std::to_string(i) + ".";
            result.push_back({norm(p + "norm1", d), norm(p + "norm2", d), linear(p + "qkv", 3*d, d),
                linear(p + "out_proj", d, d), linear(p + "linear1", 4*d, d), linear(p + "linear2", d, 4*d),
                read(p + "relative_bias", {heads, 1 + 36 / count})});
        }
        return result;
    }

    void finish() const { check(count_ == table_.size(), "unexpected tensor"); }

private:
    const TensorTable & table_;
    io::SafeTensorIndex index_;
    std::ifstream input_;
    uint64_t payload_;
    size_t count_ = 0;
};

// Each cached layer input depends only on earlier rows within its receptive
// field. The two 18-step (or four 9-step) cones never reach beyond 36 rows.
struct WindowRow {
    Row input;
    std::vector<Row> qkv;
    Row output;
};
using History = std::vector<WindowRow>;

WindowRow advance(Row input, const History & history, const std::vector<Layer> & layers, size_t heads) {
    validate(input, input.size(), "window input");
    WindowRow next{std::move(input), {}, {}};
    Row x = next.input;
    const size_t d = x.size(), width = d / heads;
    const size_t lookback = history_limit / layers.size();
    const size_t count = 1 + std::min(lookback, history.size());
    for (size_t l = 0; l < layers.size(); ++l) {
        const auto & layer = layers[l];
        next.qkv.push_back(layer.qkv(layer.norm1(x)));
        const auto & current = next.qkv.back();
        auto source = [&](size_t distance) -> const Row & {
            return distance ? history[history.size() - distance].qkv[l] : current;
        };
        Row attention(d);
        for (size_t h = 0; h < heads; ++h) {
            const size_t begin = h * width;
            std::vector<double> scores(count);
            for (size_t r = 0; r < count; ++r) {
                const auto & kv = source(r);
                double dot = 0;
                for (size_t j = begin; j < begin + width; ++j) dot += double(current[j]) * kv[d+j];
                scores[r] = dot / std::sqrt(double(width)) + layer.relative[h * (lookback + 1) + r];
            }
            const double peak = *std::max_element(scores.begin(), scores.end());
            double sum = 0;
            for (double & score : scores) {
                score = std::exp(score - peak);
                sum += score;
            }
            for (size_t j = begin; j < begin + width; ++j) {
                double total = 0;
                for (size_t r = 0; r < count; ++r) total += scores[r] * source(r)[2*d+j];
                attention[j] = static_cast<float>(total / sum);
            }
        }
        add(x, layer.out(attention));
        add(x, layer.second(gelu(layer.first(layer.norm2(x)))));
        validate(x, d, "transformer");
    }
    next.output = std::move(x);
    return next;
}

void commit(History & history, WindowRow row) {
    if (history.size() == history_limit) history.erase(history.begin());
    history.push_back(std::move(row));
}

}  // namespace

struct detail::FusionWeights {
    int64_t width, hidden, heads;
    Norm raw_norm, window_norm, audio_norm, thinker_norm, readout_norm;
    Linear fc1, fc2, carrier, user, up, control, audio, thinker, readout1, readout2;
    Row consumed, null_hidden;
    float open_scale, residual_scale;
    std::vector<Layer> fusion_layers, yield_layers;
    WindowRow padding;

    FusionWeights(const Bundle & bundle, bool miniature)
        : width(miniature ? 2 : PerceptionFrame::width), hidden(miniature ? 2 : 4096), heads(miniature ? 1 : 8) {
        if (!miniature) detail::validate_payload_pins(bundle.manifest);
        Reader proj(bundle, bundle.tensors.audio_proj, "audio_proj.safetensors");
        raw_norm = proj.norm("norm", width);
        fc1 = proj.linear("fc1", hidden, width);
        fc2 = proj.linear("fc2", hidden, hidden);
        proj.finish();
        Reader reader(bundle, bundle.tensors.heads, "heads.safetensors");
        carrier = reader.linear("fusion.carrier_proj", width, hidden, false);
        user = reader.linear("fusion.user_proj", width, hidden, false);
        up = reader.linear("fusion.up_proj", hidden, width, false);
        open_scale = reader.read("fusion.open_user_scale", {})[0];
        residual_scale = reader.read("fusion.residual_scale", {})[0];
        window_norm = reader.norm("fusion.norm", width);
        fusion_layers = reader.layers("fusion.window_transformer.", 2, width, heads);
        control = reader.linear("control_head", 5, hidden);
        consumed = reader.read("control_embedding.weight", {5, hidden});
        consumed.resize(hidden);
        const std::string y = "audio_yield_head.";
        null_hidden = reader.read(y + "null_hidden", {hidden});
        audio_norm = reader.norm(y + "audio_proj.0", width);
        audio = reader.linear(y + "audio_proj.1", width, width);
        yield_layers = reader.layers(y + "layers.", 4, width, heads);
        thinker_norm = reader.norm(y + "thinker_proj.0", hidden);
        thinker = reader.linear(y + "thinker_proj.1", width, hidden);
        readout_norm = reader.norm(y + "readout.0", 2*width);
        readout1 = reader.linear(y + "readout.1", width, 2*width);
        readout2 = reader.linear(y + "readout.3", 1, width);
        // Identical learned pads give identical values under every causal softmax.
        padding = advance(reader.read("fusion.window_pad", {width}), {}, fusion_layers, heads);
        reader.finish();
    }

    WindowRow fuse(Row & base, const Row * projected, bool closed, const History & history) const {
        auto z = carrier(base);
        if (projected) add(z, user(*projected));
        auto next = advance(std::move(z), history, fusion_layers, heads);
        if (projected && !closed) add(base, *projected, open_scale);
        add(base, up(window_norm(next.output)), residual_scale);
        validate(base, hidden, "fused embedding");
        return next;
    }

    float yield_score(const Row & h, const Row & context, float control_zero) const {
        auto joined = thinker(thinker_norm(h));
        joined.insert(joined.end(), context.begin(), context.end());
        const float logit = control_zero + readout2(gelu(readout1(readout_norm(joined))))[0];
        check(std::isfinite(logit), "non-finite yield");
        return logit;
    }
};

class FusionStream::Impl {
public:
    std::shared_ptr<const detail::FusionWeights> weights;
    detail::FusionDecoder decoder;
    int64_t capacity;
    std::unique_ptr<detail::FusionDecoder::Session> session;
    History fusion, audio;
    int64_t position = 0, frames = 0, expected = 0;
    bool open = false, consumed = false, terminal = false, failed = false;

    Impl(std::shared_ptr<const detail::FusionWeights> shared, detail::FusionDecoder boundary,
         int64_t limit, int64_t origin)
        : weights(std::move(shared)), decoder(std::move(boundary)), capacity(limit) {
        check(limit > 0 && limit <= std::numeric_limits<int32_t>::max(), "invalid capacity");
        reset(origin);
    }

    void reset(int64_t origin) {
        check(origin >= 0, "negative origin");
        History pads(history_limit, weights->padding);
        audio.reserve(history_limit);
        auto fresh = decoder.create_session(capacity);
        check(fresh && fresh->valid_steps() == 0, "invalid new session");
        session = std::move(fresh);
        fusion.swap(pads);
        audio.clear();
        position = frames = 0;
        expected = origin;
        open = consumed = terminal = failed = false;
    }

    void ready() const {
        check(!failed, "reset required");
        check(!terminal, "frame after tail");
        check(position < capacity, "position overflow");
    }

    Row decode(const Row & embedding, int64_t step) {
        // A throw after entering the decoder can leave KV/recurrent state dirty.
        failed = true;
        auto hidden = session->run_embedding_step(embedding);
        validate(hidden, weights->hidden, "decoder hidden");
        check(session->valid_steps() == step + 1, "decoder position mismatch");
        return hidden;
    }
};

Fusion::Fusion(const Bundle & bundle, Backbone & backbone)
    : Fusion(bundle, {
        [&backbone](int64_t n) { return backbone.create_session(n); },
        [&backbone](const std::vector<int32_t> & ids) { return backbone.token_embeddings(ids); },
        [&backbone](const Row & hidden) { return backbone.logits(hidden); }
    }, false) {}

Fusion::Fusion(const Bundle & bundle, detail::FusionDecoder decoder, bool miniature)
    : weights_(std::make_shared<detail::FusionWeights>(bundle, miniature)), decoder_(std::move(decoder)) {}

Fusion Fusion::synthetic(const Bundle & bundle, detail::FusionDecoder decoder) {
    return Fusion(bundle, std::move(decoder), true);
}

std::unique_ptr<FusionStream> Fusion::create_stream(int64_t capacity, int64_t origin) const {
    return std::unique_ptr<FusionStream>(new FusionStream(
        std::make_unique<FusionStream::Impl>(weights_, decoder_, capacity, origin)));
}

FusionStream::FusionStream(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
FusionStream::~FusionStream() = default;

void FusionStream::reset(int64_t origin) { impl_->reset(origin); }
int64_t FusionStream::frames() const noexcept { return impl_->frames; }

void FusionStream::mark_consumed() {
    impl_->ready();
    check(impl_->frames > 0 && !impl_->consumed, "invalid consumed marker");
    impl_->consumed = true;
}

void FusionStream::prefill(const std::vector<int32_t> & tokens) {
    auto & state = *impl_;
    state.ready();
    check(state.frames == 0 && !tokens.empty(), "invalid prefill");
    check(tokens.size() <= static_cast<size_t>(state.capacity - state.position), "position overflow");
    for (auto token : tokens) check(token >= 0 && token < vocabulary, "invalid token");
    auto history = state.fusion;
    auto position = state.position;
    const auto & w = *state.weights;
    for (auto token : tokens) {
        auto text = state.decoder.token_embeddings({token});
        validate(text, w.hidden, "prefill embedding");
        auto row = w.fuse(text, nullptr, false, history);
        state.decode(text, position);
        commit(history, std::move(row));
        ++position;
    }
    state.fusion.swap(history);
    state.position = position;
    state.failed = false;
}

FusionResult FusionStream::step(const PerceptionFrame & input, int32_t previous) {
    auto & state = *impl_;
    state.ready();
    const auto & w = *state.weights;
    check(input.start_sample == state.expected, "non-contiguous start_sample");
    check(input.valid_samples > 0 && input.valid_samples <= PerceptionFrame::samples, "invalid valid_samples");
    check(state.expected <= std::numeric_limits<int64_t>::max() - input.valid_samples, "sample overflow");
    validate(input.hidden, w.width, "perception hidden");
    check(previous >= 0 && previous < vocabulary && (state.frames || previous == FusionTokens::pad),
          "invalid previous token");
    const bool open = state.open || previous == FusionTokens::im_start;
    const bool closed = !(open || state.consumed) || (previous == FusionTokens::pad && !state.consumed);
    const auto u = w.fc2(gelu(w.fc1(w.raw_norm(input.hidden))));
    Row fused = closed ? u : state.consumed ? w.consumed : state.decoder.token_embeddings({previous});
    validate(fused, w.hidden, "token embedding");
    auto window = w.fuse(fused, &u, closed, state.fusion);
    auto audio = advance(w.audio(w.audio_norm(input.hidden)), state.audio, w.yield_layers, w.heads);
    auto h = state.decode(fused, state.position);
    FusionResult result{};
    result.frame = state.frames;
    result.user_frame = state.frames - 1;
    result.closed = closed;
    result.window = window.output;
    result.logits = state.decoder.logits(h);
    validate(result.logits, vocabulary, "logits");
    const auto control = w.control(h);
    std::copy(control.begin(), control.end(), result.control.begin());
    result.yield_logit = w.yield_score(h, audio.output, control[0]);
    if (!closed) {
        result.yield_logit = w.yield_score(w.null_hidden, audio.output, w.control(w.null_hidden)[0]);
    }
    result.yield_probability = static_cast<float>(1.0 / (1.0 + std::exp(-double(result.yield_logit))));

    commit(state.fusion, std::move(window));
    commit(state.audio, std::move(audio));
    state.open = open && previous != FusionTokens::im_end && !state.consumed;
    state.consumed = false;
    state.expected += input.valid_samples;
    state.terminal = input.valid_samples < PerceptionFrame::samples;
    ++state.frames;
    ++state.position;
    state.failed = false;
    return result;
}

}  // namespace engine::community_models::amphionlive
