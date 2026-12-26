#include "engine/community_models/amphionlive/perception.h"

#include "engine/framework/io/sha256.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::community_models::amphionlive {
namespace {

namespace fs = std::filesystem;
namespace asr = models::nemotron_asr;
namespace binding = modules::binding;
constexpr int64_t pair_samples = 2 * PerceptionFrame::samples;
constexpr int64_t lookahead = 1;
constexpr char checkpoint[] = "model.safetensors";

void check(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error("AmphionLive perception: " + message);
}

const FilePin & member(const Manifest & manifest, const std::string & name) {
    const auto & role = manifest.perception;
    const auto it = role.files.find(name);
    check(role.revision == "ea30d66debe3740a08b573244286791d423d6b3e" && !role.root.empty() &&
          role.root != manifest.thinker.root && role.root != manifest.talker.root &&
          it != role.files.end() && it->second.path == role.root + "/" + name &&
          it->second.bytes > 0 && it->second.sha256.size() == 64, "invalid role or manifest entry: " + name);
    return it->second;
}

fs::path member_path(const Manifest & manifest, const FilePin & pin) {
    const auto relative = fs::u8path(pin.path);
    const auto path = manifest.descriptor.parent_path() / relative;
    check(!relative.has_root_path() && relative.lexically_normal() == relative &&
          *relative.begin() != ".." && fs::canonical(path) == path && fs::is_regular_file(path) &&
          fs::hard_link_count(path) == 1 && fs::file_size(path) == pin.bytes, "invalid member: " + pin.path);
    return path;
}

io::json::Value sidecar(const Manifest & manifest, const std::string & name) {
    const auto & pin = member(manifest, name);
    check(pin.bytes <= 4 * 1024 * 1024, "oversized " + name);
    std::ifstream file(member_path(manifest, pin), std::ios::binary);
    std::string bytes(static_cast<size_t>(pin.bytes), '\0');
    check(bool(file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))), "short read: " + name);
    io::Sha256 hash;
    hash.update(bytes);
    check(hash.hex() == pin.sha256, "changed " + name);
    return io::json::parse(bytes);
}

void validate_profile(const Manifest & manifest) {
    const auto config = sidecar(manifest, "config.json");
    const auto processor = sidecar(manifest, "processor_config.json");
    const auto & encoder = config.require("encoder_config");
    const auto & frontend = processor.require("feature_extractor");
    const asr::NemotronConfig profile;
    const auto & enc = profile.encoder;
    const auto & mel = profile.frontend;
    check(io::json::require_string(config, "model_type") == "nemotron3_5_asr", "wrong model_type");
    auto expect = [](const io::json::Value & object, const std::string & field, int64_t value) {
        check(object.require(field).as_number() == static_cast<double>(value), "wrong " + field);
    };
    expect(encoder, "hidden_size", PerceptionFrame::width);
    expect(encoder, "intermediate_size", enc.intermediate_size);
    expect(encoder, "num_hidden_layers", enc.layers);
    expect(encoder, "num_attention_heads", enc.heads);
    expect(encoder, "num_key_value_heads", enc.kv_heads);
    expect(encoder, "conv_kernel_size", enc.conv_kernel);
    expect(encoder, "sliding_window", 57);
    check(io::json::require_i64(encoder, "max_position_embeddings") >= 58, "insufficient max_position_embeddings");
    expect(encoder, "subsampling_factor", enc.subsampling_factor);
    expect(encoder, "subsampling_conv_channels", enc.subsampling_channels);
    expect(encoder, "subsampling_conv_kernel_size", enc.subsampling_kernel);
    expect(encoder, "subsampling_conv_stride", enc.subsampling_stride);
    for (const auto * object : {&encoder, &processor}) {
        const auto & choices = object->require("supported_num_lookahead_tokens").as_array();
        check(std::any_of(choices.begin(), choices.end(), [](const auto & v) { return v.as_number() == lookahead; }),
              "missing 1 in supported_num_lookahead_tokens");
    }
    expect(frontend, "sampling_rate", LocalProfile::input_rate);
    expect(frontend, "feature_size", mel.feature_size);
    expect(frontend, "n_fft", mel.n_fft);
    expect(frontend, "win_length", mel.win_length);
    expect(frontend, "hop_length", mel.hop_length);
    check(io::json::require_f32(frontend, "preemphasis") == mel.preemphasis, "wrong preemphasis");
}

}  // namespace

std::shared_ptr<const asr::NemotronWeights> detail::bind_perception_encoder(
    const asr::NemotronASRAssets & model, core::ExecutionContext & context) {
    check(model.source != nullptr, "missing model.safetensors");
    const auto & source = *model.source;
    const auto & enc = model.config.encoder;
    const auto hidden = enc.hidden_size;
    const auto channels = enc.subsampling_channels;
    const auto kernel = enc.subsampling_kernel;
    constexpr auto storage = assets::TensorStorageType::Native;
    auto weights = std::make_shared<asr::NemotronWeights>();
    weights->store = std::make_shared<core::BackendWeightStore>(
        context.backend(), context.backend_type(), "amphionlive.perception", 8 * 1024 * 1024);
    auto & store = *weights->store;
    auto & sub = weights->encoder.subsampling;
    sub.conv_in = binding::conv2d_from_source(store, source, "encoder.subsampling.conv_in", storage,
                                               channels, 1, kernel, kernel, true);
    sub.layers.resize(2);
    for (size_t i = 0; i < sub.layers.size(); ++i) {
        const auto prefix = "encoder.subsampling.layers." + std::to_string(i);
        sub.layers[i].depthwise = binding::conv2d_from_source(
            store, source, prefix + ".depthwise_conv", storage, channels, 1, kernel, kernel, true);
        sub.layers[i].pointwise = binding::conv2d_from_source(
            store, source, prefix + ".pointwise_conv", storage, channels, channels, 1, 1, true);
    }
    sub.linear = binding::linear_from_source(store, source, "encoder.subsampling.linear", storage, hidden,
        channels * (model.config.frontend.feature_size / enc.subsampling_factor + 1), true);
    weights->encoder.layers.resize(static_cast<size_t>(enc.layers));
    for (size_t i = 0; i < weights->encoder.layers.size(); ++i) {
        auto & layer = weights->encoder.layers[i];
        const auto prefix = "encoder.layers." + std::to_string(i) + ".";
        auto norm = [&](const std::string & name) {
            return binding::norm_from_source(store, source, prefix + name, hidden);
        };
        layer.norm_feed_forward1 = norm("norm_feed_forward1");
        layer.norm_self_att = norm("norm_self_att");
        layer.norm_conv = norm("norm_conv");
        layer.conv_norm = norm("conv.norm");
        layer.norm_feed_forward2 = norm("norm_feed_forward2");
        layer.norm_out = norm("norm_out");
        auto feed_forward = [&](const std::string & name, modules::LinearWeights & first, modules::LinearWeights & second) {
            first = binding::linear_from_source(store, source, prefix + name + ".linear1", storage,
                                                enc.intermediate_size, hidden, false);
            second = binding::linear_from_source(store, source, prefix + name + ".linear2", storage,
                                                 hidden, enc.intermediate_size, false);
        };
        feed_forward("feed_forward1", layer.ff1_linear1, layer.ff1_linear2);
        feed_forward("feed_forward2", layer.ff2_linear1, layer.ff2_linear2);
        const auto attn = prefix + "self_attn.";
        auto & relative = layer.self_attn;
        relative.attention = binding::attention_from_source(
            store, source, attn + "q_proj", attn + "k_proj", attn + "v_proj", attn + "o_proj",
            storage, hidden, hidden, hidden, false, false);
        relative.pos_weight = store.load_tensor(source, attn + "relative_k_proj.weight", storage, {hidden, hidden});
        relative.pos_bias_u = store.load_f32_tensor(source, attn + "bias_u", {enc.heads, hidden / enc.heads});
        relative.pos_bias_v = store.load_f32_tensor(source, attn + "bias_v", {enc.heads, hidden / enc.heads});
        auto pointwise = [&](const std::string & name, int64_t out) {
            return store.load_tensor_as_shape(source, prefix + name, storage, {out, hidden, 1},
                                               core::TensorShape::from_dims({out, hidden}));
        };
        layer.conv_pointwise1.weight = pointwise("conv.pointwise_conv1.weight", 2 * hidden);
        layer.conv_depthwise = binding::depthwise_conv1d_from_source(
            store, source, prefix + "conv.depthwise_conv", storage, hidden, enc.conv_kernel, false);
        layer.conv_pointwise2.weight = pointwise("conv.pointwise_conv2.weight", hidden);
    }
    store.upload();
    source.release_storage();
    return weights;
}

std::unordered_map<std::string, std::string> detail::perception_routes(
    const Bundle & bundle, const io::SafeTensorIndex & index) {
    std::unordered_map<std::string, std::string> routes;
    const auto & pin = member(bundle.manifest, checkpoint);
    const auto path = bundle.manifest.descriptor.parent_path() / fs::u8path(pin.path);
    check(index.source_path == path && index.header_bytes > 8 && index.header_bytes <= pin.bytes &&
          index.header_bytes <= 8 * 1024 * 1024 + 8, "invalid model.safetensors header");
    const auto payload = pin.bytes - index.header_bytes;
    const auto & table = bundle.tensors.perception;
    auto expect = [&](const std::string & name, const std::vector<int64_t> & shape) {
        const auto it = table.find(name);
        const auto original = index.tensors.find(name);
        check(it != table.end() && original != index.tensors.end(), "missing " + name);
        const auto & tensor = it->second;
        const auto & info = tensor.info;
        const auto & file = original->second;
        check(tensor.source == path && tensor.header_bytes == index.header_bytes && !tensor.scale &&
              info.name == name && file.name == name && info.dtype == "F32" && file.dtype == info.dtype &&
              info.shape == shape && file.shape == shape, "invalid source, type or shape: " + name);
        uint64_t bytes = sizeof(float);
        for (const auto dim : shape) {
            check(dim > 0 && static_cast<uint64_t>(dim) <= payload / bytes, "size overflow: " + name);
            bytes *= dim;
        }
        check(info.data_begin == file.data_begin && info.data_end == file.data_end &&
              info.data_begin <= info.data_end && info.data_end <= payload &&
              info.data_end - info.data_begin == bytes, "invalid span: " + name);
        check(routes.emplace(name, file.name).second, "duplicate route: " + name);
    };
    auto biased = [&](const std::string & name, const std::vector<int64_t> & shape) {
        expect(name + ".weight", shape);
        expect(name + ".bias", {shape.front()});
    };
    biased("encoder.subsampling.conv_in", {256, 1, 3, 3});
    for (int i = 0; i < 2; ++i) {
        const auto prefix = "encoder.subsampling.layers." + std::to_string(i);
        biased(prefix + ".depthwise_conv", {256, 1, 3, 3});
        biased(prefix + ".pointwise_conv", {256, 256, 1, 1});
    }
    biased("encoder.subsampling.linear", {1024, 4352});
    for (int i = 0; i < 24; ++i) {
        const auto prefix = "encoder.layers." + std::to_string(i) + ".";
        for (auto name : {"norm_feed_forward1", "norm_self_att", "norm_conv", "conv.norm", "norm_feed_forward2", "norm_out"}) {
            biased(prefix + name, {1024});
        }
        for (auto name : {"feed_forward1", "feed_forward2"}) {
            expect(prefix + name + ".linear1.weight", {4096, 1024});
            expect(prefix + name + ".linear2.weight", {1024, 4096});
        }
        for (auto name : {"q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj"}) {
            expect(prefix + "self_attn." + name + ".weight", {1024, 1024});
        }
        expect(prefix + "self_attn.bias_u", {8, 128});
        expect(prefix + "self_attn.bias_v", {8, 128});
        expect(prefix + "conv.pointwise_conv1.weight", {2048, 1024, 1});
        expect(prefix + "conv.depthwise_conv.weight", {1024, 1, 9});
        expect(prefix + "conv.pointwise_conv2.weight", {1024, 1024, 1});
    }
    return routes;
}

namespace {

std::shared_ptr<const asr::NemotronASRAssets> perception_model(const std::shared_ptr<const Bundle> & bundle) {
    check(bundle != nullptr, "missing Bundle");
    const auto & manifest = bundle->manifest;
    detail::validate_payload_pins(manifest);
    validate_profile(manifest);
    const auto & pin = member(manifest, checkpoint);
    const auto path = member_path(manifest, pin);
    std::ifstream input(path, std::ios::binary);
    uint64_t length = 0;
    check(pin.bytes > 8 && bool(input.read(reinterpret_cast<char *>(&length), sizeof(length))) &&
          length > 0 && length <= 8 * 1024 * 1024 && length <= pin.bytes - 8, "invalid model.safetensors header");
    auto routes = detail::perception_routes(*bundle, io::load_safetensors_index(path));
    auto model = std::make_shared<asr::NemotronASRAssets>();
    model->config.model_type = "nemotron3_5_asr";
    model->config.encoder.default_lookahead_tokens = lookahead;
    model->config.encoder.supported_lookahead_tokens = {lookahead};
    model->source = assets::make_renamed_tensor_source(assets::open_tensor_source(path), std::move(routes));
    return model;
}

}  // namespace

Perception::Perception(std::shared_ptr<const Bundle> bundle, core::ExecutionContext & context)
    : Perception(context, perception_model(bundle)) {}

Perception::Perception(core::ExecutionContext & context, std::shared_ptr<const asr::NemotronASRAssets> model)
    : PerceptionStream(model, detail::bind_perception_encoder(*model, context), context) {}

detail::PerceptionStream::PerceptionStream(std::shared_ptr<const asr::NemotronASRAssets> model,
                                            std::shared_ptr<const asr::NemotronWeights> weights,
                                            core::ExecutionContext & context)
    : frontend_(model), encoder_(model, std::move(weights), context, 128 * 1024 * 1024) {
    check(model->config.encoder.hidden_size == PerceptionFrame::width, "wrong hidden_size");
    reset();
}

void detail::PerceptionStream::reset(int64_t start_sample) {
    check(start_sample >= 0, "negative start_sample");
    waveform_.clear();
    state_ = encoder_.make_stream_state();
    received_end_ = pair_start_ = start_sample;
    finished_ = false;
}

void detail::PerceptionStream::encode_pair(std::vector<PerceptionFrame> & frames) {
    const asr::NemotronFrontendConfig mel;
    // The causal stride emits at mel centers 0, 8, 16, ... . After centers
    // 0..8, retain the window starting half an FFT before center 9.
    const auto overlap = PerceptionFrame::samples - mel.hop_length + mel.n_fft / 2;
    const auto valid_samples = received_end_ - pair_start_;
    const auto valid_frames = 1 + (valid_samples - 1) / PerceptionFrame::samples;
    waveform_.resize(static_cast<size_t>(pair_samples + (state_.first_chunk ? 0 : overlap)), 0.f);
    const auto mel_frames = state_.first_chunk ? 1 + PerceptionFrame::samples / mel.hop_length
                                               : pair_samples / mel.hop_length;
    auto features = frontend_.extract_waveform(waveform_, state_.first_chunk);
    check(features.feature_dim == mel.feature_size && features.frames >= mel_frames, "unexpected mel shape");
    features.frames = mel_frames;
    features.valid_frames = std::min(features.valid_frames, mel_frames);
    features.values.resize(static_cast<size_t>(mel_frames * mel.feature_size));
    auto encoded = encoder_.encode_stream_chunk(features, asr::NemotronHiddenChunk{valid_frames}, lookahead, state_);
    check(encoded.hidden_size == PerceptionFrame::width && encoded.valid_frames == valid_frames &&
          encoded.values.size() == static_cast<size_t>(encoded.valid_frames * encoded.hidden_size), "hidden shape mismatch");
    for (int64_t i = 0; i < encoded.valid_frames; ++i) {
        const auto begin = encoded.values.begin() + i * encoded.hidden_size;
        const auto start = pair_start_ + i * PerceptionFrame::samples;
        frames.push_back({start, std::min(PerceptionFrame::samples, received_end_ - start),
                          std::vector<float>(begin, begin + encoded.hidden_size)});
    }
    waveform_.erase(waveform_.begin(), waveform_.end() - overlap);
    pair_start_ = received_end_;
}

std::vector<PerceptionFrame> detail::PerceptionStream::push(const runtime::AudioChunk & audio) {
    check(!finished_, "input after EOF");
    check(audio.channels == 1 && audio.sample_rate == LocalProfile::input_rate, "expected mono 16000 Hz");
    check(audio.start_sample == received_end_, "non-contiguous start_sample");
    check(audio.samples.size() <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - received_end_),
          "sample counter overflow");
    check(std::all_of(audio.samples.begin(), audio.samples.end(), [](float v) { return std::isfinite(v); }),
          "non-finite sample");
    std::vector<PerceptionFrame> frames;
    auto begin = audio.samples.begin();
    while (begin != audio.samples.end()) {
        const auto count = std::min<int64_t>(audio.samples.end() - begin, pair_samples - (received_end_ - pair_start_));
        waveform_.insert(waveform_.end(), begin, begin + count);
        begin += count;
        received_end_ += count;
        if (received_end_ - pair_start_ == pair_samples) encode_pair(frames);
    }
    return frames;
}

std::vector<PerceptionFrame> detail::PerceptionStream::finish() {
    check(!finished_, "duplicate EOF");
    finished_ = true;
    std::vector<PerceptionFrame> frames;
    if (received_end_ != pair_start_) encode_pair(frames);
    return frames;
}

}  // namespace engine::community_models::amphionlive
