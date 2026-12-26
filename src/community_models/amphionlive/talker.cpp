#include "engine/community_models/amphionlive/talker.h"

#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/io/sha256.h"
#include "engine/framework/modules/speaker_encoders/campplus_encoder.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/text_normalization.h"
#include "engine/models/dots_tts/audio_vae.h"
#include "engine/models/dots_tts/llm.h"
#include "engine/models/dots_tts/patch_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace engine::community_models::amphionlive {
namespace {

namespace dots = models::dots_tts;
namespace fs = std::filesystem;
namespace json = io::json;
using Storage = assets::TensorStorageType;
using Shape = std::vector<int64_t>;

constexpr int64_t max_patches = 512;  // Largest SOAR prefix-cache bucket.
constexpr int64_t max_positions = 2048;
constexpr char revision[] = "b7f7b77eeeef144090e1f2af59a219a538d3e6e2";

void check(bool condition, const std::string & reason) {
    if (!condition) throw std::runtime_error("AmphionLive Talker: " + reason);
}

const FilePin & member(const Bundle & bundle, const std::string & name) {
    const auto & role = bundle.manifest.talker;
    check(role.revision == revision, "wrong talker revision");
    const auto found = role.files.find(name);
    check(found != role.files.end() && found->second.path == role.root + "/" + name,
          "missing or mismatched talker member: " + name);
    return found->second;
}

fs::path checked_path(const Bundle & bundle, const FilePin & pin) {
    const auto relative = fs::u8path(pin.path);
    const auto path = bundle.manifest.descriptor.parent_path() / relative;
    check(!relative.empty() && !relative.has_root_path() && path.is_absolute() &&
          fs::is_regular_file(path) && fs::canonical(path) == path && fs::hard_link_count(path) == 1 &&
          pin.bytes && pin.bytes == fs::file_size(path) && pin.bytes <= std::numeric_limits<std::streamoff>::max(),
          "missing or invalid file: " + pin.path);
    return path;
}

void verify_file(const fs::path & path, const FilePin & pin) {
    std::ifstream input(path, std::ios::binary);
    io::Sha256 hash;
    std::array<char, 65536> block;
    for (uint64_t left = pin.bytes; left;) {
        const auto count = static_cast<size_t>(std::min<uint64_t>(left, block.size()));
        check(bool(input.read(block.data(), static_cast<std::streamsize>(count))), "short read: " + pin.path);
        hash.update(std::string_view(block.data(), count));
        left -= count;
    }
    check(input.peek() == std::char_traits<char>::eof() && !input.bad() && hash.hex() == pin.sha256,
          "SHA-256 mismatch: " + pin.path);
}

fs::path verified_member(const Bundle & bundle, const std::string & name) {
    const auto & pin = member(bundle, name);
    const auto path = checked_path(bundle, pin);
    verify_file(path, pin);
    return path;
}

class LatentStats final : public assets::TensorSource {
public:
    LatentStats(fs::path path, int64_t dims) : path_(std::move(path)), shape_{dims} {
        const auto doc = json::parse_file(path_);
        for (const std::string name : {"mean", "var"}) {
            auto values = json::number_array_as<float>(doc.require(name));
            check(dims > 0 && values.size() == static_cast<size_t>(dims), "latent_stats.json shape: " + name);
            for (float value : values) {
                check(std::isfinite(value) && (name != "var" || value > 0), "latent_stats.json value: " + name);
            }
            data_.emplace(name, std::move(values));
        }
    }

    const fs::path & source_path() const noexcept override { return path_; }
    bool has_tensor(std::string_view name) const noexcept override { return name == "mean" || name == "var"; }
    assets::TensorMetadata require_metadata(std::string_view name) const override {
        check(has_tensor(name), "missing latent stat: " + std::string(name));
        return {std::string(name), "F32", shape_};
    }
    std::vector<assets::TensorMetadata> tensors() const override {
        return {require_metadata("mean"), require_metadata("var")};
    }
    assets::RawTensorData require_tensor_data(std::string_view name) const override {
        assets::RawTensorData raw{require_metadata(name), {}};
        const auto & values = data_.at(std::string(name));
        raw.bytes.resize(values.size() * sizeof(float));
        std::memcpy(raw.bytes.data(), values.data(), raw.bytes.size());
        return raw;
    }
    std::vector<float> require_f32(std::string_view name, const std::optional<Shape> & shape) const override {
        check(has_tensor(name) && (!shape || *shape == shape_), "invalid latent stat: " + std::string(name));
        return data_.at(std::string(name));
    }
    std::optional<std::vector<float>> optional_f32(std::string_view name, const std::optional<Shape> & shape) const override {
        if (!has_tensor(name)) return std::nullopt;
        return require_f32(name, shape);
    }
    int64_t require_i64_scalar(std::string_view name) const override {
        throw std::runtime_error("Talker latent stat is not I64: " + std::string(name));
    }

private:
    fs::path path_;
    Shape shape_;
    std::map<std::string, std::vector<float>> data_;
};

}  // namespace

std::shared_ptr<const assets::TensorSource> detail::read_talker_stats(const Bundle & bundle, int64_t dims) {
    return std::make_shared<LatentStats>(verified_member(bundle, "latent_stats.json"), dims);
}

std::shared_ptr<const assets::TensorSource> detail::bind_talker_weights(const Bundle & bundle, const std::string & file) {
    const bool core_weights = file == "model.safetensors";
    const bool speaker = file == "speaker_encoder.safetensors";
    check(core_weights || speaker || file == "vocoder.safetensors", "unknown role: " + file);
    const auto & table = core_weights ? bundle.tensors.talker :
                         speaker ? bundle.tensors.speaker_encoder : bundle.tensors.vocoder;
    const auto & pin = member(bundle, file);
    const auto path = checked_path(bundle, pin);
    check(!table.empty(), "empty tensor table: " + file);
    const auto header = table.begin()->second.header_bytes;
    check(header > 8 && header <= 8 + 8 * 1024 * 1024 && header < pin.bytes, "invalid header: " + file);
    std::unordered_map<std::string, std::string> routes;
    const auto payload = pin.bytes - header;
    for (const auto & [name, tensor] : table) {
        const auto & info = tensor.info;
        check(!name.empty() && info.name == name && tensor.source == path && tensor.header_bytes == header &&
              !tensor.scale, "wrong source or name: " + name);
        const bool counter = speaker && info.dtype == "I64" && info.shape.empty();
        check(info.dtype == "BF16" || (!core_weights && info.dtype == "F32") || counter,
              "wrong dtype: " + name);
        uint64_t bytes = counter ? 8 : info.dtype == "F32" ? 4 : 2;
        for (const auto dim : info.shape) {
            check(dim > 0 && static_cast<uint64_t>(dim) <= payload / bytes, "invalid shape: " + name);
            bytes *= dim;
        }
        check(info.data_begin <= info.data_end && info.data_end <= payload &&
              info.data_end - info.data_begin == bytes, "invalid byte range: " + name);
        routes.emplace(name, info.name);
    }
    verify_file(path, pin);
    // Reopening a source must not detach an equal-shaped tensor from its pinned byte range.
    std::ifstream input(path, std::ios::binary);
    uint64_t length = 0;
    check(bool(input.read(reinterpret_cast<char *>(&length), sizeof(length))) && length == header - 8,
          "changed header length: " + file);
    const auto index = io::load_safetensors_index(path);
    check(index.header_bytes == header, "wrong tensor header: " + file);
    for (const auto & entry : index.tensors) {
        check(table.count(entry.first) == 1, "missing tensor in " + file + ": " + entry.first);
    }
    for (const auto & [name, tensor] : table) {
        const auto it = index.tensors.find(name);
        check(it != index.tensors.end(), "missing tensor: " + name);
        const auto & disk = it->second;
        const auto & info = tensor.info;
        check(disk.name == name && disk.dtype == info.dtype && disk.shape == info.shape &&
              disk.data_begin == info.data_begin && disk.data_end == info.data_end, "mismatched tensor: " + name);
    }
    return assets::make_renamed_tensor_source(assets::open_tensor_source(path), std::move(routes));
}

dots::DotsPreparedReferenceAudio detail::prepare_talker_voice(
    const Bundle & bundle, int64_t samples_per_patch, float max_seconds) {
    const auto & pin = bundle.manifest.voice.reference;
    check(bundle.manifest.talker.revision == revision, "wrong talker revision");
    check(!pin.path.empty() && fs::u8path(pin.path).extension() == ".wav", "expected pinned WAV voice reference");
    const auto path = checked_path(bundle, pin);
    verify_file(path, pin);
    auto wav = audio::read_wav_f32(path);
    check(wav.channels == LocalProfile::input_channels && wav.sample_rate == LocalProfile::input_rate &&
          !wav.samples.empty(), "voice reference must be 16 kHz mono");
    check(std::isfinite(max_seconds) && max_seconds > 0 && max_seconds * LocalProfile::input_rate <
          static_cast<float>(std::numeric_limits<int64_t>::max()), "invalid xvec_max_audio_seconds");
    check(std::all_of(wav.samples.begin(), wav.samples.end(), [](float x) { return std::isfinite(x); }) &&
          std::any_of(wav.samples.begin(), wav.samples.end(), [](float x) { return x != 0; }), "invalid voice samples");
    auto prepared = dots::prepare_dots_reference_audio(
        {wav.sample_rate, wav.channels, std::move(wav.samples)}, LocalProfile::output_rate, samples_per_patch, max_seconds);
    check(prepared.speaker_fbank.dims == 80 && prepared.speaker_fbank.frames > 0 &&
          !prepared.waveform_vocoder_rate.empty(), "invalid voice features");
    return prepared;
}

namespace {

int64_t dimension(const json::Value & doc, const std::string & key) {
    const auto value = doc.require(key).as_number();
    check(value > 0 && value <= std::numeric_limits<int32_t>::max() && std::floor(value) == value,
          "invalid dimension: " + key);
    return static_cast<int64_t>(value);
}

dots::DotsTransformerConfig transformer(const json::Value & doc) {
    dots::DotsTransformerConfig out;
    out.num_layers = dimension(doc, "num_layers");
    out.num_heads = dimension(doc, "num_heads");
    out.hidden_size = dimension(doc, "hidden_size");
    out.ffn_hidden_size = dimension(doc, "ffn_hidden_size");
    out.modulation = json::optional_bool(doc, "modulation", out.modulation);
    out.qkv_bias = json::optional_bool(doc, "qkv_bias", out.qkv_bias);
    out.qk_norm = json::optional_bool(doc, "qk_norm", out.qk_norm);
    out.attn_dropout = json::optional_f32(doc, "attn_dropout", out.attn_dropout);
    out.dropout = json::optional_f32(doc, "dropout", out.dropout);
    out.norm_layer = json::require_string(doc, "norm_layer");
    out.alibi_bias = json::optional_bool(doc, "alibi_bias", out.alibi_bias);
    out.rotary_bias = json::optional_bool(doc, "rotary_bias", out.rotary_bias);
    out.rotary_theta = json::optional_f32(doc, "rotary_theta", out.rotary_theta);
    out.input_dim = json::optional_i64(doc, "input_dim", out.input_dim);
    out.causal = json::optional_bool(doc, "causal", out.causal);
    check(out.hidden_size % out.num_heads == 0 && out.norm_layer == "RMSNorm" && !out.qkv_bias &&
          out.rotary_bias && !out.alibi_bias && out.rotary_theta > 0 && std::isfinite(out.rotary_theta),
          "invalid transformer profile");
    return out;
}

dots::DotsConfig talker_config(const json::Value & root, const json::Value & llm) {
    dots::DotsConfig out;
    const auto * meanflow = root.find("meanflow");
    check(!meanflow || meanflow->is_null() || (meanflow->is_object() &&
          !json::optional_bool(*meanflow, "enabled", false)), "SOAR required, not meanflow");
    out.latent_dim = dimension(root, "latent_dim");
    out.patch_size = dimension(root, "patch_size");
    out.campplus_embedding_size = json::optional_i64(root, "campplus_embedding_size", out.campplus_embedding_size);
    out.xvec_max_audio_seconds = json::optional_f32(root, "xvec_max_audio_seconds", out.xvec_max_audio_seconds);
    out.fm_sigma = json::optional_f32(root, "fm_sigma", out.fm_sigma);
    out.cfg_droprate = json::optional_f32(root, "cfg_droprate", out.cfg_droprate);
    out.xvec_drop_rate = json::optional_f32(root, "xvec_drop_rate", out.xvec_drop_rate);
    out.patch_encoder = transformer(root.require("PatchEncoder"));
    out.dit = transformer(root.require("DiT"));
    check(out.patch_size % 2 == 0 && out.patch_encoder.causal && out.patch_encoder.input_dim == out.latent_dim &&
          out.dit.modulation && out.dit.qk_norm && out.campplus_embedding_size > 0, "invalid PatchEncoder/DiT profile");

    auto & q = out.llm;
    q.vocab_size = dimension(llm, "vocab_size");
    q.max_position_embeddings = dimension(llm, "max_position_embeddings");
    q.hidden_size = dimension(llm, "hidden_size");
    q.intermediate_size = dimension(llm, "intermediate_size");
    q.num_hidden_layers = dimension(llm, "num_hidden_layers");
    q.num_attention_heads = dimension(llm, "num_attention_heads");
    q.num_key_value_heads = dimension(llm, "num_key_value_heads");
    q.rms_norm_eps = json::optional_f32(llm, "rms_norm_eps", q.rms_norm_eps);
    q.rope_theta = json::optional_f32(llm, "rope_theta", q.rope_theta);
    q.bos_token_id = json::optional_i64(llm, "bos_token_id", q.bos_token_id);
    q.eos_token_id = json::optional_i64(llm, "eos_token_id", q.eos_token_id);
    check(q.hidden_size % q.num_attention_heads == 0 && q.num_attention_heads % q.num_key_value_heads == 0 &&
          std::isfinite(q.rms_norm_eps) && q.rms_norm_eps > 0 && std::isfinite(q.rope_theta) && q.rope_theta > 0,
          "invalid llm_config");

    const auto & voc = root.require("vocoder");
    auto & v = out.vocoder;
    v.sample_rate = static_cast<int>(dimension(voc, "sample_rate"));
    v.upsample_rates = json::require_i64_array(voc, "upsample_rates");
    v.upsample_kernel_sizes = json::require_i64_array(voc, "upsample_kernel_sizes");
    v.upsample_initial_channel = dimension(voc, "upsample_initial_channel");
    v.resblock = json::require_string(voc, "resblock");
    v.resblock_kernel_sizes = json::require_i64_array(voc, "resblock_kernel_sizes");
    for (const auto & row : voc.require("resblock_dilation_sizes").as_array()) {
        v.resblock_dilation_sizes.push_back(json::number_array_as<int64_t>(row));
    }
    v.downsample_rates = json::require_i64_array(voc, "downsample_rates");
    v.downsample_channels = json::require_i64_array(voc, "downsample_channels");
    v.activation = json::require_string(voc, "activation");
    v.snake_logscale = json::optional_bool(voc, "snake_logscale", v.snake_logscale);
    v.latent_dim = dimension(voc, "latent_dim");
    v.causal = json::optional_bool(voc, "causal", v.causal);
    v.mi_num_layers = json::require_i64(voc, "mi_num_layers");
    v.causal_encoder = json::optional_bool(voc, "causal_encoder", v.causal_encoder);
    v.use_bias_at_final = json::optional_bool(voc, "use_bias_at_final", v.use_bias_at_final);
    v.use_tanh_at_final = json::optional_bool(voc, "use_tanh_at_final", v.use_tanh_at_final);
    check(v.sample_rate == LocalProfile::output_rate && v.latent_dim == out.latent_dim &&
          v.upsample_rates.size() < 31 && v.mi_num_layers >= 0, "invalid vocoder profile");
    auto samples = [&](const Shape & rates) {
        check(!rates.empty(), "missing vocoder rates");
        int64_t count = out.patch_size;
        for (auto rate : rates) {
            check(rate > 0 && rate <= std::numeric_limits<int32_t>::max() / count, "invalid vocoder rate");
            count *= rate;
        }
        return count;
    };
    check(samples(v.upsample_rates) == samples(v.downsample_rates), "mismatched vocoder rates");
    return out;
}

void check_anchors(const dots::DotsAssets & a) {
    const auto & c = a.config;
    const auto & core = *a.core_weights;
    assets::require_tensor_shape(core, "llm.model.embed_tokens.weight", {c.llm.vocab_size, c.llm.hidden_size});
    assets::require_tensor_shape(core, "llm.model.layers.0.self_attn.q_proj.weight", {c.llm.hidden_size, c.llm.hidden_size});
    assets::require_tensor_shape(core, "patch_encoder.ds_proj.weight", {c.latent_dim, c.latent_dim, 2});
    assets::require_tensor_shape(core, "velocity_field_predictor.input_layer.weight", {c.dit.hidden_size, c.dit.hidden_size});
    assets::require_tensor_shape(core, "xvec_proj.0.weight", {c.dit.hidden_size, c.campplus_embedding_size});
    assets::require_tensor_shape(*a.speaker_encoder_weights, "model.head.conv1.weight", {32, 1, 3, 3});
    assets::require_tensor_shape(*a.vocoder_weights, "post_proj.weight", {c.latent_dim, c.latent_dim, 1});
    assets::require_tensor_shape(*a.vocoder_weights, "decoder.conv_pre.weight",
                                 {c.vocoder.upsample_initial_channel, c.latent_dim, 5});
}

}  // namespace

std::shared_ptr<const dots::DotsAssets> load_talker_assets(std::shared_ptr<const Bundle> bundle) {
    check(bundle != nullptr, "missing Bundle");
    const auto & files = bundle->manifest.talker.files;
    auto out = std::make_shared<dots::DotsAssets>();
    const auto config = json::parse_file(verified_member(*bundle, "config.json"));
    check(files.count("llm_config.json") + files.count("llm_config/config.json") == 1,
          "missing or ambiguous llm_config");
    const auto llm_file = files.count("llm_config.json") ? "llm_config.json" : "llm_config/config.json";
    out->config = talker_config(config, json::parse_file(verified_member(*bundle, llm_file)));
    out->latent_stats = detail::read_talker_stats(*bundle, out->config.latent_dim);
    // The Bundle loader has already checked weights_sha256 and artifact_sha256.
    verified_member(*bundle, "export.json");
    std::optional<std::string> tokenizer;
    for (const std::string prefix : {"", "tokenizer/", "llm_config/"}) {
        if (files.count(prefix + "tokenizer.json")) {
            check(!tokenizer, "ambiguous tokenizer.json");
            tokenizer = prefix;
        }
    }
    check(tokenizer.has_value(), "missing tokenizer.json");
    auto add = [&](const char * key, const char * name) {
        out->resources.add_file(key, verified_member(*bundle, *tokenizer + name));
    };
    add("tokenizer_json", "tokenizer.json");
    add("tokenizer_config", "tokenizer_config.json");
    add("vocab", "vocab.json");
    add("merges", "merges.txt");
    out->core_weights = detail::bind_talker_weights(*bundle, "model.safetensors");
    out->speaker_encoder_weights = detail::bind_talker_weights(*bundle, "speaker_encoder.safetensors");
    out->vocoder_weights = detail::bind_talker_weights(*bundle, "vocoder.safetensors");
    check_anchors(*out);
    return out;
}

std::vector<std::string> detail::TalkerText::push(std::string_view delta, bool end_of_text) {
    check(!ended_, "text already ended");
    utf8_.append(delta);
    const auto input = utf8_;
    const auto complete = text::consume_utf8_prefix(utf8_);
    check(complete.size() + utf8_.size() == input.size() && input.compare(0, complete.size(), complete) == 0 &&
          (!end_of_text || utf8_.empty()), "malformed or incomplete UTF-8");
    std::vector<std::string> output;
    auto emit = [&] {
        if (word_.empty()) return;
        if (Bundle::talker_number_words && word_.find_first_of("0123456789") != std::string::npos) {
            word_ = text::normalize_english_numbers(std::move(word_));
        }
        if (space_ && emitted_) word_.insert(word_.begin(), ' ');
        output.push_back(std::move(word_));
        word_.clear();
        space_ = false;
        emitted_ = true;
    };
    for (const auto & span : text::codepoint_spans(complete)) {
        const auto cp = span.codepoint;
        // A closing tag inside a quoted tool argument is data, not a speech boundary.
        if (!hidden_until_.empty() && hidden_until_ != "</think>") {
            if (quoted_) {
                if (escaped_) escaped_ = false;
                else if (cp == '\\') escaped_ = true;
                else if (cp == '"') quoted_ = false;
                continue;
            }
            if (cp == '"') {
                quoted_ = true;
                tag_.clear();
                continue;
            }
        }
        if (!tag_.empty() || cp == '<') {
            if (cp == '<') tag_.clear();
            tag_.append(span.text);
            check(tag_.size() <= 1024, "oversized control token");
            if (cp != '>') continue;
            if (!hidden_until_.empty()) {
                if (tag_ == hidden_until_) hidden_until_.clear();
            } else {
                emit();
                if (tag_ == "<tool_call>" || tag_.rfind("<tool_call ", 0) == 0) hidden_until_ = "</tool_call>";
                else if (tag_ == "<|tool_call_start|>" || tag_ == "<|tool_call_begin|>" || tag_ == "<|tool_call|>") {
                    hidden_until_ = "<|tool_call_end|>";
                }
                else if (tag_ == "<think>") hidden_until_ = "</think>";
            }
            tag_.clear();
            continue;
        }
        if (!hidden_until_.empty()) continue;
        if (text::is_unicode_whitespace(cp)) {
            emit();
            space_ = true;
        } else if (text::is_cjk_unified_ideograph(cp)) {
            emit();
            word_.append(span.text);
            emit();
        } else {
            check(cp >= 32 && cp != 127, "invalid text control character");
            word_.append(span.text);
        }
    }
    if (end_of_text) {
        check(tag_.empty() && hidden_until_.empty(), "incomplete tool_call or control token");
        emit();
        ended_ = true;
    }
    return output;
}

void detail::TalkerText::enqueue(const dots::DotsTokenizer & tokenizer, int64_t vocabulary,
                                 std::string_view delta, bool end_of_text) {
    auto append = [&](int32_t id) {
        check(id >= 0 && id < vocabulary, "token outside llm_config vocabulary");
        pending_.push_back(id);
    };
    for (const auto & word : push(delta, end_of_text)) {
        const auto ids = tokenizer.encode(word);
        check(!ids.empty(), "empty tokenization");
        for (auto id : ids) {
            check(id != tokenizer.audio_gen_span_id() && id != tokenizer.audio_gen_start_id() &&
                  id != tokenizer.audio_gen_end_id() && id != tokenizer.text_cond_end_id(), "control in speech");
            append(id);
        }
    }
    if (end_of_text && emitted_) append(tokenizer.text_cond_end_id());
}

std::optional<int32_t> detail::TalkerText::pop() {
    if (pending_.empty()) return std::nullopt;
    const auto id = pending_.front();
    pending_.pop_front();
    return id;
}

detail::TalkerHistory::TalkerHistory(const dots::DotsConfig & config, std::vector<float> speaker,
                                     std::vector<float> null_hidden)
    : width_(config.dit.hidden_size), frames_(config.patch_size), dims_(config.latent_dim),
      speaker_(std::move(speaker)), null_hidden_(std::move(null_hidden)) {
    check(width_ > 0 && frames_ > 0 && dims_ > 0 && speaker_.size() == static_cast<size_t>(width_) &&
          null_hidden_.size() == speaker_.size(), "invalid speaker or CFG width");
    core::round_f32_to_bf16_in_place(speaker_);
    core::round_f32_to_bf16_in_place(null_hidden_);
}

void detail::TalkerHistory::begin(uint64_t seed, uint64_t offset) {
    cancel();
    state_.emplace();
    seed_ = seed;
    offset_ = offset;
}

void detail::TalkerHistory::append_hidden(std::vector<float> hidden) {
    check(state_ && hidden.size() == speaker_.size() && sequence_.size() % ((frames_ + 1) * width_) == 0,
          "invalid SOAR hidden row");
    core::round_f32_to_bf16_in_place(hidden);
    sequence_.insert(sequence_.end(), hidden.begin(), hidden.end());
    cfg_.insert(cfg_.end(), null_hidden_.begin(), null_hidden_.end());
}

void detail::TalkerHistory::append_projection(std::vector<float> projection) {
    check(state_ && projection.size() == static_cast<size_t>(frames_ * width_) &&
          sequence_.size() % ((frames_ + 1) * width_) == speaker_.size(), "invalid SOAR patch projection");
    core::round_f32_to_bf16_in_place(projection);
    sequence_.insert(sequence_.end(), projection.begin(), projection.end());
    cfg_.insert(cfg_.end(), projection.begin(), projection.end());
}

dots::DotsFlowDecodeRequest detail::TalkerHistory::request() {
    check(state_ && sequence_.size() % ((frames_ + 1) * width_) == speaker_.size(), "SOAR requires a new hidden row");
    dots::DotsFlowDecodeRequest request;
    request.sequence = &sequence_;
    request.cfg_sequence = &cfg_;
    request.speaker_condition = &speaker_;
    request.fm_seq_len = static_cast<int64_t>(sequence_.size()) / width_;
    request.num_inference_steps = LocalProfile::talker_ode_steps;
    request.guidance_scale = dots::DotsGenerationOptions{}.guidance_scale;
    request.seed = seed_;
    request.rng_offset_blocks = offset_;
    request.cache_capacity = max_patches * (frames_ + 1);
    request.decode_state = &*state_;
    request.use_cached_dit = true;
    return request;
}

void detail::TalkerHistory::commit(dots::DotsLatentMatrix patch, uint64_t blocks) {
    check(state_ && patch.frames == frames_ && patch.dims == dims_ &&
          patch.values.size() == static_cast<size_t>(frames_ * dims_), "invalid generated patch");
    previous_.push_back(std::move(patch));
    offset_ += blocks;
}

void detail::TalkerHistory::cancel() {
    state_.reset();
    sequence_.clear();
    cfg_.clear();
    previous_.clear();
    seed_ = 0;
    offset_ = 0;
}

struct Talker::Impl {
    struct Reply {
        detail::TalkerText text;
        dots::DotsQwen2State llm;
        dots::DotsPatchEncoderState patch;
        std::vector<float> hidden;
        bool finished = false;
    };

    std::shared_ptr<const dots::DotsAssets> weights;
    dots::DotsTokenizer tokenizer;
    dots::DotsLatentCodec codec;
    dots::DotsQwen2Component llm;
    dots::DotsPatchEncoderComponent patch;
    dots::DotsFlowComponent flow;
    sampling::TorchCudaSamplingPolicy rng;
    dots::DotsLatentMatrix prompt;
    std::vector<float> prompt_projection;
    std::optional<detail::TalkerHistory> history;
    std::optional<Reply> reply;

    Impl(const std::shared_ptr<const Bundle> & bundle, core::BackendConfig backend)
        : weights(load_talker_assets(bundle)), tokenizer(weights), codec(weights) {
        const auto & c = weights->config;
        int64_t samples = c.patch_size;
        for (auto rate : c.vocoder.downsample_rates) samples *= rate;
        auto reference = detail::prepare_talker_voice(*bundle, samples, c.xvec_max_audio_seconds);
        rng = sampling::resolve_torch_cuda_sampling_policy(
            backend.type, backend.device, "amphionlive.talker.rng", "AmphionLive Talker");
        std::vector<float> xvector;
        {
            modules::CampplusEncoderConfig speaker;
            speaker.embedding_size = c.campplus_embedding_size;
            speaker.tensor_prefix = "model";
            speaker.stats_variance_floor = 1.0e-2F;
            speaker.weight_storage_type = Storage::Native;
            auto encoder = modules::CampplusEncoderComponent::load_from_tensor_source(
                weights->speaker_encoder_weights, backend, speaker);
            const auto & bank = reference.speaker_fbank;
            xvector = encoder.embed_from_features(bank.values, bank.frames, bank.dims).embedding;
            for (auto & value : xvector) value *= dots::DotsGenerationOptions{}.speaker_scale;
        }
        {
            auto vae = dots::DotsAudioVAEComponent::load_from_tensor_source(
                weights->vocoder_weights, backend, c.vocoder, Storage::Native, Storage::Native);
            const auto encoded = vae.extract_latents(reference.waveform_vocoder_rate);
            check(encoded.frames > 0 && encoded.frames % c.patch_size == 0 &&
                  encoded.frames / c.patch_size < max_patches, "invalid reference patch count");
            prompt = codec.sample_from_encoder_latents(encoded.values, encoded.channels, encoded.frames,
                                                       dots::DotsGenerationOptions{}.seed, 0, rng);
        }
        flow = dots::DotsFlowComponent::load_from_tensor_source(weights->core_weights, backend, c, Storage::BF16);
        history.emplace(c, flow.project_speaker(xvector).values,
                        flow.project_llm_hidden(std::vector<float>(static_cast<size_t>(c.llm.hidden_size)), 1).values);
        prompt_projection = flow.project_latents(codec.normalize(prompt).values, prompt.frames).values;
        check(prompt_projection.size() == static_cast<size_t>(prompt.frames * c.dit.hidden_size),
              "invalid reference projection");
        patch = dots::DotsPatchEncoderComponent::load_from_tensor_source(weights->core_weights, backend, c, Storage::BF16);
        llm = dots::DotsQwen2Component::load_from_tensor_source(weights->core_weights, backend, c.llm, Storage::BF16);
    }

    void begin(uint64_t seed) {
        const auto & c = weights->config;
        auto & state = reply.emplace();
        state.llm = llm.create_state(std::min(max_positions, c.llm.max_position_embeddings));
        state.patch = patch.create_state(max_patches);
        history->begin(seed, sampling::torch_cuda_tensor_iterator_offset_blocks(prompt.values.size(), rng));
        const auto prefix = tokenizer.encode("[流式语音合成]");
        check(!prefix.empty(), "missing interleave prefix");
        for (auto id : prefix) check(id >= 0 && id < c.llm.vocab_size, "invalid interleave prefix token");
        const int64_t count = prompt.frames / c.patch_size;
        const int64_t start = static_cast<int64_t>(prefix.size());
        check(start + count + 2 <= state.llm.capacity(), "reference exceeds llm_config capacity");
        auto embeddings = llm.embed_tokens(prefix);
        auto encoded = patch.prefill(prompt.values, prompt.frames, state.patch);
        check(encoded.patches == count && encoded.hidden_size == c.llm.hidden_size, "invalid prompt embeddings");
        embeddings.insert(embeddings.end(), encoded.values.begin(), encoded.values.end());
        core::round_f32_to_bf16_in_place(embeddings);
        auto hidden = llm.prefill_embeddings(embeddings, start + count, state.llm);
        check(hidden.values.size() == static_cast<size_t>((start + count) * c.llm.hidden_size),
              "invalid prompt hidden shape");
        // Each finalized SOAR unit starts with the hidden row immediately preceding its patch.
        const int64_t stride = c.patch_size * c.dit.hidden_size;
        for (int64_t i = 0; i < count; ++i) {
            const auto row = hidden.values.begin() + (start + i - 1) * c.llm.hidden_size;
            history->append_hidden(flow.project_llm_hidden({row, row + c.llm.hidden_size}, 1).values);
            const auto projection = prompt_projection.begin() + i * stride;
            history->append_projection({projection, projection + stride});
        }
    }

    void push(std::string_view delta, bool end) {
        auto & state = *reply;
        state.text.enqueue(tokenizer, weights->config.llm.vocab_size, delta, end);
        state.finished = state.text.silent();
        const auto remaining = max_patches - prompt.frames / weights->config.patch_size;
        check(state.text.pending() + history->previous().size() <= static_cast<size_t>(remaining) &&
              state.text.pending() <= static_cast<size_t>((state.llm.capacity() - state.llm.seq_len()) / 2),
              "text exceeds Talker reply capacity");
    }

    std::optional<dots::DotsLatentMatrix> next() {
        auto & state = *reply;
        if (state.finished || (!state.text.pending() && !state.text.ended())) return std::nullopt;
        const auto & c = weights->config;
        check(history->previous().size() < static_cast<size_t>(max_patches - prompt.frames / c.patch_size) &&
              state.llm.seq_len() < state.llm.capacity(), "Talker exhausted capacity before EOS");
        if (const auto id = state.text.pop()) {
            auto embedding = llm.embed_tokens({*id});
            core::round_f32_to_bf16_in_place(embedding);
            state.hidden = llm.decode_embedding(embedding, state.llm).values;
        }
        const bool terminal = state.text.ended() && !state.text.pending() && llm.eos_probability(state.hidden) > 0.8F;
        history->append_hidden(flow.project_llm_hidden(state.hidden, 1).values);
        auto normalized = flow.decode_next_soar(history->request());
        history->append_projection(flow.project_latents(normalized.values, normalized.frames).values);
        auto payload = codec.denormalize(normalized);
        auto embedding = patch.decode_patch(payload.values, state.patch);
        core::round_f32_to_bf16_in_place(embedding.values);
        state.hidden = llm.decode_embedding(embedding.values, state.llm).values;
        history->commit(std::move(payload), sampling::torch_cuda_tensor_iterator_offset_blocks(normalized.values.size(), rng));
        state.finished = terminal;
        return history->previous().back();
    }
};

Talker::Talker() = default;
Talker::~Talker() = default;

void Talker::open(std::shared_ptr<const Bundle> bundle, core::BackendConfig backend) {
    check(!impl_, "session already open");
    check(backend.type == core::BackendType::Cuda, "LocalProfile requires Cuda");
    impl_ = std::make_unique<Impl>(bundle, backend);
}

void Talker::begin_reply(uint64_t seed) {
    check(impl_ != nullptr, "session not open");
    check(!impl_->reply || impl_->reply->finished, "reply already active");
    cancel();
    try {
        impl_->begin(seed);
    } catch (...) {
        cancel();
        throw;
    }
}

void Talker::push_text(std::string_view delta, bool end_of_text) {
    check(impl_ && impl_->reply, "no active reply");
    try {
        impl_->push(delta, end_of_text);
    } catch (...) {
        cancel();
        throw;
    }
}

std::optional<dots::DotsLatentMatrix> Talker::next_patch() {
    check(impl_ && impl_->reply, "no active reply");
    try {
        return impl_->next();
    } catch (...) {
        cancel();
        throw;
    }
}

bool Talker::finished() const {
    check(impl_ && impl_->reply, "no active reply");
    return impl_->reply->finished;
}

const std::vector<dots::DotsLatentMatrix> & Talker::previous_latents() const {
    check(impl_ && impl_->reply, "no active reply");
    return impl_->history->previous();
}

void Talker::cancel() {
    if (!impl_ || !impl_->reply) return;
    impl_->llm.release_runtime_graphs();
    impl_->patch.release_runtime_graphs();
    impl_->flow.release_decode_cache();
    impl_->history->cancel();
    impl_->reply.reset();
}

void Talker::close() noexcept {
    impl_.reset();
}

}  // namespace engine::community_models::amphionlive
