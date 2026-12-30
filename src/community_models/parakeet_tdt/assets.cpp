#include "engine/community_models/parakeet_tdt/assets.h"
#include "engine/community_models/parakeet_tdt/routing.h"

#include "engine/framework/model_spec/package.h"
#include "engine/framework/io/json.h"
#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/assets/transcribe_cpp_gguf.h"

#include <algorithm>
#include <cmath>
#include <regex>
#include <stdexcept>
#include <utility>

namespace engine::community_models::parakeet_tdt {
namespace json = engine::io::json;
namespace {

void validate_config(const ParakeetConfig & config) {
    if (config.model_type != "parakeet_tdt") {
        throw std::runtime_error("Parakeet TDT expects model_type=parakeet_tdt");
    }
    if (config.vocab_size <= 0 || config.blank_token_id < 0 || config.blank_token_id >= config.vocab_size) {
        throw std::runtime_error("Parakeet TDT invalid vocab metadata");
    }
    if (config.decoder_hidden_size <= 0 || config.decoder_layers != 2) {
        throw std::runtime_error("Parakeet TDT expects 2-layer LSTM decoder");
    }
    if (config.encoder.hidden_size <= 0 || config.encoder.layers <= 0 || config.encoder.heads <= 0 ||
        config.encoder.hidden_size % config.encoder.heads != 0) {
        throw std::runtime_error("Parakeet TDT invalid encoder metadata");
    }
    if (config.encoder.subsampling_factor != 8 || config.encoder.subsampling_kernel != 3 ||
        config.encoder.subsampling_stride != 2) {
        throw std::runtime_error("Parakeet TDT expects factor-8 causal subsampling config");
    }
    if (config.frontend.sample_rate != 16000 || config.frontend.feature_size <= 0 ||
        config.frontend.n_fft <= 0 || config.frontend.win_length <= 0 || config.frontend.hop_length <= 0) {
        throw std::runtime_error("Parakeet TDT invalid frontend metadata");
    }
}

std::vector<uint8_t> parse_special_token_ids(const std::filesystem::path & tokenizer_json, int64_t vocab_size) {
    std::vector<uint8_t> special(static_cast<size_t>(vocab_size), 0);
    const auto root = json::parse_file(tokenizer_json);
    if (const auto * added = root.find("added_tokens"); added != nullptr && added->is_array()) {
        for (const auto & item : added->as_array()) {
            if (!json::optional_bool(item, "special", false)) {
                continue;
            }
            const int64_t id = json::require_i64(item, "id");
            if (id >= 0 && id < vocab_size) {
                special[static_cast<size_t>(id)] = 1;
            }
        }
    }
    return special;
}

// transcribe.cpp names of the Parakeet subsampling; its conformer, predictor and joint use the shared naming.
const assets::transcribe_cpp::NameRules & subsampling_rules() {
    static const auto rules = assets::transcribe_cpp::compile_rules({
        {R"(^enc\.pre_encode\.conv\.(\d+)\.(weight|bias)$)", "encoder.subsampling.layers.$1.$2"},
        {R"(^enc\.pre_encode\.out\.(weight|bias)$)", "encoder.subsampling.linear.$1"},
    });
    return rules;
}

std::shared_ptr<const assets::TensorSource> open_ultra_source(
    const std::filesystem::path & path, const assets::GgufMetadata & metadata) {
    if (metadata.require_string("general.architecture") != "parakeet" ||
        metadata.has("audiocpp.tensor_names") || metadata.has("audiocpp.tensor_ranks") ||
        metadata.has("audiocpp.tensor_shapes"))
        throw std::runtime_error("Parakeet Ultra requires native Parakeet GGUF tensors");

    gguf_context_ptr header(gguf_init_from_file(path.string().c_str(), {true, nullptr}));
    if (!header) throw std::runtime_error("Invalid Parakeet Ultra GGUF header");
    const auto size = std::filesystem::file_size(path);
    const auto start = gguf_get_data_offset(header.get());
    for (int64_t i = 0; i < gguf_get_n_tensors(header.get()); ++i) {
        const auto offset = gguf_get_tensor_offset(header.get(), i);
        if (start > size || offset > size - start || gguf_get_tensor_size(header.get(), i) > size - start - offset)
            throw std::runtime_error(std::string("Parakeet Ultra truncated tensor: ") + gguf_get_tensor_name(header.get(), i));
    }
    static const auto rules = [] {
        auto result = subsampling_rules();
        result.emplace_back(std::regex(R"(^vad\.(proj|ctx|out)\.(weight|bias)$)"), "vad.$1.$2");
        return result;
    }();
    auto source = assets::transcribe_cpp::open_renamed(path, rules);
    const auto check = [&](const char * name, std::initializer_list<int64_t> shape) {
        const auto tensor = source->require_metadata(name);
        if (assets::ggml_type_for_tensor_dtype(tensor.dtype) != GGML_TYPE_F32 ||
            tensor.shape != std::vector<int64_t>(shape))
            throw std::runtime_error(std::string("Invalid Parakeet Ultra F32 tensor: ") + name);
    };
    check("vad.proj.weight", {128, 1024, 1});
    check("vad.proj.bias", {128});
    check("vad.ctx.weight", {128, 128, 5});
    check("vad.ctx.bias", {128});
    check("vad.out.weight", {128, 1});
    check("vad.out.bias", {1});
    return source;
}

void validate_ultra(const assets::GgufMetadata & metadata, const ParakeetConfig & config) {
    const auto & enc = config.encoder;
    if (metadata.tensor_count() != 703 || enc.hidden_size != 1024 || enc.intermediate_size != 4096 ||
        enc.layers != 24 || enc.heads != 8 || enc.conv_kernel != 9 || enc.subsampling_channels != 256 ||
        enc.max_position_embeddings != 5000 || config.decoder_hidden_size != 640 || config.vocab_size != 8193 ||
        metadata.require_bool("stt.parakeet.encoder.use_bias") ||
        metadata.require_bool("stt.parakeet.encoder.xscaling") ||
        metadata.require_int("stt.parakeet.encoder.att_context_left") != -1 ||
        metadata.require_int("stt.parakeet.encoder.att_context_right") != -1 ||
        metadata.require_string("stt.parakeet.encoder.att_context_style") != "regular" ||
        metadata.require_int("stt.parakeet.encoder.conv_context_left") != 4 ||
        metadata.require_int("stt.parakeet.encoder.conv_context_right") != 4 ||
        metadata.require_string("stt.parakeet.encoder.conv_norm_type") != "batch_norm" ||
        metadata.require_string("stt.parakeet.encoder.length_masking") != "kestrel")
        throw std::runtime_error("Unsupported Parakeet Ultra encoder or predictor");
    if (config.max_symbols_per_step != 10 ||
        metadata.require_int_array("stt.parakeet.tdt.durations") != std::vector<int64_t>{0, 1, 2, 3, 4} ||
        metadata.require_string("stt.parakeet.tdt.symbol_budget") != "global" ||
        metadata.require_int("stt.parakeet.joint.hidden") != 640 ||
        metadata.require_int("stt.parakeet.joint.num_extra_outputs") != 5 ||
        metadata.require_string("stt.parakeet.joint.activation") != "relu")
        throw std::runtime_error("Unsupported Parakeet Ultra TDT head");
    const auto & frontend = config.frontend;
    if (frontend.feature_size != 128 || frontend.n_fft != 512 || frontend.win_length != 400 ||
        frontend.hop_length != 160 || frontend.preemphasis != 0.97f ||
        metadata.require_string("stt.frontend.type") != "mel" ||
        metadata.require_string("stt.frontend.window") != "hann" ||
        metadata.require_string("stt.frontend.normalize") != "per_feature" ||
        metadata.require_f32("stt.frontend.dither") != 0.f ||
        metadata.require_f32("stt.frontend.f_min") != 0.f ||
        metadata.require_f32("stt.frontend.f_max") != 8000.f)
        throw std::runtime_error("Unsupported Parakeet Ultra frontend");
    if (metadata.require_int("stt.parakeet.vad.hidden") != 128 ||
        metadata.require_int("stt.parakeet.vad.context_kernel") != 5 ||
        metadata.require_string("stt.parakeet.vad.activation") != "silu" ||
        metadata.require_f32("stt.parakeet.vad.speech_threshold") != 0.5f ||
        metadata.require_f32("stt.parakeet.vad.min_speech_seconds") != 0.1f ||
        metadata.require_f32("stt.parakeet.vad.min_gap_seconds") != 0.1f ||
        metadata.require_f32("stt.parakeet.segmenter.max_segment_seconds") != 30.f ||
        metadata.require_f32("stt.parakeet.segmenter.min_segment_seconds") != 1.f ||
        metadata.require_f32("stt.parakeet.segmenter.min_pause_seconds") != 0.2f ||
        metadata.require_f32("stt.parakeet.segmenter.scan_block_seconds") != 120.f)
        throw std::runtime_error("Unsupported Parakeet Ultra VAD or segmenter");
}

std::shared_ptr<const ParakeetTDTAssets> load_transcribe_cpp_assets(const std::filesystem::path & path, std::string_view family) {
    const assets::GgufMetadata metadata(path);
    if (metadata.require_string("stt.parakeet.head_kind") != "tdt") {
        throw std::runtime_error("transcribe.cpp Parakeet GGUF is not a TDT model: " + path.string());
    }
    auto assets = std::make_shared<ParakeetTDTAssets>();
    assets->impl = &implementation_for_family(family);
    auto & config = assets->config;
    const bool ultra = metadata.find_string("stt.variant") == "tdt-0.6b-ultra";
    if (ultra) {
        if (family != "parakeet_tdt") throw std::runtime_error("Parakeet Ultra requires parakeet_tdt");
        assets->source = open_ultra_source(path, metadata);
    } else {
        if (metadata.has("stt.parakeet.vad.hidden"))
            throw std::runtime_error("Parakeet VAD requires stt.variant=tdt-0.6b-ultra");
        assets->source = assets::transcribe_cpp::open_renamed(path, subsampling_rules());
    }
    config.model_type = "parakeet_tdt";
    config.vocab_size = metadata.require_int("stt.parakeet.predictor.vocab");
    config.blank_token_id = metadata.require_int("tokenizer.ggml.blank_token_id");
    config.decoder_hidden_size = metadata.require_int("stt.parakeet.predictor.hidden");
    config.decoder_layers = metadata.require_int("stt.parakeet.predictor.n_layers");
    config.max_symbols_per_step = metadata.require_int("stt.parakeet.tdt.max_symbols");
    config.durations.clear();
    for (const int64_t duration : metadata.require_int_array("stt.parakeet.tdt.durations")) {
        config.durations.push_back(static_cast<int32_t>(duration));
    }

    config.encoder.hidden_size = metadata.require_int("stt.parakeet.encoder.d_model");
    config.encoder.intermediate_size = metadata.require_int("stt.parakeet.encoder.d_ff");
    config.encoder.layers = metadata.require_int("stt.parakeet.encoder.n_layers");
    config.encoder.heads = metadata.require_int("stt.parakeet.encoder.n_heads");
    config.encoder.conv_kernel = metadata.require_int("stt.parakeet.encoder.conv_kernel");
    config.encoder.subsampling_factor = metadata.require_int("stt.parakeet.encoder.subsampling_factor");
    config.encoder.subsampling_channels = metadata.require_int("stt.parakeet.encoder.subsampling_channels");
    config.encoder.max_position_embeddings = metadata.require_int("stt.parakeet.encoder.pos_emb_max_len");

    config.frontend.sample_rate = metadata.require_int("stt.frontend.sample_rate");
    config.frontend.feature_size = metadata.require_int("stt.frontend.num_mels");
    config.frontend.n_fft = metadata.require_int("stt.frontend.n_fft");
    config.frontend.win_length = metadata.require_int("stt.frontend.win_length");
    config.frontend.hop_length = metadata.require_int("stt.frontend.hop_length");
    config.frontend.preemphasis = metadata.require_f32("stt.frontend.pre_emphasis");

    auto tokens = metadata.require_string_array("tokenizer.ggml.tokens");
    if (static_cast<int64_t>(tokens.size()) != config.vocab_size) {
        throw std::runtime_error("transcribe.cpp Parakeet GGUF vocabulary does not match predictor.vocab");
    }
    const auto pad = std::find(tokens.begin(), tokens.end(), "<pad>");
    if (pad == tokens.end()) throw std::runtime_error("transcribe.cpp Parakeet GGUF vocabulary has no <pad> token");
    config.pad_token_id = static_cast<int64_t>(pad - tokens.begin());

    assets->special_token_ids.assign(static_cast<size_t>(config.vocab_size), 0);
    for (const int64_t id : {metadata.require_int("tokenizer.ggml.unknown_token_id"), config.pad_token_id, config.blank_token_id}) {
        if (id < 0 || id >= config.vocab_size) throw std::runtime_error("transcribe.cpp Parakeet GGUF special token id out of range");
        assets->special_token_ids[static_cast<size_t>(id)] = 1;
    }
    assets->tokenizer = std::make_shared<engine::tokenizers::HuggingFaceTokenizerJson>(std::move(tokens), "\xE2\x96\x81", true);

    const auto conv_in = assets->source->require_metadata("encoder.subsampling.layers.0.weight");
    if (conv_in.shape.size() != 4) throw std::runtime_error("transcribe.cpp Parakeet GGUF has an unexpected subsampling conv");
    config.encoder.subsampling_kernel = conv_in.shape[3];
    config.encoder.subsampling_stride = 2;
    validate_config(config);
    if (ultra) {
        validate_ultra(metadata, config);
        config.variant = "tdt-0.6b-ultra";
        config.encoder.subsampling_scale_mode = ParakeetSubsamplingScaleMode::FromConfig;
        config.encoder.scale_input = false;
        config.ultra = true;
    }
    return assets;
}

ParakeetConfig parse_config(const assets::ResourceBundle & resources) {
    const auto config_root = resources.parse_json("config");

    ParakeetConfig config;
    config.model_type = json::require_string(config_root, "model_type");
    if (config_root.find("variant")) {
        config.variant = json::require_string(config_root, "variant");
    }
    config.vocab_size = json::require_i64(config_root, "vocab_size");
    config.blank_token_id = json::require_i64(config_root, "blank_token_id");
    config.pad_token_id = json::require_i64(config_root, "pad_token_id");
    config.decoder_hidden_size = json::require_i64(config_root, "decoder_hidden_size");
    config.decoder_layers = json::require_i64(config_root, "num_decoder_layers");
    config.max_symbols_per_step = json::require_i64(config_root, "max_symbols_per_step");

    // Old development packages used unscaled projections and special runtime
    // precision controls. Reject them instead of silently applying the normal
    // loader's sqrt(hidden_size) fold to incompatible weights.
    const auto & enc_config = config_root.require("encoder_config");
    if (config_root.find("audiocpp_matmul_precision") ||
        config_root.find("audiocpp_cpu_matmul_weight_type") ||
        enc_config.find("subsampling_input_scale") || enc_config.find("batch_norm_variance_floor")) {
        throw std::runtime_error("Phonon development package uses removed precision/scaling controls; reconvert with the current phonon2_asr_convert.py");
    }
    if (config_root.find("word_timestamp_mode")) {
        config.word_timestamp_mode = json::require_string(config_root, "word_timestamp_mode");
        if (config.word_timestamp_mode != "default" && config.word_timestamp_mode != "token_duration")
            throw std::runtime_error("Parakeet TDT word_timestamp_mode must be default or token_duration");
    }
    if (const auto * ids = config_root.find("audiocpp_punctuation_token_ids")) {
        for (const auto & value : ids->as_array()) {
            const auto number = value.as_number();
            if (!std::isfinite(number) || number < 0 || number >= config.vocab_size || std::floor(number) != number)
                throw std::runtime_error("Parakeet TDT punctuation token id out of range");
            config.punctuation_token_ids.push_back(static_cast<int32_t>(number));
        }
        std::sort(config.punctuation_token_ids.begin(), config.punctuation_token_ids.end());
    } else if (config.word_timestamp_mode == "token_duration") {
        throw std::runtime_error("Parakeet TDT token_duration timestamps require punctuation token metadata");
    }

    if (const auto * dur = config_root.find("durations"); dur != nullptr && dur->is_array()) {
        config.durations.clear();
        for (const auto & d : dur->as_array()) {
            if (!d.is_number()) continue;
            config.durations.push_back(static_cast<int32_t>(d.as_i64()));
        }
    }

    const auto & encoder = config_root.require("encoder_config");
    config.encoder.hidden_size = json::require_i64(encoder, "hidden_size");
    config.encoder.intermediate_size = json::require_i64(encoder, "intermediate_size");
    config.encoder.layers = json::require_i64(encoder, "num_hidden_layers");
    config.encoder.heads = json::require_i64(encoder, "num_attention_heads");
    config.encoder.conv_kernel = json::require_i64(encoder, "conv_kernel_size");
    config.encoder.subsampling_factor = json::require_i64(encoder, "subsampling_factor");
    config.encoder.subsampling_channels = json::require_i64(encoder, "subsampling_conv_channels");
    config.encoder.subsampling_kernel = json::require_i64(encoder, "subsampling_conv_kernel_size");
    config.encoder.subsampling_stride = json::require_i64(encoder, "subsampling_conv_stride");
    config.encoder.max_position_embeddings = json::require_i64(encoder, "max_position_embeddings");
    if (const auto * mode = encoder.find("subsampling_scale_mode")) {
        const auto & value = mode->as_string();
        if (value == "config") {
            config.encoder.subsampling_scale_mode = ParakeetSubsamplingScaleMode::FromConfig;
            if (const auto * scale = encoder.find("scale_input")) {
                config.encoder.scale_input = scale->as_bool();
            }
        } else if (value != "legacy") {
            throw std::runtime_error("Parakeet TDT subsampling_scale_mode must be 'legacy' or 'config'");
        }
    }

    // processor_config.json is genuinely optional (not every model directory
    // layout provides it), so fall back to the ParakeetFrontendConfig
    // defaults when it's absent. But if the file IS present, any parse or
    // schema failure is a real problem worth failing loudly on: silently
    // keeping the defaults could load a variant model's weights against the
    // wrong frontend parameters (sample rate, FFT size, hop length, ...)
    // without any indication anything went wrong.
    if (resources.has_file("processor_config")) {
        const auto processor_root = resources.parse_json("processor_config");
        const auto & feature = processor_root.require("feature_extractor");
        config.frontend.sample_rate = json::require_i64(feature, "sampling_rate");
        config.frontend.feature_size = json::require_i64(feature, "feature_size");
        config.frontend.n_fft = json::require_i64(feature, "n_fft");
        config.frontend.win_length = json::require_i64(feature, "win_length");
        config.frontend.hop_length = json::require_i64(feature, "hop_length");
        if (const auto * p = feature.find("preemphasis"); p != nullptr) {
            config.frontend.preemphasis = json::require_f32(feature, "preemphasis");
        }
    }

    validate_config(config);
    return config;
}

}  // namespace

std::shared_ptr<const ParakeetTDTAssets> load_parakeet_assets(
    const std::filesystem::path & model_path, std::string_view family) {
    if (assets::transcribe_cpp::is_file(model_path, "tdt")) return load_transcribe_cpp_assets(model_path, family);
    auto resources = engine::model_spec::load_resource_bundle(
        model_path,
        engine::model_spec::default_spec_path(family));
    auto assets = std::make_shared<ParakeetTDTAssets>();
    assets->resources = std::move(resources);
    assets->source = assets->resources.open_tensor_source("weights");
    assets->config = parse_config(assets->resources);
    assets->impl = &implementation_for_family(family);
    const auto & tokenizer_json = assets->resources.require_file("tokenizer_json");
    assets->tokenizer = engine::tokenizers::load_huggingface_tokenizer_json(tokenizer_json);
    assets->special_token_ids =
        parse_special_token_ids(tokenizer_json, assets->config.vocab_size);
    if (assets->impl->hotwords)
        assets->hotwords.emplace(assets->tokenizer->id_to_token(), decoders::HotwordConfig{},
                                 static_cast<int32_t>(assets->config.blank_token_id));
    return assets;
}

}  // namespace engine::community_models::parakeet_tdt
