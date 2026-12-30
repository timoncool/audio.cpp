#include "engine/community_models/parakeet_tdt/assets.h"
#include "engine/community_models/parakeet_tdt/routing.h"

#include "engine/framework/model_spec/package.h"
#include "engine/framework/io/json.h"
#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/assets/transcribe_cpp_gguf.h"

#include <algorithm>
#include <cmath>
#include <regex>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace engine::community_models::parakeet_tdt {
namespace json = engine::io::json;
namespace {

void enable_vocabulary(ParakeetTDTAssets & assets) {
    decoders::HotwordConfig policy;
    policy.input = decoders::HotwordConfig::Input::Vocabulary;
    policy.encoding = decoders::HotwordConfig::Encoding::ShortestPath;
    policy.spoken_aliases = false;
    policy.max_input_bytes = std::numeric_limits<int32_t>::max();
    policy.max_states = std::numeric_limits<int32_t>::max();
    std::vector<int32_t> excluded;
    for (size_t i = 0; i < assets.special_token_ids.size(); ++i)
        if (assets.special_token_ids[i]) excluded.push_back(static_cast<int32_t>(i));
    assets.hotwords.emplace(assets.tokenizer->id_to_token(), policy,
                            static_cast<int32_t>(assets.config.blank_token_id), std::move(excluded));
}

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

constexpr char unified_variant[] = "nemotron-labs-unified-asr-0.6b";

void validate_native_file(const std::filesystem::path & path, const assets::GgufMetadata & metadata,
                          const std::string & model) {
    if (metadata.require_string("general.architecture") != "parakeet" ||
        metadata.has("audiocpp.tensor_names") || metadata.has("audiocpp.tensor_ranks") ||
        metadata.has("audiocpp.tensor_shapes"))
        throw std::runtime_error(model + " requires native Parakeet GGUF tensors");

    gguf_context_ptr header(gguf_init_from_file(path.string().c_str(), {true, nullptr}));
    if (!header) throw std::runtime_error("Invalid " + model + " GGUF header");
    const auto size = std::filesystem::file_size(path);
    const auto start = gguf_get_data_offset(header.get());
    for (int64_t i = 0; i < gguf_get_n_tensors(header.get()); ++i) {
        const auto offset = gguf_get_tensor_offset(header.get(), i);
        if (start > size || offset > size - start || gguf_get_tensor_size(header.get(), i) > size - start - offset)
            throw std::runtime_error(model + " truncated tensor: " + gguf_get_tensor_name(header.get(), i));
    }
}

std::shared_ptr<const assets::TensorSource> open_ultra_source(
    const std::filesystem::path & path, const assets::GgufMetadata & metadata) {
    validate_native_file(path, metadata, "Parakeet Ultra");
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

std::shared_ptr<const assets::TensorSource> open_unified_source(
    const std::filesystem::path & path, const assets::GgufMetadata & metadata) {
    validate_native_file(path, metadata, "Nemotron Unified");
    static const auto rules = [] {
        auto result = subsampling_rules();
        result.emplace_back(std::regex(R"(^prompt\.mlp\.([02])\.(weight|bias)$)"), "prompt.mlp.$1.$2");
        return result;
    }();
    auto source = assets::transcribe_cpp::open_renamed(path, rules);
    const auto check = [&](const std::string & name, std::vector<int64_t> shape, ggml_type type = GGML_TYPE_F32) {
        const auto tensor = source->require_metadata(name);
        if (tensor.shape != shape || assets::ggml_type_for_tensor_dtype(tensor.dtype) != type)
            throw std::runtime_error("Invalid Nemotron Unified tensor: " + name);
    };
    const auto linear = [&](const std::string & name, int64_t out, int64_t in) {
        check(name + ".weight", {out, in}, GGML_TYPE_Q8_0);
        check(name + ".bias", {out});
    };
    linear("prompt.mlp.0", 2048, 1152);
    linear("prompt.mlp.2", 1024, 2048);
    if (metadata.tensor_count() != 965 || metadata.require_int("general.file_type") != 7)
        throw std::runtime_error("Expected Nemotron Unified Q8_0 with 965 tensors");
    check("decoder.embedding.weight", {4096, 640}, GGML_TYPE_Q8_0);
    for (const std::string layer : {"0", "1"}) {
        check("decoder.lstm.weight_ih_l" + layer, {2560, 640}, GGML_TYPE_Q8_0);
        check("decoder.lstm.weight_hh_l" + layer, {2560, 640}, GGML_TYPE_Q8_0);
        check("decoder.lstm.bias_ih_l" + layer, {2560});
    }
    linear("decoder.decoder_projector", 640, 640);
    linear("encoder_projector", 640, 1024);
    linear("joint.head", 4096, 640);
    linear("encoder.subsampling.linear", 1024, 4096);
    for (int index : {0, 2, 3, 5, 6}) {
        const auto name = "encoder.subsampling.layers." + std::to_string(index);
        const bool pointwise = index == 3 || index == 6;
        const int kernel = pointwise ? 1 : 3;
        check(name + ".weight", {256, pointwise ? 256 : 1, kernel, kernel});
        check(name + ".bias", {256});
    }
    for (int i = 0; i < 24; ++i) {
        const auto prefix = "encoder.layers." + std::to_string(i) + ".";
        for (const auto * norm : {"norm_feed_forward1", "norm_feed_forward2", "norm_conv",
                                  "norm_self_att", "norm_out", "conv.norm"}) {
            check(prefix + norm + ".weight", {1024});
            check(prefix + norm + ".bias", {1024});
        }
        for (const auto * ff : {"feed_forward1", "feed_forward2"}) {
            linear(prefix + ff + ".linear1", 4096, 1024);
            linear(prefix + ff + ".linear2", 1024, 4096);
        }
        for (const auto * proj : {"q_proj", "k_proj", "v_proj", "o_proj"})
            linear(prefix + "self_attn." + proj, 1024, 1024);
        check(prefix + "self_attn.relative_k_proj.weight", {1024, 1024}, GGML_TYPE_Q8_0);
        check(prefix + "self_attn.bias_u", {8, 128});
        check(prefix + "self_attn.bias_v", {8, 128});
        check(prefix + "conv.norm.running_mean", {1024});
        check(prefix + "conv.norm.running_var", {1024});
        check(prefix + "conv.pointwise_conv1.weight", {2048, 1024, 1}, GGML_TYPE_F16);
        check(prefix + "conv.pointwise_conv1.bias", {2048});
        check(prefix + "conv.pointwise_conv2.weight", {1024, 1024, 1}, GGML_TYPE_F16);
        check(prefix + "conv.pointwise_conv2.bias", {1024});
        check(prefix + "conv.depthwise_conv.weight", {1024, 1, 9});
        check(prefix + "conv.depthwise_conv.bias", {1024});
    }
    return source;
}

void load_unified_prompts(const assets::GgufMetadata & metadata, ParakeetConfig & config) {
    if (metadata.require_int("stt.parakeet.prompt.num_prompts") != 128 ||
        metadata.require_int("stt.parakeet.prompt.hidden") != 2048 ||
        metadata.require_string("stt.parakeet.prompt.field") != "target_lang" ||
        metadata.require_string("stt.parakeet.prompt.activation") != "relu")
        throw std::runtime_error("Unsupported Nemotron Unified prompt MLP");
    config.auto_prompt = static_cast<int32_t>(metadata.require_int("stt.parakeet.prompt.auto_id", 127, 127));
    const auto languages = metadata.require_string_array("general.languages");
    const std::set<std::string> trained = {"bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr",
        "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk"};
    if (languages.size() != trained.size() || std::set<std::string>(languages.begin(), languages.end()) != trained)
        throw std::runtime_error("Expected 25 Nemotron Unified languages");
    const auto keys = metadata.require_string_array("stt.parakeet.prompt.dictionary.locales");
    const auto ids = metadata.require_int_array("stt.parakeet.prompt.dictionary.indices");
    if (keys.size() != 118 || ids.size() != keys.size())
        throw std::runtime_error("Invalid Nemotron Unified prompt dictionary length");
    std::set<std::string> seen;
    std::set<int64_t> slots{config.auto_prompt};
    for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i].empty() || !seen.insert(keys[i]).second || ids[i] < 0 || ids[i] >= 128 ||
            (keys[i] == "auto" && ids[i] != config.auto_prompt))
            throw std::runtime_error("Invalid Nemotron Unified prompt entry: " + keys[i]);
        if (trained.count(keys[i]) && !slots.insert(ids[i]).second)
            throw std::runtime_error("Duplicate Nemotron Unified language slot: " + keys[i]);
    }
    if (slots.size() != trained.size() + 1)
        throw std::runtime_error("Missing Nemotron Unified language prompt");
    // The checkpoint also lists untrained locales. Only aliases of trained slots are usable.
    for (size_t i = 0; i < keys.size(); ++i)
        if (slots.count(ids[i])) config.prompt_ids.emplace_back(keys[i], static_cast<int32_t>(ids[i]));
}

void validate_native_config(const assets::GgufMetadata & metadata, const ParakeetConfig & config) {
    const auto & enc = config.encoder;
    const bool unified = config.unified;
    if (enc.hidden_size != 1024 || enc.intermediate_size != 4096 ||
        enc.layers != 24 || enc.heads != 8 || enc.conv_kernel != 9 || enc.subsampling_channels != 256 ||
        enc.max_position_embeddings != 5000 || config.decoder_hidden_size != 640 ||
        config.vocab_size != (unified ? 4096 : 8193) ||
        metadata.require_bool("stt.parakeet.encoder.use_bias") != unified ||
        metadata.require_bool("stt.parakeet.encoder.xscaling") != unified ||
        metadata.require_int("stt.parakeet.encoder.att_context_left") != -1 ||
        metadata.require_int("stt.parakeet.encoder.att_context_right") != -1 ||
        metadata.require_string("stt.parakeet.encoder.att_context_style") != (unified ? "chunked_limited_with_rc" : "regular") ||
        metadata.require_int("stt.parakeet.encoder.conv_context_left") != 4 ||
        metadata.require_int("stt.parakeet.encoder.conv_context_right") != 4 ||
        metadata.require_string("stt.parakeet.encoder.conv_norm_type") != "batch_norm" ||
        metadata.require_int("stt.parakeet.joint.hidden") != 640 ||
        metadata.require_int("stt.parakeet.joint.num_extra_outputs") != (unified ? 0 : 5) ||
        metadata.require_string("stt.parakeet.joint.activation") != "relu")
        throw std::runtime_error("Unsupported Parakeet encoder, predictor or joint");
    const auto & frontend = config.frontend;
    if (frontend.feature_size != 128 || frontend.n_fft != 512 || frontend.win_length != 400 ||
        frontend.hop_length != 160 || frontend.preemphasis != 0.97f ||
        metadata.require_string("stt.frontend.type") != "mel" ||
        metadata.require_string("stt.frontend.window") != "hann" ||
        metadata.require_string("stt.frontend.normalize") != "per_feature" ||
        metadata.require_f32("stt.frontend.dither") != (unified ? 1e-5f : 0.f) ||
        metadata.require_f32("stt.frontend.f_min") != 0.f ||
        metadata.require_f32("stt.frontend.f_max") != 8000.f)
        throw std::runtime_error("Unsupported Parakeet frontend");
    if (unified) {
        if (metadata.has("stt.parakeet.encoder.length_masking") ||
            metadata.require_int_array("stt.parakeet.encoder.att_chunk_left_choices") != std::vector<int64_t>{70} ||
            metadata.require_int_array("stt.parakeet.encoder.att_chunk_chunk_choices") != std::vector<int64_t>{1, 2, 7, 13} ||
            metadata.require_int_array("stt.parakeet.encoder.att_chunk_right_choices") != std::vector<int64_t>{0, 1, 2, 3, 4, 7, 13} ||
            metadata.require_bool("stt.capability.translate") || metadata.require_bool("stt.capability.speaker_diarization") ||
            !metadata.require_bool("stt.capability.streaming") || !metadata.require_bool("stt.capability.lang_detect"))
            throw std::runtime_error("Unsupported Nemotron Unified attention or capabilities");
        return;
    }
    if (metadata.tensor_count() != 703 || metadata.require_string("stt.parakeet.encoder.length_masking") != "kestrel" ||
        config.max_symbols_per_step != 10 ||
        metadata.require_int_array("stt.parakeet.tdt.durations") != std::vector<int64_t>{0, 1, 2, 3, 4} ||
        metadata.require_string("stt.parakeet.tdt.symbol_budget") != "global")
        throw std::runtime_error("Unsupported Parakeet Ultra TDT head");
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
    const auto variant = metadata.find_string("stt.variant");
    const bool unified = variant == unified_variant;
    if (metadata.require_string("stt.parakeet.head_kind") != (unified ? "rnnt" : "tdt"))
        throw std::runtime_error("Unsupported Parakeet variant/head combination: " + path.string());
    auto assets = std::make_shared<ParakeetTDTAssets>();
    assets->impl = &implementation_for_family(family);
    auto & config = assets->config;
    const bool ultra = variant == "tdt-0.6b-ultra";
    if (unified) {
        if (family != "parakeet_tdt" || metadata.has("stt.parakeet.vad.hidden") ||
            metadata.has("stt.parakeet.tdt.durations") || metadata.has("stt.parakeet.tdt.max_symbols") ||
            metadata.has("stt.parakeet.tdt.symbol_budget"))
            throw std::runtime_error("Nemotron Unified requires parakeet_tdt with a pure RNN-T head");
        load_unified_prompts(metadata, config);
        assets->source = open_unified_source(path, metadata);
        config.unified = true;
    } else if (ultra) {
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
    config.durations.clear();
    if (!unified) {
        config.max_symbols_per_step = metadata.require_int("stt.parakeet.tdt.max_symbols");
        for (const int64_t duration : metadata.require_int_array("stt.parakeet.tdt.durations")) {
            config.durations.push_back(static_cast<int32_t>(duration));
        }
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
    if (unified) {
        const auto scores = metadata.require_f32_array("tokenizer.ggml.scores");
        const auto types = metadata.require_int_array("tokenizer.ggml.token_type");
        if (metadata.require_string("tokenizer.ggml.model") != "bpe" ||
            metadata.require_int("tokenizer.ggml.unknown_token_id") != 0 || config.blank_token_id != 4095 ||
            tokens.size() != 4096 || scores.size() != tokens.size() || types.size() != tokens.size() ||
            tokens[0] != "<unk>" || tokens[1] != "en" || types[0] != 2 || types[1] != 1 ||
            !std::all_of(scores.begin(), scores.end(), [](float value) { return std::isfinite(value); }) ||
            !std::all_of(types.begin(), types.end(), [](int64_t type) { return type >= 1 && type <= 6; }))
            throw std::runtime_error("Invalid Nemotron Unified tokenizer");
    } else if (pad == tokens.end()) {
        throw std::runtime_error("transcribe.cpp Parakeet GGUF vocabulary has no <pad> token");
    }
    config.pad_token_id = pad == tokens.end() ? -1 : static_cast<int64_t>(pad - tokens.begin());

    assets->special_token_ids.assign(static_cast<size_t>(config.vocab_size), 0);
    if (config.pad_token_id >= 0) assets->special_token_ids[static_cast<size_t>(config.pad_token_id)] = 1;
    for (const int64_t id : {metadata.require_int("tokenizer.ggml.unknown_token_id"), config.blank_token_id}) {
        if (id < 0 || id >= config.vocab_size) throw std::runtime_error("transcribe.cpp Parakeet GGUF special token id out of range");
        assets->special_token_ids[static_cast<size_t>(id)] = 1;
    }
    assets->tokenizer = std::make_shared<engine::tokenizers::HuggingFaceTokenizerJson>(std::move(tokens), "\xE2\x96\x81", true);

    const auto conv_in = assets->source->require_metadata("encoder.subsampling.layers.0.weight");
    if (conv_in.shape.size() != 4) throw std::runtime_error("transcribe.cpp Parakeet GGUF has an unexpected subsampling conv");
    config.encoder.subsampling_kernel = conv_in.shape[3];
    config.encoder.subsampling_stride = 2;
    validate_config(config);
    if (ultra || unified) {
        validate_native_config(metadata, config);
        config.variant = *variant;
        config.encoder.subsampling_scale_mode = ParakeetSubsamplingScaleMode::FromConfig;
        config.encoder.scale_input = unified;
        config.ultra = ultra;
    }
    if (family == "parakeet_tdt") enable_vocabulary(*assets);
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
    if (assets::transcribe_cpp::is_file(model_path, "tdt") || assets::transcribe_cpp::is_file(model_path, "rnnt"))
        return load_transcribe_cpp_assets(model_path, family);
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
    if (family == "parakeet_tdt") enable_vocabulary(*assets);
    else if (assets->impl->hotwords)
        assets->hotwords.emplace(assets->tokenizer->id_to_token(), decoders::HotwordConfig{},
                                 static_cast<int32_t>(assets->config.blank_token_id));
    return assets;
}

}  // namespace engine::community_models::parakeet_tdt
