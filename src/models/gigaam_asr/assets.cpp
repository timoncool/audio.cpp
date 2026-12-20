#include "engine/models/gigaam_asr/model.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/assets/transcribe_cpp_gguf.h"
#include "engine/framework/io/text.h"
#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <sstream>
#include <stdexcept>

namespace engine::models::gigaam_asr {

void load_zapformer_config(GigaAMAssets & out, const io::json::Value & config);
void load_frontend(GigaAMAssets & assets, const io::json::Value & config, int64_t features);
void load_stream_contexts(GigaAMAssets & out, const io::json::Value & config);

size_t GigaAMAssets::head_index(const std::string & name) const {
    if (!zapformer) {
        return 0;
    }
    for (size_t i = 0; i < heads.size(); ++i) {
        if (heads[i].name == name) {
            return i;
        }
    }
    throw std::runtime_error("GigaAM checkpoint has no head named " + name);
}

const std::vector<tokenizers::SentencePiecePiece> & GigaAMAssets::pieces_for(size_t head) const {
    return heads.at(head).pieces;
}

std::vector<float> GigaAMAssets::language_embedding(std::string language) const {
    if (language_embeddings.empty()) {
        return {};
    }
    language = io::trim_ascii_whitespace(std::move(language));
    if (language.empty()) {
        language = default_language;
    }
    std::transform(language.begin(), language.end(), language.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    std::istringstream tags(language);
    std::set<std::string> unique_tags;
    std::vector<int> slot_counts(languages.size() + 1, 0);
    std::string tag;
    if (language.empty() || language.back() == '-') {
        throw std::runtime_error("Invalid GigaAM language hint: " + language);
    }
    while (std::getline(tags, tag, '-')) {
        // The reference deduplicates split tags before lookup strips whitespace and folds aliases.
        if (!unique_tags.insert(tag).second) {
            continue;
        }
        tag = io::trim_ascii_whitespace(std::move(tag));
        if (tag == "auto") {
            ++slot_counts[0];
            continue;
        }
        const auto found = std::find(languages.begin(), languages.end(), tag == "kz" ? "kk" : tag);
        if (found == languages.end()) {
            throw std::runtime_error("Unsupported GigaAM language hint: " + tag);
        }
        ++slot_counts[1 + static_cast<size_t>(found - languages.begin())];
    }
    std::vector<float> embedding(static_cast<size_t>(zapformer_encoder.language_dim), 0.0f);
    for (size_t slot = 0; slot < slot_counts.size(); ++slot) {
        if (slot_counts[slot] == 0) {
            continue;
        }
        const float scale = static_cast<float>(slot_counts[slot]) / static_cast<float>(unique_tags.size());
        for (size_t i = 0; i < embedding.size(); ++i) {
            embedding[i] += language_embeddings[slot * embedding.size() + i] * scale;
        }
    }
    return embedding;
}

const GigaAMAssets::StreamContext & GigaAMAssets::stream_context(int64_t future_context_ms) const {
    std::string supported;
    for (const auto & context : stream_contexts) {
        if (context.future_context_ms == future_context_ms) {
            return context;
        }
        supported += (supported.empty() ? "" : ", ") + std::to_string(context.future_context_ms);
    }
    if (stream_contexts.empty()) {
        throw std::runtime_error("This GigaAM checkpoint has no streaming contexts");
    }
    throw std::runtime_error("GigaAM future_context_ms must be one of: " + supported);
}

std::string GigaAMAssets::decode(const std::vector<int32_t> & ids, size_t head) const {
    const auto & head_tokens = pieces_for(head);
    if (!head_tokens.empty()) {
        return tokenizers::decode_sentencepiece(head_tokens, ids);
    }
    std::string text;
    for (const auto id : ids) {
        text += characters.at(static_cast<size_t>(id));
    }
    return text;
}

namespace {

// transcribe.cpp names of the Zapformer encoder, its single RNN-T head and the language conditioning.
assets::transcribe_cpp::NameRules transcribe_cpp_rules(const std::string & head) {
    const std::string h = "heads." + head;
    const std::string e = "encoder.encoder.encoders.$1.layers.$2.";
    const std::vector<std::pair<std::string, std::string>> table = {
        {R"(^frontend\.(mel_filterbank|window)$)", "frontend.$1"},
        {R"(^enc\.frontend\.conv\.0\.(weight|bias)$)", "encoder.encoder_embed.conv1.$1"},
        {R"(^enc\.frontend\.conv\.1\.(weight|bias)$)", "encoder.encoder_embed.conv2.$1"},
        {R"(^enc\.frontend\.conv\.2\.(weight|bias)$)", "encoder.encoder_embed.conv3.$1"},
        {R"(^enc\.frontend\.convnext\.conv\.dw\.(weight|bias)$)", "encoder.encoder_embed.convnext.depthwise_conv.$1"},
        {R"(^enc\.frontend\.convnext\.conv\.pw([12])\.(weight|bias)$)", "encoder.encoder_embed.convnext.pointwise_conv$1.$2"},
        {R"(^enc\.frontend\.out\.(weight|bias)$)", "encoder.encoder_embed.out.$1"},
        {R"(^enc\.stages\.(\d+)\.proj\.weight$)", "encoder.encoder.encoders.$1.proj.weight"},
        {R"(^enc\.stages\.(\d+)\.proj_out\.weight$)", "encoder.encoder.encoders.$1.proj.weight_t"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.ff([12])\.in\.(weight|bias)$)", e + "feed_forward$3.in_proj.$4"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.ff([12])\.out\.(weight|bias)$)", e + "feed_forward$3.out_proj.$4"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.attn\.in_norm\.weight$)", e + "self_attn.in_norm.weight"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.attn\.qk_in\.(weight|bias)$)", e + "self_attn.qk_in_proj.$3"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.attn\.vg_in\.(weight|bias)$)", e + "self_attn.vg_in_proj.$3"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.attn\.out\.(weight|bias)$)", e + "self_attn.out_proj.$3"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.conv_in\.(weight|bias)$)", e + "conv_module.in_proj.$3"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.conv_out\.(weight|bias)$)", e + "conv_module.out_proj.$3"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.conv\.dw\.(weight|bias)$)", e + "conv_module.depthwise_conv.$3"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.conv\.weighted_mean\.weight$)", e + "conv_module.weighted_mean.weights"},
        {R"(^enc\.stages\.(\d+)\.layers\.(\d+)\.out_norm\.weight$)", e + "norm.weight"},
        {R"(^pred\.embed\.weight$)", h + ".decoder.embed.weight"},
        {R"(^pred\.lstm\.0\.Wx$)", h + ".decoder.lstm.weight_ih_l0"},
        {R"(^pred\.lstm\.0\.Wh$)", h + ".decoder.lstm.weight_hh_l0"},
        {R"(^pred\.lstm\.0\.bias$)", h + ".decoder.lstm.bias_ih_l0"},
        {R"(^joint\.(enc|pred)\.(weight|bias)$)", h + ".joint.$1.$2"},
        {R"(^joint\.out\.(weight|bias)$)", h + ".joint.joint_net.1.$1"},
        {R"(^lang\.embed\.weight$)", "language_embedding.weight"},
        {R"(^lang\.film\.(\d+)\.(weight|bias)$)", "encoder.language_film.projections.$1.$2"},
        {R"(^lang\.fusion\.0\.(weight|bias)$)", "language_fusion.kernel.0.$1"},
        {R"(^lang\.fusion\.0\.emb\.weight$)", "language_fusion.kernel.0.language.weight"},
        {R"(^lang\.fusion\.1\.(weight|bias)$)", "language_fusion.kernel.3.$1"},
    };
    std::vector<std::pair<const char *, const char *>> view;
    view.reserve(table.size());
    for (const auto & [pattern, replacement] : table) view.emplace_back(pattern.c_str(), replacement.c_str());
    return assets::transcribe_cpp::compile_rules(view);
}

std::shared_ptr<const GigaAMAssets> load_transcribe_cpp_assets(const std::filesystem::path & path) {
    const assets::GgufMetadata m(path);
    const auto fail = [&](const std::string & what) -> std::runtime_error {
        return std::runtime_error("transcribe.cpp GigaAM GGUF " + what + ": " + path.string());
    };
    if (m.require_string("stt.gigaam.encoder.type") != "zapformer") {
        throw fail("is not a Zapformer checkpoint (GigaAM v3 files load from audio.cpp packages)");
    }
    auto out = std::make_shared<GigaAMAssets>();
    auto & z = out->zapformer_encoder;
    out->zapformer = true;
    out->rnnt = true;
    const auto activation = m.find_string("stt.gigaam.encoder.activation").value_or("silu");
    if (activation != "silu" && activation != "swish") throw fail("has an unsupported activation " + activation);
    z.shifted_swish = activation == "swish";
    if (!m.find_bool("stt.gigaam.encoder.causal_frontend").value_or(true)) throw fail("needs the causal frontend");
    z.features = m.require_int("stt.gigaam.encoder.feat_in");
    const auto frontend = m.require_int_array("stt.gigaam.encoder.frontend_channels");
    if (frontend.size() != 3) throw fail("has frontend_channels of the wrong length");
    std::copy(frontend.begin(), frontend.end(), z.frontend_channels);
    const auto layers = m.require_int_array("stt.gigaam.encoder.stage_layers");
    const auto n = layers.size();
    const auto stage = [&](const char * key) {
        auto values = m.require_int_array(key);
        if (values.size() != n) throw fail(std::string("has ") + key + " of the wrong length");
        return values;
    };
    const auto dims = stage("stt.gigaam.encoder.stage_dims");
    const auto heads = stage("stt.gigaam.encoder.stage_heads");
    const auto qdims = stage("stt.gigaam.encoder.stage_qdim");
    const auto vdims = stage("stt.gigaam.encoder.stage_vdim");
    const auto multiples = stage("stt.gigaam.encoder.stage_ff_mult");
    const auto kernels = stage("stt.gigaam.encoder.stage_conv_kernel");
    const auto ds = stage("stt.gigaam.encoder.stage_downsampling");
    if (std::any_of(ds.begin(), ds.end(), [](int64_t factor) { return factor <= 0; })) {
        throw fail("requires positive stage_downsampling factors");
    }
    if (n == 0 || dims[0] != m.require_int("stt.gigaam.encoder.d_model")) throw fail("has inconsistent stage dimensions");
    z.embed_dim = dims[0];
    GigaAMAssets::TranscribeCppScales scales;
    scales.stack_input = m.require_f32_array("stt.gigaam.encoder.stage_input_scales");
    if (scales.stack_input.size() != n) throw fail("has stage_input_scales of the wrong length");
    for (size_t i = 0; i < n; ++i) {
        if (qdims[i] % 2 != 0 || (kernels[i] != 0 && kernels[i] % 2 == 0)) {
            throw fail("has an unsupported head or kernel width");
        }
        z.stacks.push_back({dims[i], layers[i], heads[i], qdims[i], vdims[i], multiples[i], kernels[i], ds[i]});
        const auto key = "stt.gigaam.encoder.stage_" + std::to_string(i) + ".residual_scales";
        scales.stack_residual.push_back(m.require_f32_array(key.c_str()));
        if (static_cast<int64_t>(scales.stack_residual.back().size()) != layers[i] + 1) {
            throw fail("has " + key + " of the wrong length");
        }
    }
    scales.out_scale = m.require_f32("stt.gigaam.encoder.out_norm.scale");
    scales.out_eps = m.require_f32("stt.gigaam.encoder.out_norm.eps");
    out->transcribe_cpp = std::move(scales);

    GigaAMHead head;
    head.name = m.require_string("stt.variant").find("-raw-") != std::string::npos ? "raw" : "e2e";
    if (m.require_int("stt.gigaam.predictor.n_layers") != 1) throw fail("needs a single-layer LSTM predictor");
    if (m.require_string("stt.gigaam.joint.activation") != "relu") throw fail("needs a ReLU joint");
    head.predictor_hidden = m.require_int("stt.gigaam.predictor.hidden");
    head.joint_hidden = m.require_int("stt.gigaam.joint.hidden");
    head.classes = m.require_int("stt.gigaam.joint.num_classes");
    if (m.has("stt.gigaam.rnnt.max_symbols")) {
        head.max_symbols_per_step = m.require_int("stt.gigaam.rnnt.max_symbols");
        if (head.max_symbols_per_step <= 0) throw fail("requires positive stt.gigaam.rnnt.max_symbols");
    }
    const auto tokens = m.require_string_array("tokenizer.ggml.tokens");
    const auto token_scores = m.require_f32_array("tokenizer.ggml.scores");
    const auto token_types = m.require_int_array("tokenizer.ggml.token_type");
    const auto blank = m.require_int("tokenizer.ggml.blank_token_id");
    if (static_cast<int64_t>(tokens.size()) != head.classes || token_scores.size() != tokens.size() ||
        token_types.size() != tokens.size() || blank != head.classes - 1 ||
        m.require_int("stt.gigaam.predictor.vocab") != head.classes) {
        throw fail("vocabulary does not match the classifier");
    }
    // The blank class follows the SentencePiece pieces.
    for (int64_t i = 0; i < blank; ++i) {
        const auto type = token_types[static_cast<size_t>(i)];
        if (type < 1 || type > 6) throw fail("has an unknown token type");
        head.pieces.push_back({static_cast<int>(i), token_scores[static_cast<size_t>(i)], tokens[static_cast<size_t>(i)],
            static_cast<tokenizers::SentencePieceType>(type)});
    }
    const auto tokenizer_model = m.require_string("tokenizer.ggml.model");
    if (tokenizer_model != "bpe" && tokenizer_model != "unigram") throw fail("has an unknown tokenizer model " + tokenizer_model);
    tokenizers::load_sentencepiece_pieces(head.pieces,
        tokenizer_model == "bpe" ? tokenizers::SentencePieceModelType::Bpe : tokenizers::SentencePieceModelType::Unigram);
    out->heads.push_back(std::move(head));
    out->source = assets::transcribe_cpp::open_renamed(path, transcribe_cpp_rules(out->heads.front().name));

    if (m.has("stt.gigaam.language.codes")) {
        out->languages = m.require_string_array("stt.gigaam.language.codes");
        z.language_dim = m.require_int("stt.gigaam.language.embedding_dim");
        const auto film = m.require_int_array("stt.gigaam.language.film_layers");
        if (film.empty()) throw fail("has no FiLM layers");
        z.film_every = film[0] + 1;
        for (size_t i = 0; i < film.size(); ++i) {
            if (film[i] != static_cast<int64_t>(i + 1) * z.film_every - 1) throw fail("has FiLM layers off a fixed interval");
        }
        z.fusion_hidden = out->source->require_metadata("language_fusion.kernel.0.bias").shape.at(0);
        const auto slots = out->source->require_metadata("language_embedding.weight").shape.at(0);
        if (slots <= static_cast<int64_t>(out->languages.size())) throw fail("has too few language slots");
        out->default_language = "auto";
        out->language_embeddings = out->source->require_f32("language_embedding.weight", {slots, z.language_dim});
    } else {
        out->languages = {"ru", "en"};
    }

    if (m.require_string("stt.frontend.type") != "mel" || m.require_int("stt.frontend.sample_rate") != 16000 ||
        m.require_int("stt.frontend.num_mels") != z.features || m.find_bool("stt.frontend.center").value_or(false) ||
        m.require_string("stt.frontend.window") != "hann_periodic" || m.require_string("stt.frontend.normalize") != "none" ||
        m.require_number("stt.frontend.pre_emphasis") != 0.0 || m.require_number("stt.frontend.dither") != 0.0) {
        throw fail("has a frontend audio.cpp does not compute");
    }
    audio::STFTConfig stft;
    stft.n_fft = m.require_int("stt.frontend.n_fft");
    stft.win_length = m.require_int("stt.frontend.win_length");
    if (stft.win_length <= 0 || stft.win_length > stft.n_fft) {
        throw fail("requires 0 < win_length <= n_fft");
    }
    stft.hop_length = m.require_int("stt.frontend.hop_length");
    // The fixed streaming contexts require 40 ms per encoder frame (four 10 ms hops at 16 kHz).
    if (stft.hop_length != 160) throw fail("requires stt.frontend.hop_length = 160");
    if (stft.n_fft < stft.hop_length) throw fail("requires n_fft >= hop_length");
    stft.center = false;
    const auto window = out->source->require_f32("frontend.window", {stft.win_length});
    const int64_t bins = stft.n_fft / 2 + 1;
    audio::AudioTensor filterbank;
    filterbank.shape = {z.features, bins};
    filterbank.values = out->source->require_f32("frontend.mel_filterbank", {z.features, bins});
    out->frontend = std::make_unique<GigaAMFrontend>(stft, window, std::move(filterbank));
    // transcribe.cpp packages carry no streaming config. Their Zapformer checkpoints, GigaAM-v4 and Multilingual-v2,
    // are dual-mode with one config.json: chunk_size [-1, 4, 8, 16], window_size [32, 0] for each chunk,
    // streaming.contexts 160/320/640 ms with left_context 32.
    const int64_t frame_ms = 1000 * stft.hop_length * 4 / 16000;
    const auto downsampling = z.max_downsampling();
    for (const auto factor : ds) {
        if (downsampling % factor != 0) {
            throw fail("requires every stage_downsampling factor to divide the maximum factor");
        }
    }
    for (const int64_t ms : {160, 320, 640}) {
        GigaAMAssets::StreamContext c;
        c.future_context_ms = ms;
        c.encoder.chunk = ms / frame_ms;
        c.encoder.left_context = 32;
        if (c.encoder.chunk % downsampling != 0 || c.encoder.left_context % downsampling != 0) {
            throw fail("has a " + std::to_string(ms) + " ms streaming context incompatible with encoder downsampling");
        }
        c.encoder.window_left = 32;
        c.encoder.window_right = 0;
        out->stream_contexts.push_back(c);
    }
    return out;
}

// The v3/multilingual rotary Conformer settings, shared by the ASR checkpoints and GigaAM's VAD.
void load_conformer_config(GigaAMAssets & out, const io::json::Value & encoder) {
    namespace json = io::json;
    auto & c = out.encoder;
    c.features = json::require_i64(encoder, "feat_in");
    c.hidden_size = json::require_i64(encoder, "d_model");
    c.intermediate_size = c.hidden_size * json::require_i64(encoder, "ff_expansion_factor");
    c.heads = json::require_i64(encoder, "n_heads");
    c.conv_kernel = json::require_i64(encoder, "conv_kernel_size");
    c.subsampling_kernel = json::require_i64(encoder, "subs_kernel_size");
    c.rope_theta = static_cast<float>(json::require_i64(encoder, "pos_emb_max_len"));
    out.layers = json::require_i64(encoder, "n_layers");
    if (json::require_string(encoder, "self_attention_model") != "rotary" ||
        json::require_string(encoder, "conv_norm_type") != "layer_norm" ||
        json::require_string(encoder, "subsampling") != "conv1d" ||
        json::require_i64(encoder, "subsampling_factor") != 4) {
        throw std::runtime_error("GigaAM requires the v3/multilingual rotary Conformer architecture");
    }
}

}  // namespace

bool is_transcribe_cpp_file(const std::filesystem::path & path) {
    return assets::transcribe_cpp::is_file(path, "rnnt", "gigaam");
}

std::shared_ptr<const GigaAMAssets> load_gigaam_assets(const std::filesystem::path & path) {
    namespace json = io::json;
    if (is_transcribe_cpp_file(path)) return load_transcribe_cpp_assets(path);
    auto out = std::make_shared<GigaAMAssets>();
    out->resources = model_spec::load_resource_bundle_for_family(path, "gigaam_asr");
    out->source = out->resources.open_tensor_source("weights");
    const auto config = out->resources.parse_json("config");
    const auto & encoder = config.require("encoder");
    if (json::optional_string(encoder, "_target_", "").find("ZapformerEncoder") != std::string::npos) {
        out->languages = {"ru", "en"};
        load_zapformer_config(*out, config);
        load_frontend(*out, config, out->zapformer_encoder.features);
        load_stream_contexts(*out, config);
        return out;
    }
    const auto model_name = json::optional_string(config, "model_name", "");
    if (model_name == "vad") {
        throw std::runtime_error("This is GigaAM's VAD checkpoint; load it with the gigaam_vad family");
    }
    out->languages = model_name.rfind("multilingual", 0) == 0
        ? std::vector<std::string>{"ru", "en", "kk", "ky", "uz"}
        : std::vector<std::string>{"ru"};
    load_conformer_config(*out, encoder);
    const auto & c = out->encoder;
    const auto & head = config.require("head");
    auto & head_config = out->heads.emplace_back();
    const auto & decoding = config.require("decoding");
    const auto decoder_type = json::require_string(decoding, "_target_");
    out->rnnt = decoder_type == "modeling_gigaam.RNNTGreedyDecoding";
    if (!out->rnnt && decoder_type != "modeling_gigaam.CTCGreedyDecoding") {
        throw std::runtime_error("Unsupported GigaAM decoding type: " + decoder_type);
    }
    if (out->rnnt) {
        const auto & predictor = head.require("decoder");
        const auto & joint = head.require("joint");
        if (json::require_i64(predictor, "pred_rnn_layers") != 1) {
            throw std::runtime_error("GigaAM RNN-T requires a single-layer LSTM predictor");
        }
        head_config.predictor_hidden = json::require_i64(predictor, "pred_hidden");
        head_config.joint_hidden = json::require_i64(joint, "joint_hidden");
        head_config.classes = json::require_i64(joint, "num_classes");
        head_config.max_symbols_per_step = json::optional_i64(decoding, "max_symbols_per_step", 10);
    } else {
        head_config.classes = json::require_i64(head, "num_classes");
    }
    const auto tokenizer = json::optional_nullable_string(decoding, "model_path", "");
    if (!tokenizer.empty()) {
        out->resources.add_model_file("tokenizer", tokenizer);
        head_config.pieces = tokenizers::load_sentencepiece_model(out->resources.require_file("tokenizer"));
    } else {
        out->characters = json::require_string_array(decoding, "vocabulary");
    }
    if (static_cast<int64_t>(head_config.pieces.size() + out->characters.size()) + 1 != head_config.classes) {
        throw std::runtime_error("GigaAM tokenizer size does not match the classifier");
    }

    load_frontend(*out, config, c.features);
    return out;
}

std::shared_ptr<const GigaAMAssets> load_gigaam_vad_assets(const std::filesystem::path & path) {
    namespace json = io::json;
    auto out = std::make_shared<GigaAMAssets>();
    out->resources = model_spec::load_resource_bundle_for_family(path, "gigaam_vad");
    out->source = out->resources.open_tensor_source("weights");
    const auto config = out->resources.parse_json("config");
    if (json::optional_string(config, "model_name", "") != "vad") {
        throw std::runtime_error("GigaAM VAD expects GigaAM's vad_config.json (model_name vad)");
    }
    out->vad = true;
    load_conformer_config(*out, config.require("encoder"));
    // One sigmoid output per encoder frame, no decoding or tokenizer.
    const auto & head = config.require("head");
    auto & head_config = out->heads.emplace_back();
    head_config.classes = json::require_i64(head, "num_classes");
    if (head_config.classes != 1 || json::require_i64(head, "feat_in") != out->encoder.hidden_size) {
        throw std::runtime_error("GigaAM VAD expects a one-class head on the encoder output");
    }
    if (const auto * vad = config.find("vad")) {
        out->vad_window_sec = json::optional_f32(*vad, "window_sec", 10.0f);
    }
    if (!(out->vad_window_sec > 0.0)) {
        throw std::runtime_error("GigaAM VAD window_sec must be positive");
    }
    load_frontend(*out, config, out->encoder.features);
    return out;
}

namespace {

// Encoder list settings (frontend channels and per-stack values), stored by the converter as integer arrays.
std::vector<int64_t> encoder_array(const io::json::Value & encoder, const std::string & key, size_t count) {
    const auto & value = encoder.require(key);
    // GGUFs converted before this normalization embed the checkpoint's "a,b,c" strings and must be re-converted.
    if (!value.is_array() || value.as_array().empty() || (count != 0 && value.as_array().size() != count)) {
        throw std::runtime_error("GigaAM Zapformer encoder option " + key +
            " must be an integer array of the expected length; re-convert with tools/gguf/gigaam_asr_convert.py");
    }
    return io::json::number_array_as<int64_t>(value);
}

void load_language_conditioning(GigaAMAssets & out, const io::json::Value & config) {
    namespace json = io::json;
    const auto * language = config.find("language_conditioning");
    if (language == nullptr || language->is_null()) {
        return;
    }
    auto & z = out.zapformer_encoder;
    if (const auto * film = language->find("film"); film && json::optional_bool(*film, "enabled", false)) {
        z.film_every = json::optional_i64(*film, "every_n", 4);
        if (json::optional_string(*film, "placement", "every_n") != "every_n" || z.film_every < 1) {
            throw std::runtime_error("Unsupported GigaAM language FiLM placement");
        }
    }
    if (const auto * fusion = language->find("late_fusion"); fusion && json::optional_bool(*fusion, "enabled", false)) {
        z.fusion_hidden = json::optional_i64(*fusion, "hidden", 2048);
        if (json::optional_string(*fusion, "fusion", "mlp") != "mlp" ||
            json::optional_string(*fusion, "activation", "relu") != "relu" || z.fusion_hidden < 1) {
            throw std::runtime_error("Unsupported GigaAM language fusion configuration");
        }
    }
    if (z.film_every == 0 && z.fusion_hidden == 0) {
        return;
    }
    z.language_dim = json::require_i64(*language, "embedding_dim");
    out.languages = json::require_string_array(*language, "languages");
    const auto slots = json::require_i64(*language, "num_slots");
    // Slot 0 stores the automatic language prior.
    if (z.language_dim < 1 || slots <= static_cast<int64_t>(out.languages.size())) {
        throw std::runtime_error("Invalid GigaAM language embedding dimensions");
    }
    out.default_language = json::optional_nullable_string(*language, "default_tag", "");
    if (out.default_language.empty()) {
        out.default_language = "auto";
    }
    out.language_embeddings = out.source->require_f32("language_embedding.weight", {slots, z.language_dim});
}

}  // namespace

void load_zapformer_config(GigaAMAssets & out, const io::json::Value & config) {
    namespace json = io::json;
    const auto & encoder = config.require("encoder");
    const auto activation = json::optional_string(encoder, "activation", "swish");
    if (activation != "SiLU" && activation != "swish") {
        throw std::runtime_error("Unsupported GigaAM Zapformer activation: " + activation);
    }
    if (json::optional_bool(encoder, "causal", false)) {
        throw std::runtime_error("GigaAM Zapformer supports the full-context (non-causal) encoder only");
    }
    if (!json::optional_bool(encoder, "causal_frontend", false)) {
        throw std::runtime_error("GigaAM Zapformer supports the causal frontend only");
    }
    if (encoder.find("embed_dim") != nullptr && !encoder.require("embed_dim").is_null()) {
        throw std::runtime_error("GigaAM Zapformer requires embed_dim = encoder_dim[0]");
    }
    auto & z = out.zapformer_encoder;
    out.zapformer = true;
    z.shifted_swish = activation == "swish";
    z.features = json::optional_i64(encoder, "in_channels", 64);
    const auto frontend = encoder_array(encoder, "frontend_channels", 3);
    std::copy(frontend.begin(), frontend.end(), z.frontend_channels);
    const auto ds = encoder_array(encoder, "downsampling_factor", 0);
    const auto n = ds.size();
    const auto dims = encoder_array(encoder, "encoder_dim", n);
    const auto layers = encoder_array(encoder, "num_encoder_layers", n);
    const auto heads = encoder_array(encoder, "num_heads", n);
    const auto qdims = encoder_array(encoder, "query_head_dim", n);
    const auto vdims = encoder_array(encoder, "value_head_dim", n);
    const auto multiples = encoder_array(encoder, "feedforward_multiple", n);
    const auto kernels = encoder_array(encoder, "conv_params", n);
    z.embed_dim = dims[0];
    for (size_t i = 0; i < n; ++i) {
        if (qdims[i] % 2 != 0 || (kernels[i] != 0 && kernels[i] % 2 == 0)) {
            throw std::runtime_error("GigaAM Zapformer stack has an unsupported head or kernel width");
        }
        z.stacks.push_back({dims[i], layers[i], heads[i], qdims[i], vdims[i], multiples[i], kernels[i], ds[i]});
    }

    const auto & heads_config = config.require("heads");
    const auto & decodings = config.require("decodings");
    for (const auto * name : {"e2e", "raw"}) {
        const auto * head = heads_config.find(name);
        if (head == nullptr) {
            continue;
        }
        if (json::require_string(*head, "_target_").find("RNNTHead") == std::string::npos) {
            throw std::runtime_error("GigaAM Zapformer supports RNN-T heads only");
        }
        const auto & predictor = head->require("decoder");
        const auto & joint = head->require("joint");
        if (json::require_i64(predictor, "pred_rnn_layers") != 1) {
            throw std::runtime_error("GigaAM RNN-T requires a single-layer LSTM predictor");
        }
        GigaAMHead loaded;
        loaded.name = name;
        loaded.predictor_hidden = json::require_i64(predictor, "pred_hidden");
        loaded.joint_hidden = json::require_i64(joint, "joint_hidden");
        loaded.classes = json::require_i64(joint, "num_classes");
        if (json::require_i64(joint, "enc_hidden") != z.embed_dim ||
            json::require_i64(predictor, "num_classes") != loaded.classes ||
            json::require_i64(joint, "pred_hidden") != loaded.predictor_hidden) {
            throw std::runtime_error("GigaAM RNN-T head " + loaded.name + " has inconsistent dimensions");
        }
        const auto & decoding = decodings.require(name);
        loaded.max_symbols_per_step = json::optional_i64(decoding, "max_symbols_per_step", 10);
        const auto file = json::require_string(decoding, "model_path");
        const std::string id = std::string("tokenizer_") + name;
        out.resources.add_model_file(id, file);
        loaded.pieces = tokenizers::load_sentencepiece_model(out.resources.require_file(id));
        if (static_cast<int64_t>(loaded.pieces.size()) + 1 != loaded.classes) {
            throw std::runtime_error("GigaAM tokenizer size does not match the classifier");
        }
        out.heads.push_back(std::move(loaded));
    }
    if (out.heads.empty()) {
        throw std::runtime_error("GigaAM Zapformer checkpoint has no e2e or raw head");
    }
    load_language_conditioning(out, config);
    out.rnnt = true;
}

// Dual-mode Zapformer checkpoints list their chunk sizes (encoder frames, -1 = full context) with an attention window
// each, and "streaming.contexts" names the usable ones in milliseconds of future context.
void load_stream_contexts(GigaAMAssets & out, const io::json::Value & config) {
    namespace json = io::json;
    const auto * streaming = config.find("streaming");
    const auto & encoder = config.require("encoder");
    if (streaming == nullptr || streaming->find("contexts") == nullptr || !json::optional_bool(encoder, "dual_mode", false)) {
        return;
    }
    if (encoder.find("chunk_window") != nullptr && !encoder.require("chunk_window").is_null()) {
        throw std::runtime_error("GigaAM Zapformer streaming does not support chunk_window");
    }
    const auto & pre = config.require("preprocessor");
    const int64_t frame_ms = 1000 * json::require_i64(pre, "hop_length") * 4 / json::require_i64(pre, "sample_rate");
    const auto chunks = json::require_i64_array_or_scalar(encoder, "chunk_size");
    const auto & windows = encoder.require("window_size").as_array();
    if (windows.size() != chunks.size()) {
        throw std::runtime_error("GigaAM Zapformer encoder chunk_size and window_size lists differ in length");
    }
    for (const auto & context : streaming->require("contexts").as_array()) {
        GigaAMAssets::StreamContext c;
        c.future_context_ms = json::require_i64(context, "future_context_ms");
        c.encoder.chunk = c.future_context_ms / frame_ms;
        c.encoder.left_context = json::require_i64(context, "left_context");
        const auto found = std::find(chunks.begin(), chunks.end(), c.encoder.chunk);
        if (c.future_context_ms % frame_ms != 0 || found == chunks.end() || c.encoder.left_context < 0 ||
            c.encoder.chunk % out.zapformer_encoder.max_downsampling() != 0 ||
            c.encoder.left_context % out.zapformer_encoder.max_downsampling() != 0) {
            throw std::runtime_error("GigaAM Zapformer streaming context " + std::to_string(c.future_context_ms) +
                " ms does not match the encoder chunk sizes");
        }
        const auto window = json::number_array_as<int64_t>(windows[static_cast<size_t>(found - chunks.begin())]);
        if (window.size() != 2) {
            throw std::runtime_error("GigaAM Zapformer encoder window_size entries must be [left, right]");
        }
        c.encoder.window_left = window[0];
        c.encoder.window_right = window[1];
        out.stream_contexts.push_back(c);
    }
}

void load_frontend(GigaAMAssets & assets, const io::json::Value & config, int64_t features) {
    namespace json = io::json;
    auto * out = &assets;
    const auto & pre = config.require("preprocessor");
    if (json::require_i64(pre, "sample_rate") != 16000 ||
        json::require_i64(pre, "features") != features) {
        throw std::runtime_error("GigaAM frontend configuration does not match the encoder");
    }
    audio::STFTConfig stft;
    stft.n_fft = json::require_i64(pre, "n_fft");
    stft.win_length = json::require_i64(pre, "win_length");
    stft.hop_length = json::require_i64(pre, "hop_length");
    stft.center = json::require_bool(pre, "center");
    const auto window = out->source->require_f32("preprocessor.featurizer.0.spectrogram.window", {stft.win_length});
    const int64_t bins = stft.n_fft / 2 + 1;
    const auto bank = out->source->require_f32("preprocessor.featurizer.0.mel_scale.fb", {bins, features});
    audio::AudioTensor filterbank;
    filterbank.shape = {features, bins};
    filterbank.values.resize(bank.size());
    for (int64_t m = 0; m < features; ++m) {
        for (int64_t f = 0; f < bins; ++f) {
            filterbank.values[static_cast<size_t>(m * bins + f)] = bank[static_cast<size_t>(f * features + m)];
        }
    }
    out->frontend = std::make_unique<GigaAMFrontend>(stft, window, std::move(filterbank));
}

}  // namespace engine::models::gigaam_asr
