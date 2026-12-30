#include "engine/community_models/parakeet_tdt/decoder.h"
#include "engine/community_models/parakeet_tdt/routing.h"
#include "engine/community_models/parakeet_tdt/word_timestamps.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::community_models::parakeet_tdt {
namespace {

using Clock = std::chrono::steady_clock;
struct GgmlDeleter { void operator()(ggml_context* c) const noexcept { if (c) ggml_free(c); } };

int32_t argmax_vocab(const std::vector<float>& v, int64_t vocab_sz) {
    return static_cast<int32_t>(std::distance(v.begin(),
        std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(vocab_sz))));
}

int32_t argmax_dur(const std::vector<float>& v, int64_t vocab_sz, int64_t n_dur) {
    auto s = v.begin() + static_cast<std::ptrdiff_t>(vocab_sz);
    return static_cast<int32_t>(std::distance(s, std::max_element(s, s + static_cast<std::ptrdiff_t>(n_dur))));
}

core::TensorValue project_frame(core::ModuleBuildContext & ctx, const ParakeetConfig & cfg,
                                const ParakeetTDTDecoderWeights & weights,
                                const core::TensorValue & frame, core::TensorValue & prompt) {
    auto input = frame;
    if (cfg.unified) {
        prompt = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 128}));
        ggml_set_input(prompt.tensor);
        auto combined = core::wrap_tensor(ggml_concat(ctx.ggml, frame.tensor, prompt.tensor, 0),
                                          core::TensorShape::from_dims({1, 1152}));
        auto hidden = modules::LinearModule({1152, 2048, true}).build(ctx, combined, weights.prompt_in);
        hidden = modules::ReluModule().build(ctx, hidden);
        input = modules::LinearModule({2048, 1024, true}).build(ctx, hidden, weights.prompt_out);
    }
    return modules::LinearModule({cfg.encoder.hidden_size, cfg.decoder_hidden_size, true})
        .build(ctx, input, weights.joint_enc);
}

}  // namespace

struct ParakeetTDTDecoderRuntime::StepGraph {
    // The CUDA/Vulkan decoder path keeps predictor state on the device.
    // These tensors have independent storage: the graph allocator must never
    // recycle them as temporary activations between decoder steps.
    std::unique_ptr<ggml_context, GgmlDeleter> state_ggml;
    ggml_backend_buffer_t state_buffer = nullptr;
    engine::core::TensorValue resident_pred_cache;
    std::unique_ptr<ggml_context, GgmlDeleter> ggml;
    ggml_cgraph* graph = nullptr;
    ggml_gallocr_t alloc = nullptr;
    engine::core::HostGraphPlan plan;
    ggml_backend_t backend = nullptr;
    engine::core::TensorValue token_id, enc_frame, prompt, embedding_scale;
    std::vector<engine::core::TensorValue> h_in, c_in, h_out, c_out;
    engine::core::TensorValue pred_cache, logits;
    ~StepGraph() {
        plan.reset();
        engine::core::release_backend_graph_resources(backend, graph, true);
        if (alloc) ggml_gallocr_free(alloc);
        if (state_buffer) ggml_backend_buffer_free(state_buffer);
    }
};

struct ParakeetTDTDecoderRuntime::JointGraph {
    std::unique_ptr<ggml_context, GgmlDeleter> ggml;
    ggml_cgraph* graph = nullptr;
    ggml_gallocr_t alloc = nullptr;
    engine::core::HostGraphPlan plan;
    ggml_backend_t backend = nullptr;
    engine::core::TensorValue enc_frame, pred_cache, logits, prompt;
    ~JointGraph() {
        plan.reset();
        engine::core::release_backend_graph_resources(backend, graph, true);
        if (alloc) ggml_gallocr_free(alloc);
    }
};

ParakeetTDTDecoderRuntime::ParakeetTDTDecoderRuntime(
    std::shared_ptr<const ParakeetTDTAssets> a, std::shared_ptr<const ParakeetWeights> w,
    engine::core::ExecutionContext& ec, size_t arena)
    : assets_(std::move(a)), weights_(std::move(w)), execution_context_(&ec), graph_arena_bytes_(arena) {
    if (!assets_ || !weights_) throw std::runtime_error("decoder requires assets/weights");
    if (assets_->config.unified && (!assets_->config.durations.empty() || assets_->config.ultra ||
                                    assets_->config.encoder.hidden_size != 1024))
        throw std::runtime_error("invalid Unified RNN-T decoder configuration");
    state_widths_ = weights_->decoder.predictor->state_widths();
    // Token-duration checkpoints already supply punctuation IDs.
    if (assets_->config.word_timestamp_mode != "token_duration") {
        const auto & vocab = assets_->tokenizer->id_to_token();
        trailing_punctuation_.reserve(vocab.size());
        for (std::string_view piece : vocab) {
            if (piece.substr(0, 3) == "\xe2\x96\x81") piece.remove_prefix(3);
            trailing_punctuation_.push_back(text::is_trailing_punctuation(piece));
        }
    }
}
ParakeetTDTDecoderRuntime::~ParakeetTDTDecoderRuntime() = default;
void ParakeetTDTDecoderRuntime::prepare() { ensure_step_graph(); ensure_joint_graph(); }

void ParakeetTDTDecoderRuntime::ensure_step_graph() {
    if (step_graph_) return;
    const auto t0 = Clock::now();
    const auto& cfg = assets_->config; const auto& dw = weights_->decoder;
    auto g = std::make_unique<StepGraph>();
    g->backend = execution_context_->backend();
    ggml_init_params p{graph_arena_bytes_, nullptr, true};
    g->ggml.reset(ggml_init(p));
    engine::core::ModuleBuildContext ctx{g->ggml.get(), "parakeet.decoder", execution_context_->backend_type()};

    const bool resident_state = dw.predictor->requires_resident_state() ||
        execution_context_->backend_type() == engine::core::BackendType::Vulkan ||
        execution_context_->backend_type() == engine::core::BackendType::Cuda;
    if (resident_state) {
        g->state_ggml.reset(ggml_init({65536, nullptr, true}));
        if (!g->state_ggml) throw std::runtime_error("decoder state context allocation failed");
    }
    engine::core::ModuleBuildContext state_ctx{
        resident_state ? g->state_ggml.get() : g->ggml.get(),
        "parakeet.decoder.state", execution_context_->backend_type()};

    g->token_id = engine::core::make_tensor(ctx, GGML_TYPE_I32, engine::core::TensorShape::from_dims({1}));
    g->enc_frame = engine::core::make_tensor(ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, cfg.encoder.hidden_size}));
    for (int64_t l = 0; l < cfg.decoder_layers; ++l) {
        g->h_in.push_back(engine::core::make_tensor(state_ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, state_widths_[0]})));
        g->c_in.push_back(engine::core::make_tensor(state_ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, state_widths_[1]})));
    }
    if (resident_state) {
        g->resident_pred_cache = engine::core::make_tensor(state_ctx, GGML_TYPE_F32,
            engine::core::TensorShape::from_dims({1, cfg.decoder_hidden_size}));
        g->state_buffer = ggml_backend_alloc_ctx_tensors(g->state_ggml.get(), execution_context_->backend());
        if (!g->state_buffer) throw std::runtime_error("decoder state buffer allocation failed");
        ggml_backend_buffer_clear(g->state_buffer, 0);
    }
    ggml_set_input(g->token_id.tensor); ggml_set_input(g->enc_frame.tensor);
    for (int64_t l = 0; l < cfg.decoder_layers; ++l) { ggml_set_input(g->h_in[static_cast<size_t>(l)].tensor); ggml_set_input(g->c_in[static_cast<size_t>(l)].tensor); }

    auto h = engine::modules::EmbeddingModule({cfg.vocab_size, cfg.decoder_hidden_size}).build(ctx, g->token_id, dw.embedding);
    h = engine::core::reshape_tensor(ctx, h, engine::core::TensorShape::from_dims({1, cfg.decoder_hidden_size}));
    if (cfg.unified) {
        g->embedding_scale = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1}));
        ggml_set_input(g->embedding_scale.tensor);
        h = core::wrap_tensor(ggml_mul(ctx.ggml, h.tensor, g->embedding_scale.tensor), h.shape);
    }
    auto prediction = dw.predictor->build(ctx, h, g->h_in, g->c_in);
    h = prediction.hidden;
    g->h_out = std::move(prediction.recurrent);
    g->c_out = std::move(prediction.auxiliary);
    auto pred = engine::modules::LinearModule({cfg.decoder_hidden_size, cfg.decoder_hidden_size, true}).build(ctx, h, dw.decoder_projector);
    g->pred_cache = pred;
    auto proj_enc = project_frame(ctx, cfg, dw, g->enc_frame, g->prompt);
    auto joint = engine::modules::AddModule().build(ctx, proj_enc, g->pred_cache);
    joint = engine::modules::ReluModule().build(ctx, joint);
    g->logits = engine::modules::LinearModule({cfg.decoder_hidden_size, static_cast<int64_t>(cfg.vocab_size + cfg.durations.size()), true}).build(ctx, joint, dw.joint_head);

    ggml_set_output(g->logits.tensor); ggml_set_output(g->pred_cache.tensor);
    for (size_t l = 0; l < g->h_out.size(); ++l) { ggml_set_output(g->h_out[l].tensor); ggml_set_output(g->c_out[l].tensor); }

    g->graph = ggml_new_graph(g->ggml.get());
    ggml_build_forward_expand(g->graph, g->logits.tensor); ggml_build_forward_expand(g->graph, g->pred_cache.tensor);
    for (size_t l = 0; l < g->h_out.size(); ++l) { ggml_build_forward_expand(g->graph, g->h_out[l].tensor); ggml_build_forward_expand(g->graph, g->c_out[l].tensor); }
    if (resident_state) {
        // Append updates after the complete logits/predictor computation. All
        // consumers of the old recurrent state therefore run before overwriting
        // it, including consumers in the next LSTM layer.
        for (size_t l = 0; l < g->h_out.size(); ++l) {
            ggml_build_forward_expand(g->graph, ggml_cpy(ctx.ggml, g->h_out[l].tensor, g->h_in[l].tensor));
            ggml_build_forward_expand(g->graph, ggml_cpy(ctx.ggml, g->c_out[l].tensor, g->c_in[l].tensor));
        }
        ggml_build_forward_expand(g->graph,
            ggml_cpy(ctx.ggml, g->pred_cache.tensor, g->resident_pred_cache.tensor));
    }

    g->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution_context_->backend()));
    if (!g->alloc || !ggml_gallocr_alloc_graph(g->alloc, g->graph)) throw std::runtime_error("step graph alloc failed");
    engine::core::validate_backend_graph_supported(execution_context_->backend(), g->graph, "Parakeet decoder");
    engine::core::prepare_host_graph_plan(*execution_context_, g->graph, g->plan);

    size_t vt = static_cast<size_t>(cfg.vocab_size + cfg.durations.size());
    logits_scratch_.assign(vt, 0.f);
    hidden_scratch_.assign(static_cast<size_t>(cfg.decoder_layers * state_widths_[0]), 0.f);
    cell_scratch_.assign(static_cast<size_t>(cfg.decoder_layers * state_widths_[1]), 0.f);
    decoder_cache_scratch_.assign(static_cast<size_t>(cfg.decoder_hidden_size), 0.f);
    hidden_read_scratch_.assign(static_cast<size_t>(state_widths_[0]), 0.f);
    cell_read_scratch_.assign(static_cast<size_t>(state_widths_[1]), 0.f);
    step_graph_ = std::move(g);
    debug::timing_log_scalar("parakeet.decoder.graph_build_ms", engine::debug::elapsed_ms(t0, Clock::now()));
}

void ParakeetTDTDecoderRuntime::ensure_joint_graph() {
    if (joint_graph_) return;
    const auto t0 = Clock::now(); const auto& cfg = assets_->config;
    auto g = std::make_unique<JointGraph>();
    g->backend = execution_context_->backend();
    ggml_init_params p{graph_arena_bytes_, nullptr, true};
    g->ggml.reset(ggml_init(p));
    engine::core::ModuleBuildContext ctx{g->ggml.get(), "parakeet.decoder_joint", execution_context_->backend_type()};
    g->enc_frame = engine::core::make_tensor(ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, cfg.encoder.hidden_size}));
    g->pred_cache = step_graph_ && step_graph_->state_buffer
        ? step_graph_->resident_pred_cache
        : engine::core::make_tensor(ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, cfg.decoder_hidden_size}));
    ggml_set_input(g->enc_frame.tensor); ggml_set_input(g->pred_cache.tensor);
    auto proj_enc = project_frame(ctx, cfg, weights_->decoder, g->enc_frame, g->prompt);
    auto joint = engine::modules::AddModule().build(ctx, proj_enc, g->pred_cache);
    joint = engine::modules::ReluModule().build(ctx, joint);
    g->logits = engine::modules::LinearModule({cfg.decoder_hidden_size, static_cast<int64_t>(cfg.vocab_size + cfg.durations.size()), true}).build(ctx, joint, weights_->decoder.joint_head);
    ggml_set_output(g->logits.tensor);
    g->graph = ggml_new_graph(g->ggml.get()); ggml_build_forward_expand(g->graph, g->logits.tensor);
    g->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution_context_->backend()));
    if (!g->alloc || !ggml_gallocr_alloc_graph(g->alloc, g->graph)) throw std::runtime_error("joint graph alloc failed");
    engine::core::validate_backend_graph_supported(execution_context_->backend(), g->graph, "Parakeet decoder joint");
    engine::core::prepare_host_graph_plan(*execution_context_, g->graph, g->plan);
    joint_graph_ = std::move(g);
    debug::timing_log_scalar("parakeet.decoder.joint_graph_build_ms", engine::debug::elapsed_ms(t0, Clock::now()));
}

void ParakeetTDTDecoderRuntime::bind_prompt(int32_t prompt_id) {
    const auto & cfg = assets_->config;
    if (prompt_id < 0) prompt_id = cfg.auto_prompt;
    if (prompt_id < 0 || static_cast<size_t>(prompt_id) >= prompt_.size() ||
        (prompt_id != cfg.auto_prompt && std::none_of(cfg.prompt_ids.begin(), cfg.prompt_ids.end(),
            [prompt_id](const auto & entry) { return entry.second == prompt_id; })))
        throw runtime::InvalidRequestError("unsupported Unified language prompt");
    if (active_prompt_ >= 0 && active_prompt_ != prompt_id)
        throw runtime::InvalidRequestError("reset decoder state before changing Unified language prompt");
    active_prompt_ = prompt_id;
    prompt_[prompt_id] = 1.f;
}

int32_t ParakeetTDTDecoderRuntime::run_joint_step(const float* enc, int32_t* out_dur_id) {
    auto& g = *joint_graph_;
    const auto& cfg = assets_->config;
    engine::core::write_tensor_f32(g.enc_frame, enc, static_cast<size_t>(cfg.encoder.hidden_size));
    if (cfg.unified) {
        if (active_prompt_ < 0) bind_prompt(-1);
        core::write_tensor_f32(g.prompt, prompt_.data(), prompt_.size());
    }
    if (!step_graph_->state_buffer) engine::core::write_tensor_f32(g.pred_cache, decoder_cache_scratch_);
    if (engine::core::compute_graph(*execution_context_, g.graph, g.plan, "Parakeet joint") != GGML_STATUS_SUCCESS)
        throw std::runtime_error("joint compute failed");
    engine::core::read_tensor_f32_into(g.logits.tensor, logits_scratch_);
    if (out_dur_id) *out_dur_id = cfg.unified ? -1 : argmax_dur(logits_scratch_, cfg.vocab_size, cfg.durations.size());
    return select_token();
}

int32_t ParakeetTDTDecoderRuntime::run_step(int32_t tok, const float* enc, bool pred_valid, int32_t* out_dur_id) {
    auto& g = *step_graph_;
    const auto& cfg = assets_->config;
    const int32_t blank = static_cast<int32_t>(cfg.blank_token_id);
    if (!pred_valid || tok != blank) {
        if (cfg.unified) {
            if (active_prompt_ < 0) bind_prompt(-1);
            core::write_tensor_f32(g.prompt, prompt_.data(), prompt_.size());
            const float scale = tok == blank ? 0.f : 1.f;
            core::write_tensor_f32(g.embedding_scale, &scale, 1);
        }
        engine::core::write_tensor_i32(g.token_id, &tok, 1);
        engine::core::write_tensor_f32(g.enc_frame, enc, static_cast<size_t>(cfg.encoder.hidden_size));
        for (int64_t l = 0; !g.state_buffer && l < cfg.decoder_layers; ++l) {
            const auto h_off = static_cast<size_t>(l * state_widths_[0]);
            const auto c_off = static_cast<size_t>(l * state_widths_[1]);
            engine::core::write_tensor_f32(g.h_in[static_cast<size_t>(l)], hidden_scratch_.data() + h_off, static_cast<size_t>(state_widths_[0]));
            engine::core::write_tensor_f32(g.c_in[static_cast<size_t>(l)], cell_scratch_.data() + c_off, static_cast<size_t>(state_widths_[1]));
        }
        if (engine::core::compute_graph(*execution_context_, g.graph, g.plan, "Parakeet step") != GGML_STATUS_SUCCESS)
            throw std::runtime_error("step compute failed");
        engine::core::read_tensor_f32_into(g.logits.tensor, logits_scratch_);
        if (!g.state_buffer) engine::core::read_tensor_f32_into(g.pred_cache.tensor, decoder_cache_scratch_);
        for (int64_t l = 0; !g.state_buffer && l < cfg.decoder_layers; ++l) {
            const auto h_off = static_cast<size_t>(l * state_widths_[0]);
            const auto c_off = static_cast<size_t>(l * state_widths_[1]);
            engine::core::read_tensor_f32_into(g.h_out[static_cast<size_t>(l)].tensor, hidden_read_scratch_);
            std::copy(hidden_read_scratch_.begin(), hidden_read_scratch_.end(), hidden_scratch_.begin() + static_cast<std::ptrdiff_t>(h_off));
            engine::core::read_tensor_f32_into(g.c_out[static_cast<size_t>(l)].tensor, cell_read_scratch_);
            std::copy(cell_read_scratch_.begin(), cell_read_scratch_.end(), cell_scratch_.begin() + static_cast<std::ptrdiff_t>(c_off));
        }
    } else {
        return run_joint_step(enc, out_dur_id);
    }
    if (out_dur_id) *out_dur_id = cfg.unified ? -1 : argmax_dur(logits_scratch_, cfg.vocab_size, cfg.durations.size());
    return select_token();
}

int32_t ParakeetTDTDecoderRuntime::select_token() {
    if (!hotwords_) return argmax_vocab(logits_scratch_, assets_->config.vocab_size);
    // The native Parakeet dictionary may rerank emitted pieces but must
    // never turn a blank (silence) into a word or alter duration logits.
    if (!assets_->impl->hotwords) {
        const auto best = argmax_vocab(logits_scratch_, assets_->config.vocab_size);
        if (best == assets_->config.blank_token_id) return best;
        logits_scratch_[assets_->config.blank_token_id] = -std::numeric_limits<float>::infinity();
    }
    return hotwords_->select(logits_scratch_.data(), assets_->config.vocab_size, hotword_state_);
}

std::string ParakeetTDTDecoderRuntime::decode_text(const std::vector<int32_t>& ids, bool keep_tags) const {
    std::vector<int32_t> f; f.reserve(ids.size());
    for (auto id : ids) {
        if (id == static_cast<int32_t>(assets_->config.blank_token_id) || id == static_cast<int32_t>(assets_->config.pad_token_id)) continue;
        if (!keep_tags && id >= 0 && id < static_cast<int32_t>(assets_->special_token_ids.size()) && assets_->special_token_ids[static_cast<size_t>(id)]) continue;
        f.push_back(id);
    }
    return assets_->tokenizer->decode_ids(f);
}

std::vector<runtime::WordTimestamp> ParakeetTDTDecoderRuntime::build_word_timestamps(
    const std::vector<int32_t>& ids,
    const std::vector<int32_t>& frame_indices,
    const std::vector<int32_t>& durs,
    int64_t audio_end_frame,
    int64_t audio_end_sample,
    ParakeetWordEnd word_end,
    std::vector<size_t> * word_token_ends) const {
    std::vector<runtime::WordTimestamp> out;
    const int64_t spf = assets_->config.frontend.hop_length * assets_->config.encoder.subsampling_factor;
    const size_t count = std::min({ids.size(), frame_indices.size(), durs.size()});
    const auto & vocab = assets_->tokenizer->id_to_token();
    const auto visible = [&](int32_t id) {
        return id >= 0 && static_cast<size_t>(id) < vocab.size() &&
               id != assets_->config.blank_token_id && id != assets_->config.pad_token_id &&
               (static_cast<size_t>(id) >= assets_->special_token_ids.size() || !assets_->special_token_ids[id]);
    };
    if (assets_->config.word_timestamp_mode == "token_duration") {
        std::vector<TimestampPiece> pieces;
        std::vector<size_t> piece_token_ends;
        pieces.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto tid = ids[i];
            if (!visible(tid)) continue;
            auto text = vocab[tid];
            size_t pos = 0;
            while ((pos = text.find("\xe2\x96\x81", pos)) != std::string::npos) {
                text.replace(pos++, 3, " ");
            }
            const auto & punctuation = assets_->config.punctuation_token_ids;
            pieces.push_back({std::move(text), frame_indices[i] * spf,
                              std::max<int32_t>(durs[i], 0) * spf,
                              std::binary_search(punctuation.begin(), punctuation.end(), tid)});
            if (word_end == ParakeetWordEnd::TokenDuration && pieces.size() > 1 && pieces.back().punctuation) {
                // NeMo TDT: delayed punctuation has zero duration at the previous token end.
                auto & piece = pieces.back();
                const auto & previous = pieces[pieces.size() - 2];
                piece.start_sample = previous.start_sample + previous.duration_samples;
                piece.duration_samples = 0;
            }
            if (word_token_ends) piece_token_ends.push_back(i + 1);
        }
        auto words = token_duration_word_timestamps(
            pieces, audio_end_sample >= 0 ? audio_end_sample : audio_end_frame * spf,
            word_token_ends);
        if (word_token_ends) {
            for (auto & end : *word_token_ends) end = piece_token_ends.at(end - 1);
        }
        return words;
    }

    const bool natural = word_end == ParakeetWordEnd::TokenDuration;
    const auto start = [&](size_t i) { return std::clamp<int64_t>(frame_indices[i], 0, audio_end_frame); };
    std::vector<int32_t> word_ids;
    decoders::group_word_pieces(count, [&](size_t i) -> decoders::WordPiece {
        if (!visible(ids[i])) return {};
        return {vocab[ids[i]], natural && trailing_punctuation_[ids[i]]
            ? decoders::PieceRole::AttachedPunctuation : decoders::PieceRole::Speech};
    }, [&](const decoders::WordRange & word) {
        // Decode the complete word together for byte fallback. NeMo assigns delayed
        // punctuation to the previous emission, even across overlapping windows.
        word_ids.clear();
        int64_t end = start(word.first);
        for (size_t i = word.first; i <= word.last; ++i) {
            if (!visible(ids[i])) continue;
            // A standalone marker before delayed punctuation contributes neither text nor time.
            if (natural && vocab[ids[i]] == "▁") continue;
            word_ids.push_back(ids[i]);
            if (natural && i != word.first && trailing_punctuation_[ids[i]]) continue;
            end = std::max(end, start(i) + std::max(durs[i], natural ? 0 : 1));
        }
        if (!natural && !out.empty())
            out.back().span.end_sample = std::max(out.back().span.start_sample, start(word.first) * spf);
        out.push_back({{start(word.first) * spf, std::min(end, audio_end_frame) * spf},
                       assets_->tokenizer->decode_ids(word_ids)});
        if (word_token_ends) word_token_ends->push_back(word.last + 1);
    });
    return out;
}

void ParakeetTDTDecoderRuntime::reset_state() {
    active_prompt_ = -1;
    prompt_.fill(0.f);
    hotword_state_ = 0;
    hotwords_.reset();
    const auto& cfg = assets_->config;
    hidden_scratch_.assign(static_cast<size_t>(cfg.decoder_layers * state_widths_[0]), 0.f);
    cell_scratch_.assign(static_cast<size_t>(cfg.decoder_layers * state_widths_[1]), 0.f);
    decoder_cache_scratch_.assign(static_cast<size_t>(cfg.decoder_hidden_size), 0.f);
    if (step_graph_ && step_graph_->state_buffer) {
        ggml_backend_buffer_clear(step_graph_->state_buffer, 0);
    }
    pending_input_token_ = static_cast<int32_t>(cfg.blank_token_id);
    predictor_cache_valid_ = false;
    state_initialized_ = true;
}

TdtFrameCursor::TdtFrameCursor(const ParakeetConfig & config, int64_t frames)
    : global_(config.ultra), frames_(frames), symbols_per_frame_(config.max_symbols_per_step),
      remaining_(symbols_per_frame_) {
    if (symbols_per_frame_ <= 0 || frames < 0 || frames > std::numeric_limits<int64_t>::max() / symbols_per_frame_)
        throw std::runtime_error("invalid TDT iteration budget");
    if (global_) remaining_ *= frames;
}

void TdtFrameCursor::advance(bool blank, int32_t duration) {
    // Ultra charges every joint evaluation, even a blank, to the whole window.
    --remaining_;
    if (duration > 0) frame_ += duration;
    else if (blank || (!global_ && remaining_ == 0)) ++frame_;
    else return;
    if (!global_) remaining_ = symbols_per_frame_;
}

ParakeetDecodedText ParakeetTDTDecoderRuntime::decode_incremental(
    const ParakeetEncodedAudio& enc,
    const ParakeetDecodeOptions& opts,
    int64_t frame_offset) {
    if (enc.valid_frames <= 0 || enc.hidden_size != assets_->config.encoder.hidden_size)
        throw std::runtime_error("decoder requires encoded frames");
    if (!state_initialized_) {
        throw std::runtime_error("incremental decoder state must be reset before decoding");
    }
    if (frame_offset < 0) {
        throw std::runtime_error("incremental decoder frame offset must be non-negative");
    }
    const auto& cfg = assets_->config;
    if (cfg.unified) {
        if (enc.valid_frames > std::numeric_limits<int32_t>::max() - frame_offset + 1 ||
            static_cast<size_t>(enc.valid_frames) > enc.values.size() / static_cast<size_t>(enc.hidden_size))
            throw std::runtime_error("invalid Unified encoded frame range");
        if (opts.hotwords && !assets_->hotwords)
            throw runtime::InvalidRequestError("This package does not support hotwords");
        if (predictor_cache_valid_ && hotwords_ != opts.hotwords)
            throw runtime::InvalidRequestError("reset decoder state before changing Unified hotwords");
        bind_prompt(opts.prompt_id);
    }
    const auto t0 = Clock::now(); ensure_step_graph();
    if (cfg.unified) ensure_joint_graph();
    hotwords_ = opts.hotwords;
    engine::core::set_backend_threads(execution_context_->backend(), execution_context_->config().threads);
    TdtFrameCursor cursor(cfg, enc.valid_frames);
    const int64_t max_tok = opts.max_tokens > 0
        ? opts.max_tokens
        : (enc.valid_frames * cfg.max_symbols_per_step);

    ParakeetDecodedText out;
    out.token_ids.reserve(static_cast<size_t>(std::min(max_tok, int64_t{4096})));
    out.token_frame_indices.reserve(out.token_ids.capacity());
    out.durations.reserve(out.token_ids.capacity());

    const int32_t blank = static_cast<int32_t>(cfg.blank_token_id);

    while (cursor.active() && static_cast<int64_t>(out.token_ids.size()) < max_tok) {
        if (opts.cancel_flag && opts.cancel_flag->load(std::memory_order_relaxed))
            throw runtime::TaskCancelled();
        const int64_t fi = cursor.frame();
        const float* f = enc.values.data() + static_cast<std::ptrdiff_t>(fi * enc.hidden_size);
        int32_t dur_id = 0;
        const int32_t tok = run_step(
            pending_input_token_,
            f,
            predictor_cache_valid_,
            cfg.unified ? nullptr : &dur_id);
        predictor_cache_valid_ = true;
        pending_input_token_ = tok;

        // RNN-T tokens span one frame but only blank or the symbol cap advances time.
        const int32_t advance = cfg.unified ? 0 : cfg.durations.at(static_cast<size_t>(dur_id));
        cursor.advance(tok == blank, advance);
        if (tok == blank) continue;

        out.token_ids.push_back(tok);
        out.token_frame_indices.push_back(static_cast<int32_t>(frame_offset + fi));
        out.durations.push_back(cfg.unified ? 1 : advance);
    }
    out = format_tokens(
        std::move(out.token_ids),
        std::move(out.token_frame_indices),
        std::move(out.durations),
        opts,
        frame_offset + enc.valid_frames);
    debug::timing_log_scalar("parakeet.decoder_ms", engine::debug::elapsed_ms(t0, Clock::now()));
    return out;
}

ParakeetDecodedText ParakeetTDTDecoderRuntime::format_tokens(
    std::vector<int32_t> token_ids,
    std::vector<int32_t> token_frame_indices,
    std::vector<int32_t> durations,
    const ParakeetDecodeOptions& opts,
    int64_t audio_end_frame) const {
    ParakeetDecodedText out;
    out.token_ids = std::move(token_ids);
    out.token_frame_indices = std::move(token_frame_indices);
    out.durations = std::move(durations);
    out.text = decode_text(out.token_ids, opts.keep_language_tags);
    out.word_timestamps = build_word_timestamps(
        out.token_ids,
        out.token_frame_indices,
        out.durations,
        audio_end_frame,
        opts.audio_end_sample,
        opts.word_end,
        opts.word_end == ParakeetWordEnd::TokenDuration ? &out.word_token_ends : nullptr);
    if (assets_->config.unified && opts.audio_end_sample >= 0) {
        for (auto & word : out.word_timestamps) {
            word.span.start_sample = std::min(word.span.start_sample, opts.audio_end_sample);
            word.span.end_sample = std::min(word.span.end_sample, opts.audio_end_sample);
        }
    }
    return out;
}

ParakeetDecodedText ParakeetTDTDecoderRuntime::decode(
    const ParakeetEncodedAudio& enc,
    const ParakeetDecodeOptions& opts) {
    reset_state();
    return decode_incremental(enc, opts);
}

}  // namespace engine::community_models::parakeet_tdt
