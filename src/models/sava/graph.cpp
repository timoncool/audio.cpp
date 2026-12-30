// Adapted from transcribe.cpp SAVA (490110a7), MIT.
// Copyright (c) 2026 The transcribe.cpp authors. See THIRD-PARTY.

#include "detail.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace engine::models::sava {

ggml_tensor * Runtime::Impl::project(const std::string & name, Tensor x, int rows) {
    auto * ctx = context.get();
    auto * matrix = weight(name + ".weight", static_cast<int>(x->ne[0]), rows, true);
    // Match the reference's minimum matmul width and CPU reduction order.
    // Only one column ever enters a scan or updates a cache.
    auto * batch = ggml_repeat_4d(ctx, x, x->ne[0], columns, 1, 1);
    return ggml_view_1d(ctx, ggml_mul_mat(ctx, matrix, batch), rows, 0);
}

ggml_tensor * Runtime::Impl::norm(const std::string & name, Tensor x) {
    auto * ctx = context.get();
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, epsilon), weight(name + ".weight", static_cast<int>(x->ne[0])));
}

ggml_tensor * Runtime::Impl::mlp(const std::string & prefix, Tensor x, int width) {
    auto * ctx = context.get();
    auto * input = norm(prefix + ".norm_mlp", x);
    auto * gate = ggml_silu(ctx, project(prefix + ".mlp.gate", input, width));
    auto * up = project(prefix + ".mlp.up", input, width);
    return ggml_add(ctx, x, project(prefix + ".mlp.down", ggml_mul(ctx, gate, up), hidden));
}

ggml_tensor * Runtime::Impl::mamba(const std::string & prefix, Tensor x, MambaState state) {
    auto * ctx = context.get();
    constexpr int heads = inner / head_dim;
    constexpr size_t bytes = sizeof(float);
    const auto base = prefix + ".ssm.";
    auto * input = project(base + "in", norm(prefix + ".norm_mix", x), inner + conv_dim + heads);
    auto * gate = ggml_view_1d(ctx, input, inner, 0);
    auto * raw = ggml_view_2d(ctx, input, 1, conv_dim, bytes, inner * bytes);
    auto * dt = ggml_view_1d(ctx, input, heads, (inner + conv_dim) * bytes);
    dt = ggml_add(ctx, dt, weight(base + "dt.bias", heads));

    auto * sequence = ggml_concat(ctx, state.conv, raw, 0);
    auto * conv = ggml_ssm_conv(ctx, sequence, weight(base + "conv1d.weight", 4, conv_dim));
    conv = ggml_silu(ctx, ggml_add(ctx, conv, weight(base + "conv1d.bias", conv_dim)));
    auto * signal = ggml_view_4d(ctx, conv, head_dim, heads, 1, 1,
                                head_dim * bytes, conv->nb[1], conv->nb[1], 0);
    auto * b = ggml_view_4d(ctx, conv, state_size, 1, 1, 1,
                           state_size * bytes, conv->nb[1], conv->nb[1], inner * bytes);
    auto * c = ggml_view_4d(ctx, conv, state_size, 1, 1, 1,
                           state_size * bytes, conv->nb[1], conv->nb[1], (inner + state_size) * bytes);
    auto * scan = ggml_ssm_scan(ctx, state.scan, signal, dt, weight(base + "a", 1, heads), b, c, ids);
    auto * next = ggml_view_4d(ctx, scan, state_size, head_dim, heads, 1, state.scan->nb[1],
                              state.scan->nb[2], state.scan->nb[3], inner * bytes);
    writes.push_back(ggml_cpy(ctx, next, state.scan));
    auto * recent = ggml_view_2d(ctx, sequence, 3, conv_dim, sequence->nb[1], bytes);
    writes.push_back(ggml_cpy(ctx, recent, state.conv));

    auto * y = ggml_view_2d(ctx, scan, head_dim, heads, head_dim * bytes, 0);
    auto * skip = ggml_reshape_2d(ctx, weight(base + "d", heads), 1, heads);
    y = ggml_add(ctx, y, ggml_mul(ctx, signal, skip));
    y = ggml_mul(ctx, ggml_reshape_1d(ctx, y, inner), ggml_silu(ctx, gate));
    return project(base + "out", norm(base + "norm_gated", y), hidden);
}

ggml_tensor * Runtime::Impl::rotate(Tensor x) {
    auto * ctx = context.get();
    constexpr int half = head_dim / 2;
    auto * first = ggml_view_2d(ctx, x, half, x->ne[1], x->nb[1], 0);
    auto * second = ggml_view_2d(ctx, x, half, x->ne[1], x->nb[1], half * sizeof(float));
    auto * a = ggml_sub(ctx, ggml_mul(ctx, first, cosine), ggml_mul(ctx, second, sine));
    auto * b = ggml_add(ctx, ggml_mul(ctx, second, cosine), ggml_mul(ctx, first, sine));
    return ggml_concat(ctx, a, b, 0);
}

ggml_tensor * Runtime::Impl::attention(const std::string & prefix, Tensor x, AttentionState state) {
    auto * ctx = context.get();
    constexpr int heads = 8;
    constexpr int kv_heads = 2;
    constexpr int kv = head_dim * kv_heads;
    constexpr size_t stride = head_dim * sizeof(float);
    const auto base = prefix + ".attn.";
    auto * qkv = project(base + "qkv", norm(prefix + ".norm_attn", x), hidden + 2 * kv);
    auto * q = ggml_view_2d(ctx, qkv, head_dim, heads, stride, 0);
    auto * k = ggml_view_2d(ctx, qkv, head_dim, kv_heads, stride, heads * stride);
    auto * v = ggml_view_1d(ctx, qkv, kv, (heads + kv_heads) * stride);
    q = rotate(norm(base + "q_norm", q));
    k = rotate(norm(base + "k_norm", k));

    auto * keys = ggml_set_rows(ctx, state.keys, ggml_reshape_1d(ctx, k, kv), slot);
    auto * values = ggml_set_rows(ctx, ggml_reshape_3d(ctx, state.values, 1, ring, kv),
                                 ggml_reshape_3d(ctx, v, 1, 1, kv), slot);
    keys = ggml_permute(ctx, ggml_reshape_3d(ctx, keys, head_dim, kv_heads, ring), 0, 2, 1, 3);
    values = ggml_reshape_3d(ctx, values, ring, head_dim, kv_heads);
    q = ggml_repeat_4d(ctx, q, head_dim, heads, columns, 1);
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    auto * scores = ggml_mul_mat(ctx, keys, q);
    scores = ggml_soft_max_ext(ctx, scores, mask, 1.0f / std::sqrt(float(head_dim)), 0.0f);
    auto * result = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, values, scores), 0, 2, 1, 3));

    // Exclusive attention removes each head's projection onto its own value.
    auto * output = ggml_view_3d(ctx, result, head_dim, heads / kv_heads, kv_heads,
                                 stride, stride * (heads / kv_heads), 0);
    auto * value = ggml_reshape_3d(ctx, v, head_dim, 1, kv_heads);
    auto * dot = ggml_sum_rows(ctx, ggml_mul(ctx, output, value));
    auto * squared = ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, value)),
                               1e-12f, std::numeric_limits<float>::max());
    auto * projection = ggml_mul(ctx, ggml_repeat(ctx, value, output), ggml_div(ctx, dot, squared));
    output = ggml_sub(ctx, output, projection);
    return project(base + "out", ggml_reshape_1d(ctx, output, hidden), hidden);
}

void Runtime::Impl::build_graph() {
    state_context.reset(ggml_init({32 * ggml_tensor_overhead(), nullptr, true}));
    if (!state_context) throw std::runtime_error("SAVA state context allocation failed");
    auto * storage = state_context.get();
    tail = ggml_new_tensor_1d(storage, GGML_TYPE_F32, row_width);
    previous_speech = ggml_new_tensor_1d(storage, GGML_TYPE_F32, 1);
    for (auto & state : recurrent) {
        state.conv = ggml_new_tensor_2d(storage, GGML_TYPE_F32, 3, conv_dim);
        state.scan = ggml_new_tensor_4d(storage, GGML_TYPE_F32, state_size, head_dim, inner / head_dim, 1);
    }
    for (auto & state : attention_cache) {
        state.keys = ggml_new_tensor_2d(storage, GGML_TYPE_F32, 2 * head_dim, ring);
        state.values = ggml_new_tensor_2d(storage, GGML_TYPE_F32, ring, 2 * head_dim);
    }
    state_buffer.reset(ggml_backend_alloc_ctx_tensors(storage, backend));
    if (!state_buffer) throw std::runtime_error("SAVA state allocation failed");

    constexpr size_t capacity = 2048;
    const auto size = ggml_graph_overhead_custom(capacity, false) + capacity * ggml_tensor_overhead();
    context.reset(ggml_init({size, nullptr, true}));
    if (!context) throw std::runtime_error("SAVA graph context allocation failed");
    auto * ctx = context.get();
    row = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, row_width);
    ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    slot = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ring, columns);
    cosine = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim / 2);
    sine = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim / 2);
    for (auto * tensor : {row, ids, slot, mask, cosine, sine}) ggml_set_input(tensor);

    auto * mixed = project("mixer.proj", ggml_concat(ctx, tail, row, 0), hidden);
    auto * x = norm("mixer.norm_out", mixed);
    writes.push_back(ggml_cpy(ctx, row, tail));
    for (size_t i = 0; i < recurrent.size(); ++i) {
        const auto prefix = "trunk." + std::to_string(i);
        x = mlp(prefix, ggml_add(ctx, x, mamba(prefix, x, recurrent[i])), 2048);
    }
    x = mlp("trunk.3", ggml_add(ctx, x, attention("trunk.3", x, attention_cache[0])), 2048);
    auto * trunk = norm("trunk.norm_out", x);

    auto * vad = project("head.vad.down", norm("head.vad.norm_in", trunk), hidden);
    vad = ggml_add(ctx, vad, attention("head.vad.blk", vad, attention_cache[1]));
    vad = norm("head.vad.norm_out", mlp("head.vad.blk", vad, 1536));
    on_time = ggml_add(ctx, project("head.vad.readout", vad, 1), weight("head.vad.readout.bias", 1));
    speech = ggml_add(ctx, project("head.vad.readout_la", vad, 1), weight("head.vad.readout_la.bias", 1));
    writes.push_back(ggml_cpy(ctx, ggml_sigmoid(ctx, on_time), previous_speech));

    auto * embedding = ggml_mul(ctx, weight("head.turn.speech_embed.weight", 64), previous_speech);
    embedding = ggml_add(ctx, embedding, weight("head.turn.speech_embed.bias", 64));
    auto * input = ggml_concat(ctx, norm("head.turn.norm_in", trunk), embedding, 0);
    auto * branch = project("head.turn.down", input, hidden);
    branch = ggml_add(ctx, branch, attention("head.turn.blk", branch, attention_cache[2]));
    branch = norm("head.turn.norm_out", mlp("head.turn.blk", branch, 1536));
    turn = ggml_add(ctx, project("head.turn.readout", branch, 4), weight("head.turn.readout.bias", 4));

    graph = ggml_new_graph_custom(ctx, capacity, false);
    for (auto * output : {turn, speech, on_time}) {
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
    }
    // The mixer and turn embedding must consume the old carries before replacement.
    for (auto * write : writes) ggml_build_forward_expand(graph, write);
    core::validate_backend_graph_supported(backend, graph, "sava");
    allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!allocator || !ggml_gallocr_alloc_graph(allocator.get(), graph)) {
        throw std::runtime_error("SAVA graph allocation failed");
    }
}

}  // namespace engine::models::sava
