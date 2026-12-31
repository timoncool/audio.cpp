#pragma once
#include "engine/community_models/mat_tts_v3/prosody.h"
#include "engine/community_models/mat_tts_v3/device.h"
#include "engine/framework/core/backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace engine::mat_tts_v3 {
using tensor = ggml_tensor *;
struct graph {
    const context & env;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory;
    ggml_context * c;
    explicit graph(const context & ctx, size_t mb) : env(ctx),
        memory(ggml_init({mb * 1024 * 1024, nullptr, false}), ggml_free), c(memory.get()) {
        if (!c) throw std::bad_alloc();
    }
    tensor data(const float * src, int width, int count = 1) {
        auto * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, count);
        std::memcpy(x->data, src, ggml_nbytes(x));
        return x;
    }
    tensor ids(const std::vector<int> & v) {
        auto * x = ggml_new_tensor_1d(c, GGML_TYPE_I32, v.size());
        std::copy(v.begin(), v.end(), static_cast<int32_t *>(x->data));
        return x;
    }
    tensor f32(const std::string & key) {
        auto * t = env.model.get(key);
        return t->type == GGML_TYPE_F32 ? t : ggml_cast(c, t, GGML_TYPE_F32);
    }
    tensor add(tensor x, tensor y) { return ggml_add(c, x, y); }
    tensor mul(tensor x, tensor y) { return ggml_mul(c, x, y); }
    tensor linear(const std::string & p, tensor x, bool bias = true) {
        auto * w = env.model.get(p+".weight");
        if (w->ne[0] != x->ne[0]) throw std::invalid_argument("Mat-TTS: input shape " + p);
        // Reference CPU inference expands BF16 to F32. Native BF16 matmul
        // rounds activations too, amplifying drift through the residual stack.
        if (w->type == GGML_TYPE_BF16) w = ggml_cast(c, w, GGML_TYPE_F32);
        auto * t = ggml_mul_mat(c, w, x);
        return bias ? add(t, f32(p+".bias")) : t;
    }
    tensor rms(const std::string & p, tensor x) {
        return mul(ggml_rms_norm(c, x, 1.e-6f), f32(p+".weight"));
    }
    tensor slice(tensor x, int index, int width) {
        return ggml_view_2d(c, x, width, x->ne[1], x->nb[1], index * width * x->nb[0]);
    }
    tensor glu(const std::string & p, tensor x) {
        auto * ab = linear(p+".w12", x, false);
        const int h = int(ab->ne[0]/2);
        auto * a = ggml_cont(c, slice(ab,0,h));
        auto * b = ggml_cont(c, slice(ab,1,h));
        return linear(p+".c_proj", mul(ggml_silu(c,a), b), false);
    }
    std::vector<tensor> keep;
    void execute(ggml_cgraph * g,tensor t) {
        if(env.gpu) env.gpu->run(t,keep);
        else {
            // All-variants builds load ggml-cpu at runtime. No CPU-only symbols
            // can be linked into the server, even when using a GPU for the decoder.
            core::BackendConfig config;
            config.threads = env.threads;
            std::unique_ptr<ggml_backend, decltype(&core::free_backend)> cpu(
                core::init_backend(config), core::free_backend);
            core::set_backend_threads(cpu.get(), config.threads);
            if (!cpu || ggml_backend_graph_compute(cpu.get(), g) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("Mat-TTS: graph execution failed");
        }
        keep.clear();
    }
    void run(tensor t, float * out, size_t size) {
        env.check();
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || size != size_t(ggml_nelements(t)))
            throw std::invalid_argument("Mat-TTS: output shape");
        auto * g = ggml_new_graph(c);
        ggml_build_forward_expand(g, t);
        execute(g,t);
        env.check();
        auto * p = static_cast<const float *>(t->data);
        if (!std::all_of(p, p+size, [](float f) {return std::isfinite(f);}))
            throw std::runtime_error("Mat-TTS: nonfinite result");
        std::copy_n(p, size, out);
    }
};
} // namespace engine::mat_tts_v3
