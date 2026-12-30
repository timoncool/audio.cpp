#include "engine/community_models/mat_tts_v3/ops.h"
#include "engine/framework/runtime/session.h"
#include <numeric>

namespace engine::mat_tts_v3 {
void context::check() const {
    if (threads < 1 || threads > GGML_MAX_N_THREADS) throw std::invalid_argument("Mat-TTS: threads");
    if (cancelled && cancelled->load()) throw runtime::TaskCancelled();
}

static void validate(const std::vector<int> & ids) {
    for (int x : ids) if (x < 1 || x >= 60) throw std::invalid_argument("Mat-TTS: phoneme ID");
}

semantic encode(const context & env, const std::vector<int> & phones, const std::vector<int> & prev,
                attention mode) {
    env.check();
    if (phones.empty() || phones.size() > 320 || prev.size() > 160)
        throw std::invalid_argument("Mat-TTS: sentence length");
    validate(phones);
    validate(prev);
    std::vector<int> ids{60};
    if (!prev.empty()) {
        ids.insert(ids.end(), prev.begin(), prev.end());
        ids.push_back(61);
    }
    const size_t start = ids.size();
    ids.insert(ids.end(), phones.begin(), phones.end());
    ids.push_back(61);
    const int n = int(ids.size());
    std::vector<int> seg(n, 1), pos(n);
    if (!prev.empty()) std::fill_n(seg.begin(), start, 0);
    std::iota(pos.begin(), pos.end(), 0);
    std::vector<float> h(n*384);
    {
        graph g(env, 8);
        auto * x = ggml_get_rows(g.c, env.model.get("plbert.tok_emb.weight"), g.ids(ids));
        auto * y = ggml_get_rows(g.c, env.model.get("plbert.seg_emb.weight"), g.ids(seg));
        g.run(g.add(x,y), h.data(), h.size());
    }
    for (int layer = 0; layer < 6; ++layer) {
        env.check();
        const auto p = "plbert.blocks." + std::to_string(layer);
        graph g(env, 24 + n/8);
        auto * c = g.c;
        tensor x = g.data(h.data(),384,n);
        // The published sampler supplies an all-true padding mask. PyTorch
        // SDPA returns zeros for fully masked rows, and c_proj has no bias.
        if (mode == attention::contextual) {
            auto * qkv = g.linear(p+".qkv",g.rms(p+".ln1",x),false);
            auto * positions = g.ids(pos);
            auto heads = [&](int i) {
                auto * v = ggml_reshape_3d(c, ggml_cont(c, g.slice(qkv,i,384)),64,6,n);
                if (i != 2) v = ggml_rope(c, g.rms(p+(i ? ".k_norm" : ".q_norm"),v),positions,64,0);
                return ggml_permute(c,v,0,2,1,3);
            };
            auto * q = heads(0);
            auto * k = heads(1);
            auto * v = ggml_cont(c,ggml_transpose(c,heads(2)));
            auto * probs = ggml_soft_max(c,ggml_scale(c,ggml_mul_mat(c,k,q),0.125f));
            auto * y = ggml_cont_2d(c,ggml_permute(c,ggml_mul_mat(c,v,probs),0,2,1,3),384,n);
            x = g.add(x,g.linear(p+".c_proj",y,false));
        }
        x = g.add(x,g.glu(p+".mlp",g.rms(p+".ln2",x)));
        if (layer == 5) x = g.rms("plbert.ln_f",x);
        g.run(x,h.data(),h.size());
    }
    semantic output;
    std::copy_n(h.begin(),384,output.cls.begin());
    output.tokens.assign(h.begin()+384*start,h.end()-384);
    return output;
}

emotion condition(std::string_view mood, std::string_view style, float strength) {
    static constexpr std::string_view moods[] = {"neutral","happy","angry","sad","surprised","fear","ironic","disgust"};
    static constexpr std::string_view styles[] = {"normal","whisper","shout","cheerful","calm","tense","sarcastic","tender"};
    const auto a = std::find(moods,moods+8,mood);
    const auto b = std::find(styles,styles+8,style);
    if (a == moods+8 || b == styles+8 || !std::isfinite(strength) || strength < 0 || strength > 1.5f)
        throw std::invalid_argument("Mat-TTS: emotion/style");
    emotion v{};
    v[a-moods] = v[8+(b-styles)] = 1;
    v[16] = strength;
    return v;
}

prosody predict(const context & env, const std::vector<int> & phones, const std::array<float,384> & cls,
                const emotion & options, const prosody & noise, float guidance) {
    env.check();
    validate(phones);
    if (phones.empty() || phones.size() > 320 || !std::isfinite(guidance))
        throw std::invalid_argument("Mat-TTS: invalid flow input");
    std::array<float,388> text{};
    std::copy(cls.begin(),cls.end(),text.begin());
    for (int id : phones) {
        if (id == 7) text[384] = 1;
        if (id == 8) text[385] = 1;
        if (id == 5 || id == 10) text[386] = std::min(1.f,text[386]+0.25f);
    }
    text[387] = std::log(std::max<size_t>(phones.size(),4)/40.f);
    graph g(env, 128);
    auto * c = g.c;
    auto mlp = [&](const std::string & p, tensor x, int i) {
        return g.linear(p+std::to_string(i+2),ggml_silu(c,g.linear(p+std::to_string(i),x)));
    };
    auto * txt = mlp("emo_flow.txt_proj.",g.data(text.data(),388),0);
    auto * emo = mlp("emo_flow.emo_proj.",g.data(options.data(),17),0);
    auto * time = ggml_new_tensor_1d(c,GGML_TYPE_F32,256);
    auto * tc = g.add(mlp("emo_flow.time_emb.",time,1),txt);
    auto * input = ggml_new_tensor_1d(c,GGML_TYPE_F32,385);
    auto * projected = g.linear("emo_flow.in_proj",input);
    auto velocity = [&](tensor cond) {
        auto * activation = ggml_silu(c,cond);
        tensor x = projected;
        for (int i=0;i<6;++i) {
            auto p = "emo_flow.blocks."+std::to_string(i);
            auto * a = g.linear(p+".ada.1",activation);
            auto * y = ggml_norm(c,x,1.e-5f);
            y = g.add(g.add(y,g.mul(y,g.slice(a,1,512))),g.slice(a,0,512));
            y = g.linear(p+".fc2",ggml_silu(c,g.linear(p+".fc1",y)));
            x = g.add(x,g.mul(y,g.slice(a,2,512)));
        }
        x = g.add(g.mul(ggml_norm(c,x,1.e-5f),g.f32("emo_flow.out_norm.weight")),g.f32("emo_flow.out_norm.bias"));
        return g.linear("emo_flow.out_proj",x);
    };
    auto * v = velocity(g.add(tc,emo));
    if (std::abs(guidance-1.f) > 1.e-4f) {
        auto * u = velocity(g.add(tc,g.f32("emo_flow.null_emo")));
        v = g.add(u,ggml_scale(c,ggml_sub(c,v,u),guidance));
    }
    auto * flow = ggml_new_graph(c);
    ggml_build_forward_expand(flow,v);
    auto step = [&](const prosody & x,float t) {
        env.check();
        auto * f = static_cast<float *>(time->data);
        for (int i=0;i<128;++i) {
            const float angle = t * std::exp(-std::log(10000.f)*i/127.f)*100;
            f[i] = std::sin(angle);
            f[128+i] = std::cos(angle);
        }
        std::memcpy(input->data,x.data(),sizeof(float)*385);
        g.execute(flow,v);
        return static_cast<float *>(v->data);
    };
    prosody result = noise, mid;
    for (int i=0;i<8;++i) {
        const auto * first = step(result,i/8.f);
        for (size_t j=0;j<385;++j) mid[j] = result[j]+first[j]/16;
        const auto * second = step(mid,(i+0.5f)/8);
        for (size_t j=0;j<385;++j) result[j] += second[j]/8;
    }
    auto * y = g.mul(g.data(result.data(),385),g.f32("emo_flow.target_std"));
    g.run(g.add(y,g.f32("emo_flow.target_mean")),result.data(),385);
    result.back() = std::clamp(result.back(),2.4f,7.2f);
    return result;
}
} // namespace engine::mat_tts_v3
