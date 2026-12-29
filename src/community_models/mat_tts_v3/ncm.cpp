#include "engine/community_models/mat_tts_v3/ncm.h"
#include "engine/community_models/mat_tts_v3/ops.h"
#include "engine/framework/sampling/torch_random.h"
#include <numeric>
#include <limits>
#include <random>
#if defined(_MSC_VER) && !defined(__clang__)
#include <ppl.h>
#endif

namespace engine::mat_tts_v3 {
namespace {
struct state { matrix k, v; };

matrix read(tensor t) {
    matrix f(ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) std::memcpy(f.data(),t->data,ggml_nbytes(t));
    else ggml_get_type_traits(t->type)->to_float(t->data,f.data(),int64_t(f.size()));
    return f;
}

// Prefix tokens attend to the prefix only. Subsequent calls append one complete
// parallel level, or exactly one token of the autoregressive first level.
void block(const context & env, const std::string & p, int d, int offset, matrix & h, state & cache) {
    env.check();
    const int n = int(h.size()/d), before = int(cache.k.size()/d), heads = d/64;
    graph g(env, 20 + (n*size_t(d)*120 + n*size_t(before+n)*heads*16 + before*size_t(d)*32)/1048576);
    auto * c = g.c;
    std::vector<int> pos(n);
    std::iota(pos.begin(),pos.end(),offset);
    if(d==1024 && offset==4 && env.reference)
        for(int i=0;i<32;++i) pos[i]=i; // reference then four masked prosody slots
    auto * positions = g.ids(pos);
    auto * x = g.data(h.data(),d,n);
    auto attn=p.rfind("vqvae.",0)==0?p:p+".attn";
    auto * qkv = g.linear(attn+".qkv",g.rms(p+".ln1",x),false);
    auto make = [&](int i) {
        auto * z = ggml_cont(c,g.slice(qkv,i,d));
        if (i == 2) return z;
        auto * r = g.rms(attn+(i ? ".k_norm" : ".q_norm"),ggml_reshape_3d(c,z,64,heads,n));
        return ggml_reshape_2d(c,ggml_rope(c,r,positions,64,0),d,n);
    };
    auto * q = make(0);
    auto * k = make(1);
    auto * v = make(2);
    auto append = [&](tensor t,const matrix & old) {
        return before ? ggml_concat(c,g.data(old.data(),d,before),t,1) : t;
    };
    auto split = [&](tensor z) {
        return ggml_permute(c,ggml_reshape_3d(c,z,64,heads,z->ne[1]),0,2,1,3);
    };
    auto * logits = ggml_mul_mat(c,split(append(k,cache.k)),split(q));
    auto * prob = ggml_soft_max(c,ggml_scale(c,logits,.125f));
    auto * values = ggml_cont(c,ggml_transpose(c,split(append(v,cache.v))));
    auto * att = ggml_cont_2d(c,ggml_permute(c,ggml_mul_mat(c,values,prob),0,2,1,3),d,n);
    x = g.add(x,g.linear(attn+".c_proj",att,false));
    x = g.add(x,g.glu(p+".mlp",g.rms(p+".ln2",x)));
    if (d == 1024) g.keep={k,v};
    g.run(x,h.data(),h.size());
    if (d == 1024) {
        for (auto pair : {std::make_pair(k,&cache.k),std::make_pair(v,&cache.v)}) {
            const auto * data = static_cast<float *>(pair.first->data);
            pair.second->insert(pair.second->end(),data,data+h.size());
        }
    }
}

matrix compute(graph & g, tensor x) {
    matrix out(ggml_nelements(x));
    g.run(x,out.data(),out.size());
    return out;
}
void push(matrix & a,const matrix & b) { a.insert(a.end(),b.begin(),b.end()); }
matrix softmax(matrix x, float temperature) {
    const float max = *std::max_element(x.begin(),x.end());
    double sum = 0;
    for (float & a : x) sum += (a = std::exp((a-max)/temperature));
    for (float & a : x) a /= float(sum);
    return x;
}
}

phonetic_prefix prefix(const context & env,const std::vector<int> & phones,const semantic & sem,
                       const speaker & voice,float rate,const emotion * em,const prosody * pros) {
    env.check();
    const int n = int(phones.size());
    if (n < 1 || n > 320 || sem.tokens.size()!=phones.size()*384 || !std::isfinite(rate))
        throw std::invalid_argument("Mat-TTS: invalid prefix");
    float counts[6] = {std::clamp((rate-4.5f)/2,-3.f,3.f),n/200.f,1.f/30,0,0,0};
    for (int ph : phones) {
        if (ph<1 || ph>=60) throw std::invalid_argument("Mat-TTS: phoneme");
        if (ph==4) counts[2]+=1.f/30;
        if (ph>=12 && ph<24) counts[3]+=1.f/80;
        if (ph>=12 && ph<18) counts[4]+=1.f/40;
        if (ph>=5 && ph<=11) counts[5]+=.1f;
    }
    matrix h, speaker_v, mood;
    {
        graph g(env,24);
        auto trunk = [&](const std::string & p,tensor x) {
            auto * a = ggml_silu(g.c,g.rms(p+".1",g.linear(p+".0",x)));
            return g.rms(p+".4",g.linear(p+".3",a));
        };
        auto * s = trunk("ncm.spk_proj",g.data(voice.data(),512));
        auto * txt = ggml_get_rows(g.c,env.model.get("ncm.ctx_wte.weight"),g.ids(phones));
        txt = g.add(txt,g.linear("ncm.ctx_cond_proj",s));
        if (em) {
            auto * emo = ggml_silu(g.c,trunk("ncm.emo_cond.trunk",g.data(em->data(),17)));
            txt = g.add(txt,g.linear("ncm.emo_cond.to_ctx",emo,false));
            mood = compute(g,emo);
        }
        auto * token = g.rms("ncm.plbert_tok_proj.0",g.data(sem.tokens.data(),384,n));
        g.keep={s};
        h = compute(g,g.add(txt,g.linear("ncm.plbert_tok_proj.1",token,false)));
        speaker_v = read(s);
    }
    for (int i=0;i<6;++i) {
        state scratch;
        block(env,"ncm.ctx_blocks."+std::to_string(i),640,0,h,scratch);
    }
    graph g(env,48);
    auto * txt = g.rms("ncm.ctx_ln",g.data(h.data(),640,n));
    g.keep={txt};
    auto pauses = compute(g,g.linear("ncm.pause_head",txt));
    h = read(txt);
    auto emb = read(env.model.get("ncm.pause_emb.weight"));
    matrix pooled(640);
    for (int i=0;i<n;++i) {
        auto it = pauses.begin()+6*i;
        const int chosen = int(std::max_element(it,it+6)-it);
        for (int j=0;j<640;++j) {
            float & item=h[i*640+j];
            if (phones[i]==4) item+=emb[chosen*640+j];
            pooled[j]+=item/n;
        }
    }
    push(pooled,speaker_v);
    auto cls = [&](const std::string & key) {
        return g.linear(key+".1",g.rms(key+".0",g.data(sem.cls.data(),384)),false);
    };
    push(pooled,compute(g,cls("ncm.plbert_cls_dur")));
    pooled.insert(pooled.end(),counts,counts+6);
    auto * dur = ggml_gelu(g.c,g.rms("ncm.dur_trunk.1",g.linear("ncm.dur_trunk.0",g.data(pooled.data(),1030))));
    auto shift = [&](const std::string & key) {
        return g.linear("ncm.emo_cond.to_"+key,g.data(mood.data(),256),false);
    };
    if (em) dur=g.add(dur,shift("dur"));
    auto probs=softmax(compute(g,g.linear("ncm.dur_head",dur)),1);
    float expectation=.5f;
    for (int j=0;j<128;++j) expectation+=j*probs[j];
    float reg=compute(g,g.linear("ncm.dur_reg_head",dur))[0];
    int frames=int(std::nearbyint(std::clamp(720.f*(expectation/128+1/(1+std::exp(-reg))),60.f,1440.f)));
    int bin=int((frames-1)/11.25f);
    // Eliminate masked reference rows, retaining the exact positions for RoPE.
    matrix result;
    if (pros || em) {
        result = pros ? compute(g,g.linear("ncm.prosody_enc.to_embd",g.data(pros->data(),96,4),false))
                      : read(env.model.get("ncm.emo_cond.base_emo_tokens"));
        if (em) {
            auto delta=compute(g,shift("prosody_slots"));
            for (size_t i=0;i<result.size();++i) result[i]+=delta[i];
        }
    }
    if(env.reference) result.insert(result.begin(),env.reference->header.begin(),env.reference->header.end());
    auto * spk=g.linear("ncm.cond_to_embd",g.data(speaker_v.data(),256));
    push(result,compute(g,em ? g.add(spk,shift("spk")) : spk));
    push(result,compute(g,ggml_get_rows(g.c,env.model.get("ncm.dur_emb.weight"),g.ids({bin}))));
    push(result,compute(g,cls("ncm.plbert_cls_proj")));
    push(result,compute(g,g.linear("ncm.ctx_to_embd",g.data(h.data(),640,n))));
    return {std::move(result), ((pros||em)?32:36)-(env.reference?32:0),frames,phones};
}

namespace {
using cache = std::array<state,16>;
void backbone(const context & env, matrix & x, cache & history, int offset) {
    for (int j=0;j<16;++j)
        block(env,"ncm.blocks."+std::to_string(j),1024,offset,x,history[j]);
}

matrix logits(const context & env,const matrix & in,int level,int offset,cache & history,matrix * ctc=nullptr) {
    const int n=int(in.size()/256);
    const auto p="ncm.lm_heads."+std::to_string(level)+".";
    matrix h;
    {
        graph g(env,16);
        auto * x = g.linear("ncm.wte",g.data(in.data(),256,n),false);
        h=compute(g,g.add(x,ggml_get_rows(g.c,env.model.get("ncm.wle.weight"),g.ids({level}))));
    }
    backbone(env,h,history,offset);
    graph g(env,48);
    auto * norm=g.rms("ncm.ln_f",g.data(h.data(),1024,n));
    if(ctc) *ctc=compute(g,g.linear("ncm.ctc_head_l6",norm));
    auto * z=g.linear(p+"proj",norm,false);
    auto * inner=ggml_mul_mat(g.c,g.f32(p+"E"),z);
    auto * dist=ggml_sub(g.c,ggml_scale(g.c,inner,2.f),g.f32(p+"E_sq"));
    const auto scale=std::exp(read(env.model.get(p+"log_inv_T"))[0])/read(env.model.get(p+"d_scale"))[0];
    return compute(g,g.add(ggml_scale(g.c,dist,scale),g.f32(p+"bias")));
}

// Alternate conditional and unconditional rows. Each branch can see the
// entire current scale, except L0 where a call contains just one time step.
// Keep K/V on the device across the 16 layers and all scale transitions.
class batched_decoder {
    const context & env;
    const int batch, prefix_size, capacity, speaker_position;
    int used=0;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> storage{nullptr,ggml_free};
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer{nullptr,ggml_backend_buffer_free};
    std::array<tensor,32> kv;
public:
    batched_decoder(const context & e,const phonetic_prefix & pref,int candidates,int total)
        : env(e), batch(candidates*2),prefix_size(int(pref.tokens.size()/1024)),capacity(prefix_size+total),
          speaker_position(36-pref.first_position) {
        if(speaker_position>=prefix_size) throw std::invalid_argument("Mat-TTS: no speaker row");
        storage.reset(ggml_init({ggml_tensor_overhead()*40,nullptr,true}));
        if(!storage) throw std::bad_alloc();
        for(auto & x:kv) x=ggml_new_tensor_4d(storage.get(),GGML_TYPE_F16,64,16,capacity,batch);
        buffer.reset(ggml_backend_alloc_ctx_tensors(storage.get(),env.gpu->handle()));
        if(!buffer) throw std::bad_alloc();
        matrix prefix_data;
        auto empty=read(env.model.get("ncm.null_prefix_token"));
        matrix uncond(pref.tokens.size());
        std::copy_n(empty.begin(),1024,uncond.begin()+(36-pref.first_position)*1024);
        for(int i=0;i<candidates;++i) { push(prefix_data,pref.tokens); push(prefix_data,uncond); }
        forward(prefix_data,-1,pref.first_position,nullptr);
    }

    matrix forward(const matrix & input,int level,int offset,matrix * ctc) {
        env.check();
        const int width=level<0?1024:256;
        const int tokens=int(input.size()/width), n=tokens/batch, end=used+n;
        if(n<1 || end>capacity || tokens%batch) throw std::logic_error("Mat-TTS: invalid cache write");
        graph g(env,8+int((input.size()*4+size_t(n)*end*4)/1048576));
        auto * c=g.c;
        auto * h=g.data(input.data(),width,tokens);
        std::vector<int> pos(n);
        std::iota(pos.begin(),pos.end(),offset);
        if(level<0 && offset==4 && env.reference)
            for(int i=0;i<32;++i) pos[i]=i;
        auto * positions=g.ids(pos);
        auto * mask=ggml_new_tensor_4d(c,GGML_TYPE_F16,end,n,1,2);
        std::memset(mask->data,0,ggml_nbytes(mask));
        const auto blocked=ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        for(int i=0;i<n;++i) {
            auto * row=static_cast<ggml_fp16_t *>(mask->data)+(n+i)*end;
            std::fill_n(row,prefix_size,blocked);
            row[speaker_position]=0;
        }
        auto * lid=level<0 ? nullptr:g.ids({level});
        ggml_set_no_alloc(c,true);
        if(level>=0)
            h=g.add(g.linear("ncm.wte",h,false),ggml_get_rows(c,env.model.get("ncm.wle.weight"),lid));
        std::vector<tensor> writes;
        for(int i=0;i<16;++i) {
            auto p="ncm.blocks."+std::to_string(i);
            auto * qkv=g.linear(p+".attn.qkv",g.rms(p+".ln1",h),false);
            auto split=[&](int j) {
                auto * x=ggml_cont(c,g.slice(qkv,j,1024));
                x=ggml_reshape_4d(c,x,64,16,n,batch);
                if(j<2) {
                    x=g.rms(p+(j?".attn.k_norm":".attn.q_norm"),x);
                    x=ggml_rope(c,x,positions,64,0);
                }
                if(j) {
                    auto * store=kv[2*i+j-1];
                    auto view=[&](int at,int count) {
                        return ggml_view_4d(c,store,64,16,count,batch,store->nb[1],store->nb[2],
                                            store->nb[3],at*store->nb[2]);
                    };
                    writes.push_back(ggml_cpy(c,ggml_cast(c,x,GGML_TYPE_F16),view(used,n)));
                    x=view(0,end);
                }
                return ggml_permute(c,x,0,2,1,3);
            };
            auto * q=split(0);
            auto * k=split(1);
            auto * v=split(2);
            auto * att=ggml_flash_attn_ext(c,q,k,v,mask,.125f,0,0);
            ggml_flash_attn_ext_set_prec(att,GGML_PREC_F32);
            h=g.add(h,g.linear(p+".attn.c_proj",ggml_reshape_2d(c,att,1024,tokens),false));
            h=g.add(h,g.glu(p+".mlp",g.rms(p+".ln2",h)));
        }
        tensor output;
        std::vector<tensor> extra;
        if(level<0) {
            // The prefill produces K/V only. Avoid a readback of all prefix rows.
            output=ggml_sum(c,h);
        } else {
            auto p="ncm.lm_heads."+std::to_string(level)+".";
            auto * norm=g.rms("ncm.ln_f",h);
            if(ctc) {
                extra.push_back(g.linear("ncm.ctc_head_l6",norm));
                ctc->resize(ggml_nelements(extra.front()));
            }
            auto * z=g.linear(p+"proj",norm,false);
            auto * inner=ggml_mul_mat(c,g.f32(p+"E"),z);
            auto * dist=ggml_sub(c,ggml_scale(c,inner,2.f),g.f32(p+"E_sq"));
            float scale=std::exp(read(env.model.get(p+"log_inv_T"))[0])/read(env.model.get(p+"d_scale"))[0];
            output=g.add(ggml_scale(c,dist,scale),g.f32(p+"bias"));
        }
        matrix out(ggml_nelements(output));
        env.gpu->run(output,extra,writes,out.data(),ctc?ctc->data():nullptr);
        used=end;
        if(!std::all_of(out.begin(),out.end(),[](float x){return std::isfinite(x);}))
            throw std::runtime_error("Mat-TTS: nonfinite device logits");
        return out;
    }
};

matrix resize(const matrix & in,int m) {
    int n=int(in.size()/256);
    if (n==m) return in;
    matrix out(m*256);
    for (int i=0;i<m;++i) {
        if (n>m) {
            const int first=i*n/m, last=((i+1)*n+m-1)/m;
            for (int k=first;k<last;++k)
                for (int j=0;j<256;++j) out[i*256+j]+=in[k*256+j]/(last-first);
        } else {
            const float src=std::clamp((i+.5f)*n/m-.5f,0.f,float(n-1));
            const int a=int(src), b=std::min(a+1,n-1);
            for (int j=0;j<256;++j)
                out[i*256+j]=in[a*256+j]+(in[b*256+j]-in[a*256+j])*(src-a);
        }
    }
    return out;
}

matrix refine(const context & env,const matrix & in,const std::string & p,float skip,float gain) {
    const int n=int(in.size()/256);
    matrix patches(3*in.size());
    for (int i=0;i<n;++i)
        for (int j=0;j<256;++j)
            for (int k=0;k<3;++k)
                if (i+k>0 && i+k<=n) patches[(i*256+j)*3+k]=in[(i+k-1)*256+j];
    graph g(env,12);
    auto * w=ggml_reshape_2d(g.c,g.f32(p+".weight"),768,256);
    auto * y=ggml_mul_mat(g.c,w,g.data(patches.data(),768,n));
    auto z=compute(g,g.add(y,g.f32(p+".bias")));
    for (size_t i=0;i<z.size();++i) z[i]=skip*in[i]+gain*z[i];
    return z;
}

int sample(const matrix & prob,std::mt19937_64 & rng,
           const sampling::TorchCudaSamplingPolicy * policy,uint64_t seed,
           uint64_t population,uint64_t start,uint64_t offset) {
    std::vector<int> ids(prob.size());
    std::iota(ids.begin(),ids.end(),0);
    std::sort(ids.begin(),ids.end(),[&](int i,int j){return prob[i]>prob[j];});
    if(policy) {
        // torch.multinomial(probs,1) is an exponential race over SORTED
        // vocabulary indices. Preserve the batched Philox index even when
        // candidates run sequentially to bound scratch use.
        double total=0,best=-1;
        int chosen=ids.front();
        for(size_t rank=0;rank<ids.size();++rank) {
            auto i=ids[rank];
            float noise=sampling::torch_cuda_tensor_iterator_exponential_element_at_offset(
                seed,population,start+rank,offset,policy->multiprocessor_count,policy->max_threads_per_multiprocessor);
            double score=prob[i]/std::max(noise,1.e-30f);
            if(score>best) { best=score; chosen=i; }
            total+=prob[i];
            if(total>.90) break;
        }
        return chosen;
    }
    double sum=0;
    for (int id:ids) {
        sum+=prob[id];
        if (sum>.90) break;
    }
    double pick=((rng()>>12)+.5)*0x1p-52*sum;
    for (int id:ids) if ((pick-=prob[id])<=0) return id;
    return ids.front();
}

matrix lookup(const context & env,int level,const std::vector<int> & ids,const matrix & soft) {
    auto p="vqvae.vq.levels_vq."+std::to_string(level);
    auto table=read(env.model.get(p+".codebook"));
    int vocab=int(table.size()/32);
    for (int i=0;i<vocab;++i) {
        auto * row=table.data()+32*i;
        float length=std::sqrt(std::inner_product(row,row+32,row,0.f));
        for (int j=0;j<32;++j) row[j]/=std::max(length,1.e-12f);
    }
    graph g(env,24);
    auto * codebook=g.data(table.data(),32,vocab);
    tensor x;
    if (soft.empty()) x=ggml_get_rows(g.c,codebook,g.ids(ids));
    else x=ggml_mul_mat(g.c,ggml_cont(g.c,ggml_transpose(g.c,codebook)),
                        g.data(soft.data(),vocab,int(ids.size())));
    return compute(g,g.linear(p+".out_proj",x,false));
}
} // namespace

// Normalized CTC negative log-likelihood, with blank 1 and mandatory
// separation of adjacent identical phones. Traverse states backwards.
double ctc_cost(const matrix & scores,int frames,const std::vector<int> & phones) {
    if(frames<1 || scores.size()%frames || phones.empty())
        throw std::invalid_argument("Mat-TTS: invalid CTC shape");
    const int vocab=int(scores.size()/frames);
    std::vector<int> labels{1};
    for(int p:phones) {
        if(p<2 || p>=vocab) throw std::invalid_argument("Mat-TTS: invalid CTC label");
        labels.push_back(p);
        labels.push_back(1);
    }
    auto combine=[](double a,double b) {
        if(a<b) std::swap(a,b);
        return std::isinf(b) ? a : a+std::log1p(std::exp(b-a));
    };
    std::vector<double> alpha(labels.size(),-std::numeric_limits<double>::infinity());
    alpha[0]=0;
    for(int t=0;t<frames;++t) {
        auto row=scores.data()+t*vocab;
        double peak=*std::max_element(row,row+vocab),sum=0;
        for(int j=0;j<vocab;++j) sum+=std::exp(row[j]-peak);
        double norm=peak+std::log(sum);
        for(int s=int(labels.size())-1;s>=0;--s) {
            double cost=alpha[s];
            if(s>0) cost=combine(cost,alpha[s-1]);
            if(s>1 && labels[s]!=1 && labels[s]!=labels[s-2]) cost=combine(cost,alpha[s-2]);
            alpha[s]=cost+(row[labels[s]]-norm);
        }
    }
    return -combine(alpha.back(),alpha[alpha.size()-2])/phones.size();
}

matrix vq_quantize(const context & env,matrix h) {
    const int b=int(h.size()/512),l=std::max(2,b/128);
    const int lengths[]={l,2*l,4+2*l,16,32,b/4,b/2,b};
    for(int i=0;i<3;++i) {
        state scratch;
        block(env,"vqvae.enc_tr."+std::to_string(i),512,0,h,scratch);
    }
    matrix residual;
    {
        graph g(env,24);
        auto * y=g.linear("vqvae.to_latent",g.rms("vqvae.enc_ln",g.data(h.data(),512,b)));
        residual=compute(g,ggml_scale(g.c,g.rms("vqvae.pre_quant_norm",y),1.f/16));
    }
    matrix sum(residual.size());
    for(int k=0;k<8;++k) {
        auto p="vqvae.vq.levels_vq."+std::to_string(k);
        int n=lengths[k];
        graph g(env,32);
        auto * z=g.linear(p+".in_proj",g.data(resize(residual,n).data(),256,n),false);
        auto * book=g.f32(p+".codebook");
        int vocab=int(book->ne[1]);
        auto scores=compute(g,ggml_mul_mat(g.c,ggml_rms_norm(g.c,book,1.e-24f),z));
        std::vector<int> ids(n);
        for(int j=0;j<n;++j) {
            auto row=scores.begin()+j*vocab;
            ids[j]=int(std::max_element(row,row+vocab)-row);
        }
        auto delta=refine(env,resize(lookup(env,k,ids,{}),b),"vqvae.vq.phi_convs."+std::to_string(k),.5f,.5f);
        for(size_t i=0;i<sum.size();++i) {sum[i]+=delta[i];residual[i]-=delta[i];}
    }
    return sum;
}

concepts generate(const context & env,const phonetic_prefix & pref,uint64_t seed,int candidates) {
    if(candidates<1 || pref.phones.empty()) throw std::invalid_argument("Mat-TTS: missing candidates or phones");
    if (pref.mel_length<60 || pref.mel_length>1440 || pref.tokens.empty() ||
        pref.tokens.size()%1024 || pref.tokens.size()>359*1024 ||
        pref.first_position<0 || pref.first_position>36)
        throw std::invalid_argument("Mat-TTS: prefix shape");
    env.check();
    const int size=(pref.mel_length+1)/2;
    const int b=size<=212?192:size<=284?256:size<=424?384:size<=564?512:640;
    const int l=std::max(2,b/128);
    const int lengths[]={l,2*l,4+2*l,16,32,b/4,b/2,b};
    constexpr float cfg[]={1.75f,1.8f,1.85f,1.9f,1.8f,1.65f,1.4f,1.15f};
    constexpr float temp[]={.7f,.65f,.6f,.55f,.5f,.48f,.55f,.65f};
    std::mt19937_64 rng(seed);
    const int batch=env.gpu ? candidates : 1;
    cache positive,negative;
    std::unique_ptr<batched_decoder> gpu;
    if(env.gpu) gpu=std::make_unique<batched_decoder>(env,pref,batch,std::accumulate(lengths,lengths+8,0));
    else {
        auto h=pref.tokens;
        backbone(env,h,positive,pref.first_position);
        auto u=read(env.model.get("ncm.null_prefix_token"));
        backbone(env,u,negative,36);
    }
    concepts best{};
    for(int base=0;base<candidates;base+=batch) {
        uint64_t offset=0;
        cache conditional=positive,unconditional=negative;
        std::vector<concepts> options(batch,concepts{pref.mel_length,b,matrix(b*256),{},{}});
        auto query=read(env.model.get("ncm.l0_queries"));
        query.resize(256);
        for(int k=0;k<8;++k) {
            std::vector<matrix> inputs(batch),soft(batch);
            for(int r=0;r<batch;++r)
                inputs[r]=k==0 ? query : refine(env,resize(options[r].latent,lengths[k]),
                    "ncm.post_upsample_convs."+std::to_string(k-1)+".conv",1,1);
            for(int t=0;t<(k==0?l:1);++t) {
                matrix ctc,all;
                if(gpu) {
                    matrix packed;
                    for(auto & x:inputs) { push(packed,x); push(packed,x); }
                    all=gpu->forward(packed,k,t,k==6?&ctc:nullptr);
                } else {
                    all=logits(env,inputs[0],k,t,conditional,k==6?&ctc:nullptr);
                    push(all,logits(env,inputs[0],k,t,unconditional));
                }
                int count=int(inputs[0].size()/256), stride=int(all.size())/(batch*2),vocab=stride/count;
                const uint64_t population=uint64_t(candidates)*count*vocab;
                for(int r=0;r<batch;++r) {
                    auto & out=options[r];
                    if(k==6) {
                        auto m=ctc.size()/(gpu?2*batch:1);
                        auto a=ctc.begin()+2*r*m;
                        out.cost=ctc_cost(matrix(a,a+m),count,pref.phones);
                    }
                    auto cond=all.begin()+2*r*stride;
                    auto uncond=cond+stride;
                    if(k==0 && t==0) out.first_logits.assign(cond,uncond);
                    const auto first=out.codes[k].size();
                    out.codes[k].resize(first+count);
                    if(k==7) soft[r].resize(size_t(count)*vocab);
                    auto draw=[&](int i) {
                        matrix v(vocab);
                        for(int j=0;j<vocab;++j) {
                            int at=i*vocab+j;
                            v[j]=uncond[at]+cfg[k]*(cond[at]-uncond[at]);
                        }
                        if(k==7) {
                            out.codes[k][first+i]=int(std::max_element(v.begin(),v.end())-v.begin());
                            auto probs=softmax(std::move(v),.75f);
                            std::copy(probs.begin(),probs.end(),soft[r].begin()+size_t(i)*vocab);
                        } else out.codes[k][first+i]=sample(softmax(std::move(v),temp[k]),rng,env.cuda_sampling,seed,
                            population,(uint64_t(base+r)*count+i)*vocab,offset);
                    };
                    // CUDA Philox uses absolute row offsets, unlike the stateful CPU RNG.
#if defined(_MSC_VER) && !defined(__clang__)
                    if(env.cuda_sampling && count>=32) concurrency::parallel_for(0,count,draw);
                    else
#endif
                    for(int i=0;i<count;++i) draw(i);
                    if(k==0 && t+1<l) inputs[r]=lookup(env,0,{out.codes[0].back()},{});
                }
                if(env.cuda_sampling && k!=7)
                    offset+=sampling::torch_cuda_tensor_iterator_offset_blocks(population,*env.cuda_sampling);
            }
            for(int r=0;r<batch;++r) {
                auto & out=options[r];
                auto code=lookup(env,k,out.codes[k],soft[r]);
                auto extra=refine(env,resize(code,b),"vqvae.vq.phi_convs."+std::to_string(k),.5f,.5f);
                for(size_t j=0;j<extra.size();++j) out.latent[j]+=extra[j];
            }
        }
        for(int r=0;r<batch;++r) {
            options[r].selected=base+r;
            if(base+r==0 || options[r].cost<best.cost) best=std::move(options[r]);
        }
    }
    return best;
}
void transform_condition(const context & env, matrix & h) {
    for (int i=0;i<2;++i) {
        state scratch;
        block(env,"cfm.cond_enc.tr_blocks."+std::to_string(i),512,0,h,scratch);
    }
}
} // namespace engine::mat_tts_v3
