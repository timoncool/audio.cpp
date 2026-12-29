#include "engine/community_models/mat_tts_v3/ncm.h"
#include "engine/community_models/mat_tts_v3/ops.h"
#include "engine/framework/sampling/torch_random.h"
#include <numeric>
#include <random>
#include "engine/framework/audio/fft.h"

namespace engine::mat_tts_v3 {
namespace {
matrix evaluate(graph & g, tensor value) {
    matrix out(ggml_nelements(value));
    g.run(value,out.data(),out.size());
    return out;
}

tensor mlp(graph & g,const std::string & key,tensor x) {
    return g.linear(key+".2",ggml_silu(g.c,g.linear(key+".0",x)));
}

tensor duration(graph & g,int frames) {
    float d[]={frames/1440.f,std::log(frames/400.f)};
    return g.data(d,2);
}

// Rows are physical frames. A depthwise kernel never mixes channels.
matrix local(const context & env,const std::string & key,const matrix & in) {
    const int n=int(in.size()/512);
    graph g(env,22+n/20);
    auto * w=g.f32(key+".dwconv.weight");
    const int k=int(w->ne[0]);
    const auto kernel=evaluate(g,w);
    auto conv=evaluate(g,g.f32(key+".dwconv.bias"));
    conv.resize(in.size());
    for(int i=n-1;i>=0;--i) {
        for(int j=0;j<512;++j) {
            float sum=conv[j];
            for(int a=0;a<k;++a) {
                int t=i+a-k/2;
                if(t>=0 && t<n) sum+=in[t*512+j]*kernel[j*k+a];
            }
            conv[i*512+j]=sum;
        }
    }
    auto * norm=ggml_norm(g.c,g.data(conv.data(),512,n),1.e-6f);
    auto * x=g.add(g.mul(norm,g.f32(key+".norm.weight")),g.f32(key+".norm.bias"));
    x=g.linear(key+".pw2",ggml_gelu_erf(g.c,g.linear(key+".pw1",x)));
    return evaluate(g,g.add(g.data(in.data(),512,n),g.mul(x,g.f32(key+".gamma"))));
}

matrix conditioning(const context & env,const concepts & z) {
    const int m=z.bucket,n=z.frames;
    matrix h;
    {
        graph g(env,32);
        auto * x=g.linear("cfm.cond_enc.from_latent",g.data(z.latent.data(),256,m));
        h=evaluate(g,g.add(x,mlp(g,"cfm.cond_enc.dur_proj",duration(g,n))));
    }
    transform_condition(env,h);
    {
        graph g(env,24);
        h=evaluate(g,g.rms("cfm.cond_enc.tr_ln",g.data(h.data(),512,m)));
    }
    matrix y(n*512);
    for(int i=0;i<n;++i) {
        float pos=std::clamp((i+.5f)*m/n-.5f,0.f,float(m-1));
        int a=int(pos),b=std::min(a+1,m-1);
        for(int j=0;j<512;++j)
            y[i*512+j]=h[a*512+j]+(h[b*512+j]-h[a*512+j])*(pos-a);
    }
    y=local(env,"cfm.cond_enc.phys_conv.0",y);
    y=local(env,"cfm.cond_enc.phys_conv.1",y);
    graph g(env,32);
    return evaluate(g,g.rms("cfm.cond_enc.cond_ln",g.linear("cfm.cond_enc.to_cond",g.data(y.data(),512,n))));
}

tensor sinusoid(graph & g,float t) {
    float data[256];
    for(int j=0;j<128;++j) {
        float a=t*1000.f*std::exp(-std::log(10000.f)*j/127.f);
        data[j]=std::sin(a);
        data[j+128]=std::cos(a);
    }
    return g.data(data,256);
}

tensor chunk(graph & g,tensor x,int i,int d=512) {
    return ggml_cont(g.c,g.slice(x,i,d));
}

tensor modulate(graph & g,tensor x,tensor ada,int index) {
    auto * scale=chunk(g,ada,index+1);
    return g.add(g.add(x,g.mul(x,scale)),chunk(g,ada,index));
}

tensor attend(graph & g,const std::string & key,tensor q,tensor k,tensor v,tensor positions) {
    auto * c=g.c;
    int n=int(q->ne[1]);
    const bool self=positions!=nullptr;
    auto split=[&](tensor x,const char * which) {
        x=ggml_reshape_3d(c,x,64,8,x->ne[1]);
        if(which) {
            x=g.rms(key+which,x);
            if(self) x=ggml_rope(c,x,positions,64,0);
        }
        return ggml_permute(c,x,0,2,1,3);
    };
    auto * score=ggml_mul_mat(c,split(k,".k_norm"),split(q,".q_norm"));
    auto * prob=ggml_soft_max(c,ggml_scale(c,score,.125f));
    auto * val=ggml_cont(c,ggml_transpose(c,split(v,nullptr)));
    auto * out=ggml_cont_2d(c,ggml_permute(c,ggml_mul_mat(c,val,prob),0,2,1,3),512,n);
    return g.linear(key+(self?".proj":".c_proj"),out,false);
}

tensor dit(graph & g,tensor x,tensor style,tensor skip,tensor positions,int i,tensor prompt) {
    std::string p="cfm.blocks."+std::to_string(i);
    if(i>=6) {
        auto * cat=ggml_concat(g.c,x,skip,0);
        x=g.linear("cfm.skip_projs."+std::to_string(i-6),cat,false);
    }
    auto * ada=g.linear(p+".adaLN.1",style);
    auto * qkv=g.linear(p+".qkv",modulate(g,g.rms(p+".norm1",x),ada,0),false);
    auto * att=attend(g,p,chunk(g,qkv,0),chunk(g,qkv,1),chunk(g,qkv,2),positions);
    x=g.add(x,g.mul(att,chunk(g,ada,2)));
    auto * ab=g.linear(p+".w12",modulate(g,g.rms(p+".norm2",x),ada,3),false);
    int width=int(ab->ne[0]/2);
    auto * gate=g.mul(ggml_silu(g.c,chunk(g,ab,0,width)),chunk(g,ab,1,width));
    x=g.add(x,g.mul(g.linear(p+".w3",gate,false),chunk(g,ada,5)));
    if(i%2==0) {
        auto r="cfm.ref_xattn."+std::to_string(i/2);
        auto * q=g.linear(r+".q_proj",g.rms(r+".norm_q",x),false);
        auto * ref=prompt?prompt:ggml_reshape_2d(g.c,g.f32("cfm.null_ref"),512,32);
        auto * kv=g.linear(r+".kv_proj",g.rms(r+".norm_kv",ref),false);
        x=g.add(x,attend(g,r,q,chunk(g,kv,0),chunk(g,kv,1),nullptr));
    }
    return x;
}

matrix velocity(const context & env,const matrix & noise,const matrix & cond,
                const speaker & spk,float t,float dt) {
    const int n=int(noise.size()/100);
    matrix h,style;
    {
        graph g(env,40);
        auto * a=g.add(mlp(g,"cfm.time_mlp",sinusoid(g,t)),mlp(g,"cfm.dur_mlp",duration(g,n)));
        a=g.add(a,mlp(g,"cfm.spk_mlp",g.data(spk.data(),512)));
        style=evaluate(g,ggml_silu(g.c,g.add(a,mlp(g,"cfm.dt_mlp",sinusoid(g,dt)))));
        auto * input=ggml_concat(g.c,g.data(noise.data(),100,n),g.data(cond.data(),256,n),0);
        h=evaluate(g,g.linear("cfm.in_proj",input));
    }
    h=local(env,"cfm.in_conv",h);
    std::vector<int> idx(n);
    std::iota(idx.begin(),idx.end(),0);
    if(env.gpu) {
        // Keep the entire U-Net including skip connections on device.
        graph g(env,12);
        auto * x=g.data(h.data(),512,n);
        auto * embedding=g.data(style.data(),256);
        auto * pos=g.ids(idx);
        auto * prompt=env.reference?g.data(env.reference->flow.data(),512,32):nullptr;
        ggml_set_no_alloc(g.c,true);
        std::array<tensor,6> skips{};
        for(int i=0;i<12;++i) {
            x=dit(g,x,embedding,i<6?nullptr:skips[11-i],pos,i,prompt);
            if(i<6) skips[i]=x;
        }
        env.gpu->run(x,{}, {},h.data());
    } else {
        std::array<matrix,6> skips;
        for(int i=0;i<12;++i) {
            graph g(env,32+(size_t(n)*(165000+96*n))/1048576);
            auto * x=g.data(h.data(),512,n);
            auto * skip=i<6?nullptr:g.data(skips[11-i].data(),512,n);
            auto * prompt=env.reference?g.data(env.reference->flow.data(),512,32):nullptr;
            h=evaluate(g,dit(g,x,g.data(style.data(),256),skip,g.ids(idx),i,prompt));
            if(i<6) skips[i]=h;
        }
    }
    graph g(env,40);
    auto * final=g.linear("cfm.final_adaLN.1",g.data(style.data(),256));
    h=evaluate(g,modulate(g,g.rms("cfm.final_norm",g.data(h.data(),512,n)),final,0));
    h=local(env,"cfm.out_conv",h);
    return evaluate(g,g.linear("cfm.out_proj",g.data(h.data(),512,n)));
}
} // namespace

namespace {
matrix conv512(const context & env,const std::string & p,const matrix & x,int d,int k,int stride=1) {
    int n=int(x.size()/d),m=(n+stride-1)/stride;
    matrix patch(m*d*k);
    for(int i=0;i<m;++i) for(int j=0;j<k;++j) {
        int t=i*stride+j-(k-1)/2;
        if(t>=0 && t<n) for(int a=0;a<d;++a) patch[(i*d+a)*k+j]=x[t*d+a];
    }
    graph g(env,24);
    auto * w=ggml_reshape_2d(g.c,g.f32(p+".weight"),d*k,512);
    auto * y=g.add(ggml_mul_mat(g.c,w,g.data(patch.data(),d*k,m)),g.f32(p+".bias"));
    return evaluate(g,stride==2?ggml_gelu_erf(g.c,y):y);
}
matrix resample_frames(const matrix & x,int d,int m,bool area=false) {
    const int n=int(x.size()/d);
    matrix out(m*d);
    for(int i=0;i<m;++i) {
        if(area) {
            int a=i*n/m,b=((i+1)*n+m-1)/m;
            for(int t=a;t<b;++t) for(int j=0;j<d;++j) out[i*d+j]+=x[t*d+j]/(b-a);
        } else {
            float t=std::clamp((i+.5f)*n/m-.5f,0.f,float(n-1));
            int a=int(t),b=std::min(n-1,a+1);
            for(int j=0;j<d;++j) out[i*d+j]=x[a*d+j]+(t-a)*(x[b*d+j]-x[a*d+j]);
        }
    }
    return out;
}
matrix log_mel(const matrix & wav) {
    const int n=int(wav.size()),frames=n/256+1;
    if(n<19200 || n>180000) throw std::invalid_argument("Mat-TTS: acoustic reference length");
    matrix window(1024),signal(1024),mel(frames*100);
    for(int j=0;j<1024;++j) window[j]=float(.5-.5*std::cos(j*6.283185307179586/1024));
    std::vector<std::complex<float>> spec(513);
    std::vector<std::pair<int,float>> filters[100];
    double hz[102];
    for(int j=0;j<102;++j) hz[j]=700*(std::pow(1+12000./700,j/101.)-1);
    for(int j=0;j<100;++j) for(int k=0;k<=512;++k) {
        double f=k*24000./1024;
        double a=std::min((f-hz[j])/(hz[j+1]-hz[j]),(hz[j+2]-f)/(hz[j+2]-hz[j+1]));
        if(a>0) filters[j].emplace_back(k,float(a));
    }
    auto fft=audio::get_real_fft_plan(1024);
    for(int i=0;i<frames;++i) {
        for(int j=0;j<1024;++j) {
            int t=std::abs(i*256+j-512);
            signal[j]=window[j]*wav[t<n?t:2*n-2-t];
        }
        fft->forward({1024},{4},{8},0,signal.data(),spec.data(),1,1);
        for(int j=0;j<100;++j) {
            float s=0;
            for(auto [k,a]:filters[j]) s+=a*std::abs(spec[k]);
            mel[i*100+j]=std::log(std::max(1.e-5f,s));
        }
    }
    return mel;
}
}
matrix vq_encode(const context & env,const matrix & mel) {
    int frames=int(mel.size()/100),size=(frames+1)/2;
    if(frames<2 || frames>1440 || mel.size()%100) throw std::invalid_argument("Mat-TTS: reference mel shape");
    const int b=size<=212?192:size<=284?256:size<=424?384:size<=564?512:640;
    graph g(env,24);
    float mean=evaluate(g,g.f32("vqvae.mel_mean"))[0],sd=evaluate(g,g.f32("vqvae.mel_std"))[0];
    matrix x=mel;
    for(auto & v:x) v=(v-mean)/sd;
    x=conv512(env,"vqvae.in_conv",x,100,7);
    for(int i=0;i<3;++i) x=local(env,"vqvae.enc_pre."+std::to_string(i),x);
    x=conv512(env,"vqvae.down1",x,512,4,2);
    for(int i=0;i<4;++i) x=local(env,"vqvae.enc_post."+std::to_string(i),x);
    x=resample_frames(x,512,b);
    float duration_features[]={(frames+1)*.5f/b,std::log(frames/400.f)};
    auto dur=evaluate(g,mlp(g,"vqvae.enc_dur_proj",g.data(duration_features,2)));
    for(size_t i=0;i<x.size();++i) x[i]+=dur[i%512];
    return vq_quantize(env,std::move(x));
}

acoustic_prompt encode_prompt(const context & env,const matrix & waveform) {
    auto z=vq_encode(env,log_mel(waveform));
    auto summary=resample_frames(resample_frames(z,256,256),256,96,true);
    auto x=conv512(env,"ncm.ref_enc.in_proj",summary,256,5);
    graph g(env,48);
    auto kv=g.rms("ncm.ref_enc.kv_ln",ggml_silu(g.c,g.data(x.data(),512,96)));
    auto lat=ggml_reshape_2d(g.c,g.f32("ncm.ref_enc.queries"),512,32);
    for(int i=0;i<2;++i) {
        auto p="ncm.ref_enc.layers."+std::to_string(i);
        auto q=g.linear(p+".q_proj",g.rms(p+".ln_q",lat),false);
        auto a=g.linear(p+".kv_proj",g.rms(p+".ln_kv",kv),false);
        lat=g.add(lat,attend(g,p,q,chunk(g,a,0),chunk(g,a,1),nullptr));
        lat=g.add(lat,g.glu(p+".mlp",g.rms(p+".ln2",lat)));
    }
    auto h=evaluate(g,g.linear("ncm.ref_enc.to_embd",g.rms("ncm.ref_enc.out_ln",lat),false));
    auto frames=resample_frames(z,256,32,true);
    auto flow=evaluate(g,g.rms("cfm.ref_in_norm",g.linear("cfm.ref_in_proj",g.data(frames.data(),256,32),false)));
    return {std::move(h),std::move(flow)};
}

matrix decode_mel(const context & env,const concepts & z,const speaker & voice,uint64_t seed) {
    if(z.frames<2 || z.frames>1440) throw std::invalid_argument("Mat-TTS: invalid frame count");
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> gaussian;
    matrix noise(z.frames*100);
    if(env.cuda_sampling) {
        // Author samples [batch, mel_bins, frames], our graph is time-major.
        auto values=sampling::generate_torch_cuda_tensor_iterator_randn(noise.size(),seed,0,*env.cuda_sampling);
        for(int i=0;i<z.frames;++i)
            for(int j=0;j<100;++j) noise[i*100+j]=values[j*z.frames+i];
    } else for(auto & v:noise) v=gaussian(rng);
    return flow_from_noise(env,z,voice,std::move(noise));
}

matrix flow_from_noise(const context & env,const concepts & z,const speaker & voice,matrix noise) {
    if(noise.size()!=size_t(z.frames)*100) throw std::invalid_argument("Mat-TTS: invalid noise");
    if(z.frames<2 || z.frames>1440 || z.bucket<1 || z.bucket>640 || z.latent.size()!=size_t(z.bucket)*256)
        throw std::invalid_argument("Mat-TTS: invalid latent dimensions");
    auto cond=conditioning(env,z);
    for(int i=0;i<4;++i) {
        auto update=velocity(env,noise,cond,voice,i*.25f,.25f);
        for(size_t j=0;j<noise.size();++j) noise[j]+=update[j]*.25f;
    }
    graph g(env,10);
    return evaluate(g,g.add(g.mul(g.data(noise.data(),100,z.frames),g.f32("cfm.mel_std")),g.f32("cfm.mel_mean")));
}
} // namespace engine::mat_tts_v3
