#include "engine/community_models/mat_tts_v3/ncm.h"
#include "engine/community_models/mat_tts_v3/phonemes.h"
#include <ggml-cpu.h>
#include <algorithm>
#include <chrono>
#include "engine/framework/sampling/torch_random.h"
#include "engine/community_models/mat_tts_v3/device.h"
#include <cmath>
#include <fstream>
#include <iostream>
#include "engine/framework/modules/vocoders/vocos_vocoder.h"
using namespace engine::mat_tts_v3;
int main(int argc,char ** argv) try {
    if (argc < 2) return 2;
    ggml_cpu_init();
    weights model(std::filesystem::u8path(argv[1]));
    context env{model,12};
    // "Привет!" (p r' i v' E t !)
    std::vector<int> ids=phonemize_ru("Прив+ет!").ids,previous;
    if(argc>=4 && (std::string(argv[3])=="--prepared-stdin" || std::string(argv[3])=="--dialog-stdin")) {
        std::string text;
        if(std::string(argv[3])=="--dialog-stdin") {
            if(!std::getline(std::cin,text)) return 9;
            previous=phonemize_ru(text).ids;
            if(previous.size()>160) previous.erase(previous.begin(),previous.end()-160);
        }
        if(!std::getline(std::cin,text)) return 9;
        ids=phonemize_ru(text).ids;
    } else if(argc>=4 && std::string(argv[3])!="-") {
        std::ifstream input(argv[3]);
        int id;
        ids.clear();
        while(input>>id) ids.push_back(id);
        if(!input.eof() || ids.empty()) return 9;
    }
    if(std::abs(ctc_cost(matrix(6),2,{2})-std::log(3.0))>1e-8 ||
       !std::isinf(ctc_cost(matrix(6),2,{2,2}))) return 10;
    auto voice=model.seed_voice(42,gender::female);
    engine::core::BackendConfig cfg;
    if(argc>=5 && std::string(argv[4])!="cuda" && std::string(argv[4])!="cpu") return 11;
    const bool cuda=argc>=5 && std::string(argv[4])=="cuda";
    if(cuda) cfg.type=engine::core::BackendType::Cuda;
    cfg.threads=env.threads;
    engine::core::ExecutionContext exec(cfg);
    std::unique_ptr<device> gpu;
    engine::sampling::TorchCudaSamplingPolicy policy;
    if(cuda) {
        if(exec.backend_type()!=engine::core::BackendType::Cuda) throw std::runtime_error("Expected CUDA");
        gpu=std::make_unique<device>(exec.backend(),model);
        env.gpu=gpu.get();
        policy=engine::sampling::resolve_torch_cuda_sampling_policy(cfg.type,cfg.device,"mat_tts_v3","Mat-TTS");
        env.cuda_sampling=&policy;
        std::cout<<"backend "<<ggml_backend_name(exec.backend())<<std::endl;
    }
    auto source=engine::assets::open_tensor_source(model.vocoder_path());
    std::unordered_map<std::string,std::string> names;
    for(const auto & t:source->tensors())
        if(t.name.rfind("vocos.",0)==0) names.emplace(t.name.substr(6),t.name);
    if(!names.empty()) source=engine::assets::make_renamed_tensor_source(source,std::move(names));
    engine::modules::VocosVocoder voc(source,exec,{});
    int runs=argc>=6?std::stoi(argv[5]):1;
    if(runs<1) return 2;
    for(int run=0;run<runs;++run) {
        using clock=std::chrono::steady_clock;
        const auto start=clock::now();
        auto sem=encode(env,ids,previous,attention::release_mask);
        auto p=prefix(env,ids,sem,voice,6.f);
        const auto encoded=clock::now();
        auto z=generate(env,p,42);
        const auto generated=clock::now();
        auto mel=decode_mel(env,z,voice,42);
        const auto decoded=clock::now();
        auto audio=voc.decode(mel);
        if(cuda) ggml_backend_synchronize(exec.backend());
        auto end=clock::now();
        auto seconds=[](auto a,auto b){return std::chrono::duration<double>(b-a).count();};
        std::cout<<"bench "<<run<<" "<<audio.size()<<" "<<seconds(start,end)<<" "<<seconds(start,encoded)
                 <<" "<<seconds(encoded,generated)<<" "<<seconds(generated,decoded)<<" "<<seconds(decoded,end)<<std::endl;
        std::cout<<"chosen "<<z.selected<<" CTC "<<z.cost<<std::endl;
        const int sizes[]={512,512,1024,1024,1024,2048,2048,2048};
        for (int i=0;i<8;++i) {
            if (z.codes[i].empty()) return 3;
            for (int value : z.codes[i]) if (value<0 || value>=sizes[i]) return 4;
            std::cout << i << ": " << z.codes[i].size() << " codes first " << z.codes[i][0] << '\n';
        }
        const auto range=std::minmax_element(z.latent.begin(),z.latent.end());
        if (!(*range.first<0 && *range.second>0)) return 5;
        std::cout << "latent " << *range.first << " " << *range.second << std::endl;
        if (argc>=3 && std::string(argv[2])!="-" && run==runs-1) {
            std::ofstream f(argv[2],std::ios::binary);
            for (auto * values : {&p.tokens,&z.first_logits,&z.latent})
                f.write(reinterpret_cast<const char *>(values->data()),values->size()*sizeof(float));
            f.write(reinterpret_cast<const char *>(voice.data()),sizeof(voice));
            if (!f) return 6;
        }

        double energy=0;
        for(float x:audio) energy+=x*x;
        std::cout<<"samples "<<audio.size()<<" rms "<<std::sqrt(energy/audio.size())<<std::endl;
        if(audio.size()!=size_t(z.frames-1)*256 || !std::isfinite(energy) || energy<.001) return 7;
        if(argc>=3 && std::string(argv[2])!="-" && run==runs-1) {
            std::ofstream f(std::string(argv[2])+".pcm",std::ios::binary);
            f.write(reinterpret_cast<const char *>(audio.data()),audio.size()*sizeof(float));
            if(!f) return 8;
        }
    }
    return 0;
} catch(const std::exception & e) { std::cerr<<e.what()<<'\n'; return 1; }
