#include "engine/community_models/mat_tts_v3/frontend.h"
#include "engine/framework/audio/wav_reader.h"
#include <fstream>
#include <iostream>
#include <numeric>
#include <cmath>

using namespace engine::mat_tts_v3;

int main(int argc,char ** argv) try {
    if(argc<2) return 2;
    frontend front(argv[1]);
    auto expect=[&](std::string text,std::string part) {
        auto s=front.stress(text);
        std::cout<<s<<std::endl;
        if(s.find(part)==std::string::npos) throw std::runtime_error("Expected "+part);
    };
    expect("На воротах висел замок.","зам+ок");
    expect("На холме стоял старый замок.","з+амок");
    expect("В три часа ночи на кухне вдруг заиграло радио.","н+очи");
    expect("Робот умел заваривать чай.","ум+ел");
    expect("Я открыл з+амок.","з+амок");
    expect("Я открыл за́мок.","з+амок");
    for(int seconds:{2,3,11}) {
        try {
            front.clone(std::vector<float>(seconds*16000),16000,1);
            throw std::runtime_error("Invalid reference accepted");
        } catch(const std::invalid_argument &) {}
    }
    auto signal=[](int hz) {
        std::vector<float> x(64000);
        for(int i=0;i<64000;++i) x[i]=float(.2*std::sin(i*hz*6.28318530718/16000));
        return x;
    };
    std::vector<float> raw;
    auto a=front.clone(signal(220),16000,1,&raw);
    if(!raw.empty()) throw std::runtime_error("16 kHz must be speaker only");
    auto b=front.clone(signal(380),16000,1,&raw,true);
    if(raw.empty()) throw std::runtime_error("Missing forced prompt");
    auto c=front.clone(signal(220),16000,1,&raw);
    auto dot=[](auto & x,auto & y){return std::inner_product(x.begin(),x.end(),y.begin(),0.);};
    if(!raw.empty() || dot(a,c)<.99999 || dot(a,b)>.9999) throw std::runtime_error("Speaker state leaked");
    if(argc==4) {
        auto wav=engine::audio::read_wav_f32(std::filesystem::path(argv[2]));
        auto embedding=front.clone(wav.samples,wav.sample_rate,wav.channels,&raw);
        std::cout<<"prompt samples "<<raw.size()<<std::endl;
        std::ofstream(argv[3],std::ios::binary).write(reinterpret_cast<const char *>(embedding.data()),512*sizeof(float));
    }
    return 0;
} catch(const std::exception & e) {std::cerr<<e.what()<<std::endl;return 1;}
