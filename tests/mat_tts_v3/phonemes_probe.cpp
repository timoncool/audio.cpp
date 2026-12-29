#include "engine/community_models/mat_tts_v3/phonemes.h"
#include <iostream>
#include <string>
#include <stdexcept>
using namespace engine::mat_tts_v3;
int main(int argc,char **) try {
    if(argc>1) {
        std::string line;
        while(std::getline(std::cin,line)) {
            auto u=phonemize_ru(line);
            for(int id:u.ids) std::cout<<id<<" ";
            std::cout<<std::endl;
        }
        return 0;
    }
    const auto hello=phonemize_ru("Прив+ет!");
    if(hello.ids!=std::vector<int>{24,53,22,46,15,26,7}) return 1;
    if(phonemize_ru("приве́т!").ids!=hello.ids) return 2;
    if(phonemize_ru("з+амок").ids==phonemize_ru("зам+ок").ids) return 3;
    // Author's phonemizer_base at 221edba9, prepared by RUAccent v2 small.
    if(phonemize_ru("На вор+отах вис+ел зам+ок.").ids!=std::vector<int>{
        36,18,4,31,18,38,13,26,19,34,4,46,22,47,15,37,4,33,18,35,13,28,6}) return 7;
    if(phonemize_ru("На холм+е сто+ял ст+арый з+амок.").ids!=std::vector<int>{
        36,18,4,34,18,37,50,15,4,32,26,18,59,12,37,4,32,26,12,38,23,59,4,33,12,35,19,28,6}) return 8;
    const auto pair=phonemize_ru("В три час+а н+очи.");
    if(pair.words.size()!=4 || pair.ids.front()!=30 || pair.ids.back()!=6 ||
       pair.words[3].end!=pair.ids.size()-1 || pair.ids[pair.words[3].begin+1]!=13) return 4;
    for(auto s:{"","!","з+м","з+ам+ок","замок","123"}) {
        try { phonemize_ru(s); return 5; } catch(const std::invalid_argument &) {}
    }
    return 0;
} catch(const std::exception & e) { std::cerr<<e.what()<<std::endl; return 6; }
