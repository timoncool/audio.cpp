#pragma once
#include "engine/community_models/mat_tts_v3/prosody.h"
namespace engine::mat_tts_v3 {
using matrix = std::vector<float>;  // row-major [time,channels]
matrix vq_encode(const context &,const matrix & mel);
matrix vq_quantize(const context &,matrix latent);
acoustic_prompt encode_prompt(const context &,const matrix & waveform);
struct phonetic_prefix {
    matrix tokens;
    int first_position;
    int mel_length;
    std::vector<int> phones;
};
struct concepts {
    int frames;
    int bucket;
    matrix latent;
    std::array<std::vector<int>,8> codes;
    matrix first_logits;
    double cost = 0;
    int selected = 0;
};
phonetic_prefix prefix(const context &, const std::vector<int> &, const semantic &, const speaker &,
                       float rate, const emotion * = nullptr, const prosody * = nullptr);
concepts generate(const context &, const phonetic_prefix &, uint64_t seed,int candidates=4);
double ctc_cost(const matrix &,int frames,const std::vector<int> &);
matrix flow_from_noise(const context &,const concepts &,const speaker &,matrix noise);
void transform_condition(const context &, matrix &);
matrix decode_mel(const context &, const concepts &, const speaker &, uint64_t seed);
} // namespace engine::mat_tts_v3
