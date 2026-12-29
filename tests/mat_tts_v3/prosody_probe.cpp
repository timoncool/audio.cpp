#include "engine/community_models/mat_tts_v3/prosody.h"
#include <ggml-cpu.h>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace engine::mat_tts_v3;

static void compare(const float * v, std::initializer_list<double> ref, double tolerance) {
    for (double target : ref) {
        if (!(std::abs(*v-target) < tolerance)) {
            std::cerr << *v << " vs " << target << '\n';
            throw std::runtime_error("reference mismatch");
        }
        ++v;
    }
}

int main(int argc, char ** argv) try {
    if (argc != 2) return 2;
    ggml_cpu_init();
    weights model(std::filesystem::u8path(argv[1]));
    std::atomic_bool cancelled{false};
    context ctx{model,4,&cancelled};
    const std::vector<int> ph{2,34,12,35,8,3};
    const auto a = encode(ctx,ph,{25,13},attention::release_mask);
    const auto b = encode(ctx,ph,{25,13},attention::contextual);
    // Independent PyTorch reference.py (CPU F32); ggml BF16 GEMM rounds activations.
    compare(a.cls.data(),{-.000275,.149669,.654022,-.388009,-.316108,.150067},.025);
    compare(a.tokens.data(),{.165072,.381231,1.141071,-.265428,.197624,.477301},.025);
    compare(b.cls.data(),{-.629395,-1.120834,-.482967,-.271707,.047947,.496393},.025);
    compare(b.tokens.data(),{-.487085,-.576159,-.533303,.175083,.240611,.381634},.025);
    prosody noise;
    for (int j=0;j<385;++j) noise[j]=(j%17)/8.f-1;
    auto v = predict(ctx,ph,a.cls,condition("happy","cheerful",1),noise,2.2f);
    compare(v.data(),{.966763,-.046428,.053704,.010777,.694153,.063566},.025);
    compare(&v.back(),{2.4},.025);
    auto u = predict(ctx,ph,a.cls,condition("sad","whisper",1),noise,1.f);
    if (u == v) return 3;
    try { condition("happy","invalid",1); return 4; } catch(const std::invalid_argument &) {}
    try { encode(ctx,{60},{},attention::contextual); return 5; } catch(const std::invalid_argument &) {}
    try { encode(ctx,std::vector<int>(321,5),{},attention::contextual); return 6; } catch(const std::invalid_argument &) {}
    cancelled = true;
    try { encode(ctx,ph,{},attention::contextual); return 7; } catch(const std::runtime_error &) {}
    cancelled = false;
    if (encode(ctx,ph,{25,13},attention::release_mask).tokens != a.tokens) return 8;
    std::cout << "Mat-TTS: PL-BERT and emotion flow OK\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
