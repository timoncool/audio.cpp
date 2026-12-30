#include "engine/community_models/mat_tts_v3/weights.h"
#include <ggml-cpu.h>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace engine::mat_tts_v3;

int main(int argc, char ** argv) try {
    if (argc != 2) return 2;
    ggml_cpu_init();
    const weights model(std::filesystem::u8path(argv[1]));
    const auto * w = model.get("ncm.spk_proj.0.weight");
    if (w->ne[0] != 512 || w->ne[1] != 256 || w->type != GGML_TYPE_Q8_0) return 3;
    // Reference: release INT8 rows times their original f16 scales, then
    // NumPy float32 matrix-vector product with x[i] = (i % 11) - 5.
    constexpr float expected[] = {-1.0089111f, -5.2634983f, -2.886486f, -3.2338715f,
                                   -18.174648f, -4.2458935f, -0.18120575f, -14.837402f};
    for (int i = 0; i < 8; ++i) {
        float row[512];
        ggml_get_type_traits(w->type)->to_float(static_cast<const char *>(w->data) + i*w->nb[1], row, 512);
        float value = 0;
        for (int j = 0; j < 512; ++j) value += row[j] * float(j % 11 - 5);
        if (!(std::abs(value - expected[i]) < 0.0001f)) return 4;
    }
    if (model.get("cfm.in_proj.weight")->ne[0] != 356 ||
        model.get("ncm.dur_trunk.0.weight")->ne[0] != 1030 ||
        !std::filesystem::is_regular_file(model.vocoder_path())) return 5;
    if (model.vocoder_path().extension() != ".safetensors" &&
        model.get("vocos.head.out.weight")->ne[1] != 1026) return 5;
    for (int i = 0; i < 8; ++i)
        if (model.get("vqvae.vq.levels_vq." + std::to_string(i) + ".codebook")->ne[0] != 32) return 6;
    for (auto sex : {gender::any, gender::male, gender::female}) {
        const auto v = model.seed_voice(42, sex);
        const double sq = std::inner_product(v.begin(), v.end(), v.begin(), 0.0);
        if (!(std::abs(sq-1.) < 1.e-6) || v != model.seed_voice(42, sex) || v == model.seed_voice(43, sex)) return 7;
    }
    if (model.seed_voice(42, gender::female) == model.seed_voice(42, gender::male)) return 8;
    try { model.get("no.such.tensor"); return 9; } catch (const std::runtime_error &) {}
    std::cout << "Mat-TTS: 8 linear rows, codebooks, 3 voice pools OK\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
