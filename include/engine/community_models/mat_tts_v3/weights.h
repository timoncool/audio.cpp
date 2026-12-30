#pragma once

#include <ggml.h>
#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace engine::mat_tts_v3 {

using speaker = std::array<float, 512>;
enum class gender { any, female, male };

class weights {
public:
    explicit weights(const std::filesystem::path & file);
    const std::filesystem::path & vocoder_path() const { return vocoder_; }
    ggml_tensor * get(const std::string & key) const;
    speaker seed_voice(uint64_t seed, gender pool) const;

private:
    friend class device;
    std::filesystem::path vocoder_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_{nullptr, ggml_free};
};

} // namespace engine::mat_tts_v3
