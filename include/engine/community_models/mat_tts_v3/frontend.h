#pragma once
#include "engine/community_models/mat_tts_v3/weights.h"
namespace engine::mat_tts_v3 {
class frontend {
    struct impl;
    std::unique_ptr<impl> data;
public:
    explicit frontend(const std::filesystem::path & root);
    ~frontend();
    std::string stress(const std::string & text);
    speaker clone(const std::vector<float> & samples,int rate,int channels,
                  std::vector<float> * acoustic=nullptr,bool force=false);
};
}
