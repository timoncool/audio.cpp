#pragma once

#include "engine/framework/runtime/model.h"

namespace engine::modules::voxlingua {

std::shared_ptr<runtime::IVoiceModelLoader> make_loader();
std::vector<float> features(const runtime::TaskRequest & request, int bins);
io::json::Value rank(const std::vector<std::string> & labels, const std::vector<float> & logits,
                     const std::vector<std::string> & allowed);

}  // namespace engine::modules::voxlingua
