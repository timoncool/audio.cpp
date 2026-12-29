#pragma once
#include "engine/framework/runtime/model.h"
namespace engine::mat_tts_v3 {
std::shared_ptr<runtime::IVoiceModelLoader> make_loader();
}
