#include "engine/framework/modules/speaker_encoders/voxlingua.h"

#include <ggml-cpp.h>
#include <gguf.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <set>

using namespace engine;
using namespace engine::modules::voxlingua;

template<class Error, class Action>
void expect_error(Action action) {
    try {
        action();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

void check_speech_header() {
    runtime::ModelLoadRequest load;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    load.model_path = std::filesystem::temp_directory_path() / ("eng-lang-" + std::to_string(stamp) + ".gguf");
    gguf_context_ptr header(gguf_init_empty());
    gguf_set_val_str(header.get(), "general.architecture", "ecapa_tdnn");
    auto reject = [&](const char * variant, const char * expected) {
        gguf_set_val_str(header.get(), "stt.variant", variant);
        if (!gguf_write_to_file(header.get(), load.model_path.string().c_str(), true))
            throw std::runtime_error("cannot write ECAPA test header");
        std::string message;
        try {
            make_loader()->load(load);
        } catch (const std::runtime_error & error) {
            message = error.what();
        }
        std::filesystem::remove(load.model_path);
        if (message.find(expected) == std::string::npos)
            throw std::runtime_error("unexpected Speech header validation: " + message);
    };
    reject("speaker", "unsupported ecapa_tdnn variant");
    reject("lang-id-voxlingua107-ecapa", "stt.frontend.type");
}

void check_speech_model(const char * path) {
    runtime::ModelLoadRequest load;
    load.model_path = path;
    auto model = make_loader()->load(load);
    const auto & codes = model->capabilities().languages;
    if (codes.size() != 107 || codes[20] != "en" || codes[77] != "ru" || codes[44] != "iw")
        throw std::runtime_error("Speech label order mismatch");
    runtime::SessionOptions options;
    options.backend.type = core::BackendType::Cpu;
    auto session = model->create_task_session({runtime::VoiceTaskKind::AudioClassification, runtime::RunMode::Offline}, options);
    auto & offline = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*session);
    runtime::TaskRequest request;
    auto & audio = request.audio_input.emplace();
    audio.sample_rate = 16000;
    audio.channels = 1;
    audio.samples.resize(8000);
    audio.samples[4000] = 1;
    request.option_arrays["allowed"] = {"ru", "uk", "be", "en", "he", "jv", "fil", "nb"};
    const auto result = offline.run(request);
    const auto & items = result.custom_schema_output.value().data.require("ranked").as_array();
    std::set<std::string> remaining{"ru", "uk", "be", "en", "iw", "jw", "tl", "no"};
    double previous = 1, sum = 0;
    for (const auto & item : items) {
        const double p = item.require("probability").as_number();
        if (!remaining.erase(item.require("language").as_string()) || !std::isfinite(p) || p < 0 || p > previous)
            throw std::runtime_error("invalid Speech ranking");
        previous = p;
        sum += p;
    }
    if (!remaining.empty() || std::abs(sum - 1) > 1e-9) throw std::runtime_error("incomplete Speech ranking");
    request.cancel_flag = std::make_shared<std::atomic_bool>(true);
    expect_error<runtime::TaskCancelled>([&] { offline.run(request); });
}

int main() try {
    std::vector<std::string> labels{"ru", "en", "uk", "be"};
    for (int i = 0; i < 103; ++i)
        labels.push_back(std::string("x") + char('a' + i / 26) + char('a' + i % 26));
    std::vector<float> logits(107);
    logits[0] = 10000;
    logits[1] = 9999;
    logits[2] = 2;
    logits[3] = 1;
    auto check = [&](std::vector<std::string> allowed, std::string winner, size_t size) {
        const auto result = rank(labels, logits, allowed);
        const auto & items = result.require("ranked").as_array();
        if (items.size() != size || items.front().require("language").as_string() != winner)
            throw std::runtime_error("unexpected ranking");
        double previous = 1, sum = 0;
        for (const auto & item : items) {
            double p = item.require("probability").as_number();
            if (!std::isfinite(p) || p < 0 || p > previous) throw std::runtime_error("invalid probability");
            previous = p;
            sum += p;
        }
        if (std::abs(sum - 1) > 1e-9) throw std::runtime_error("invalid probability sum");
        const double expected = 1 / (1 + std::exp(-1.0));
        if (std::abs(items.front().require("probability").as_number() - expected) > 1e-9)
            throw std::runtime_error("softmax reference mismatch");
    };
    check({}, "ru", 107);
    std::swap(logits[0], logits[1]);
    check({}, "en", 107);
    check({"be", "uk"}, "uk", 2);
    expect_error<std::invalid_argument>([&] { rank(labels, logits, {"zz"}); });
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    expect_error<std::runtime_error>([&] { rank(labels, logits, {"en"}); });
    logits[0] = 0;
    labels[0] = "en";
    expect_error<std::runtime_error>([&] { rank(labels, logits, {}); });
    labels[0].clear();
    expect_error<std::runtime_error>([&] { rank(labels, logits, {}); });
    runtime::TaskRequest request;
    auto & audio = request.audio_input.emplace();
    audio.sample_rate = 16000;
    audio.samples.resize(7999);
    expect_error<std::invalid_argument>([&] { features(request, 60); });
    audio.samples.push_back(1);
    auto mel = features(request, 60);
    if (mel.size() != 60 * 51 || !(mel[50] > 0)) throw std::runtime_error("invalid mel");
    audio.channels = 2;
    expect_error<std::invalid_argument>([&] { features(request, 60); });
    audio.channels = 1;
    audio.sample_rate = 8000;
    expect_error<std::invalid_argument>([&] { features(request, 60); });
    audio.sample_rate = 16000;
    audio.samples.resize(480000);
    mel = features(request, 60);
    audio.samples.push_back(std::numeric_limits<float>::quiet_NaN());
    if (features(request, 60) != mel) throw std::runtime_error("30 second limit ignored");
    request.cancel_flag = std::make_shared<std::atomic_bool>(true);
    expect_error<runtime::TaskCancelled>([&] { features(request, 60); });
    runtime::ModelLoadRequest load;
    load.model_path = __FILE__;
    expect_error<std::runtime_error>([&] { make_loader()->load(load); });
    check_speech_header();
    if (const char * path = std::getenv("SPEECH_VOX_GGUF")) check_speech_model(path);
    std::cout << "VoxLingua107 CPU contract: ranking, filters, invalid data, frontend, cancellation OK\n";
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
