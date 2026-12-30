#include "engine/community_models/mat_tts_v3/ncm.h"
#include "engine/community_models/mat_tts_v3/phonemes.h"
#include "engine/community_models/mat_tts_v3/session.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

using namespace engine;
using namespace engine::mat_tts_v3;

template<class Error, class Action>
void expect_error(Action action, const char * message) {
    try {
        action();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error(message);
}

#ifdef MAT_TTS_SERVER_INFERENCE
void check_stream(const char * path) {
    runtime::ModelLoadRequest load;
    load.model_path = std::filesystem::u8path(path);
    auto model = make_loader()->load(load);
    runtime::SessionOptions options;
    options.backend.threads = 4;
    auto session = model->create_task_session({runtime::VoiceTaskKind::Tts, runtime::RunMode::Streaming}, options);
    session->prepare({});
    auto & stream = dynamic_cast<runtime::IStreamingVoiceTaskSession &>(*session);
    runtime::TaskRequest request;
    request.text_input.emplace().text = "На воротах висел замок. На холме стоял старый замок.";
    request.options["seed"] = "42";
    auto cancelled = std::make_shared<std::atomic_bool>(false);
    request.cancel_flag = cancelled;
    stream.set_stream_event_sink([&](const runtime::StreamEvent &) { *cancelled = true; });
    expect_error<runtime::TaskCancelled>([&] { stream.start_stream(request); }, "ignored cancellation");
    *cancelled = false;
    auto run = [&] {
        using clock = std::chrono::steady_clock;
        auto start = clock::now();
        std::vector<float> samples;
        int chunks = 0;
        stream.set_stream_event_sink([&](const runtime::StreamEvent & event) {
            const auto & audio = event.audio_output.value();
            if (audio.sample_rate != 24000 || audio.channels != 1 || audio.samples.empty())
                throw std::runtime_error("invalid chunk");
            if (++chunks == 1) std::cout << "TTFA_s=" << std::chrono::duration<double>(clock::now()-start).count();
            samples.insert(samples.end(), audio.samples.begin(), audio.samples.end());
        });
        stream.start_stream(request);
        auto result = stream.finalize();
        stream.set_stream_event_sink({});
        if (chunks != 2 || result.audio_output.value().samples != samples ||
            !std::all_of(samples.begin(), samples.end(), [](float x) { return std::isfinite(x); }) ||
            !std::any_of(samples.begin(), samples.end(), [](float x) { return std::abs(x) > 0.001f; }))
            throw std::runtime_error("bad stream or silent output");
        const double duration = samples.size()/24000.0;
        std::cout << " duration_s=" << duration << " RTF="
                  << std::chrono::duration<double>(clock::now()-start).count()/duration << '\n';
        return samples;
    };
    auto first = run();
    if (run() != first) throw std::runtime_error("seed mismatch");
    request.options["seed"] = "43";
    if (run() == first) throw std::runtime_error("seed ignored");
}
#endif

int main(int argc, char ** argv) try {
    auto contract = runtime::require_model_contract("mat_tts_v3");
    runtime::TaskRequest request;
    request.options = {{"seed","42"}, {"gender","any"}, {"emotion","neutral"},
                       {"style","normal"}, {"prev_text","Привет!"}, {"ref_mode","auto"}};
    auto validate = [&] {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract, "Mat-TTS");
    };
    validate();
    request.options["unknown"] = "1";
    expect_error<runtime::InvalidRequestError>(validate, "unknown option accepted");
    auto cancelled = std::make_shared<std::atomic_bool>(true);
    request.cancel_flag = cancelled;
    expect_error<runtime::TaskCancelled>([&] { runtime::throw_if_cancelled(request); }, "cancel ignored");
    *cancelled = false;
    runtime::throw_if_cancelled(request);

    // phonemizer_base 221edba9, RUAccent v2 small.
    if (phonemize_ru("На вор+отах вис+ел зам+ок.").ids != std::vector<int>{
        36,18,4,31,18,38,13,26,19,34,4,46,22,47,15,37,4,33,18,35,13,28,6})
        throw std::runtime_error("phoneme reference mismatch");
    // Uniform logits: 123, 213, 231, 223 and 233 collapse to 23 (blank=1).
    const matrix logits(12, 0.f);
    const double cost = ctc_cost(logits, 3, {2,3});
    if (!(std::abs(cost - std::log(64.0/5)/2) < 1e-10))
        throw std::runtime_error("CTC reference mismatch");
    expect_error<std::invalid_argument>([&] { ctc_cost(logits, 5, {2}); }, "invalid shape accepted");
    expect_error<std::invalid_argument>([&] { ctc_cost(logits, 3, {4}); }, "invalid label accepted");
    if (ctc_cost(logits, 3, {2,3}) != cost) throw std::runtime_error("CTC repeat mismatch");
    std::cout << "Mat-TTS v3: request keys, cancellation flag, phonemes and CTC OK\n";
#ifdef MAT_TTS_SERVER_INFERENCE
    if (argc != 2) throw std::runtime_error("missing package");
    check_stream(argv[1]);
#else
    if (argc > 1 && *argv[1]) throw std::runtime_error("package requires linked mat_tts_v3 and ORT headers");
    std::cout << "No package: contract checks only, no audio inference\n";
#endif
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
