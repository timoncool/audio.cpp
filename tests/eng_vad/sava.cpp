#include "engine/models/sava/session.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/core/backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace engine;

namespace {

void check(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

struct Track {
    std::vector<double> speech, turn;
    void append(const io::json::Value & data) {
        check(data.require("schema").as_string() == "sava.v1" &&
              data.require("hop_samples").as_number() == 640 &&
              data.require("sample_rate").as_number() == 16000, "wrong schema");
        check(data.require("first_frame").as_number() == static_cast<double>(turn.size()) &&
              data.require("speech_first_frame").as_number() == static_cast<double>(speech.size()),
              "broken clocks");
        const auto extend = [&](std::vector<double> & track, const char * name) {
            for (const auto & item : data.require(name).as_array()) {
                const auto v = item.as_number();
                check(v >= 0 && v <= 1, "invalid score");
                track.push_back(v);
            }
        };
        extend(speech, "speech");
        extend(turn, "turn");
    }
};

}  // namespace

int main() try {
    const auto path = std::getenv("SPEECH_SAVA_GGUF");
    const auto recording = std::getenv("SPEECH_SAVA_WAV");
    if (!path || !recording) {
        std::cout << "requires SAVA GGUF and sava-speech.wav" << std::endl;
        return 77;
    }
    auto registry = runtime::make_default_registry();
    runtime::ModelLoadRequest load;
    load.model_path = std::filesystem::u8path(path);
    load.family_hint = "sava";
    auto model = registry.load(load);
    runtime::SessionOptions options;
    options.backend.type = core::BackendType::Cpu;
    options.backend.threads = 1;  // reference path; compare with multithreaded inference below
    auto wav = audio::read_wav_f32(std::filesystem::u8path(recording));
    runtime::TaskRequest req;
    req.audio_input = runtime::AudioBuffer{wav.sample_rate, wav.channels, std::move(wav.samples)};
    const auto & pcm = req.audio_input->samples;
    auto session = [&](runtime::RunMode mode) {
        auto task = model->create_task_session({runtime::VoiceTaskKind::TurnDetection, mode}, options);
        task->prepare(runtime::build_preparation_request(*req.audio_input));
        return task;
    };
    auto file = session(runtime::RunMode::Offline);
    auto & offline = dynamic_cast<runtime::IOfflineVoiceTaskSession &>(*file);
    const auto result = offline.run(req).custom_schema_output.value();
    Track reference;
    reference.append(result.data);
    std::cout << "SAVA turn=" << reference.turn.size() << " speech=" << reference.speech.size()
              << " p=" << result.data.require("probability").as_number() << std::endl;
    check(reference.turn.size() == 574 && reference.speech.size() == 574, "wrong frame count");
    check(result.data.require("complete").as_bool() &&
          std::abs(reference.turn.back() - 0.9989077) < 1e-4, "reference mismatch");
    check(*std::min_element(reference.speech.begin(), reference.speech.end()) < 0.2 &&
          *std::max_element(reference.speech.begin(), reference.speech.end()) > 0.8,
          "missing speech activity");
    req.options["threshold"] = "1";
    check(!offline.run(req).custom_schema_output.value().data.require("complete").as_bool(), "threshold ignored");

    options.backend.threads = 4;
    auto buffered = session(runtime::RunMode::Streaming);
    auto & stream = dynamic_cast<models::sava::ScoredTurnStream &>(*buffered);
    stream.start_stream({});
    stream.process_audio_chunk({16000, 1, 0, {0.25f}});
    stream.start_stream({});
    Track collected;
    for (size_t i = 0; i < pcm.size();) {
        const auto end = std::min(pcm.size(), i + 1 + (i * 43 + 13) % 2017);
        stream.process_audio_chunk({16000, 1, static_cast<int64_t>(i), {pcm.begin()+i, pcm.begin()+end}});
        const auto batch = stream.take_scores();
        collected.append(batch);
        i = end;
        check(batch.require("input_samples").as_number() == static_cast<double>(i), "ragged sample clock");
        const auto lag = static_cast<size_t>(batch.require("speech_lookahead_frames").as_number());
        check(collected.turn.size() == i/640 && collected.speech.size() + std::min(lag, i/640) == i/640,
              "lookahead drift");
    }
    collected.append(stream.finalize().custom_schema_output.value().data);
    check(collected.speech == reference.speech && collected.turn == reference.turn, "stream/file mismatch");
    for (size_t n : {1, 639, 640, 641, 1280}) {
        stream.reset();
        stream.process_audio_chunk({16000, 1, 0, std::vector<float>(n)});
        Track short_track;
        short_track.append(stream.finalize().custom_schema_output.value().data);
        check(short_track.turn.size() == (n + 639)/640 && short_track.turn.size() == short_track.speech.size(),
              "padding produced extra frames");
    }
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
