#include "server_protocol.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <iostream>
#include <stdexcept>

using namespace engine::runtime;
using namespace minitts::server;

namespace minitts::server {
TaskRequest build_profile_transcription_request(const engine::io::json::Value &, const std::filesystem::path &,
                                               bool, const std::string *);
void validate_speech_profile(const std::string &, RunMode, const CapabilitySet &, const TaskRequest &);
}

template<class Action>
void rejected(Action action) {
    try {
        action();
    } catch (const InvalidRequestError &) {
        return;
    }
    throw std::runtime_error("invalid request accepted");
}

int main() try {
    const auto offline = RunMode::Offline;
    const auto streaming = RunMode::Streaming;
    const char pcm[] = "RIFF\xa4\x02\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0"
                       "\0\x7d\0\0\x02\0\x10\0data\x80\x02\0\0";
    std::string wav(pcm, sizeof(pcm) - 1);
    wav.resize(wav.size() + 640, '\0');
    auto upload = [&](const std::string & json) {
        return build_profile_transcription_request(parse_request_body(json), {}, true, &wav);
    };
    const auto hinted = upload(R"({"prompt":"Kyiv","language":"en","options":{"return_timestamps":true}})");
    if (hinted.text_input.value().text != "Kyiv" || hinted.options.at("language") != "en" ||
        hinted.audio_input.value().samples.size() != 320 || upload("{}").text_input)
        throw std::runtime_error("upload prompt or language leaked or lost");
    rejected([&] { upload(R"({"language":"en","options":{"language":"fr"}})"); });
    rejected([&] { upload(R"({"prompt":"first","text":"second"})"); });
    rejected([&] { upload(R"({"options":{"hotwords":["first",2]}})"); });
    auto check = [&](const std::string & family, RunMode mode, const std::string & json) {
        const auto contract = require_model_contract(family);
        auto request = upload("{\"options\":" + json + "}");
        validate_spec_backed_request_options(request.options, *contract, family);
        validate_speech_profile(family, mode, contract->capabilities, request);
        return request;
    };
    rejected([] { detail_options_object("[]"); });
    const auto turn_contract = require_model_contract("smart_turn");
    const auto & tasks = turn_contract->capabilities.supported_tasks;
    if (tasks.size() != 1 || tasks.front().task != VoiceTaskKind::TurnDetection ||
        tasks.front().modes != std::vector<RunMode>{offline})
        throw std::runtime_error("Smart Turn must be an offline turn detector");
    auto turn_request = check("smart_turn", offline, R"({"threshold":0.5})");
    turn_request.audio_input->sample_rate = 8000;
    rejected([&] { validate_speech_profile("smart_turn", offline, turn_contract->capabilities, turn_request); });
    turn_request.audio_input->sample_rate = 16000;
    turn_request.audio_input->channels = 2;
    rejected([&] { validate_speech_profile("smart_turn", offline, turn_contract->capabilities, turn_request); });
    for (const std::string family : {"cohere_asr2", "nemotron_asr", "gigaam_asr", "smart_turn"}) {
        const bool turn = family == "smart_turn";
        const auto mode = turn ? offline : streaming;
        const auto valid = check(family, mode, turn ? R"({"threshold":0.75})" :
            R"({"language":"en","return_timestamps":true})");
        if (!turn && (valid.options.at("language") != "en" || valid.options.at("return_timestamps") != "true"))
            throw std::runtime_error("lost language or word request");
        rejected([&] { check(family, mode, R"({"unsupported":1})"); });
        rejected([&] { check(family, mode, R"({"return_timestamps":"wrong"})"); });
        if (!check(family, mode, "{}").options.empty()) throw std::runtime_error("options leaked");
        std::cout << family << " request contract OK\n";
    }
    const auto biased = check("cohere_asr2", offline, R"({"hotwords":["New York","Kyiv"],"hotwords_score":3})");
    if (engine::io::json::parse(biased.options.at("hotwords")).as_array().size() != 2)
        throw std::runtime_error("lost hotwords");
    rejected([&] { check("cohere_asr2", streaming, R"({"hotwords":"term","hotwords_score":11})"); });
    if (!check("cohere_asr2", offline, "{}").options.empty()) throw std::runtime_error("dictionary leaked");
    for (const std::string family : {"parakeet_tdt", "phonon2_asr"}) {
        check(family, offline, R"({"return_timestamps":true})");
        rejected([&] { check(family, streaming, R"({"language":"en"})"); });
        rejected([&] { check(family, streaming, R"({"lookahead_tokens":3})"); });
        rejected([&] { check(family, streaming, R"({"audio_chunk_mode":"fixed"})"); });
        if (!check(family, offline, "{}").options.empty()) throw std::runtime_error("TDT options leaked");
    }
    rejected([&] { check("parakeet_tdt", offline, R"({"hotwords":["term"]})"); });
    check("phonon2_asr", streaming, R"({"hotwords":["term"],"hotwords_score":20})");
    rejected([&] { check("phonon2_asr", streaming, R"({"hotwords_score":101})"); });
    check("cohere_asr2", streaming, R"({"streaming_partial_interval_sec":0.5,"transcript_mode":"clean"})");
    rejected([&] { check("cohere_asr2", offline, R"({"language":"unknown"})"); });
    rejected([&] { check("cohere_asr2", offline, R"({"transcript_mode":"unknown"})"); });
    rejected([&] { check("cohere_asr2", streaming, R"({"num_beams":0})"); });
    rejected([&] { check("cohere_asr2", offline, R"({"streaming_partial_interval_sec":1})"); });
    rejected([&] { check("smart_turn", offline, R"({"language":"en"})"); });
    rejected([&] { check("smart_turn", offline, R"({"threshold":1.1})"); });
    rejected([&] { check("smart_turn", streaming, "{}"); });
    check("nemotron_asr", streaming, R"({"lookahead_tokens":3,"language":"en-US"})");
    rejected([&] { check("nemotron_asr", streaming, R"({"language":"en-unknown"})"); });
    rejected([&] { check("nemotron_asr", streaming, R"({"lookahead_tokens":-1})"); });
    rejected([&] { check("nemotron_asr", offline, R"({"audio_chunk_mode":"vad"})"); });
    rejected([&] { check("nemotron_asr", streaming, R"({"audio_chunk_mode":"fixed"})"); });
    rejected([&] { check("nemotron_asr", offline, R"({"hotwords":"test"})"); });
    check("gigaam_asr", streaming, R"({"endpoint_silence_ms":500,"language":"ru-en"})");
    rejected([&] { check("gigaam_asr", offline, R"({"endpoint_silence_ms":500})"); });
    rejected([&] { check("gigaam_asr", streaming, R"({"endpoint_silence_ms":"500ms"})"); });
    rejected([&] { check("gigaam_asr", offline, R"({"language":"ru-unknown"})"); });
    const auto multilingual = check("gigaam_asr", offline, R"({"language":"ru-kk"})");
    CapabilitySet bilingual;
    bilingual.languages = {"ru", "en"};
    rejected([&] { validate_speech_profile("gigaam_asr", offline, bilingual, multilingual); });

    TaskResult result;
    result.text_output = Transcript{"hello", "en"};
    result.word_timestamps.push_back({{160, 800}, "hello"});
    for (const auto update : {WordTimestampsUpdate::Append, WordTimestampsUpdate::ReplaceFinal}) {
        DetailStreamEvents stream(16000);
        StreamEvent event;
        event.word_timestamps = result.word_timestamps;
        event.word_timestamps_update = update;
        const auto delta = parse_request_body(stream.events(event).at(0));
        const auto & word = delta.require("words").as_array().at(0);
        if (delta.require("type").as_string() != "transcript.words.delta" ||
            delta.require("index").as_i64() != 0 || delta.require("sample_rate").as_i64() != 16000 ||
            word.require("start_sample").as_i64() != 160 || word.require("end").as_number() != 0.05)
            throw std::runtime_error("invalid SSE delta index or time");
        if (stream.final_events(result, "{}").size() != 1)
            throw std::runtime_error("committed SSE word repeated");
    }
    const auto done = parse_request_body(DetailStreamEvents(16000).final_events(result, "{}").back());
    if (done.require("type").as_string() != "transcript.text.done" ||
        done.require("sample_rate").as_i64() != 16000 || done.require("language").as_string() != "en" ||
        done.require("words").as_array().at(0).require("end_sample").as_i64() != 800)
        throw std::runtime_error("invalid SSE word clock");
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
