#include "engine/models/sava/session.h"
#include "engine/models/sava/runtime.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <array>
#include <limits>

namespace engine::models::sava {
namespace {

using io::json::Value;
using runtime::InvalidRequestError;
constexpr int hop = Runtime::frame_samples;

Value scores(const std::vector<float> & values) {
    Value::Array out;
    out.reserve(values.size());
    for (const auto score : values) out.push_back(Value::make_number(score));
    return Value::make_array(std::move(out));
}

struct Assets {
    std::filesystem::path path;
    assets::ResourceBundle resources;
};

class Session final : public runtime::RuntimeSessionBase,
                      public runtime::IOfflineVoiceTaskSession,
                      public ScoredTurnStream {
public:
    Session(const runtime::SessionOptions & options, runtime::RunMode mode, const std::filesystem::path & path,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), mode_(mode), contract_(std::move(contract)), runtime_(path, execution_context()) {}

    std::string family() const override { return "sava"; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::TurnDetection; }
    runtime::RunMode run_mode() const override { return mode_; }

    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "SAVA");
        mark_prepared();
    }

    runtime::StreamingPolicy streaming_policy() const override {
        auto policy = ScoredTurnStream::streaming_policy();
        policy.preferred_audio_chunk_samples = hop;
        return policy;
    }

    void reset() override {
        runtime_.reset();
        pending_ = {};
        frames_ = samples_ = steps_ = 0;
        used_ = 0;
        finished_ = false;
        last_turn_ = 0.0f;
        threshold_ = 0.5f;
        cancellation_.cancel_flag.reset();
    }

    void start_stream(const runtime::TaskRequest & request) override {
        require_prepared("SAVA start");
        runtime::throw_if_cancelled(request);
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "SAVA");
        const auto threshold = runtime::parse_finite_float_option(request.options, {"threshold"}).value_or(0.5f);
        if (threshold < 0.f || threshold > 1.f) throw InvalidRequestError("SAVA threshold outside [0,1]");
        reset();
        threshold_ = threshold;
        cancellation_.cancel_flag = request.cancel_flag;
    }

    int64_t input_samples() const override { return samples_; }

    Value take_scores() override {
        auto out = Value::make_object({
            {"schema", Value::make_string("sava.v1")},
            {"sample_rate", Value::make_number(16000)},
            {"hop_samples", Value::make_number(hop)},
            {"speech_lookahead_frames", Value::make_number(runtime_.lookahead_frames())},
            {"input_samples", Value::make_number(static_cast<double>(samples_))},
            {"first_frame", Value::make_number(static_cast<double>(pending_.first_turn))},
            {"speech_first_frame", Value::make_number(static_cast<double>(pending_.first_speech))},
            {"turn", scores(pending_.turn)},
            {"speech", scores(pending_.speech)},
            {"probability", Value::make_number(last_turn_)},
            {"complete", Value::make_bool(frames_ > 0 && last_turn_ > threshold_)},
        });
        pending_.first_turn += static_cast<int64_t>(pending_.turn.size());
        pending_.first_speech += static_cast<int64_t>(pending_.speech.size());
        pending_.turn.clear();
        pending_.speech.clear();
        return out;
    }

    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        if (chunk.start_sample != samples_) throw InvalidRequestError("Non-contiguous SAVA sample clock");
        append(chunk.sample_rate, chunk.channels, chunk.samples);
        return {};
    }

    runtime::TaskResult finalize() override {
        require_prepared("SAVA finalize");
        if (finished_) throw InvalidRequestError("SAVA stream already finalized");
        if (used_) {
            std::fill(buffer_.begin() + used_, buffer_.end(), 0.f);
            step(true);
        }
        // Only the lagged speech head sees the extra frames. Never treat a
        // padding turn or the warm-up speech logits as input observations.
        if (frames_ > 0) {
            buffer_.fill(0.f);
            for (int i = 0; i < runtime_.lookahead_frames(); ++i) step(false);
        }
        finished_ = true;
        runtime::TaskResult result;
        result.custom_schema_output = runtime::CustomSchemaOutput{"sava.v1", take_scores()};
        return result;
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (!request.audio_input || request.audio_input->samples.empty())
            throw InvalidRequestError("SAVA requires nonempty audio_input");
        start_stream(request);
        const auto & input = *request.audio_input;
        append(input.sample_rate, input.channels, input.samples);
        return finalize();
    }

private:
    void append(int rate, int channels, const std::vector<float> & pcm) {
        require_prepared("SAVA feed");
        if (finished_ || rate != 16000 || channels != 1 ||
            pcm.size() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - samples_))
            throw InvalidRequestError("SAVA requires an active stream of mono 16000 Hz audio");
        for (size_t offset = 0; offset < pcm.size();) {
            const auto n = std::min(buffer_.size() - used_, pcm.size() - offset);
            std::copy_n(pcm.data() + offset, n, buffer_.data() + used_);
            offset += n;
            used_ += n;
            if (used_ == hop) {
                step(true);
                used_ = 0;
            }
        }
        samples_ += static_cast<int64_t>(pcm.size());
    }

    void step(bool real) {
        runtime::throw_if_cancelled(cancellation_);
        const auto current = runtime_.step(buffer_.data());
        if (real) {
            ++frames_;
            last_turn_ = current.turn;
            pending_.turn.push_back(current.turn);
        }
        if (steps_ >= runtime_.lookahead_frames()) pending_.speech.push_back(current.speech);
        ++steps_;
    }

    runtime::RunMode mode_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    Runtime runtime_;
    runtime::TaskRequest cancellation_;
    ScoreBlock pending_;
    std::array<float, hop> buffer_{};
    size_t used_ = 0;
    int64_t frames_ = 0, steps_ = 0, samples_ = 0;
    float last_turn_ = 0.f, threshold_ = 0.5f;
    bool finished_ = false;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_sava_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "sava";
    config.reads_file = [](const std::filesystem::path & path) {
        return path.extension() == ".gguf" && std::filesystem::is_regular_file(path);
    };
    config.load_assets = [](const std::filesystem::path & path) {
        auto file = path;
        if (std::filesystem::is_directory(path)) {
            const bool q8 = std::filesystem::is_regular_file(path / "sava-Q8_0.gguf");
            const bool f16 = std::filesystem::is_regular_file(path / "sava-F16.gguf");
            if (q8 == f16) throw std::runtime_error("Expected one SAVA GGUF in model directory");
            file /= q8 ? "sava-Q8_0.gguf" : "sava-F16.gguf";
        }
        if (!std::filesystem::is_regular_file(file)) throw std::runtime_error("SAVA GGUF missing");
        auto result = std::make_shared<Assets>();
        result->path = file;
        result->resources = assets::ResourceBundle(file.parent_path());
        result->resources.add_file("weights", file);
        return result;
    };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const Assets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        if (task.task != runtime::VoiceTaskKind::TurnDetection ||
            (task.mode != runtime::RunMode::Streaming && task.mode != runtime::RunMode::Offline))
            throw std::runtime_error("SAVA supports turn detection");
        runtime::validate_spec_backed_session_options(options, *contract, "sava", "SAVA");
        return std::make_unique<Session>(options, task.mode, assets->path, std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::sava
