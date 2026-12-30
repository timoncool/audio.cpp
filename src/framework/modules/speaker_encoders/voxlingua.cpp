#include "engine/framework/modules/speaker_encoders/voxlingua.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/audio/fft.h"
#include "engine/framework/modules/speaker_encoders/ecapa_tdnn_runtime.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>

namespace engine::modules::voxlingua {
using io::json::Value;

namespace {
void check_cancel(const runtime::TaskRequest & request) {
    runtime::throw_if_cancelled(request);
    if (core::is_run_cancelled()) throw runtime::TaskCancelled();
}

void validate_labels(const std::vector<std::string> & labels) {
    std::set<std::string> unique;
    if (labels.size() != 107) throw std::runtime_error("VoxLingua107 requires 107 labels");
    for (const auto & code : labels) {
        if ((code.size() != 2 && code.size() != 3) ||
            code.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos ||
            !unique.insert(code).second)
            throw std::runtime_error("invalid or duplicate VoxLingua107 language label");
    }
}
}  // namespace

Value rank(const std::vector<std::string> & labels, const std::vector<float> & logits,
           const std::vector<std::string> & allowed) {
    validate_labels(labels);
    if (labels.size() != logits.size() ||
        !std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("invalid VoxLingua107 logits");
    std::set<std::string> filter(allowed.begin(), allowed.end());
    std::vector<size_t> indices;
    for (size_t i = 0; i < labels.size(); ++i) {
        if (allowed.empty() || filter.erase(labels[i])) indices.push_back(i);
    }
    if (!filter.empty()) throw std::invalid_argument("unknown allowed language: " + *filter.begin());
    std::stable_sort(indices.begin(), indices.end(), [&](size_t a, size_t b) { return logits[a] > logits[b]; });
    const double peak = logits[indices.front()];
    double sum = 0;
    for (auto i : indices) sum += std::exp(logits[i] - peak);
    Value::Array ranked;
    for (auto i : indices) {
        ranked.push_back(Value::make_object({
            {"language", Value::make_string(labels[i])},
            {"probability", Value::make_number(std::exp(logits[i] - peak) / sum)}
        }));
    }
    return Value::make_object({{"ranked", Value::make_array(std::move(ranked))}});
}

std::vector<float> features(const runtime::TaskRequest & request, int bins) {
    check_cancel(request);
    if (!request.audio_input || request.audio_input->sample_rate != 16000 ||
        request.audio_input->channels != 1 || request.audio_input->samples.size() < 8000)
        throw std::invalid_argument("VoxLingua107 requires at least 8000 mono samples at 16000 Hz");
    if (bins < 1 || bins > 201) throw std::runtime_error("invalid VoxLingua107 mel count");
    const auto & samples = request.audio_input->samples;
    const int count = static_cast<int>(std::min<size_t>(480000, samples.size()));
    if (!std::all_of(samples.begin(), samples.begin() + count, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("non-finite audio");

    // SpeechBrain Fbank: centered STFT with constant padding and periodic Hamming window.
    const int frames = 1 + count / 160;
    float window[400];
    for (int n = 0; n < 400; ++n) window[n] = 0.54 - 0.46 * std::cos(2 * 3.141592653589793 * n / 400);
    std::vector<std::vector<std::pair<int, float>>> filters(bins);
    auto hz = [bins](int i) { return 700 * (std::pow(1 + 8000.0 / 700, double(i) / (bins + 1)) - 1); };
    for (int m = 0; m < bins; ++m) {
        const double center = hz(m + 1);
        const double width = center - hz(m);
        for (int k = 0; k <= 200; ++k) {
            const double weight = 1 - std::abs(k * 40 - center) / width;
            if (weight > 0) filters[m].emplace_back(k, weight);
        }
    }
    auto fft = audio::get_real_fft_plan(400);
    std::vector<float> values(bins * frames);
    float peak = -100;
    for (int t = 0; t < frames; ++t) {
        check_cancel(request);
        float frame[400];
        for (int n = 0; n < 400; ++n) {
            const int pos = t * 160 + n - 200;
            frame[n] = pos >= 0 && pos < count ? window[n] * samples[pos] : 0;
        }
        std::complex<float> spectrum[201];
        fft->forward({400}, {sizeof(float)}, {sizeof(std::complex<float>)}, 0, frame, spectrum, 1, 1);
        for (int m = 0; m < bins; ++m) {
            float power = 0;
            for (auto [k, weight] : filters[m]) power += weight * std::norm(spectrum[k]);
            if (!std::isfinite(power)) throw std::invalid_argument("invalid mel power");
            float db = 10 * std::log10(std::max(power, 1e-10f));
            values[m * frames + t] = db;
            peak = std::max(peak, db);
        }
    }
    for (int m = 0; m < bins; ++m) {
        auto first = values.begin() + m * frames;
        for (int t = 0; t < frames; ++t) first[t] = std::max(first[t], peak - 80);
        const float mean = std::accumulate(first, first + frames, 0.0) / frames;
        for (int t = 0; t < frames; ++t) first[t] -= mean;
    }
    return values;
}

namespace {
using namespace runtime;
constexpr auto family_name = "voxlingua107";
const CapabilitySet supported{{{VoiceTaskKind::AudioClassification, {RunMode::Offline}}}};

struct Dense {
    std::vector<float> weight, bias;

    Dense(const assets::TensorSource & source, const std::string & name, int64_t in, int64_t out)
        : weight(source.require_f32(name + ".weight", {out, in})),
          bias(source.require_f32(name + ".bias", {out})) {
        for (const auto * tensor : {&weight, &bias})
            if (!std::all_of(tensor->begin(), tensor->end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("non-finite weights in " + name);
    }

    std::vector<float> operator()(const std::vector<float> & x) const {
        if (x.size() != weight.size() / bias.size()) throw std::runtime_error("invalid classifier input size");
        auto out = bias;
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = std::inner_product(x.begin(), x.end(), weight.begin() + i * x.size(), out[i]);
        return out;
    }
};

struct Session final : IOfflineVoiceTaskSession {
    core::ExecutionContext execution;
    std::vector<std::string> labels;
    ecapa_tdnn::EcapaConfig config;
    ecapa_tdnn::EcapaRuntime encoder;
    Dense hidden, output;

    Session(const assets::TensorSource & source, const SessionOptions & options,
            const std::vector<std::string> & codes, ecapa_tdnn::EcapaConfig cfg)
        : execution(options.backend), labels(codes), config(cfg),
          encoder(source, execution, config, {family_name, "embedding_model."}),
          hidden(source, "classifier.hidden", config.embedding_dim, 512),
          output(source, "classifier.output", 512, 107) {}

    std::string family() const override { return family_name; }
    VoiceTaskKind task_kind() const override { return VoiceTaskKind::AudioClassification; }
    RunMode run_mode() const override { return RunMode::Offline; }
    void prepare(const SessionPreparationRequest &) override {}

    TaskResult run(const TaskRequest & request) override {
        auto mel = features(request, static_cast<int>(config.feature_dim));
        check_cancel(request);
        auto embedding = encoder.embed_features(mel, mel.size() / config.feature_dim);
        check_cancel(request);
        auto activation = hidden(embedding);
        for (float & x : activation) if (x < 0) x *= 0.01f;
        const auto allowed = request.option_arrays.find("allowed");
        const std::vector<std::string> all;
        TaskResult result;
        result.custom_schema_output = CustomSchemaOutput{family_name, rank(labels, output(activation),
            allowed == request.option_arrays.end() ? all : allowed->second)};
        check_cancel(request);
        return result;
    }
};

struct Model final : ILoadedVoiceModel {
    ModelMetadata info{family_name, "ecapa", "SpeechBrain VoxLingua107"};
    CapabilitySet caps = supported;
    std::filesystem::path path;
    ecapa_tdnn::EcapaConfig config;

    explicit Model(const std::filesystem::path & file) : path(file) {
        assets::GgufMetadata metadata(file);
        if (metadata.require_string("general.architecture") != family_name)
            throw std::runtime_error("expected VoxLingua107 GGUF");
        caps.languages = metadata.require_string_array("voxlingua107.labels");
        validate_labels(caps.languages);
        config.feature_dim = metadata.require_int("voxlingua107.n_mels", 1, 201);
        config.channels = 1024;
        config.mfa_channels = 3072;
        config.embedding_dim = 256;
        config.variance_floor = ecapa_tdnn::VarianceFloor::Clamp;
    }

    const ModelMetadata & metadata() const noexcept override { return info; }
    const CapabilitySet & capabilities() const noexcept override { return caps; }
    std::unique_ptr<IVoiceTaskSession> create_task_session(
        const TaskSpec & task, const SessionOptions & options) const override {
        if (task.task != VoiceTaskKind::AudioClassification || task.mode != RunMode::Offline)
            throw std::invalid_argument("VoxLingua107 requires offline cls");
        auto source = assets::open_tensor_source(path);
        return std::make_unique<Session>(*source, options, caps.languages, config);
    }
};

struct Loader final : IVoiceModelLoader {
    std::string family() const override { return family_name; }
    CapabilitySet advertised_capabilities() const override { return supported; }
    std::vector<std::string> advertised_api_endpoints() const override {
        return {"/v1/audio/language", "/v1/tasks/run"};
    }
    bool can_load(const ModelLoadRequest & request) const override {
        return request.family_hint == family_name;
    }
    ModelInspection inspect(const ModelLoadRequest & request) const override {
        Model model(request.model_path);
        ModelInspection inspection;
        inspection.metadata = model.info;
        inspection.capabilities = model.caps;
        inspection.model_root = request.model_path.parent_path();
        return inspection;
    }
    std::unique_ptr<ILoadedVoiceModel> load(const ModelLoadRequest & request) const override {
        return std::make_unique<Model>(request.model_path);
    }
};
}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_loader() {
    return std::make_shared<Loader>();
}
}  // namespace engine::modules::voxlingua
