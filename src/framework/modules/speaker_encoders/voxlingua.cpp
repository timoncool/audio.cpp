#include "engine/framework/modules/speaker_encoders/voxlingua.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/audio/fft.h"
#include "engine/framework/modules/speaker_encoders/ecapa_tdnn_runtime.h"

#include <algorithm>
#include <cmath>
#include <ggml-cpp.h>
#include <gguf.h>
#include <numeric>
#include <optional>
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

static std::vector<float> extract_features(const runtime::TaskRequest & request, int bins,
                                           const std::vector<float> * filterbank) {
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
        if (filterbank) {
            for (int k = 0; k <= 200; ++k) {
                const float weight = filterbank->at(m * 201 + k);
                if (!std::isfinite(weight) || weight < 0) throw std::runtime_error("invalid SpeechBrain filterbank");
                if (weight > 0) filters[m].emplace_back(k, weight);
            }
            continue;
        }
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

std::vector<float> features(const runtime::TaskRequest & request, int bins) {
    return extract_features(request, bins, nullptr);
}

namespace {
using namespace runtime;
constexpr auto family_name = "voxlingua107";
const CapabilitySet supported{{{VoiceTaskKind::AudioClassification, {RunMode::Offline}}}};
using ecapa_tdnn::CheckpointLayout;

const std::vector<std::string> speech_codes{
    "ab","af","am","ar","as","az","ba","be","bg","bn","bo","br","bs","ca","ceb","cs","cy","da","de","el",
    "en","eo","es","et","eu","fa","fi","fo","fr","gl","gn","gu","gv","ha","haw","hi","hr","ht","hu","hy",
    "ia","id","is","it","iw","ja","jw","ka","kk","km","kn","ko","la","lb","ln","lo","lt","lv","mg","mi",
    "mk","ml","mn","mr","ms","mt","my","ne","nl","nn","no","oc","pa","pl","ps","pt","ro","ru","sa","sco",
    "sd","si","sk","sl","sn","so","sq","sr","su","sv","sw","ta","te","tg","th","tk","tl","tr","tt","uk",
    "ur","uz","vi","war","yi","yo","zh"
};
const std::vector<std::string> speech_aliases{"he=iw", "jv=jw", "fil=tl", "nb=no"};

void validate_speech_metadata(const assets::GgufMetadata & metadata, const std::filesystem::path & path) {
    if (metadata.require_string("stt.variant") != "lang-id-voxlingua107-ecapa")
        throw std::runtime_error("unsupported ecapa_tdnn variant");
    if (metadata.require_string("stt.frontend.type") != "speechbrain_fbank" ||
        metadata.require_string("stt.frontend.window") != "hamming_periodic" ||
        metadata.require_string("stt.frontend.pad_mode") != "constant" ||
        metadata.require_string("stt.frontend.normalize") != "sentence_mean" ||
        metadata.require_f32("stt.frontend.log_clamp_min") != 1e-10f ||
        metadata.require_f32("stt.frontend.top_db") != 80.0f)
        throw std::runtime_error("unsupported VoxLingua107 frontend");
    // GgufMetadata accepts multiple integer widths; Speech scalars are strictly uint32.
    gguf_context_ptr header(gguf_init_from_file(path.string().c_str(), {true, nullptr}));
    if (!header) throw std::runtime_error("invalid Speech GGUF header");
    auto scalar = [&](const char * key, uint32_t expected) {
        const auto id = gguf_find_key(header.get(), key);
        if (id < 0 || gguf_get_kv_type(header.get(), id) != GGUF_TYPE_UINT32 ||
            gguf_get_val_u32(header.get(), id) != expected)
            throw std::runtime_error(std::string("invalid Speech field: ") + key);
    };
    scalar("stt.frontend.sample_rate", 16000);
    scalar("stt.frontend.n_fft", 400);
    scalar("stt.frontend.hop_length", 160);
    scalar("stt.frontend.win_length", 400);
    scalar("stt.frontend.num_mels", 60);
    scalar("stt.ecapa_tdnn.res2net_scale", 8);
    scalar("stt.ecapa_tdnn.se_channels", 128);
    scalar("stt.ecapa_tdnn.attention_channels", 128);
    scalar("stt.ecapa_tdnn.embedding_dim", 256);
    scalar("stt.ecapa_tdnn.classifier_hidden", 512);
    const auto size = std::filesystem::file_size(path);
    const auto start = gguf_get_data_offset(header.get());
    for (int64_t i = 0; i < gguf_get_n_tensors(header.get()); ++i) {
        const auto offset = gguf_get_tensor_offset(header.get(), i);
        if (start > size || offset > size - start || gguf_get_tensor_size(header.get(), i) > size - start - offset)
            throw std::runtime_error("truncated Speech GGUF tensor");
    }
    if (metadata.require_int_array("stt.ecapa_tdnn.channels") != std::vector<int64_t>{1024,1024,1024,1024,3072} ||
        metadata.require_int_array("stt.ecapa_tdnn.kernel_sizes") != std::vector<int64_t>{5,3,3,3,1} ||
        metadata.require_int_array("stt.ecapa_tdnn.dilations") != std::vector<int64_t>{1,2,3,4,1} ||
        metadata.require_f32("stt.ecapa_tdnn.asp_eps") != 1e-12f ||
        metadata.require_f32("stt.ecapa_tdnn.classifier_leaky_slope") != 0.01f)
        throw std::runtime_error("unsupported VoxLingua107 ECAPA parameters");
    if (metadata.require_string_array("stt.langid.labels.codes") != speech_codes ||
        metadata.require_string_array("stt.langid.labels.aliases") != speech_aliases)
        throw std::runtime_error("invalid VoxLingua107 Speech labels");
    if (metadata.has("stt.langid.labels.names")) {
        const auto names = metadata.require_string_array("stt.langid.labels.names");
        if (names.size() != speech_codes.size() ||
            std::any_of(names.begin(), names.end(), [](const auto & name) { return name.empty(); }))
            throw std::runtime_error("invalid VoxLingua107 Speech label names");
    }
}

void validate_speech_tensors(const assets::TensorSource & source) {
    size_t count = 0;
    auto require = [&](const std::string & name, std::vector<int64_t> shape, ggml_type type = GGML_TYPE_F32) {
        const auto tensor = source.require_metadata(name);
        if (tensor.shape != shape || assets::ggml_type_for_tensor_dtype(tensor.dtype) != type)
            throw std::runtime_error("invalid VoxLingua107 tensor: " + name);
        ++count;
    };
    auto norm = [&](const std::string & key, int64_t out) {
        require(key + ".bn.scale", {out});
        require(key + ".bn.shift", {out});
    };
    auto matrix = [&](const std::string & key, int64_t out, int64_t in) {
        require(key + ".weight", {out, in}, GGML_TYPE_Q8_0);
        require(key + ".bias", {out});
    };
    require("frontend.mel_filterbank", {60, 201});
    require("blk.0.conv.weight", {5, 1024, 60});
    require("blk.0.conv.bias", {1024});
    norm("blk.0", 1024);
    for (int i = 1; i <= 3; ++i) {
        const auto base = "blk." + std::to_string(i) + ".";
        for (const auto key : {"tdnn1", "tdnn2"}) {
            matrix(base + key, 1024, 1024);
            norm(base + key, 1024);
        }
        for (int j = 0; j < 7; ++j) {
            const auto key = base + "res2." + std::to_string(j);
            require(key + ".conv.weight", {3, 128, 128});
            require(key + ".conv.bias", {128});
            norm(key, 128);
        }
        matrix(base + "se.c1", 128, 1024);
        matrix(base + "se.c2", 1024, 128);
        require("mfa.w" + std::to_string(i) + ".weight", {3072, 1024}, GGML_TYPE_Q8_0);
    }
    require("mfa.bias", {3072});
    norm("mfa", 3072);
    for (const auto key : {"asp.tdnn.x.weight", "asp.tdnn.mean.weight", "asp.tdnn.std.weight"})
        require(key, {128, 3072}, GGML_TYPE_Q8_0);
    require("asp.tdnn.bias", {128});
    norm("asp.tdnn", 128);
    matrix("asp.attn", 3072, 128);
    matrix("fc", 256, 6144);
    matrix("cls.l1", 512, 256);
    matrix("cls.out", 107, 512);
    if (source.tensors().size() != count) throw std::runtime_error("unexpected VoxLingua107 tensor count");
}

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
    std::optional<std::vector<float>> filterbank;
    ecapa_tdnn::EcapaRuntime encoder;
    Dense hidden, output;

    Session(const assets::TensorSource & source, const SessionOptions & options,
            const std::vector<std::string> & codes, ecapa_tdnn::EcapaConfig cfg, bool speech)
        : execution(options.backend), labels(codes), config(cfg),
          encoder(source, execution, config, {family_name, speech ? "" : "embedding_model.",
                  speech ? CheckpointLayout::SpeechBrain : CheckpointLayout::Blocks}),
          hidden(source, speech ? "cls.l1" : "classifier.hidden", config.embedding_dim, 512),
          output(source, speech ? "cls.out" : "classifier.output", 512, 107) {
        if (speech) filterbank = source.require_f32("frontend.mel_filterbank", {60, 201});
    }

    std::string family() const override { return family_name; }
    VoiceTaskKind task_kind() const override { return VoiceTaskKind::AudioClassification; }
    RunMode run_mode() const override { return RunMode::Offline; }
    void prepare(const SessionPreparationRequest &) override {}

    TaskResult run(const TaskRequest & request) override {
        auto mel = extract_features(request, static_cast<int>(config.feature_dim), filterbank ? &*filterbank : nullptr);
        check_cancel(request);
        auto embedding = encoder.embed_features(mel, mel.size() / config.feature_dim);
        check_cancel(request);
        auto leaky_relu = [](std::vector<float> & values) {
            for (float & x : values) if (x < 0) x *= 0.01f;
        };
        // SpeechBrain folds the two classifier norms into the following linears, not across LeakyReLU.
        if (filterbank) leaky_relu(embedding);
        auto activation = hidden(embedding);
        leaky_relu(activation);
        const auto allowed = request.option_arrays.find("allowed");
        std::vector<std::string> selected;
        if (allowed != request.option_arrays.end()) selected = allowed->second;
        if (filterbank) {
            for (auto & code : selected) {
                for (const auto & alias : speech_aliases) {
                    const auto split = alias.find('=');
                    if (code == alias.substr(0, split)) code = alias.substr(split + 1);
                }
            }
        }
        TaskResult result;
        result.custom_schema_output = CustomSchemaOutput{family_name, rank(labels, output(activation), selected)};
        check_cancel(request);
        return result;
    }
};

struct Model final : ILoadedVoiceModel {
    ModelMetadata info{family_name, "ecapa", "SpeechBrain VoxLingua107"};
    CapabilitySet caps = supported;
    std::filesystem::path path;
    std::shared_ptr<const assets::TensorSource> speech_source;
    ecapa_tdnn::EcapaConfig config;

    explicit Model(const std::filesystem::path & file) : path(file) {
        assets::GgufMetadata metadata(file);
        const auto architecture = metadata.require_string("general.architecture");
        if (architecture == "ecapa_tdnn") {
            validate_speech_metadata(metadata, path);
            caps.languages = speech_codes;
            config.feature_dim = 60;
            speech_source = assets::open_tensor_source(path, assets::TensorSourceOptions{true});
            validate_speech_tensors(*speech_source);
        } else if (architecture == family_name) {
            caps.languages = metadata.require_string_array("voxlingua107.labels");
            config.feature_dim = metadata.require_int("voxlingua107.n_mels", 1, 201);
        } else {
            throw std::runtime_error("expected VoxLingua107 GGUF");
        }
        validate_labels(caps.languages);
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
        auto source = speech_source ? speech_source : assets::open_tensor_source(path);
        return std::make_unique<Session>(*source, options, caps.languages, config, speech_source != nullptr);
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
