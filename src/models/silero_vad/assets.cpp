#include "engine/models/silero_vad/assets.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/io/filesystem.h"

#include <ggml-cpp.h>
#include <gguf.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::models::silero_vad {
namespace {

std::filesystem::path default_weight_candidate(const std::filesystem::path & model_root) {
    return model_root / "silero_vad_16k.safetensors";
}

SileroWeights load_speech_v62(const std::filesystem::path & path) {
    const assets::GgufMetadata metadata(path);
    if (metadata.require_string("general.architecture") != "silero_vad" ||
        metadata.require_string("stt.variant") != "silero-vad-v6.2" ||
        metadata.require_string("stt.silero_vad.source_sha256") !=
            "e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720" ||
        metadata.require_int("stt.frontend.sample_rate") != 16000 ||
        metadata.require_int("stt.frontend.n_fft") != 256 ||
        metadata.require_int("stt.frontend.hop_length") != 128 ||
        metadata.require_int("stt.vad.frame_samples") != 512 ||
        metadata.require_int("stt.silero_vad.context_samples") != 64 ||
        metadata.require_int("stt.silero_vad.reflect_pad") != 64 ||
        metadata.require_int_array("stt.silero_vad.encoder_channels") != std::vector<int64_t>{129, 128, 64, 64, 128} ||
        metadata.require_int_array("stt.silero_vad.encoder_strides") != std::vector<int64_t>{1, 2, 2, 1} ||
        metadata.require_int("stt.silero_vad.lstm_hidden") != 128 ||
        !metadata.require_bool("stt.capability.streaming") ||
        metadata.require_bool("stt.capability.translate") ||
        metadata.require_bool("stt.capability.lang_detect") ||
        metadata.require_bool("stt.capability.speaker_diarization") ||
        metadata.has("audiocpp.tensor_names") || metadata.has("audiocpp.tensor_ranks") ||
        metadata.has("audiocpp.tensor_shapes") || metadata.tensor_count() != 15) {
        throw std::runtime_error("invalid Speech Silero VAD v6.2 metadata: " + path.string());
    }

    // TensorSource exposes logical shapes but not the physical byte ranges.
    gguf_context_ptr header(gguf_init_from_file(path.string().c_str(), gguf_init_params{true, nullptr}));
    const auto size = std::filesystem::file_size(path);
    if (!header || gguf_get_data_offset(header.get()) > size) {
        throw std::runtime_error("invalid Speech Silero VAD data offset");
    }
    const auto available = size - gguf_get_data_offset(header.get());
    auto source = assets::open_tensor_source(path, assets::TensorSourceOptions{true});
    std::unordered_map<std::string, std::string> routes;
    auto bind = [&](const char * logical, const char * physical, std::vector<int64_t> shape) {
        const auto tensor = source->require_metadata(physical);
        const auto index = gguf_find_tensor(header.get(), physical);
        if (index < 0 || tensor.shape != shape || assets::ggml_type_for_tensor_dtype(tensor.dtype) != GGML_TYPE_F32) {
            throw std::runtime_error(std::string("invalid Speech Silero VAD tensor: ") + physical);
        }
        size_t bytes = sizeof(float);
        for (auto dimension : shape) bytes *= dimension;
        const auto offset = gguf_get_tensor_offset(header.get(), index);
        if (gguf_get_tensor_size(header.get(), index) != bytes || offset > available || bytes > available - offset) {
            throw std::runtime_error(std::string("invalid Speech Silero VAD tensor size: ") + physical);
        }
        routes.emplace(logical, physical);
    };
    bind("stft_conv.weight", "frontend.stft_basis", {258, 256});
    bind("conv1.weight", "enc.0.conv.weight", {128, 129, 3});
    bind("conv1.bias", "enc.0.conv.bias", {128});
    bind("conv2.weight", "enc.1.conv.weight", {64, 128, 3});
    bind("conv2.bias", "enc.1.conv.bias", {64});
    bind("conv3.weight", "enc.2.conv.weight", {64, 64, 3});
    bind("conv3.bias", "enc.2.conv.bias", {64});
    bind("conv4.weight", "enc.3.conv.weight", {128, 64, 3});
    bind("conv4.bias", "enc.3.conv.bias", {128});
    bind("lstm_cell.weight_ih", "lstm.weight_ih", {512, 128});
    bind("lstm_cell.weight_hh", "lstm.weight_hh", {512, 128});
    bind("lstm_cell.bias_ih", "lstm.bias_ih", {512});
    bind("lstm_cell.bias_hh", "lstm.bias_hh", {512});
    bind("final_conv.weight", "head.weight", {128});
    bind("final_conv.bias", "head.bias", {1});
    return {assets::make_renamed_tensor_source(std::move(source), std::move(routes)), true};
}

SileroWeights load_silero_weights(const std::filesystem::path & checkpoint_path) {
    assets::ResourceBundle resources(checkpoint_path.parent_path());
    resources.add_file("weights", checkpoint_path);
    SileroWeights weights;
    weights.source = resources.open_tensor_source("weights");
    if (weights.source->has_tensor("frontend.stft_basis")) {
        return load_speech_v62(checkpoint_path);
    }
    if (!weights.source->has_tensor("stft_conv.weight")) {
        throw std::runtime_error("the file has no Silero VAD tensors: " + checkpoint_path.string());
    }
    return weights;
}

std::string checkpoint_cache_key(const std::filesystem::path & checkpoint_path) {
    std::error_code ec;
    const auto canonical = std::filesystem::weakly_canonical(checkpoint_path, ec);
    return ec ? checkpoint_path.lexically_normal().string() : canonical.string();
}

}  // namespace

SileroAssetPaths resolve_silero_assets(const std::filesystem::path & model_path) {
    if (engine::io::is_existing_file(model_path)) {
        const auto checkpoint_path = std::filesystem::weakly_canonical(model_path);
        SileroAssetPaths paths;
        paths.model_root = checkpoint_path.parent_path();
        paths.checkpoint_path = checkpoint_path;
        return paths;
    }
    if (!engine::io::is_existing_directory(model_path)) {
        throw std::runtime_error("Silero VAD model path does not exist: " + model_path.string());
    }
    const auto checkpoint_path = default_weight_candidate(model_path);
    if (!engine::io::is_existing_file(checkpoint_path)) {
        throw std::runtime_error("Silero VAD weights not found: " + checkpoint_path.string());
    }
    SileroAssetPaths paths;
    paths.model_root = std::filesystem::weakly_canonical(model_path);
    paths.checkpoint_path = std::filesystem::weakly_canonical(checkpoint_path);
    return paths;
}

std::shared_ptr<const SileroWeights> load_silero_weights_cached(const std::filesystem::path & checkpoint_path) {
    static std::mutex cache_mutex;
    static std::unordered_map<std::string, std::weak_ptr<const SileroWeights>> cache;
    const auto key = checkpoint_cache_key(checkpoint_path);
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (const auto it = cache.find(key); it != cache.end()) {
            if (auto existing = it->second.lock()) {
                return existing;
            }
        }
    }
    auto loaded = std::make_shared<const SileroWeights>(load_silero_weights(checkpoint_path));
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        cache[key] = loaded;
    }
    return loaded;
}

}  // namespace engine::models::silero_vad
