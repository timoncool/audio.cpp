#pragma once

#include "engine/framework/io/json.h"
#include "engine/framework/io/safetensors.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::community_models::amphionlive {

struct ModelEntry {
    std::string id;
    std::filesystem::path path;
    static constexpr const char * family = "amphionlive_9b_fp8";
    static constexpr const char * task = "s2s";
    static constexpr const char * mode = "streaming";
};

// Only id/path and the fixed family/task/mode cross the catalog boundary.
// load_options, session_options and default_request_options must be empty or absent.
ModelEntry parse_model_entry(const io::json::Value & entry, const ModelEntry & installed);

struct LocalProfile {
    static constexpr const char * backend = "Cuda";
    static constexpr const char * input_format = "s16le";
    static constexpr int input_channels = 1;
    static constexpr int input_rate = 16000;
    static constexpr int output_rate = 48000;
    static constexpr int talker_ode_steps = 10;
};

struct FilePin {
    std::string path;  // Relative to the descriptor, including the role root.
    uint64_t bytes;
    std::string sha256;
};

// Supplied independently by the package owner, never inferred from the descriptor.
struct TrustedPackage {
    std::vector<FilePin> files;
    std::string voice_ref;
};

struct Source {
    std::string root;
    std::string revision;
    std::map<std::string, FilePin> files;  // Keyed relative to this role.
};

struct Voice {
    FilePin reference;
};

struct Manifest {
    std::filesystem::path descriptor;
    Source thinker;
    Source perception;
    Source talker;
    FilePin frontend_contract;
    Voice voice;
};

struct Tensor {
    io::SafeTensorInfo info;  // Offsets are relative to the data section.
    std::filesystem::path source;
    uint64_t header_bytes;
    std::optional<float> scale;
};

using TensorTable = std::map<std::string, Tensor>;

struct Metadata {
    TensorTable thinker;
    TensorTable heads;
    TensorTable audio_proj;
    TensorTable perception;
    TensorTable talker;
    TensorTable speaker_encoder;
    TensorTable vocoder;
};

struct Bundle {
    Manifest manifest;
    Metadata tensors;
    static constexpr const char * frontend_version = "5.1";
    static constexpr int header_frames = 0;
    static constexpr int speech_delay_frames = 1;
    static constexpr bool talker_number_words = true;
    static constexpr bool fused_call_after_reply = true;
};

std::shared_ptr<const Bundle> load_bundle(const std::filesystem::path & descriptor, const TrustedPackage & trusted);

namespace detail {

Manifest read_manifest(const std::filesystem::path & descriptor, const TrustedPackage & trusted);
void validate_payload_pins(const Manifest & manifest);
Metadata read_metadata(const Manifest & manifest);
void validate_index(const io::json::Value & index, const TensorTable & tensors);
void validate_thinker(const TensorTable & tensors);

}  // namespace detail
}  // namespace engine::community_models::amphionlive
