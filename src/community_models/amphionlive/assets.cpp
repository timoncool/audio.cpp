#include "engine/community_models/amphionlive/assets.h"

#include "engine/framework/io/sha256.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace engine::community_models::amphionlive {
namespace {

namespace fs = std::filesystem;
namespace json = io::json;

constexpr char descriptor_name[] = "amphionlive.bundle.json";
constexpr char frontend_name[] = "frontend_contract_v5_1.json";
constexpr char frontend_digest[] = "2d66759e17302a24a1e2e49dd340a1fed9862adac5d4de259932c68c8ecd57ab";
constexpr char index_name[] = "model.safetensors.index.json";
constexpr uint64_t max_json_bytes = 4 * 1024 * 1024;
constexpr uint64_t max_header_bytes = 8 * 1024 * 1024;

const FilePin thinker_auxiliary[] = {
    {"audio_proj.safetensors", 83927552, "4dd458c82fccf40e8084d423c971dbfbc6846b2f9d82b99ef63964fff79812aa"},
    {"heads.safetensors", 382281344, "64607ebccbab242ee4bf5851f37a985a5fdb6fe70a5844d779cc90b6cb09d381"},
};
const FilePin thinker_shards[] = {
    {"model-00001-of-00010.safetensors", 2034237568, "52ba02d77aae842f842034cb4c90038425480bc01f6bf7f1511925ba8bc81668"},
    {"model-00002-of-00010.safetensors", 2034237592, "a47ca457ca6efc4c9675375fad64b162cad76f41b46c601920d94a45487509e6"},
    {"model-00003-of-00010.safetensors", 982866724, "b81313aae8e5de1addb65467f38e1658e9ac5a6560b1ae89184303580b4e1acb"},
    {"model-00004-of-00010.safetensors", 999651624, "e23b4810279e7b2266bde327cbc5211ecf66ca4dfa7a828b5c9310e41bad54c4"},
    {"model-00005-of-00010.safetensors", 999307012, "8fa878e060d7a2aabdd4ffe1f571aef78406c80634c93a976abadbf517192516"},
    {"model-00006-of-00010.safetensors", 982875156, "56110bd51c3efe318ae3116946c638918301de4016e04ee506c24ae3e9057a2e"},
    {"model-00007-of-00010.safetensors", 965751708, "d98d2467169c132a5716520070084052de3e424b058760eaf001a879b8fa45e7"},
    {"model-00008-of-00010.safetensors", 965768340, "9518ce67c11019cf0fc363f35b2644a4f7a9b3b644c4b5db54eb966ffec6d23d"},
    {"model-00009-of-00010.safetensors", 986733308, "805f7c8f99e845bf6a617ac20b02a0a0df901a421aed7aa08697f8ec820ceea9"},
    {"model-00010-of-00010.safetensors", 37757552, "d92166a541315d4dca6ea67fc7f638af7fb6b25bb8938486fdf8833e7f0f22d9"},
};
const FilePin perception_payloads[] = {
    {"model.safetensors", 2552062944, "9eebdd6590289cb3030f310858f3df93256600a800a3e8200c5993d5f967e174"},
};
const FilePin talker_payloads[] = {
    {"model.safetensors", 4396289228, "3bfd7e5396016c01cc4bf4d0b1687011a9bd101af2b97523d01e3499009f8efa"},
    {"speaker_encoder.safetensors", 29150484, "1cf3861c9dee79e4db34bd0b8a4155e68bed27a7c6274e168bb6ee4fed191c85"},
    {"vocoder.safetensors", 723585584, "c0e45c08f480df67ac4c354b465355fcc7e2f6c8765263b6dfeddd1f4671c93d"},
};

void check(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error("AmphionLive: " + message);
}

uint64_t integer(const json::Value & value) {
    // io::json stores numbers as doubles. Never round a byte count or offset.
    const double n = value.as_number();
    check(n >= 0 && n <= 9007199254740991.0 && n == std::floor(n), "invalid unsigned integer");
    return static_cast<uint64_t>(n);
}

std::string lowercase(std::string value) {
    for (char & c : value) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    }
    return value;
}

std::string digest(const std::string & value) {
    auto hex = lowercase(value);
    check(hex.size() == 64 && hex.find_first_not_of("0123456789abcdef") == std::string::npos, "invalid SHA-256");
    return hex;
}

void check_relative(const std::string & name) {
    check(!name.empty() && name.front() != '/' && name.back() != '/' &&
          name.find("//") == std::string::npos && name.find_first_of("\\:*?\"<>|") == std::string::npos &&
          std::none_of(name.begin(), name.end(), [](unsigned char c) { return c < 32; }), "invalid relative path");
    for (const auto & component : fs::u8path(name)) {
        const auto & part = component.native();
        check(!part.empty() && part.back() != '.' && part.back() != ' ', "invalid path component: " + name);
    }
}

bool inside(const std::string & path, const std::string & root) {
    return path.compare(0, root.size() + 1, root + "/") == 0;
}

fs::path member_path(const fs::path & base, const FilePin & pin) {
    check_relative(pin.path);
    const auto path = base / fs::u8path(pin.path);
    check(fs::canonical(path) == path && fs::is_regular_file(path) && fs::hard_link_count(path) == 1,
          "aliased or invalid file: " + pin.path);
    check(fs::file_size(path) == pin.bytes, "file size mismatch: " + pin.path);
    return path;
}

json::Value parse_object(const std::string & bytes) {
    check(bytes.find("\\u0000") == std::string::npos && bytes.find('\0') == std::string::npos, "NUL in JSON");
    auto object = json::parse(bytes);
    check(!object.as_object().empty(), "empty JSON object");
    return object;
}

std::string read_block(std::ifstream & input, uint64_t bytes, uint64_t limit) {
    check(bytes > 0 && bytes <= limit, "metadata size outside limit");
    std::string block(static_cast<size_t>(bytes), '\0');
    check(bool(input.read(block.data(), static_cast<std::streamsize>(bytes))), "short metadata read");
    return block;
}

const FilePin & required(const Source & source, const std::string & name) {
    const auto it = source.files.find(name);
    check(it != source.files.end(), "missing " + source.root + "/" + name);
    return it->second;
}

void check_pin(const FilePin & actual, const FilePin & expected) {
    check(actual.bytes == expected.bytes && actual.sha256 == digest(expected.sha256),
          "pin mismatch: " + actual.path);
}

}  // namespace

ModelEntry parse_model_entry(const json::Value & entry, const ModelEntry & installed) {
    for (const auto & [key, value] : entry.as_object()) {
        if (key == "id" || key == "family" || key == "task" || key == "mode" || key == "path") continue;
        check((key == "load_options" || key == "session_options" || key == "default_request_options") &&
              value.as_object().empty(), "unsupported ModelEntry field or options: " + key);
    }
    const auto path = json::require_string(entry, "path");
    check(!installed.id.empty() && json::require_string(entry, "id") == installed.id &&
          json::require_string(entry, "family") == ModelEntry::family &&
          json::require_string(entry, "task") == ModelEntry::task &&
          json::require_string(entry, "mode") == ModelEntry::mode &&
          path.find("://") == std::string::npos && fs::u8path(path) == installed.path &&
          installed.path.filename() == descriptor_name, "ModelEntry does not match local installation");
    return installed;
}

Manifest detail::read_manifest(const fs::path & descriptor, const TrustedPackage & trusted) {
    check(!trusted.files.empty() && !trusted.voice_ref.empty(), "missing owner binding");
    check(descriptor.filename() == descriptor_name && fs::is_regular_file(descriptor) &&
          !fs::is_symlink(descriptor), "invalid descriptor");
    Manifest manifest{};
    manifest.descriptor = fs::canonical(descriptor);
    std::ifstream input(manifest.descriptor, std::ios::binary);
    const auto doc = parse_object(read_block(input, fs::file_size(manifest.descriptor), max_json_bytes));
    check(doc.as_object().size() == 9 && integer(doc.require("schema_version")) == 1 &&
          json::require_string(doc, "family") == ModelEntry::family, "wrong descriptor schema or family");
    const auto & revisions = doc.require("revisions");
    check(revisions.as_object().size() == 3, "wrong revision set");
    auto role = [&](const std::string & key, const std::string & revision) {
        auto root = json::require_string(doc, key + "_root");
        check_relative(root);
        check(json::require_string(revisions, key) == revision, "wrong revision: " + key);
        return Source{root, revision, {}};
    };
    manifest.thinker = role("thinker", "9f3dcbe79c1cc92c7c68e1ccd0268589b9a24a05");
    manifest.perception = role("perception", "ea30d66debe3740a08b573244286791d423d6b3e");
    manifest.talker = role("talker", "b7f7b77eeeef144090e1f2af59a219a538d3e6e2");
    const std::array<Source *, 3> roles{&manifest.thinker, &manifest.perception, &manifest.talker};
    for (const auto * a : roles) {
        for (const auto * b : roles) {
            if (a == b) continue;
            const auto root = lowercase(a->root);
            check(root != lowercase(b->root) && !inside(root, lowercase(b->root)), "overlapping roots");
        }
    }
    check(json::require_string(doc, "voice_ref") == trusted.voice_ref, "unconfirmed voice");
    check(json::require_string(doc, "frontend_contract") == manifest.thinker.root + "/" + frontend_name,
          "wrong frontend contract");

    std::map<std::string, const FilePin *> allowed;
    for (const auto & pin : trusted.files) {
        check(allowed.emplace(pin.path, &pin).second, "duplicate owner pin: " + pin.path);
    }
    std::set<std::string> seen;
    for (const auto & item : doc.require("files").as_array()) {
        FilePin pin{json::require_string(item, "path"), integer(item.require("bytes")),
                    digest(json::require_string(item, "sha256"))};
        check(item.as_object().size() == 3 && pin.bytes > 0, "invalid file record");
        check_relative(pin.path);
        check(seen.insert(lowercase(pin.path)).second, "duplicate file: " + pin.path);
        const auto owner = allowed.find(pin.path);
        check(owner != allowed.end(), "untrusted file: " + pin.path);
        check_pin(pin, *owner->second);
        const auto ext = fs::u8path(pin.path).extension().string();
        if (pin.path == trusted.voice_ref) {
            check(ext == ".wav" || ext == ".flac", "invalid voice reference");
            manifest.voice.reference = pin;
            continue;
        }
        check(ext == ".safetensors" || ext == ".json" || ext == ".jinja" || ext == ".txt" || ext == ".model",
              "unsupported file: " + pin.path);
        auto it = std::find_if(roles.begin(), roles.end(), [&](const Source * source) {
            return inside(pin.path, source->root);
        });
        check(it != roles.end(), "file outside role roots: " + pin.path);
        auto & source = **it;
        source.files.emplace(pin.path.substr(source.root.size() + 1), pin);
    }
    check(!manifest.voice.reference.path.empty(), "missing voice");
    check(seen.size() == allowed.size(), "incomplete owner inventory");
    manifest.frontend_contract = required(manifest.thinker, frontend_name);
    for (const auto & pin : thinker_shards) required(manifest.thinker, pin.path);
    for (const auto & pin : thinker_auxiliary) required(manifest.thinker, pin.path);
    for (const auto & pin : perception_payloads) required(manifest.perception, pin.path);
    for (const auto & pin : talker_payloads) required(manifest.talker, pin.path);
    for (const auto * source : roles) {
        const auto count = std::count_if(source->files.begin(), source->files.end(), [](const auto & item) {
            return fs::u8path(item.first).extension() == ".safetensors";
        });
        check(count == (source == &manifest.thinker ? 12 : source == &manifest.perception ? 1 : 3),
              "unexpected weights: " + source->root);
    }
    for (const auto * name : {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                              "chat_template.jinja", "duplex_config.json", "model.safetensors.index.json"}) {
        required(manifest.thinker, name);
    }
    required(manifest.perception, "config.json");
    required(manifest.perception, "processor_config.json");
    required(manifest.talker, "export.json");
    required(manifest.talker, "latent_stats.json");
    required(manifest.talker, "config.json");
    check(std::any_of(manifest.talker.files.begin(), manifest.talker.files.end(), [](const auto & file) {
        const auto name = fs::u8path(file.first).filename();
        return name == "tokenizer.json" || name == "tokenizer.model" || name == "vocab.json" || name == "vocab.txt";
    }), "missing Talker tokenizer or vocabulary");
    return manifest;
}

void detail::validate_payload_pins(const Manifest & manifest) {
    for (const auto & pin : thinker_auxiliary) check_pin(required(manifest.thinker, pin.path), pin);
    for (const auto & pin : thinker_shards) check_pin(required(manifest.thinker, pin.path), pin);
    for (const auto & pin : perception_payloads) check_pin(required(manifest.perception, pin.path), pin);
    for (const auto & pin : talker_payloads) check_pin(required(manifest.talker, pin.path), pin);
}

namespace {

// Parse and hash the same open stream. Reopening by name for a second index
// pass would allow a different, unchecked header length to reach the allocator.
class MemberReader {
public:
    MemberReader(const fs::path & base, const FilePin & pin)
        : path(member_path(base, pin)), pin_(pin), input_(path, std::ios::binary) {
        check(input_.good(), "cannot open " + pin.path);
    }

    std::string block(uint64_t count, uint64_t limit) {
        auto bytes = read_block(input_, count, limit);
        hash_.update(bytes);
        return bytes;
    }

    void consume(uint64_t bytes) {
        std::array<char, 65536> buffer;
        while (bytes > 0) {
            const auto count = static_cast<size_t>(std::min<uint64_t>(buffer.size(), bytes));
            check(bool(input_.read(buffer.data(), static_cast<std::streamsize>(count))), "short read: " + pin_.path);
            hash_.update(std::string_view(buffer.data(), count));
            bytes -= count;
        }
    }

    void finish() {
        check(input_.peek() == std::char_traits<char>::eof() && !input_.bad() && hash_.hex() == pin_.sha256,
              "SHA-256 mismatch: " + pin_.path);
    }

    const fs::path path;

private:
    const FilePin & pin_;
    std::ifstream input_;
    io::Sha256 hash_;
};

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

uint64_t element_bytes(const std::string & dtype) {
    if (dtype == "F8_E4M3" || dtype == "I8" || dtype == "U8" || dtype == "BOOL") return 1;
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16") return 2;
    if (dtype == "F32" || dtype == "I32") return 4;
    if (dtype == "F64" || dtype == "I64") return 8;
    throw std::runtime_error("AmphionLive: unsupported dtype " + dtype);
}

void read_shard(const fs::path & base, const FilePin & file, TensorTable & table) {
    MemberReader reader(base, file);
    check(file.bytes >= 8, "truncated header length");
    const auto prefix = reader.block(8, 8);
    uint64_t length = 0;
    for (size_t i = 0; i < 8; ++i) length |= uint64_t(static_cast<unsigned char>(prefix[i])) << (8 * i);
    check(length <= file.bytes - 8 && length <= max_header_bytes, "invalid header length: " + file.path);
    const auto header = parse_object(reader.block(length, max_header_bytes));
    const uint64_t header_bytes = 8 + length;
    const uint64_t data_bytes = file.bytes - header_bytes;
    std::vector<Tensor *> ordered;
    for (const auto & [name, entry] : header.as_object()) {
        if (name == "__metadata__") {
            if (!entry.is_null()) {
                for (const auto & pair : entry.as_object()) pair.second.as_string();
            }
            continue;
        }
        check(!name.empty() && entry.as_object().size() == 3, "invalid tensor fields: " + name);
        io::SafeTensorInfo info;
        info.name = name;
        info.dtype = json::require_string(entry, "dtype");
        uint64_t bytes = element_bytes(info.dtype);
        for (const auto & dim : entry.require("shape").as_array()) {
            const auto n = integer(dim);
            check(n > 0 && n <= data_bytes / bytes, "tensor shape exceeds payload: " + name);
            bytes *= n;
            info.shape.push_back(static_cast<int64_t>(n));
        }
        const auto & offsets = entry.require("data_offsets").as_array();
        check(offsets.size() == 2, "bad offsets: " + name);
        const auto begin = integer(offsets[0]);
        const auto end = integer(offsets[1]);
        check(begin <= end && end <= data_bytes && end - begin == bytes &&
              end <= std::numeric_limits<size_t>::max(), "invalid tensor range: " + name);
        info.data_begin = static_cast<size_t>(begin);
        info.data_end = static_cast<size_t>(end);
        auto result = table.emplace(name, Tensor{std::move(info), reader.path, header_bytes, std::nullopt});
        check(result.second, "duplicate tensor: " + name);
        ordered.push_back(&result.first->second);
    }
    check(!ordered.empty(), "empty shard: " + file.path);
    std::sort(ordered.begin(), ordered.end(), [](const Tensor * a, const Tensor * b) {
        return a->info.data_begin < b->info.data_begin;
    });
    uint64_t cursor = 0;
    for (auto * tensor : ordered) {
        const auto & info = tensor->info;
        check(info.data_begin == cursor, "overlap or gap: " + info.name);
        cursor = info.data_end;
    }
    check(cursor == data_bytes, "unindexed shard bytes: " + file.path);
    for (auto * tensor : ordered) {
        const auto & info = tensor->info;
        if (ends_with(info.name, ".weight_scale")) {
            check(info.dtype == "F32" && info.shape.empty(), "expected scalar F32: " + info.name);
            const auto bytes = reader.block(4, 4);
            float scale;
            std::memcpy(&scale, bytes.data(), sizeof(scale));
            check(std::isfinite(scale) && scale > 0, "invalid scale: " + info.name);
            tensor->scale = scale;
        } else {
            reader.consume(info.data_end - info.data_begin);
        }
    }
    reader.finish();
}

void pair_scales(TensorTable & table) {
    for (auto & [name, tensor] : table) {
        if (tensor.info.dtype == "F8_E4M3") {
            const auto it = table.find(name + "_scale");
            check(ends_with(name, ".weight") && tensor.info.shape.size() == 2 && it != table.end() &&
                  it->second.scale.has_value(), "missing FP8 matrix scale: " + name);
            tensor.scale = it->second.scale;
        } else if (ends_with(name, ".weight_scale")) {
            const auto it = table.find(name.substr(0, name.size() - 6));
            check(it != table.end() && it->second.info.dtype == "F8_E4M3", "orphan scale: " + name);
        }
    }
}

void validate_config(const json::Value & config) {
    const auto & text = config.require("text_config");
    const auto & quant = config.require("quantization_config");
    check(integer(text.require("vocab_size")) == 248320 && integer(text.require("hidden_size")) == 4096 &&
          integer(text.require("num_hidden_layers")) == 32 && integer(text.require("full_attention_interval")) == 4 &&
          json::require_string(quant, "activation_scheme") == "dynamic" &&
          json::require_string(quant, "quant_method") == "fp8", "wrong Thinker profile");
    const auto * outer = config.find("tie_word_embeddings");
    const auto * inner = text.find("tie_word_embeddings");
    check((outer || inner) && (!outer || !outer->as_bool()) && (!inner || !inner->as_bool()), "tied lm_head");
    if (const auto * layers = text.find("layer_types")) {
        check(layers->as_array().size() == 32, "wrong layer count");
        for (size_t i = 0; i < 32; ++i) {
            const auto type = i % 4 == 3 ? "full_attention" : "linear_attention";
            check(layers->as_array()[i].as_string() == type, "wrong attention order");
        }
    }
}

void validate_duplex(const json::Value & duplex, const json::Value & frontend) {
    // The author's canonical digest is a protocol pin, not the file's raw SHA-256.
    check(duplex.as_object().size() == 6 && json::require_string(duplex, "frontend_contract") == frontend_name &&
          json::require_string(duplex, "frontend_contract_sha256") == frontend_digest &&
          integer(duplex.require("header_frames")) == Bundle::header_frames &&
          integer(duplex.require("speech_delay_frames")) == Bundle::speech_delay_frames &&
          json::require_bool(duplex, "talker_number_words") == Bundle::talker_number_words &&
          json::require_bool(duplex, "fused_call_after_reply") == Bundle::fused_call_after_reply, "wrong duplex v5.1");
    if (const auto * version = frontend.find("version")) {
        check(version->as_string() == Bundle::frontend_version || version->as_string() == "v5.1",
              "wrong frontend version");
    }
}

void validate_export(const Source & talker, const json::Value & doc) {
    check(digest(json::require_string(doc, "weights_sha256")) == required(talker, "model.safetensors").sha256,
          "Talker weights_sha256 mismatch");
    const auto & artifacts = doc.require("artifact_sha256").as_object();
    for (const auto & [name, hash] : artifacts) {
        check_relative(name);
        if (name == "latent_stats.pt" && !talker.files.count(name)) continue;
        check(digest(hash.as_string()) == required(talker, name).sha256, "Talker artifact mismatch: " + name);
    }
    for (const auto * name : {"speaker_encoder.safetensors", "vocoder.safetensors"}) {
        check(artifacts.count(name) != 0, std::string("missing Talker artifact: ") + name);
    }
}

using Documents = std::map<std::string, json::Value>;

Documents read_sidecars(const fs::path & base, const Source & source) {
    Documents docs;
    for (const auto & [name, file] : source.files) {
        if (ends_with(name, ".safetensors")) continue;
        MemberReader reader(base, file);
        if (ends_with(name, ".json") && !ends_with(name, "tokenizer.json") && !ends_with(name, "vocab.json")) {
            const auto bytes = reader.block(file.bytes, max_json_bytes);
            reader.finish();
            docs.emplace(name, parse_object(bytes));
        } else {
            reader.consume(file.bytes);
            reader.finish();
        }
    }
    return docs;
}

}  // namespace

void detail::validate_index(const json::Value & index, const TensorTable & tensors) {
    const auto & weights = index.require("weight_map").as_object();
    auto remaining = integer(index.require("metadata").require("total_size"));
    check(weights.size() == tensors.size(), "weight_map size mismatch");
    std::set<std::string> shards;
    for (const auto & [name, tensor] : tensors) {
        const auto it = weights.find(name);
        const auto shard = tensor.source.filename().string();
        check(it != weights.end() && it->second.as_string() == shard, "weight_map shard mismatch: " + name);
        shards.insert(shard);
        const auto & info = tensor.info;
        check(info.data_end >= info.data_begin && info.data_end - info.data_begin <= remaining,
              "weight_map total_size exceeded");
        remaining -= info.data_end - info.data_begin;
    }
    check(!remaining && shards.size() == 10, "weight_map total_size or shard count mismatch");
    for (const auto & pin : thinker_shards) check(shards.count(pin.path) == 1, "missing shard: " + pin.path);
}

Metadata detail::read_metadata(const Manifest & manifest) {
    const auto base = manifest.descriptor.parent_path();
    const auto & thinker = manifest.thinker;
    const auto & perception = manifest.perception;
    const auto & talker = manifest.talker;
    const auto & voice = manifest.voice.reference;
    MemberReader reference(base, voice);
    reference.consume(voice.bytes);
    reference.finish();
    const auto docs = read_sidecars(base, thinker);
    validate_config(docs.at("config.json"));
    validate_duplex(docs.at("duplex_config.json"), docs.at(frontend_name));
    const auto nemotron = read_sidecars(base, perception);
    if (const auto * rate = nemotron.at("processor_config.json").find("sampling_rate")) {
        check(integer(*rate) == LocalProfile::input_rate, "wrong perception sample rate");
    }
    validate_export(talker, read_sidecars(base, talker).at("export.json"));

    Metadata result;
    for (const auto & pin : thinker_shards) read_shard(base, required(thinker, pin.path), result.thinker);
    validate_index(docs.at(index_name), result.thinker);
    pair_scales(result.thinker);
    read_shard(base, required(thinker, "heads.safetensors"), result.heads);
    read_shard(base, required(thinker, "audio_proj.safetensors"), result.audio_proj);
    read_shard(base, required(perception, "model.safetensors"), result.perception);
    read_shard(base, required(talker, "model.safetensors"), result.talker);
    read_shard(base, required(talker, "speaker_encoder.safetensors"), result.speaker_encoder);
    read_shard(base, required(talker, "vocoder.safetensors"), result.vocoder);
    return result;
}

void detail::validate_thinker(const TensorTable & tensors) {
    check(tensors.size() == 675, "wrong Thinker tensor count");
    using Shape = std::vector<int64_t>;
    uint64_t total = 0;
    const auto expect = [&](const std::string & name, const Shape & shape, const std::string & dtype = "BF16")
        -> const Tensor & {
        const auto it = tensors.find(name);
        check(it != tensors.end(), "missing Thinker tensor: " + name);
        const auto & info = it->second.info;
        check(info.name == name && info.dtype == dtype && info.shape == shape, "wrong Thinker tensor: " + name);
        uint64_t bytes = element_bytes(dtype);
        for (const auto dim : shape) bytes *= dim;
        check(info.data_end >= info.data_begin && info.data_end - info.data_begin == bytes,
              "wrong Thinker span: " + name);
        total += bytes;
        return it->second;
    };
    expect("lm_head.weight", {248320, 4096});
    expect("model.language_model.embed_tokens.weight", {248320, 4096});
    expect("model.language_model.norm.weight", {4096});
    for (int layer = 0; layer < 32; ++layer) {
        const auto prefix = "model.language_model.layers." + std::to_string(layer) + ".";
        const auto matrix = [&](const std::string & projection, int64_t rows, int64_t columns) {
            const auto name = prefix + projection + ".weight";
            const auto & weight = expect(name, {rows, columns}, "F8_E4M3");
            const auto & scale = expect(name + "_scale", {}, "F32");
            check(scale.scale && std::isfinite(*scale.scale) && *scale.scale > 0 && weight.scale == scale.scale,
                  "invalid Thinker scale: " + name);
        };
        expect(prefix + "input_layernorm.weight", {4096});
        expect(prefix + "post_attention_layernorm.weight", {4096});
        matrix("mlp.down_proj", 4096, 12288);
        matrix("mlp.gate_proj", 12288, 4096);
        matrix("mlp.up_proj", 12288, 4096);
        if (layer % 4 == 3) {
            matrix("self_attn.q_proj", 8192, 4096);
            matrix("self_attn.k_proj", 1024, 4096);
            matrix("self_attn.v_proj", 1024, 4096);
            matrix("self_attn.o_proj", 4096, 4096);
            expect(prefix + "self_attn.k_norm.weight", {256});
            expect(prefix + "self_attn.q_norm.weight", {256});
        } else {
            matrix("linear_attn.in_proj_a", 32, 4096);
            matrix("linear_attn.in_proj_b", 32, 4096);
            matrix("linear_attn.in_proj_qkv", 8192, 4096);
            matrix("linear_attn.in_proj_z", 4096, 4096);
            matrix("linear_attn.out_proj", 4096, 4096);
            expect(prefix + "linear_attn.A_log", {32});
            expect(prefix + "linear_attn.dt_bias", {32});
            expect(prefix + "linear_attn.norm.weight", {128});
            expect(prefix + "linear_attn.conv1d.weight", {8192, 1, 4});
        }
    }
    check(total == 10989103072ULL, "wrong 9B total_size");
}

std::shared_ptr<const Bundle> load_bundle(const fs::path & descriptor, const TrustedPackage & trusted) {
    auto manifest = detail::read_manifest(descriptor, trusted);
    detail::validate_payload_pins(manifest);
    auto tensors = detail::read_metadata(manifest);
    detail::validate_thinker(tensors.thinker);
    return std::make_shared<const Bundle>(Bundle{std::move(manifest), std::move(tensors)});
}

}  // namespace engine::community_models::amphionlive
