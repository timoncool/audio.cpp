#include "engine/community_models/amphionlive/assets.h"
#include "engine/framework/io/sha256.h"

#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

namespace amph = engine::community_models::amphionlive;
namespace io = engine::io;
namespace fs = std::filesystem;

void require(bool ok, const std::string & scenario) {
    if (!ok) throw std::runtime_error(scenario);
}

template<class Operation>
void rejects(const std::string & expected, Operation operation) {
    try {
        operation();
    } catch (const std::runtime_error & error) {
        require(std::string(error.what()).find(expected) != std::string::npos,
                "expected '" + expected + "', got: " + error.what());
        return;
    }
    throw std::runtime_error("accepted invalid case: " + expected);
}

std::string replace_once(std::string value, const std::string & from, const std::string & to) {
    const auto pos = value.find(from);
    require(pos != std::string::npos, "bad test mutation: " + from);
    value.replace(pos, from.size(), to);
    return value;
}

std::string sha(const std::string & bytes) {
    io::Sha256 hash;
    hash.update(bytes);
    return hash.hex();
}

void write(const fs::path & path, const std::string & data) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    require(out.good(), "fixture write failed: " + path.string());
}

std::string shard(const std::vector<io::SafeTensorWriteEntry> & entries) {
    const auto bytes = io::encode_safetensors(entries);
    return {reinterpret_cast<const char *>(bytes.data()), bytes.size()};
}

std::string scale_shard(float value) {
    std::vector<unsigned char> bytes(sizeof(value));
    std::memcpy(bytes.data(), &value, sizeof(value));
    return shard({{"matrix.weight_scale", "F32", {}, bytes}});
}

std::string raw_shard(const std::string & header, size_t bytes) {
    const uint64_t size = header.size();
    return std::string(reinterpret_cast<const char *>(&size), sizeof(size)) + header + std::string(bytes, '\0');
}

constexpr char first[] = "thinker/model-00001-of-00010.safetensors";
constexpr char second[] = "thinker/model-00002-of-00010.safetensors";
constexpr char index_path[] = "thinker/model.safetensors.index.json";
constexpr char voice[] = "voices/test.wav";
constexpr char frontend[] = "thinker/frontend_contract_v5_1.json";

struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("amphion-assets-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::path descriptor = root / "amphionlive.bundle.json";
    std::map<std::string, std::string> files;

    Fixture() {
        require(fs::create_directory(root), "fixture directory collision");
        files[voice] = "abc";
        files[frontend] = R"({"version":"5.1"})";
        files["thinker/config.json"] = R"({
            "text_config":{"vocab_size":248320,"hidden_size":4096,"num_hidden_layers":32,"full_attention_interval":4},
            "tie_word_embeddings":false,"quantization_config":{"activation_scheme":"dynamic","quant_method":"fp8"}})";
        files["thinker/generation_config.json"] = R"({"eos_token_id":1})";
        files["thinker/tokenizer.json"] = R"({"vocab":{"a":0}})";
        files["thinker/tokenizer_config.json"] = R"({"add_bos_token":false})";
        files["thinker/chat_template.jinja"] = "{{ invalid template }}";
        files["thinker/duplex_config.json"] = R"({
            "frontend_contract":"frontend_contract_v5_1.json",
            "frontend_contract_sha256":"2d66759e17302a24a1e2e49dd340a1fed9862adac5d4de259932c68c8ecd57ab",
            "header_frames":0,"talker_number_words":true,"speech_delay_frames":1,"fused_call_after_reply":true})";
        files[first] = shard({{"bias", "BF16", {1}, {0, 1}}, {"matrix.weight", "F8_E4M3", {2, 2}, {1, 2, 3, 4}}});
        files[second] = scale_shard(0.125f);
        std::string index = R"({"metadata":{"total_size":18},"weight_map":{
            "matrix.weight_scale":"model-00002-of-00010.safetensors",
            "matrix.weight":"model-00001-of-00010.safetensors","bias":"model-00001-of-00010.safetensors")";
        for (int i = 3; i <= 10; ++i) {
            const auto name = "t" + std::to_string(i);
            const auto file = "model-" + std::to_string(100000 + i).substr(1) + "-of-00010.safetensors";
            files["thinker/" + file] = shard({{name, "U8", {1}, {0}}});
            index += ",\"" + name + "\":\"" + file + "\"";
        }
        files[index_path] = index + "}}";
        files["thinker/heads.safetensors"] = shard({{"head", "F16", {1}, {0, 1}}});
        files["thinker/audio_proj.safetensors"] = shard({{"audio", "F16", {1}, {2, 3}}});
        files["perception/config.json"] = R"({"model_type":"nemotron_asr"})";
        files["perception/processor_config.json"] = R"({"sampling_rate":16000})";
        files["perception/model.safetensors"] = shard({{"encoder.layer", "F32", {1}, {1, 2, 3, 4}}});
        files["talker/config.json"] = R"({"sample_rate":48000})";
        files["talker/vocab.json"] = R"({"b":0})";
        files["talker/latent_stats.json"] = R"({"mean":[1],"std":[2]})";
        files["talker/model.safetensors"] = shard({{"flow", "F32", {1}, {1, 2, 3, 4}}});
        files["talker/speaker_encoder.safetensors"] = shard({{"speaker", "F16", {1}, {3, 4}}});
        files["talker/vocoder.safetensors"] = shard({{"wave", "F16", {1}, {1, 4}}});
        files["talker/export.json"] = "{\"weights_sha256\":\"" + sha(files.at("talker/model.safetensors")) +
            "\",\"artifact_sha256\":{\"speaker_encoder.safetensors\":\"" + sha(files.at("talker/speaker_encoder.safetensors")) +
            "\",\"vocoder.safetensors\":\"" + sha(files.at("talker/vocoder.safetensors")) +
            "\",\"latent_stats.pt\":\"" + std::string(64, '0') + "\"}}";
        for (const auto & [name, bytes] : files) write(root / name, bytes);
    }

    ~Fixture() {
        std::error_code error;
        fs::remove_all(root, error);
        if (error) std::cerr << "fixture cleanup: " << error.message() << '\n';
    }

    amph::TrustedPackage trust() const {
        amph::TrustedPackage owner{{}, voice};
        for (const auto & [name, bytes] : files) owner.files.push_back({name, bytes.size(), sha(bytes)});
        return owner;
    }

    std::string description() const {
        std::string doc = R"({"schema_version":1,"family":"amphionlive_9b_fp8",
            "thinker_root":"thinker","perception_root":"perception","talker_root":"talker",
            "frontend_contract":"thinker/frontend_contract_v5_1.json","voice_ref":"voices/test.wav",
            "revisions":{"thinker":"9f3dcbe79c1cc92c7c68e1ccd0268589b9a24a05",
            "perception":"ea30d66debe3740a08b573244286791d423d6b3e",
            "talker":"b7f7b77eeeef144090e1f2af59a219a538d3e6e2"},"files":[)";
        for (const auto & [path, data] : files) {
            if (doc.back() != '[') doc += ',';
            doc += "{\"path\":\"" + path + "\",\"bytes\":" + std::to_string(data.size()) +
                   ",\"sha256\":\"" + sha(data) + "\"}";
        }
        return doc + "]}";
    }

    amph::Manifest manifest() const {
        write(descriptor, description());
        return amph::detail::read_manifest(descriptor, trust());
    }

    void malformed(const std::string & file, const std::string & bytes, const std::string & expected) {
        const auto original = files.at(file);
        files.at(file) = bytes;
        write(root / file, bytes);
        rejects(expected, [&] { amph::detail::read_metadata(manifest()); });
        files.at(file) = original;
        write(root / file, original);
    }
};

void check_entry() {
    const amph::ModelEntry installed{"local-9b", "test/amphionlive.bundle.json"};
    const std::string doc = R"({"family":"amphionlive_9b_fp8","id":"local-9b","path":"test/amphionlive.bundle.json",
        "task":"s2s","mode":"streaming","load_options":{},"session_options":{},"default_request_options":{}})";
    auto parse = [&](const std::string & text) { return amph::parse_model_entry(io::json::parse(text), installed); };
    const auto entry = parse(doc);
    const auto compact = parse(R"({"id":"local-9b","path":"test/amphionlive.bundle.json",
        "family":"amphionlive_9b_fp8","task":"s2s","mode":"streaming"})");
    require(compact.path == entry.path && compact.id == entry.id, "omitted option sets changed local binding");
    require(entry.id == "local-9b" && entry.path == "test/amphionlive.bundle.json" && amph::LocalProfile::input_rate == 16000 &&
            amph::LocalProfile::output_rate == 48000 && amph::LocalProfile::talker_ode_steps == 10, "catalog binding");
    for (const auto * token : {"local-9b", "test/", "s2s", "streaming", "amphionlive_9b_fp8"}) {
        rejects("ModelEntry", [&] { parse(replace_once(doc, token, "other")); });
    }
    for (const auto * field : {"load_options", "session_options", "default_request_options"}) {
        const auto prefix = std::string(field) + "\":";
        rejects("options", [&] { parse(replace_once(doc, prefix + "{}", prefix + R"({"voice_ref":"other"})")); });
        rejects("not an object", [&] { parse(replace_once(doc, prefix + "{}", prefix + "[]")); });
    }
}

void check_manifest(Fixture & f) {
    const auto m = f.manifest();
    require(m.descriptor == fs::canonical(f.descriptor) && m.thinker.root == "thinker" &&
            m.perception.root == "perception" && m.talker.root == "talker" &&
            m.thinker.revision == "9f3dcbe79c1cc92c7c68e1ccd0268589b9a24a05" &&
            m.perception.revision == "ea30d66debe3740a08b573244286791d423d6b3e" &&
            m.talker.revision == "b7f7b77eeeef144090e1f2af59a219a538d3e6e2" &&
            m.frontend_contract.path == frontend && m.voice.reference.path == voice && m.voice.reference.bytes == 3 &&
            m.voice.reference.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "descriptor paths, pins or revisions");
    const auto owner = f.trust();
    rejects("owner binding", [&] { amph::load_bundle(f.descriptor, {}); });
    rejects("pin mismatch: thinker/audio_proj", [&] { amph::load_bundle(f.descriptor, owner); });
    auto untrusted = owner;
    untrusted.files.pop_back();
    rejects("untrusted file", [&] { amph::load_bundle(f.descriptor, untrusted); });
    auto bad = [&](const std::string & from, const std::string & to, const std::string & error) {
        write(f.descriptor, replace_once(f.description(), from, to));
        rejects(error, [&] { amph::load_bundle(f.descriptor, owner); });
    };
    bad("9f3dcbe7", "0f3dcbe7", "wrong revision");
    bad("ea30d66d", "ea30d66c", "wrong revision");
    bad("b7f7b77e", "b7f7b77f", "wrong revision");
    bad("amphionlive_9b_fp8", "amphionlive_9b_bf16", "wrong descriptor");
    bad("schema_version\":1", "schema_version\":2", "wrong descriptor");
    bad(voice, "voices/foreign.wav", "unconfirmed voice");
    bad(frontend, "thinker/frontend_contract_v5_0.json", "wrong frontend");
    bad("ba7816bf", "0a7816bf", "pin mismatch");
    bad("\"bytes\":3,\"sha256\":\"ba7816bf", "\"bytes\":3.5,\"sha256\":\"ba7816bf", "unsigned integer");
    bad("thinker_root\":\"thinker", "thinker_root\":\"../discard", "path component");
    bad("talker_root\":\"talker", "talker_root\":\"THINKER", "overlapping roots");
    bad("talker_root\":\"talker", "talker_root\":\"C:/talker", "relative path");
    bad("\"files\":[", "\"files\":[{\"path\":\"voices/test.wav\",\"bytes\":3,\"sha256\":\"" + sha("abc") + "\"},",
        "duplicate file");
    for (const auto * path : {voice, "thinker/heads.safetensors", "thinker/audio_proj.safetensors",
                             "talker/vocoder.safetensors", "talker/speaker_encoder.safetensors", "talker/vocab.json"}) {
        auto item = f.files.extract(path);
        rejects("missing", [&] { f.manifest(); });
        f.files.insert(std::move(item));
    }
    write(f.root / voice, "xyz");
    rejects("SHA-256 mismatch: voices/test.wav", [&] { amph::detail::read_metadata(m); });
    write(f.root / voice, "abc");
    write(f.root / frontend, R"({"version":"5.0"})");
    rejects("SHA-256 mismatch: thinker/frontend", [&] { amph::detail::read_metadata(m); });
    write(f.root / frontend, f.files.at(frontend));
    write(f.root / first, f.files.at(first) + "x");
    rejects("file size mismatch", [&] { amph::detail::read_metadata(m); });
    auto corrupt = f.files.at(first);
    corrupt.back() ^= 1;
    write(f.root / first, corrupt);
    rejects("SHA-256 mismatch: thinker/model-", [&] { amph::detail::read_metadata(m); });
    write(f.root / first, f.files.at(first));
}

void check_shards(Fixture & f) {
    const auto data = amph::detail::read_metadata(f.manifest());
    const auto & matrix = data.thinker.at("matrix.weight");
    require(data.thinker.size() == 11 && matrix.info.dtype == "F8_E4M3" &&
            matrix.info.shape == std::vector<int64_t>{2, 2} && matrix.info.data_begin == 2 &&
            matrix.info.data_end == 6 && matrix.header_bytes == f.files.at(first).size() - 6 &&
            matrix.source == fs::canonical(f.root / first) && matrix.scale == 0.125f &&
            data.thinker.at("matrix.weight_scale").source == fs::canonical(f.root / second), "FP8 pair or offsets");
    require(data.heads.count("head") && data.audio_proj.count("audio") && data.perception.count("encoder.layer") &&
            data.talker.count("flow") && data.speaker_encoder.count("speaker") && data.vocoder.count("wave"),
            "wrong auxiliary tensor role");
    rejects("tensor count", [&] { amph::detail::validate_thinker(data.thinker); });

    const auto index = f.files.at(index_path);
    f.malformed(index_path, replace_once(index, "00002-of", "00001-of"), "shard mismatch");
    f.malformed(index_path, replace_once(index, "total_size\":18", "total_size\":17"), "total_size exceeded");
    f.malformed(index_path, replace_once(index, "\"bias\"", "\"another\""), "shard mismatch");
    f.malformed(index_path, replace_once(index, "\"bias\"", "\"matrix.weight\""), "duplicate json");
    f.malformed(first, std::string(8, '\xff'), "invalid header length");
    f.malformed(first, "x", "truncated header length");
    f.malformed(first, raw_shard(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},
        "a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", 2), "duplicate json");
    f.malformed(second, shard({{"bias", "F32", {}, {1, 2, 3, 4}}}), "duplicate tensor");
    f.malformed(first, raw_shard(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})", 3), "shape exceeds");
    f.malformed(first, raw_shard(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}})", 4), "invalid tensor range");
    f.malformed(first, raw_shard(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,2]}})", 2), "invalid tensor range");
    f.malformed(first, raw_shard(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[-1,0]}})", 1), "unsigned integer");
    f.malformed(first, raw_shard(R"({"a":{"dtype":"F32","shape":[4,4503599627370496,1024],"data_offsets":[0,16]}})", 16),
                "shape exceeds");
    f.malformed(first, raw_shard(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},
        "b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", 2), "overlap or gap");
    f.malformed(first, raw_shard(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", 2), "unindexed");
    for (float invalid : {0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        f.malformed(second, scale_shard(invalid), "invalid scale");
    }
    f.malformed(second, shard({{"matrix.weight_scale", "F16", {}, {0, 1}}}), "scalar F32");
    f.malformed(second, shard({{"matrix.weight_scale", "F32", {1}, {0, 1, 2, 3}}}), "scalar F32");
    f.malformed(first, shard({{"bias", "BF16", {1}, {0, 1}}, {"matrix.weight", "BF16", {2, 1}, {1, 2, 3, 4}}}),
                "orphan scale");
    const auto & duplex = f.files.at("thinker/duplex_config.json");
    f.malformed("thinker/duplex_config.json", replace_once(duplex, "2d66759e", "2d66759f"), "wrong duplex");
    f.malformed("thinker/duplex_config.json", replace_once(duplex, "true", "false"), "wrong duplex");
    f.malformed(frontend, R"({"version":"5.0"})", "wrong frontend version");
    const auto & config = f.files.at("thinker/config.json");
    f.malformed("thinker/config.json", replace_once(config, "dynamic", "static"), "wrong Thinker profile");
    f.malformed("thinker/config.json", replace_once(config, "false", "true"), "tied lm_head");
    f.malformed("perception/processor_config.json", R"({"sampling_rate":48000})", "wrong perception");
    const auto & record = f.files.at("talker/export.json");
    f.malformed("talker/export.json", replace_once(record, sha(f.files.at("talker/model.safetensors")),
                std::string(64, '0')), "weights_sha256 mismatch");
    f.malformed("talker/export.json", replace_once(record, sha(f.files.at("talker/vocoder.safetensors")),
                std::string(64, '0')), "artifact mismatch");
}

void check_payload_pins(const Fixture & fixture) {
    auto manifest = fixture.manifest();
    auto pin = [](amph::Source & role, const std::string & name, uint64_t bytes, const char * sha256) {
        role.files.at(name) = {role.root + "/" + name, bytes, sha256};
    };
    pin(manifest.thinker, "audio_proj.safetensors", 83927552,
        "4dd458c82fccf40e8084d423c971dbfbc6846b2f9d82b99ef63964fff79812aa");
    pin(manifest.thinker, "heads.safetensors", 382281344,
        "64607ebccbab242ee4bf5851f37a985a5fdb6fe70a5844d779cc90b6cb09d381");
    const std::pair<uint64_t, const char *> shards[] = {
        {2034237568, "52ba02d77aae842f842034cb4c90038425480bc01f6bf7f1511925ba8bc81668"},
        {2034237592, "a47ca457ca6efc4c9675375fad64b162cad76f41b46c601920d94a45487509e6"},
        {982866724, "b81313aae8e5de1addb65467f38e1658e9ac5a6560b1ae89184303580b4e1acb"},
        {999651624, "e23b4810279e7b2266bde327cbc5211ecf66ca4dfa7a828b5c9310e41bad54c4"},
        {999307012, "8fa878e060d7a2aabdd4ffe1f571aef78406c80634c93a976abadbf517192516"},
        {982875156, "56110bd51c3efe318ae3116946c638918301de4016e04ee506c24ae3e9057a2e"},
        {965751708, "d98d2467169c132a5716520070084052de3e424b058760eaf001a879b8fa45e7"},
        {965768340, "9518ce67c11019cf0fc363f35b2644a4f7a9b3b644c4b5db54eb966ffec6d23d"},
        {986733308, "805f7c8f99e845bf6a617ac20b02a0a0df901a421aed7aa08697f8ec820ceea9"},
        {37757552, "d92166a541315d4dca6ea67fc7f638af7fb6b25bb8938486fdf8833e7f0f22d9"},
    };
    int number = 0;
    for (const auto & [bytes, hash] : shards) {
        const auto name = "model-" + std::to_string(100000 + ++number).substr(1) + "-of-00010.safetensors";
        pin(manifest.thinker, name, bytes, hash);
    }
    pin(manifest.perception, "model.safetensors", 2552062944,
        "9eebdd6590289cb3030f310858f3df93256600a800a3e8200c5993d5f967e174");
    pin(manifest.talker, "model.safetensors", 4396289228,
        "3bfd7e5396016c01cc4bf4d0b1687011a9bd101af2b97523d01e3499009f8efa");
    pin(manifest.talker, "speaker_encoder.safetensors", 29150484,
        "1cf3861c9dee79e4db34bd0b8a4155e68bed27a7c6274e168bb6ee4fed191c85");
    pin(manifest.talker, "vocoder.safetensors", 723585584,
        "c0e45c08f480df67ac4c354b465355fcc7e2f6c8765263b6dfeddd1f4671c93d");
    amph::detail::validate_payload_pins(manifest);
    manifest.talker.files.at("model.safetensors").sha256[0] = '0';
    rejects("pin mismatch: talker/model", [&] { amph::detail::validate_payload_pins(manifest); });
    manifest.talker.files.at("model.safetensors").sha256[0] = '3';
    manifest.perception.files.at("model.safetensors").bytes += 1;
    rejects("pin mismatch: perception/model", [&] { amph::detail::validate_payload_pins(manifest); });
}

void check_9b() {
    using Shape = std::vector<int64_t>;
    amph::TensorTable table;
    std::array<size_t, 10> offsets{};
    io::json::Value::Object weights;
    uint64_t total = 0;
    size_t pairs = 0;
    auto add = [&](std::string name, Shape dims, std::string type = "BF16", std::optional<float> scale = std::nullopt) {
        size_t bytes = type == "F32" ? 4 : type == "BF16" ? 2 : 1;
        for (auto dim : dims) bytes *= dim;
        const size_t slot = table.size() < 2 ? table.size() : 2 + table.size() % 8;
        const auto file = "model-" + std::to_string(100001 + slot).substr(1) + "-of-00010.safetensors";
        auto & offset = offsets.at(slot);
        io::SafeTensorInfo info{name, type, dims, offset, offset + bytes};
        require(table.emplace(name, amph::Tensor{info, file, 16384, scale}).second, "duplicate synthetic tensor");
        weights.emplace(name, io::json::Value::make_string(file));
        offset += bytes;
        total += bytes;
    };
    const std::string root = "model.language_model.";
    add(root + "embed_tokens.weight", {248320, 4096});
    add("lm_head.weight", {248320, 4096});
    add(root + "norm.weight", {4096});
    for (int i = 0; i < 32; ++i) {
        const auto layer = root + "layers." + std::to_string(i) + ".";
        std::map<std::string, Shape> projections{
            {"mlp.up_proj", {12288, 4096}}, {"mlp.gate_proj", {12288, 4096}}, {"mlp.down_proj", {4096, 12288}}};
        for (const auto * norm : {"input_layernorm.weight", "post_attention_layernorm.weight"}) {
            add(layer + norm, {4096});
        }
        if ((i + 1) % 4) {
            const auto linear = layer + "linear_attn.";
            add(linear + "dt_bias", {32});
            add(linear + "A_log", {32});
            add(linear + "conv1d.weight", {8192, 1, 4});
            add(linear + "norm.weight", {128});
            projections["linear_attn.in_proj_a"] = projections["linear_attn.in_proj_b"] = {32, 4096};
            projections["linear_attn.in_proj_z"] = projections["linear_attn.out_proj"] = {4096, 4096};
            projections["linear_attn.in_proj_qkv"] = {8192, 4096};
        } else {
            add(layer + "self_attn.q_norm.weight", {256});
            add(layer + "self_attn.k_norm.weight", {256});
            projections["self_attn.q_proj"] = {8192, 4096};
            projections["self_attn.k_proj"] = projections["self_attn.v_proj"] = {1024, 4096};
            projections["self_attn.o_proj"] = {4096, 4096};
        }
        for (const auto & [projection, dims] : projections) {
            const auto weight = layer + projection + ".weight";
            add(weight, dims, "F8_E4M3", 0.25f);
            add(weight + "_scale", {}, "F32", 0.25f);
            ++pairs;
        }
    }
    require(pairs == 248 && total == 10989103072ULL && table.size() == 675, "synthetic 9B profile totals");
    const auto index = io::json::Value::make_object({
        {"metadata", io::json::parse(R"({"total_size":10989103072})")},
        {"weight_map", io::json::Value::make_object(std::move(weights))}});
    amph::detail::validate_index(index, table);
    amph::detail::validate_thinker(table);
    auto & head = table.at("lm_head.weight");
    std::swap(head.source, table.at(root + "embed_tokens.weight").source);
    rejects("shard mismatch", [&] { amph::detail::validate_index(index, table); });
    std::swap(head.source, table.at(root + "embed_tokens.weight").source);
    head.info.dtype = "F8_E4M3";
    rejects("wrong Thinker tensor: lm_head", [&] { amph::detail::validate_thinker(table); });
    head.info.dtype = "BF16";
    const auto down = root + "layers.31.mlp.down_proj.weight";
    table.at(down + "_scale").scale = -1.f;
    rejects("invalid Thinker scale", [&] { amph::detail::validate_thinker(table); });
    table.at(down + "_scale").scale = 0.25f;
    auto missing = table.extract("lm_head.weight");
    missing.key() = "substitute";
    table.insert(std::move(missing));
    rejects("missing Thinker tensor: lm_head", [&] { amph::detail::validate_thinker(table); });
}

}  // namespace

int main() {
    try {
        check_entry();
        std::cout << "passed: ModelEntry binding and option sets\n";
        Fixture fixture;
        check_manifest(fixture);
        std::cout << "passed: descriptor, roots, revisions, owner inventory and voice\n";
        check_shards(fixture);
        std::cout << "passed: ten shards, index, ranges, scales, duplex and Talker export\n";
        check_payload_pins(fixture);
        std::cout << "passed: 16 production payload pins and substitutions\n";
        check_9b();
        std::cout << "passed: 9B metadata, 675 names, 248 FP8 pairs and independent head\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "amphion_assets_test failed: " << error.what() << '\n';
        return 1;
    }
}
