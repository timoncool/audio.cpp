#include "engine/community_models/amphionlive/talker.h"

#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/io/sha256.h"
#include "engine/models/dots_tts/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

namespace amph = engine::community_models::amphionlive;
namespace dots = engine::models::dots_tts;
namespace io = engine::io;
namespace fs = std::filesystem;
using Words = std::vector<std::string>;
using Values = std::vector<float>;

void require(bool ok, const std::string & scenario) {
    if (!ok) throw std::runtime_error(scenario);
}

template<class Operation>
void rejects(const std::string & expected, Operation operation) {
    try {
        operation();
    } catch (const std::runtime_error & error) {
        require(std::string(error.what()).find(expected) != std::string::npos,
                "expected " + expected + ", got " + error.what());
        return;
    }
    throw std::runtime_error("did not reject: " + expected);
}

constexpr char q[] = "llm.model.layers.0.self_attn.q_proj.weight";
constexpr char k[] = "llm.model.layers.0.self_attn.k_proj.weight";
constexpr char model[] = "model.safetensors";

struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("amphion-talker-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::shared_ptr<amph::Bundle> bundle = std::make_shared<amph::Bundle>();

    Fixture() {
        require(fs::create_directory(root), "fixture directory collision");
        root = fs::canonical(root);
        fs::create_directory(root / "talk");
        bundle->manifest.descriptor = root / "amphionlive.bundle.json";
        bundle->manifest.talker.root = "talk";
        bundle->manifest.talker.revision = "b7f7b77eeeef144090e1f2af59a219a538d3e6e2";
    }

    ~Fixture() {
        std::error_code error;
        fs::remove_all(root, error);
        if (error) std::cerr << "fixture cleanup: " << error.message() << '\n';
    }

    amph::FilePin write(const std::string & path, const std::string & bytes) {
        std::ofstream out(root / path, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        out.close();
        require(out.good(), "cannot write " + path);
        io::Sha256 hash;
        hash.update(bytes);
        return {path, bytes.size(), hash.hex()};
    }

    void file(const std::string & name, const std::string & bytes) {
        bundle->manifest.talker.files[name] = write("talk/" + name, bytes);
    }

    void shard(const std::string & name, amph::TensorTable & table,
               const std::vector<io::SafeTensorWriteEntry> & entries) {
        const auto bytes = io::encode_safetensors(entries);
        file(name, {reinterpret_cast<const char *>(bytes.data()), bytes.size()});
        const auto path = root / "talk" / name;
        const auto index = io::load_safetensors_index(path);
        for (const auto & [key, info] : index.tensors) {
            table.emplace(key, amph::Tensor{info, path, index.header_bytes, std::nullopt});
        }
    }

    void assets() {
        file("config.json", R"({
            "latent_dim":2,"patch_size":2,"campplus_embedding_size":2,
            "PatchEncoder":{"num_layers":1,"num_heads":1,"hidden_size":2,"ffn_hidden_size":4,
                            "input_dim":2,"norm_layer":"RMSNorm","causal":true},
            "DiT":{"num_layers":1,"num_heads":1,"hidden_size":2,"ffn_hidden_size":4,
                   "norm_layer":"RMSNorm","modulation":true},
            "vocoder":{"sample_rate":48000,"latent_dim":2,"upsample_initial_channel":2,
                       "upsample_rates":[2],"upsample_kernel_sizes":[4],"downsample_rates":[2],
                       "downsample_channels":[1,2],"resblock":"1","resblock_kernel_sizes":[3,7,11],
                       "resblock_dilation_sizes":[[1,3,5],[1,3,5],[1,3,5]],"activation":"snakebeta","mi_num_layers":1}
        })");
        file("llm_config.json", R"({"vocab_size":6,"max_position_embeddings":64,"hidden_size":2,
            "intermediate_size":4,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1})");
        file("tokenizer.json", R"({"added_tokens":[]})");
        file("tokenizer_config.json", R"({"added_tokens_decoder":{
            "2":{"content":"<|audio_gen_start|>","special":true},
            "3":{"content":"<|audio_gen_span|>","special":true},
            "4":{"content":"<|audio_gen_end|>","special":true},
            "5":{"content":"<|text_cond_end|>","special":true}}})");
        file("vocab.json", R"({"a":0,"b":1})");
        file("merges.txt", "#version: 0.2\n");
        file("latent_stats.json", R"({"mean":[1,-2],"var":[4,9]})");
        auto & tensors = bundle->tensors;
        shard(model, tensors.talker, {
            {k, "BF16", {2,2}, {0,64,0,64,0,64,0,64}},
            {q, "BF16", {2,2}, {128,63,128,63,128,63,128,63}},
            {"llm.model.embed_tokens.weight", "BF16", {6,2}, std::vector<unsigned char>(24)},
            {"patch_encoder.ds_proj.weight", "BF16", {2,2,2}, std::vector<unsigned char>(16)},
            {"velocity_field_predictor.input_layer.weight", "BF16", {2,2}, std::vector<unsigned char>(8)},
            {"xvec_proj.0.weight", "BF16", {2,2}, std::vector<unsigned char>(8)}});
        shard("speaker_encoder.safetensors", tensors.speaker_encoder, {
            {"model.head.conv1.weight", "F32", {32,1,3,3}, std::vector<unsigned char>(1152)}});
        shard("vocoder.safetensors", tensors.vocoder, {
            {"post_proj.weight", "F32", {2,2,1}, std::vector<unsigned char>(16)},
            {"decoder.conv_pre.weight", "F32", {2,2,5}, std::vector<unsigned char>(80)}});
        const auto & pins = bundle->manifest.talker.files;
        file("export.json", "{\"weights_sha256\":\"" + pins.at(model).sha256 +
             "\",\"artifact_sha256\":{\"speaker_encoder.safetensors\":\"" + pins.at("speaker_encoder.safetensors").sha256 +
             "\",\"vocoder.safetensors\":\"" + pins.at("vocoder.safetensors").sha256 + "\"}}");
    }

    amph::FilePin voice(const std::string & name, int period, int rate = 16000) {
        Values samples(3200);
        for (size_t i = 0; i < samples.size(); ++i) {
            samples[i] = 0.4F * std::sin(6.2831853F * static_cast<float>(i) / (i < 1600 ? period : period + 7));
        }
        std::ostringstream out(std::ios::binary);
        engine::audio::write_wav(out, rate, 1, samples);
        return write(name, out.str());
    }
};

void tensor_binding() {
    Fixture f;
    f.assets();
    const auto a = amph::load_talker_assets(f.bundle);
    require(a->core_weights->require_f32(q, {2,2}) == Values(4, 1) &&
            a->core_weights->require_f32(k, {2,2}) == Values(4, 2), "swapped equal-shaped Q/K or header offset");
    require(a->config.vocoder.sample_rate == 48000 && !a->speaker_encoder_weights->has_tensor("post_proj.weight") &&
            !a->vocoder_weights->has_tensor(q), "role isolation");
    dots::DotsTokenizer tokenizer(a);
    require(tokenizer.encode("ba") == std::vector<int32_t>{1,0} && tokenizer.text_cond_end_id() == 5,
            "Talker BPE order and end token");
    amph::detail::TalkerText text;
    text.enqueue(tokenizer, 6, "b<|im_", false);
    require(!text.pop() && !text.ended(), "partial control was tokenized");
    text.enqueue(tokenizer, 6, "end|>", false);
    require(text.pop() == 1 && !text.pop(), "expected exactly one new condition");
    text.enqueue(tokenizer, 6, "a", true);
    require(text.ended() && text.pending() == 2 && text.pop() == 0 && text.pop() == 5 && !text.pop(),
            "continuation replayed a condition or lost text end");
    amph::detail::TalkerText silent;
    silent.enqueue(tokenizer, 6, "<tool_call>ba</tool_call>", true);
    require(silent.silent() && !silent.pop(), "tool-only reply must not generate a patch");
    auto bind = [&] { amph::detail::bind_talker_weights(*f.bundle, model); };
    auto & table = f.bundle->tensors.talker;
    const auto original = table.at(q);
    table.at(q).info.dtype = "F16";
    rejects(q, bind);
    table.at(q) = original;
    table.at(q).info.shape = {4,1};
    rejects(q, bind);
    table.at(q) = original;
    table.at(q).info.data_end = std::numeric_limits<size_t>::max();
    rejects(q, bind);
    table.at(q) = original;
    table.at(q).source = f.root / "talk" / "vocoder.safetensors";
    rejects(q, bind);
    table.at(q) = original;
    std::swap(table.at(q), table.at(k));
    rejects("wrong source or name", bind);
    std::swap(table.at(q), table.at(k));
    std::swap(table.at(q).info.data_begin, table.at(k).info.data_begin);
    std::swap(table.at(q).info.data_end, table.at(k).info.data_end);
    rejects("mismatched tensor", bind);
    std::swap(table.at(q).info.data_begin, table.at(k).info.data_begin);
    std::swap(table.at(q).info.data_end, table.at(k).info.data_end);
    table.erase(q);
    rejects(q, bind);
    table.emplace(q, original);
    f.bundle->manifest.talker.files.at(model).sha256.assign(64, '0');
    rejects("SHA-256", bind);
    f.bundle->manifest.talker.files.erase("merges.txt");
    rejects("merges.txt", [&] { amph::load_talker_assets(f.bundle); });
    f.bundle->manifest.talker.revision = "other";
    rejects("revision", bind);
}

void text_boundaries() {
    const std::string input = "First 2024-10-01 42.5 café 你<|im_end|><tool_call>{\"n\":37}</tool_call> last";
    const Words expected{"First", " the first of october twenty twenty four", " forty two point five", " café", " 你", " last"};
    amph::detail::TalkerText all;
    require(all.push(input, true) == expected && all.ended(), "date, decimal, word order or hidden tool_call");
    rejects("already ended", [&] { all.push("again", true); });
    amph::detail::TalkerText pieces;
    Words result;
    for (char c : input) {
        const auto words = pieces.push(std::string_view(&c, 1), false);
        result.insert(result.end(), words.begin(), words.end());
    }
    const auto tail = pieces.push("", true);
    result.insert(result.end(), tail.begin(), tail.end());
    require(result == expected && tail == Words{" last"}, "byte splits changed utterance or repeated prefix");
    amph::detail::TalkerText stream;
    require(stream.push("a 1", false) == Words{"a"} && stream.push("2.", false).empty(), "premature number");
    require(stream.push("5 \xe4", false) == Words{" twelve point five"} &&
            stream.push("\xbd\xa0", false) == Words{" 你"}, "UTF-8 carry after number");
    require(stream.push("<|tool_call_start|>private<|tool_call_end|><|audio_gen_span|>", true).empty(),
            "control-only tail became speech");
    amph::detail::TalkerText arguments;
    require(arguments.push(R"(<tool_call>{"text":"</tool_call> )", false).empty() &&
            arguments.push(R"(private"}</tool_call>ok)", true) == Words{"ok"}, "quoted tool_call boundary leaked");
    amph::detail::TalkerText invalid;
    rejects("UTF-8", [&] { invalid.push("\xf0\x9f", true); });
    amph::detail::TalkerText unfinished;
    rejects("tool_call", [&] { unfinished.push("<tool_call>secret", true); });
}

void voices() {
    Fixture f;
    auto & pin = f.bundle->manifest.voice.reference;
    auto prepare = [&] { return amph::detail::prepare_talker_voice(*f.bundle, 1024, 1); };
    rejects("voice reference", prepare);
    const auto first = f.voice("a.wav", 80);
    const auto second = f.voice("z.wav", 32);
    pin = second;
    const auto b = prepare();
    pin = first;
    const auto a = prepare();
    require(a.waveform_16k.size() == 3200 && a.waveform_vocoder_rate.size() == 10240 &&
            a.speaker_fbank.frames == 18 && a.speaker_fbank.dims == 80 &&
            a.speaker_fbank.values.size() == 1440, "16 kHz fbank and padded 48 kHz lengths");
    require(std::abs(a.waveform_vocoder_rate.at(60) - 0.4F) < 0.01F &&
            b.waveform_vocoder_rate.at(60) < -0.2F && a.speaker_fbank.values != b.speaker_fbank.values,
            "wrong pinned voice or shared features");
    pin = second;
    require(prepare().waveform_vocoder_rate == b.waveform_vocoder_rate, "reopened voice changed");
    pin.bytes++;
    rejects("invalid file", prepare);
    pin = f.voice("wrong.wav", 40, 8000);
    rejects("16 kHz mono", prepare);
    pin = first;
    pin.sha256 = second.sha256;
    rejects("SHA-256", prepare);
}

void history() {
    Fixture f;
    f.file("latent_stats.json", R"({"mean":[1,-2],"var":[4,9]})");
    auto assets = std::make_shared<dots::DotsAssets>();
    auto & config = assets->config;
    config.latent_dim = 2;
    config.patch_size = 2;
    config.dit.hidden_size = 2;
    assets->latent_stats = amph::detail::read_talker_stats(*f.bundle, 2);
    dots::DotsLatentCodec codec(assets);
    const dots::DotsLatentMatrix raw{{3,4,-1,-5},2,2};
    const auto normalized = codec.normalize(raw);
    require(normalized.values == Values{1,2,-1,-1}, "JSON mean/variance normalization");
    Values joined;
    for (const auto & row : {Values{3,4}, Values{-1,-5}}) {
        const auto part = codec.normalize({row,1,2});
        joined.insert(joined.end(), part.values.begin(), part.values.end());
    }
    require(joined == normalized.values && codec.denormalize({joined,2,2}).values == raw.values,
            "split frame normalization and inverse");
    amph::detail::TalkerHistory a(config, {2,3}, {-1,0});
    amph::detail::TalkerHistory b(config, {7,9}, {-1,0});
    a.begin(101, 4);
    b.begin(101, 4);
    a.append_hidden({8,5});
    b.append_hidden({8,5});
    const auto first = a.request();
    const auto second = b.request();
    require(first.decode_state != second.decode_state && *first.speaker_condition == Values{2,3} &&
            *second.speaker_condition == Values{7,9} && first.num_inference_steps == 10 &&
            first.fm_seq_len == 1 && first.seed == 101 && first.rng_offset_blocks == 4, "voice/session isolation");
    rejects("projection", [&] { a.append_projection({1,2}); });
    a.append_projection(normalized.values);
    a.commit(codec.denormalize(normalized), 4);
    rejects("new hidden", [&] { a.request(); });
    a.append_hidden({6,4});
    auto continued = a.request();
    require(continued.decode_state == first.decode_state && continued.fm_seq_len == 4 &&
            continued.rng_offset_blocks == 8 && *continued.sequence == Values{8,5,1,2,-1,-1,6,4} &&
            *continued.cfg_sequence == Values{-1,0,1,2,-1,-1,-1,0} && a.previous().size() == 1 &&
            a.previous().front().values == raw.values && b.previous().empty() && *second.sequence == Values{8,5},
            "SOAR continuation, CFG history or latent cache");
    a.cancel();
    require(a.previous().empty(), "cancel retained generated patch");
    rejects("hidden", [&] { a.append_hidden({1,2}); });
    a.begin(102, 0);
    a.append_hidden({4,7});
    const auto reopened = a.request();
    require(*reopened.speaker_condition == Values{2,3} && reopened.seed == 102 && reopened.rng_offset_blocks == 0 &&
            *reopened.sequence == Values{4,7} && *reopened.cfg_sequence == Values{-1,0}, "new reply inherited history");
    f.file("latent_stats.json", R"({"mean":[1,-2],"var":[4,0]})");
    rejects("var", [&] { amph::detail::read_talker_stats(*f.bundle, 2); });
    rejects("mean", [&] { amph::detail::read_talker_stats(*f.bundle, 3); });
    amph::Talker talker;
    rejects("LocalProfile", [&] { talker.open(f.bundle, {}); });
    talker.close();
    rejects("no active reply", [&] { talker.next_patch(); });
}

}  // namespace

int main() {
    try {
        tensor_binding();
        std::cout << "passed: tensor_binding\n";
        text_boundaries();
        std::cout << "passed: text_boundaries\n";
        voices();
        std::cout << "passed: voices\n";
        history();
        std::cout << "passed: history\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "amphion_talker_test failed: " << error.what() << '\n';
        return 1;
    }
}
