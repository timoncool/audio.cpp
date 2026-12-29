#pragma once

#include "engine/community_models/amphionlive/session.h"
#include "engine/community_models/amphionlive/vocoder.h"
#include "engine/framework/io/sha256.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>

namespace probe {
namespace amph = engine::community_models::amphionlive;
namespace fs = std::filesystem;
namespace io = engine::io;
namespace json = io::json;
namespace runtime = engine::runtime;
using Profile = amph::LocalProfile;
using Execution = amph::SessionExecution;
constexpr int64_t hop = amph::PerceptionFrame::samples;
constexpr int64_t vocabulary = 248320;
constexpr int64_t patch = amph::detail::patch_samples;
constexpr int64_t lookahead = amph::detail::lookahead_samples;

struct Failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void check(bool ok, const std::string & scenario) {
    if (!ok) throw Failure(scenario);
}

inline std::string digest(std::string_view bytes) {
    io::Sha256 hash;
    hash.update(bytes);
    return hash.hex();
}

inline bool hex_id(const std::string & text, size_t length) {
    return text.size() == length && text.find_first_not_of("0123456789abcdef") == std::string::npos;
}

inline fs::path member(const fs::path & root, const fs::path & name) {
    check(name == name.filename() && !name.has_root_path() && name.string().find(':') == std::string::npos,
          "invalid member name");
    const auto file = root / name;
    check(fs::is_regular_file(file) && !fs::is_symlink(file) && fs::canonical(file).parent_path() == root &&
          fs::hard_link_count(file) == 1, "missing or aliased member");
    return file;
}

inline std::string document(const fs::path & path) {
    auto size = fs::file_size(path);
    check(size && size <= 16 * 1024 * 1024, "invalid document size");
    std::string bytes(static_cast<size_t>(size), '\0');
    std::ifstream file(path, std::ios::binary);
    check(file.read(bytes.data(), bytes.size()) && file.peek() == EOF, "document read");
    return bytes;
}

struct Metric {
    int64_t points = 0;
    double absolute = 0;
    double relative = 0;
};

struct Report {
    const char * phase = "invalid bundle or reference root";
    std::string descriptor, reference, tensors, revision;
    std::map<std::string, std::string> revisions;
    std::map<std::string, Metric> metrics;
    amph::ProjectionStats load;
    uint64_t seed = 0;
    int64_t frames = 0, events = 0, tails = 0, cancelled = 0;
    bool cuda = false;
    double atol = 0, rtol = 0;

    std::string format(const std::string & error) const {
        std::ostringstream out;
        out.precision(17);
        out << R"({"mode":"bundle","verified":)" << (error.empty() ? "true" : "false")
            << R"(,"first_error":)" << json::stringify_string(error)
            << R"(,"frontend":")" << amph::Bundle::frontend_version
            << R"(","descriptor_sha256":")" << descriptor << R"(","reference_sha256":")" << reference
            << R"(","tensors_sha256":")" << tensors << R"(","source_revision":")" << revision << '"';
        for (const auto & entry : revisions)
            out << ",\"" << entry.first << "_revision\":\"" << entry.second << '"';
        out << R"(,"input_rate":)" << Profile::input_rate << R"(,"output_rate":)" << Profile::output_rate
            << R"(,"prime_frames":)" << Execution::prime_frames << R"(,"lag_frames":)" << Execution::lag_frames
            << R"(,"header_frames":)" << amph::Bundle::header_frames
            << R"(,"prefill_logits_points":0)"
            << R"(,"seed":)" << seed << R"(,"frames":)" << frames << R"(,"events":)" << events
            << R"(,"tails":)" << tails << R"(,"cancelled":)" << cancelled
            << R"(,"backend":)" << (cuda ? "\"Cuda\"" : "null")
            << R"(,"kernel":)";
        if (!load.kernel) out << "null";
        else if (*load.kernel == amph::Fp8Kernel::WeightOnlyF32)
            out << R"("WeightOnlyF32","conversion":"E4M3FN weights, F32 input")";
        else out << R"("DynamicE4M3Mma","conversion":"dynamic per-row E4M3FN")";
        out << R"(,"matrices":)" << load.matrices << R"(,"code_bytes":)" << load.code_bytes
            << R"(,"weight_buffer_bytes":)" << load.weight_buffer_bytes
            << R"(,"workspace_bytes":)" << load.workspace_bytes << R"(,"launches":)" << load.launches
            << R"(,"atol":)" << atol << R"(,"rtol":)" << rtol << R"(,"metrics":{)";
        bool first = true;
        for (const auto & [name, m] : metrics) {
            if (!first) out << ',';
            first = false;
            out << '"' << name << R"(":{"points":)" << m.points << R"(,"max_abs":)" << m.absolute
                << R"(,"max_rel":)" << m.relative << '}';
        }
        return out.str() + "}}\n";
    }
};

// The caller supplies an independent trusted reference root. Only two fixed
// members are read. The JSON pins both the production descriptor and the entire
// tensor container. Rows are read on demand; full logits can exceed 4 GiB.
class Reference {
    std::ifstream data_;
    io::SafeTensorIndex index_;
    std::map<std::string, int64_t> sizes_;

    void shape(const std::string & name, const std::vector<int64_t> & dims) {
        const auto it = index_.tensors.find(name);
        check(it != index_.tensors.end(), "missing " + name);
        const auto & t = it->second;
        check(t.dtype == "F32" && t.shape == dims, "shape or dtype " + name);
        int64_t count = 1;
        for (auto d : dims) count *= d;
        check(t.data_end - t.data_begin == static_cast<uint64_t>(count) * sizeof(float), "bytes " + name);
        sizes_.emplace(name, count);
    }

    int64_t extent(const std::string & name, int64_t limit) const {
        auto it = index_.tensors.find(name);
        check(it != index_.tensors.end() && !it->second.shape.empty(), "missing extent " + name);
        auto count = it->second.shape.front();
        check(count > 0 && count <= limit, "invalid extent " + name);
        return count;
    }

public:
    json::Value manifest;
    std::vector<float> input;
    int64_t frames = 0, cancel_frame = 0;
    uint64_t seed = 0;
    Report & report;

    Reference(const fs::path & root, const std::string & descriptor, bool synthetic, Report & result)
        : report(result) {
        const auto bytes = document(member(root, "reference.json"));
        report.reference = digest(bytes);
        manifest = json::parse(bytes);
        check(json::require_string(manifest, "schema") == "amphionlive.probe/1" &&
              json::require_string(manifest, "source") == (synthetic ? "synthetic" : "upstream") &&
              json::require_string(manifest, "descriptor_sha256") == descriptor, "reference provenance");
        const auto revision = json::require_string(manifest, "source_revision");
        check(hex_id(revision, 40), "source revision");
        report.revision = revision;
        check(json::require_string(manifest, "frontend") == amph::Bundle::frontend_version &&
              manifest.require("input_rate").as_number() == Profile::input_rate &&
              manifest.require("output_rate").as_number() == Profile::output_rate &&
              manifest.require("header_frames").as_number() == amph::Bundle::header_frames,
              "frontend or rates");
        const auto initial = manifest.require("seed").as_number();
        check(initial > 0 && initial <= Execution::capacity && initial == std::floor(initial), "seed");
        seed = static_cast<uint64_t>(initial);
        const auto absolute = manifest.require("atol").as_number();
        const auto relative = manifest.require("rtol").as_number();
        check(absolute >= 0 && absolute < 1 && relative >= 0 && relative < 1, "invalid tolerance");
        report.atol = absolute;
        report.rtol = relative;
        check(!manifest.require("events").as_array().empty(), "empty timeline");

        const auto path = member(root, "reference.safetensors");
        data_.open(path, std::ios::binary);
        uint64_t header = 0;
        const auto length = fs::file_size(path);
        check(data_.read(reinterpret_cast<char *>(&header), sizeof(header)) && header > 0 &&
              header <= 1024 * 1024 && header + 8 < length && length <= (6ULL << 30), "invalid tensor header");
        check((length - header - 8) % sizeof(float) == 0, "misaligned tensor data");
        data_.seekg(0);
        io::Sha256 hash;
        std::string prefix(static_cast<size_t>(header + 8), '\0');
        check(bool(data_.read(prefix.data(), prefix.size())), "short tensor header");
        hash.update(prefix);
        std::vector<float> buffer(1 << 18);
        for (auto left = (length - header - 8) / sizeof(float); left;) {
            const auto count = std::min<uint64_t>(left, buffer.size());
            const auto size = count * sizeof(float);
            auto * block = reinterpret_cast<char *>(buffer.data());
            check(bool(data_.read(block, size)), "short tensor data");
            hash.update({block, static_cast<size_t>(size)});
            check(std::all_of(buffer.begin(), buffer.begin() + count, [](float x) { return std::isfinite(x); }),
                  "nonfinite reference tensor");
            left -= count;
        }
        check(data_.peek() == EOF && !data_.bad(), "tensor read");
        data_.clear();
        report.tensors = hash.hex();
        check(report.tensors == json::require_string(manifest, "tensors_sha256"), "tensor digest");
        index_ = io::load_safetensors_index(path);
        check(index_.header_bytes == header + 8, "tensor header changed");
        auto samples = extent("input", (Execution::capacity - Execution::lag_frames) * hop);
        frames = Execution::lag_frames + (samples + hop - 1) / hop;
        const auto cancel = manifest.require("cancel_frame").as_number();
        check(cancel > 0 && cancel < frames && cancel == std::floor(cancel), "cancel index");
        cancel_frame = static_cast<int64_t>(cancel);
        shape("input", {samples});
        shape("hidden", {frames, amph::PerceptionFrame::width});
        shape("projection", {frames, 4096});
        shape("fused", {frames, 4096});
        shape("window", {frames, amph::PerceptionFrame::width});
        shape("logits", {frames, vocabulary});
        shape("control", {frames, 5});
        shape("yield", {frames, 2});
        shape("latent", {extent("latent", Execution::capacity), amph::detail::patch_frames, amph::detail::latent_width});
        for (const auto * name : {"pcm", "retained"})
            shape(name, {extent(name, Execution::capacity * patch)});
        check(index_.tensors.size() == sizes_.size(), "unexpected tensor");
        std::vector<std::pair<size_t, size_t>> regions;
        for (const auto & [name, t] : index_.tensors) {
            regions.emplace_back(t.data_begin, t.data_end);
            if (name != "input") report.metrics.emplace(name, Metric{});
        }
        std::sort(regions.begin(), regions.end());
        size_t end = 0;
        for (auto span : regions) {
            check(span.first == end && span.second <= length - index_.header_bytes, "tensor offsets");
            end = span.second;
        }
        check(end == length - index_.header_bytes, "tensor trailing bytes");
        input = read("input", 0, samples);
    }

    int64_t latent_count() const { return index_.tensors.at("latent").shape.front(); }

    std::vector<float> read(const std::string & name, int64_t offset, int64_t count) {
        check(count > 0 && offset >= 0 && offset <= sizes_.at(name) - count, "index " + name);
        const auto & t = index_.tensors.at(name);
        data_.seekg(index_.header_bytes + t.data_begin + offset * sizeof(float));
        std::vector<float> values(static_cast<size_t>(count));
        check(bool(data_.read(reinterpret_cast<char *>(values.data()), count * sizeof(float))), "short " + name);
        check(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }),
              "nonfinite reference " + name);
        return values;
    }

    void compare(const std::string & name, const float * actual, int64_t count) {
        auto & m = report.metrics.at(name);
        const auto expected = read(name, m.points, count);
        for (int64_t i = 0; i < count; ++i) {
            const double value = actual[i], target = expected[i];
            if (!std::isfinite(value)) throw Failure("nonfinite actual " + name);
            const double error = std::abs(value - target);
            m.absolute = std::max(m.absolute, error);
            m.relative = std::max(m.relative, error / std::max(1e-30, std::abs(target)));
            ++m.points;
            if (error > report.atol + report.rtol * std::abs(target))
                throw Failure("tolerance " + name + " at " + std::to_string(m.points - 1));
        }
    }

    void complete() const {
        std::string missing;
        for (const auto & [name, metric] : report.metrics) {
            if (metric.points != sizes_.at(name)) missing += " " + name;
        }
        check(missing.empty(), "incomplete comparison:" + missing);
    }
};
}  // namespace probe
