#include "engine/community_models/amphionlive/assets.h"
#include "engine/community_models/amphionlive/fp8.h"

// GGML_BACKEND_DL omits GGML_USE_CUDA; engine_runtime still exports its CUDA feature.
#if (defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)) || defined(ENGINE_HAS_CUDA_ISTFT)
#define AMPHION_TEST_CUDA
#include "engine/framework/core/backend.h"
#include "ggml-alloc.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

namespace amph = engine::community_models::amphionlive;
namespace fs = std::filesystem;
using amph::Fp8Kernel;
using amph::Fp8Projection;
constexpr float sentinel = -12345.f;
constexpr auto weight_only = Fp8Kernel::WeightOnlyF32;
constexpr auto dynamic = Fp8Kernel::DynamicE4M3Mma;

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

// Independent codebook in units of the smallest subnormal.
double oracle_value(unsigned code) {
    const unsigned magnitude = code % 128;
    if (magnitude == 127) return std::numeric_limits<double>::quiet_NaN();
    unsigned units = magnitude;
    if (magnitude >= 8) units = (8 + magnitude % 8) << (magnitude / 8 - 1);
    return (code >= 128 ? -1.0 : 1.0) * units / 512.0;
}

uint8_t nearest(float x) {
    unsigned best = 0;
    double distance = std::abs(double(x));
    for (unsigned i = 1; i <= 126; ++i) {
        const double d = std::abs(std::abs(double(x)) - oracle_value(i));
        if (d < distance || (d == distance && i % 2 == 0)) {
            distance = d;
            best = i;
        }
    }
    return static_cast<uint8_t>(best + (std::signbit(x) ? 128 : 0));
}

void check_codes() {
    using amph::decode_e4m3fn;
    using amph::encode_e4m3fn;
    for (unsigned i = 0; i < 256; ++i) {
        const auto value = decode_e4m3fn(static_cast<uint8_t>(i));
        const auto expected = oracle_value(i);
        if (std::isnan(expected)) {
            require(std::isnan(value) && (encode_e4m3fn(value) & 127) == 127, "NaN code " + std::to_string(i));
        } else {
            require(value == expected && std::signbit(value) == std::signbit(expected) &&
                    encode_e4m3fn(value) == i, "code " + std::to_string(i));
        }
    }
    for (unsigned i = 0; i < 126; ++i) {
        const float midpoint = float((oracle_value(i) + oracle_value(i + 1)) / 2);
        for (float x : {std::nextafter(midpoint, 0.f), midpoint, std::nextafter(midpoint, 448.f)}) {
            require(encode_e4m3fn(x) == nearest(x) && encode_e4m3fn(-x) == nearest(-x),
                    "nearest even at code " + std::to_string(i));
        }
    }
    require(decode_e4m3fn(1) == 1.f / 512 && decode_e4m3fn(0x81) == -1.f / 512 &&
            decode_e4m3fn(0x7e) == 448 && decode_e4m3fn(0xfe) == -448, "E4M3FN limits");
    for (float x : {449.f, 500.f, std::numeric_limits<float>::infinity()}) {
        require(encode_e4m3fn(x) == 0x7e && encode_e4m3fn(-x) == 0xfe, "finite saturation");
    }
}

void check_shard() {
    const auto path = fs::temp_directory_path() /
        ("amphion-fp8-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".safetensors");
    const std::vector<uint8_t> codes{0x38, 0xc0, 0x80, 0x01, 0x7e, 0xfe};
    engine::io::write_safetensors_file(path, {
        {"bias", "BF16", {1}, {0xff, 0xff}},
        {"matrix.weight", "F8_E4M3", {2, 3}, codes},
        {"tail", "U8", {1}, {0x7f}}
    });
    const auto index = engine::io::load_safetensors_index(path);
    amph::TensorTable table;
    table.emplace("matrix.weight", amph::Tensor{index.tensors.at("matrix.weight"), path, index.header_bytes, 0.25f});
    auto & weight = table.at("matrix.weight");
    const auto matrix = amph::read_fp8_matrix(weight);
    require(weight.info.data_begin == 2 && matrix.codes == codes && matrix.rows == 2 &&
            matrix.columns == 3 && matrix.view().ld == 3 && matrix.scale == 0.25f, "weight slice or scale");
    const float x[]{2, -1, 0};
    float y[2]{};
    amph::fp8_reference({matrix.view(), 1, x, 3, 3, y, 2, 2}, weight_only);
    require(y[0] == 1 && y[1] == -112 + 1.f / 1024, "scaled analytic GEMV");
    auto read = [&] { amph::read_fp8_matrix(weight); };
    weight.header_bytes += 2;
    rejects("outside shard", read);
    require(fs::remove(path), "fixture cleanup");
    weight.header_bytes = std::numeric_limits<uint64_t>::max();
    rejects("file offset", read);
    weight.header_bytes = index.header_bytes;
    weight.info.data_end = 1;
    rejects("weight range", read);
    weight.info.data_end = 7;
    rejects("weight range", read);
    weight.info.shape = {std::numeric_limits<int64_t>::max(), 3};
    rejects("overflow", read);
    weight.info.shape = {0, 3};
    rejects("shape", read);
    weight.info.shape = {2, 3};
    weight.scale.reset();
    rejects("missing weight scale", read);
    for (float scale : {0.f, -1.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        weight.scale = scale;
        rejects("positive finite", read);
    }
    weight.info.dtype = "BF16";
    rejects("F8_E4M3", read);
}

void check_layout() {
    const uint8_t codes[6]{};
    float x[6]{};
    float y[4]{};
    const Fp8Projection valid{{codes, 6, 2, 3, 3, 1}, 2, x, 6, 3, y, 4, 2};
    require(amph::fp8_workspace_bytes(valid, weight_only) == 0 &&
            amph::fp8_workspace_bytes(valid, dynamic) == 14, "workspace sizes");
    auto op = valid;
    auto project = [&] { amph::fp8_reference(op, dynamic); };
    for (auto * ld : {&op.input_ld, &op.output_ld, &op.weight.ld}) {
        --*ld;
        rejects("leading dimension", project);
        *ld = std::numeric_limits<size_t>::max();
        rejects("overflow", project);
        op = valid;
    }
    for (auto * count : {&op.input_capacity, &op.output_capacity, &op.weight.capacity}) {
        --*count;
        rejects("short buffer", project);
        op = valid;
    }
    op.batch = 0;
    rejects("empty matrix", project);
    op.batch = std::numeric_limits<size_t>::max();
    rejects("overflow", project);
    op = valid;
    op.output = x + 1;
    rejects("overlapping output", project);
    op = valid;
    op.input = nullptr;
    rejects("buffer pointer", project);
    op = valid;
    for (float scale : {-0.f, -1.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        op.weight.scale = scale;
        rejects("positive finite", project);
    }
}

struct Expected {
    std::vector<float> result;
    std::vector<float> scales;
    std::vector<uint8_t> codes;
};

Expected oracle(const Fp8Projection & op, Fp8Kernel kernel) {
    const auto & w = op.weight;
    Expected expected;
    expected.result.assign(op.output_capacity, sentinel);
    for (size_t b = 0; b < op.batch; ++b) {
        const float * x = op.input + b * op.input_ld;
        std::vector<double> values(x, x + w.columns);
        if (kernel == dynamic) {
            const double peak = std::abs(*std::max_element(values.begin(), values.end(),
                [](double a, double b) { return std::abs(a) < std::abs(b); }));
            const float scale = peak == 0 ? 1.f : float(peak / 448);
            expected.scales.push_back(scale);
            for (double & v : values) {
                const auto code = nearest(float(v / scale));
                expected.codes.push_back(code);
                v = oracle_value(code) * scale;
            }
        }
        for (size_t r = 0; r < w.rows; ++r) {
            double y = 0;
            for (size_t k = 0; k < w.columns; ++k) y += values[k] * (w.scale * oracle_value(w.codes[r * w.ld + k]));
            expected.result[b * op.output_ld + r] = float(y);
        }
    }
    return expected;
}

void compare(const std::vector<float> & actual, const Expected & expected, const std::string & label) {
    require(actual.size() == expected.result.size() && !actual.empty(), label + " output count");
    for (size_t i = 0; i < actual.size(); ++i) {
        const float ref = expected.result[i];
        const float tolerance = ref == sentinel || ref == 0 ? 0.f : 2e-5f * std::abs(ref);
        require(std::isnan(ref) ? std::isnan(actual[i]) : std::abs(actual[i] - ref) <= tolerance,
                label + " output " + std::to_string(i) + ": got " + std::to_string(actual[i]) +
                ", expected " + std::to_string(ref));
    }
}

#ifdef AMPHION_TEST_CUDA
void check_cuda(const Fp8Projection & host, const Expected & full, const Expected & quantized,
                const std::string & label) {
    namespace core = engine::core;
    static std::unique_ptr<ggml_backend, decltype(&core::free_backend)> backend(
        core::init_backend({core::BackendType::Cuda, 0, 1}), core::free_backend);
    require(backend && core::backend_type(backend.get()) == core::BackendType::Cuda, "expected CUDA backend");
    auto * stream = core::backend_cuda_stream(backend.get());
    require(stream != nullptr, "missing CUDA backend stream");
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({8 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    require(ctx != nullptr, "CUDA test tensor context");
    auto * weight = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, host.weight.capacity);
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, host.input_capacity);
    auto * output = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, host.output_capacity);
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    Buffer storage(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    require(storage != nullptr, "CUDA tensor storage");
    auto op = host;
    op.weight.codes = static_cast<const uint8_t *>(weight->data);
    op.input = static_cast<const float *>(input->data);
    op.output = static_cast<float *>(output->data);
    const auto plan = amph::fp8_cuda_plan(op);
    require(plan.device == 0 && (plan.sm == 86 || plan.sm == 89 || plan.sm == 120), "CUDA device or SM");
    const bool mma = plan.sm != 86;
    const size_t bytes = mma ? op.batch * (4 + op.weight.columns) : 0;
    require(plan.kernel == (mma ? dynamic : weight_only) && plan.workspace_bytes == bytes, "CUDA kernel plan");
    Buffer scratch(nullptr, ggml_backend_buffer_free);
    ggml_tensor * workspace = nullptr;
    if (mma) {
        workspace = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, bytes);
        auto * type = ggml_backend_get_default_buffer_type(backend.get());
        scratch.reset(ggml_backend_alloc_buffer(backend.get(), ggml_backend_buft_get_alloc_size(type, workspace)));
        require(scratch && ggml_backend_tensor_alloc(scratch.get(), workspace,
                ggml_backend_buffer_get_base(scratch.get())) == GGML_STATUS_SUCCESS, "CUDA scratch allocation");
        rejects("workspace", [&] { amph::fp8_cuda(op, workspace->data, bytes - 1, stream); });
        rejects("overlapping CUDA workspace", [&] { amph::fp8_cuda(op, op.output, bytes, stream); });
    }
    void * work = workspace ? workspace->data : nullptr;
    auto invalid = op;
    invalid.weight.scale = -1.f;
    rejects("positive finite", [&] { amph::fp8_cuda(invalid, work, bytes, stream); });
    invalid = op;
    invalid.output_ld = 0;
    rejects("leading dimension", [&] { amph::fp8_cuda(invalid, work, bytes, stream); });
    std::vector<float> result(op.output_capacity, sentinel);
    ggml_backend_tensor_set(weight, host.weight.codes, 0, host.weight.capacity);
    ggml_backend_tensor_set(input, host.input, 0, host.input_capacity * sizeof(float));
    ggml_backend_tensor_set(output, result.data(), 0, result.size() * sizeof(float));
    const auto used = amph::fp8_cuda(op, work, bytes, stream);
    ggml_backend_synchronize(backend.get());
    require(used.device == plan.device && used.sm == plan.sm && used.kernel == plan.kernel &&
            used.workspace_bytes == bytes, "CUDA launch did not match plan");
    ggml_backend_tensor_get(output, result.data(), 0, result.size() * sizeof(float));
    compare(result, mma ? quantized : full, label + " CUDA");
    std::vector<uint8_t> unchanged(op.weight.capacity);
    ggml_backend_tensor_get(weight, unchanged.data(), 0, unchanged.size());
    require(std::equal(unchanged.begin(), unchanged.end(), host.weight.codes), "CUDA modified weights");
    if (mma) {
        std::vector<float> scales(op.batch);
        std::vector<uint8_t> codes(op.batch * op.weight.columns);
        ggml_backend_tensor_get(workspace, scales.data(), 0, op.batch * sizeof(float));
        ggml_backend_tensor_get(workspace, codes.data(), op.batch * sizeof(float), codes.size());
        require(scales == quantized.scales && codes == quantized.codes, label + " dynamic scales or codes");
    }
    const size_t scratch_peak = scratch ? ggml_backend_buffer_get_size(scratch.get()) : 0;
    const size_t storage_bytes = ggml_backend_buffer_get_size(storage.get());
    require(scratch_peak >= bytes && storage_bytes >= op.weight.capacity +
            sizeof(float) * (op.input_capacity + op.output_capacity), "CUDA buffer sizes");
    std::cout << "passed: " << label << " backend=" << ggml_backend_name(backend.get()) << " SM" << used.sm
              << " kernel=" << (mma ? "dynamic_mma" : op.batch == 1 ? "weight_only<1>" : "weight_only<4>")
              << " weight_bytes=" << op.weight.capacity << " workspace_bytes=" << bytes
              << " scratch_peak_bytes=" << scratch_peak << " live_buffer_peak_bytes=" << storage_bytes + scratch_peak
              << '\n';
}
#endif

void check_projection(const std::string & label, amph::Fp8View w, const std::vector<float> & x,
                      size_t batch, size_t ld) {
    std::vector<float> output(batch * (w.rows + 2), sentinel);
    const Fp8Projection op{w, batch, x.data(), x.size(), ld, output.data(), output.size(), w.rows + 2};
    const auto full = oracle(op, weight_only);
    const auto quantized = oracle(op, dynamic);
    amph::fp8_reference(op, weight_only);
    compare(output, full, label + " weight-only");
    std::fill(output.begin(), output.end(), sentinel);
    amph::fp8_reference(op, dynamic);
    compare(output, quantized, label + " dynamic");
    std::cout << "passed: " << label << " CPU weight-only and dynamic\n";
#ifdef AMPHION_TEST_CUDA
    check_cuda(op, full, quantized, label);
#endif
}

void check_products() {
    const uint8_t limits[]{0, 128, 1, 129, 126, 254, 127, 255};
    check_projection("gemv_limits_nan", {limits, 8, 8, 1, 1, 0.5f}, {2}, 1, 1);
    const uint8_t select_first[]{0x38, 0};
    check_projection("gemv_activation_tie", {select_first, 2, 1, 2, 2, 1.f}, {1.0625f, 448.f}, 1, 2);
    const uint8_t zeros[15]{};
    check_projection("gemm_zero", {zeros, 15, 3, 5, 5, 2.f}, std::vector<float>(15), 3, 5);

    constexpr size_t rows = 19, columns = 133, batch = 11;
    constexpr size_t ldw = columns + 3, ldx = columns + 2;
    std::vector<uint8_t> codes(rows * ldw, 127);
    std::vector<float> x(batch * ldx, std::numeric_limits<float>::quiet_NaN());
    for (size_t row = 0; row < rows; ++row) {
        for (size_t k = 0; k < columns; ++k) {
            codes[row * ldw + k] = static_cast<uint8_t>(0x30 + (row * 13 + k * 7) % 24 +
                                                       ((row + k) % 5 == 0 ? 128 : 0));
        }
    }
    for (size_t b = 0; b < batch; ++b) {
        for (size_t k = 0; k < columns; ++k) {
            x[b * ldx + k] = b == 1 ? 0.f : (int((b + 3 * k) % 17) - 6) / 16.f;
        }
        x[b * ldx + columns - 1] = b == 1 ? 0.f : (b + 1) * 1.25f;
    }
    amph::Fp8View w{codes.data(), codes.size(), rows, columns, ldw, 0.125f};
    check_projection("gemv_tail133", w, x, 1, ldx);
    check_projection("batched_gemm_tail133", w, x, batch, ldx);
    w.scale = 0.75f;
    check_projection("batched_gemm_second_scale", w, x, batch, ldx);
}

}  // namespace

int main() {
    try {
        check_codes();
        std::cout << "passed: e4m3fn_codes_rounding_saturation\n";
        check_shard();
        std::cout << "passed: shard_offsets_scales_gemv\n";
        check_layout();
        std::cout << "passed: layout_workspace_overflow\n";
        check_products();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "amphion_fp8_test failed: " << error.what() << '\n';
        return 1;
    }
}
