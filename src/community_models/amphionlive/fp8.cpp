#include "engine/community_models/amphionlive/fp8.h"

#include "engine/community_models/amphionlive/assets.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace engine::community_models::amphionlive {
namespace {

void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(std::string("AmphionLive FP8: ") + message);
}

void check_scale(float scale) {
    check(scale > 0 && std::isfinite(scale), "expected a positive finite weight scale");
}

size_t span(size_t rows, size_t columns, size_t ld, size_t element_bytes) {
    check(rows && columns, "empty matrix");
    check(ld >= columns, "short leading dimension");
    const auto limit = std::numeric_limits<size_t>::max() / element_bytes;
    check(columns <= limit && rows - 1 <= (limit - columns) / ld, "matrix size overflow");
    return (rows - 1) * ld + columns;
}

struct Range {
    uintptr_t begin;
    uintptr_t end;

    bool overlaps(Range other) const { return begin < other.end && other.begin < end; }
};

template<class T>
Range buffer(const T * data, size_t capacity, size_t count) {
    const auto address = reinterpret_cast<uintptr_t>(data);
    check(data && address % alignof(T) == 0, "invalid buffer pointer");
    check(count <= capacity, "short buffer");
    check(count <= (std::numeric_limits<uintptr_t>::max() - address) / sizeof(T), "address overflow");
    return {address, address + count * sizeof(T)};
}

}  // namespace

Fp8View Fp8Matrix::view() const {
    return {codes.data(), codes.size(), rows, columns, columns, scale};
}

Fp8Matrix read_fp8_matrix(const Tensor & weight) {
    const auto & info = weight.info;
    check(info.dtype == "F8_E4M3", "expected F8_E4M3");
    check(weight.scale.has_value(), "missing weight scale");
    check_scale(*weight.scale);
    check(info.shape.size() == 2 && info.shape[0] > 0 && info.shape[1] > 0 &&
          uint64_t(info.shape[0]) <= std::numeric_limits<size_t>::max() &&
          uint64_t(info.shape[1]) <= std::numeric_limits<size_t>::max(), "invalid weight shape");
    const auto rows = static_cast<size_t>(info.shape[0]);
    const auto columns = static_cast<size_t>(info.shape[1]);
    const size_t count = span(rows, columns, columns, 1);
    check(info.data_end >= info.data_begin && info.data_end - info.data_begin == count,
          "weight range does not match shape");
    constexpr uint64_t max_offset = std::numeric_limits<std::streamoff>::max();
    check(weight.header_bytes >= 8 && weight.header_bytes <= max_offset &&
          info.data_end <= max_offset - weight.header_bytes &&
          count <= uint64_t(std::numeric_limits<std::streamsize>::max()), "invalid file offset or length");

    std::ifstream input(weight.source, std::ios::binary | std::ios::ate);
    check(input.good(), "cannot open weight shard");
    const std::streamoff length = input.tellg();
    check(length >= 0 && weight.header_bytes + info.data_end <= uint64_t(length), "weight outside shard");
    check(bool(input.seekg(static_cast<std::streamoff>(weight.header_bytes + info.data_begin))), "weight seek failed");
    Fp8Matrix result{{}, rows, columns, *weight.scale};
    result.codes.resize(count);
    check(bool(input.read(reinterpret_cast<char *>(result.codes.data()), static_cast<std::streamsize>(count))),
          "short weight read");
    return result;
}

size_t fp8_workspace_bytes(const Fp8Projection & op, Fp8Kernel kernel) {
    const auto & w = op.weight;
    check_scale(w.scale);
    const auto weights = buffer(w.codes, w.capacity, span(w.rows, w.columns, w.ld, 1));
    const auto x = buffer(op.input, op.input_capacity, span(op.batch, w.columns, op.input_ld, sizeof(float)));
    const auto y = buffer(op.output, op.output_capacity, span(op.batch, w.rows, op.output_ld, sizeof(float)));
    check(!y.overlaps(weights) && !y.overlaps(x), "overlapping output");
    if (kernel == Fp8Kernel::WeightOnlyF32) return 0;
    check(kernel == Fp8Kernel::DynamicE4M3Mma, "unknown kernel");
    check(w.columns <= std::numeric_limits<size_t>::max() / op.batch - sizeof(float), "workspace overflow");
    return op.batch * (sizeof(float) + w.columns);
}

float decode_e4m3fn(uint8_t code) {
    const int magnitude = code & 127;
    if (magnitude == 127) return std::numeric_limits<float>::quiet_NaN();
    const int exponent = magnitude >> 3;
    const int mantissa = magnitude & 7;
    const float value = exponent ? std::ldexp(float(8 + mantissa), exponent - 10) : mantissa / 512.f;
    return code & 128 ? -value : value;
}

uint8_t encode_e4m3fn(float value) {
    const int sign = std::signbit(value) ? 128 : 0;
    if (value == 0.f) return static_cast<uint8_t>(sign);
    const float magnitude = std::abs(value);
    if (std::isnan(value)) return static_cast<uint8_t>(sign | 127);
    if (magnitude >= 448) return static_cast<uint8_t>(sign | 126);
    int exponent;
    std::frexp(magnitude, &exponent);
    const int field = std::max(1, exponent + 6);
    const float scaled = std::ldexp(magnitude, 10 - field);
    int digit = static_cast<int>(scaled);
    const float remainder = scaled - digit;
    if (remainder > 0.5f || (remainder == 0.5f && (digit & 1))) ++digit;
    return static_cast<uint8_t>(sign | ((field - 1) * 8 + digit));
}

void fp8_reference(const Fp8Projection & op, Fp8Kernel kernel) {
    fp8_workspace_bytes(op, kernel);
    const auto & w = op.weight;
    const bool dynamic = kernel == Fp8Kernel::DynamicE4M3Mma;
    std::vector<uint8_t> quantized(dynamic ? w.columns : 0);
    for (size_t b = 0; b < op.batch; ++b) {
        const auto * x = op.input + b * op.input_ld;
        float scale = 1;
        if (dynamic) {
            float peak = 0;
            for (size_t k = 0; k < w.columns; ++k) peak = std::max(peak, std::abs(x[k]));
            if (peak > 0) scale = std::max(peak / 448.f, std::numeric_limits<float>::denorm_min());
            for (size_t k = 0; k < w.columns; ++k) quantized[k] = encode_e4m3fn(x[k] / scale);
        }
        for (size_t row = 0; row < w.rows; ++row) {
            float sum = 0;
            for (size_t k = 0; k < w.columns; ++k) {
                const float activation = dynamic ? decode_e4m3fn(quantized[k]) : x[k];
                sum += activation * decode_e4m3fn(w.codes[row * w.ld + k]);
            }
            op.output[b * op.output_ld + row] = static_cast<float>(double(sum) * w.scale * scale);
        }
    }
}

}  // namespace engine::community_models::amphionlive
