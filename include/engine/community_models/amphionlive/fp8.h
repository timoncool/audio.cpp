#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::community_models::amphionlive {

struct Tensor;

// W[rows, columns] is raw E4M3FN, not ggml's block-scaled FP8.
// All leading dimensions and capacities are in elements, not bytes.
struct Fp8View {
    const uint8_t * codes;
    size_t capacity;
    size_t rows;
    size_t columns;
    size_t ld;
    float scale;
};

struct Fp8Matrix {
    std::vector<uint8_t> codes;
    size_t rows;
    size_t columns;
    float scale;

    Fp8View view() const;
};

// Pass the already paired weight from Bundle::tensors.thinker.
Fp8Matrix read_fp8_matrix(const Tensor & weight);

// Y[batch, rows] = X[batch, columns] * W^T. Output must not alias either input.
struct Fp8Projection {
    Fp8View weight;
    size_t batch;
    const float * input;
    size_t input_capacity;
    size_t input_ld;
    float * output;
    size_t output_capacity;
    size_t output_ld;
};

enum class Fp8Kernel { WeightOnlyF32, DynamicE4M3Mma };

// Dynamic: one F32 scale per input row followed by batch * columns E4M3FN codes.
// Weight-only: no scratch. Invalid layouts and scales throw std::runtime_error.
size_t fp8_workspace_bytes(const Fp8Projection & op, Fp8Kernel kernel);

float decode_e4m3fn(uint8_t code);
uint8_t encode_e4m3fn(float value);  // nearest even, saturate finite
void fp8_reference(const Fp8Projection & host, Fp8Kernel kernel);

struct Fp8CudaPlan {
    int device;
    int sm;
    Fp8Kernel kernel;
    size_t workspace_bytes;
};

// CUDA builds only. Use device pointers on the current device and its backend
// stream. Keep them and the separate, float-aligned workspace live until sync.
Fp8CudaPlan fp8_cuda_plan(const Fp8Projection & op);
Fp8CudaPlan fp8_cuda(const Fp8Projection & op, void * workspace, size_t bytes, void * stream);

}  // namespace engine::community_models::amphionlive
