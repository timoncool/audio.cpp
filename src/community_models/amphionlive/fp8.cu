#include "engine/community_models/amphionlive/fp8.h"

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <stdexcept>
#include <string>

namespace engine::community_models::amphionlive {
namespace {

void cuda_check(cudaError_t status, const char * operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("AmphionLive FP8: ") + operation + ": " + cudaGetErrorString(status));
    }
}

constexpr unsigned warps_per_block = 4;

// One warp streams a weight row in tiles of 32 codes. SM86 uses only F32 FMA.
template<unsigned Tokens>
__global__ void weight_only(Fp8Projection op) {
    const auto & w = op.weight;
    const unsigned lane = threadIdx.x;
    const size_t row = size_t(blockIdx.x) * warps_per_block + threadIdx.y;
    const size_t first = size_t(blockIdx.y) * Tokens;
    if (row >= w.rows) return;
    float sums[Tokens] = {};
    for (size_t k = lane; k < w.columns; k += 32) {
        const unsigned code = w.codes[row * w.ld + k];
        const unsigned exponent = (code >> 3) & 15;
        const unsigned mantissa = code & 7;
        float value = exponent ? __uint_as_float(((exponent + 120) << 23) | (mantissa << 20))
                               : float(mantissa) / 512.f;
        if ((code & 127) == 127) value = CUDART_NAN_F;
        if (code & 128) value = -value;
        #pragma unroll
        for (unsigned i = 0; i < Tokens; ++i) {
            if (first + i < op.batch) sums[i] = fmaf(value, op.input[(first + i) * op.input_ld + k], sums[i]);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < Tokens; ++i) {
        if (first + i >= op.batch) break;
        for (int offset = 16; offset; offset >>= 1) sums[i] += __shfl_down_sync(0xffffffff, sums[i], offset);
        if (!lane) op.output[(first + i) * op.output_ld + row] = sums[i] * w.scale;
    }
}

__global__ void scale_activations(Fp8Projection op, float * scales, uint8_t * codes) {
    const size_t token = blockIdx.x;
    const size_t columns = op.weight.columns;
    const float * x = op.input + token * op.input_ld;
    float peak = 0;
    for (size_t k = threadIdx.x; k < columns; k += blockDim.x) peak = fmaxf(peak, fabsf(x[k]));
    __shared__ float peaks[256];
    peaks[threadIdx.x] = peak;
    __syncthreads();
    for (unsigned step = blockDim.x / 2; step; step >>= 1) {
        if (threadIdx.x < step) peaks[threadIdx.x] = fmaxf(peaks[threadIdx.x], peaks[threadIdx.x + step]);
        __syncthreads();
    }
    const float scale = peaks[0] == 0 ? 1.f : fmaxf(__fdiv_rn(peaks[0], 448.f), __uint_as_float(1));
    if (!threadIdx.x) scales[token] = scale;
    for (size_t k = threadIdx.x; k < columns; k += blockDim.x) {
        codes[token * columns + k] = __nv_cvt_float_to_fp8(__fdiv_rn(x[k], scale), __NV_SATFINITE, __NV_E4M3);
    }
}

__device__ unsigned fragment(const uint8_t * codes, size_t rows, size_t columns, size_t ld, size_t row, size_t k) {
    if (row >= rows || k >= columns) return 0;
    unsigned packed = 0;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        if (k + i < columns) packed |= unsigned(codes[row * ld + k + i]) << (8 * i);
    }
    return packed;
}

__global__ void dynamic_mma(Fp8Projection op, const float * scales, const uint8_t * codes) {
#if __CUDA_ARCH__ >= 890 && CUDART_VERSION >= 12040
    const auto & w = op.weight;
    const unsigned group = threadIdx.x / 4;
    const unsigned lane = threadIdx.x % 4;
    const size_t row = size_t(blockIdx.x) * 16 + group;
    const size_t first = size_t(blockIdx.y) * 8;
    float acc[4] = {};
    // MMA A is W, B is X^T. Each lane carries four adjacent K values per
    // register, in the low/high row halves and then the low/high K halves.
    for (size_t tile = 0; tile < w.columns; tile += 32) {
        const size_t k = tile + lane * 4;
        const unsigned a0 = fragment(w.codes, w.rows, w.columns, w.ld, row, k);
        const unsigned a1 = fragment(w.codes, w.rows, w.columns, w.ld, row + 8, k);
        const unsigned a2 = fragment(w.codes, w.rows, w.columns, w.ld, row, k + 16);
        const unsigned a3 = fragment(w.codes, w.rows, w.columns, w.ld, row + 8, k + 16);
        const unsigned b0 = fragment(codes, op.batch, w.columns, w.columns, first + group, k);
        const unsigned b1 = fragment(codes, op.batch, w.columns, w.columns, first + group, k + 16);
        // Pair adjacent weight exponents and keep one activation exponent.
        // In common units each partial dot is bounded by 32 * 30 * 15 < 2^14.
        unsigned weight_bins = 0;
        unsigned input_bins = 0;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned shift = 8 * i + 3;
            weight_bins |= (1u << ((a0 >> shift) & 14)) | (1u << ((a1 >> shift) & 14)) |
                           (1u << ((a2 >> shift) & 14)) | (1u << ((a3 >> shift) & 14));
            input_bins |= (1u << ((b0 >> shift) & 15)) | (1u << ((b1 >> shift) & 15));
        }
        // All lanes must issue the same MMAs, including lanes with padded fragments.
        weight_bins = __reduce_or_sync(0xffffffff, weight_bins);
        input_bins = __reduce_or_sync(0xffffffff, input_bins);
        for (; weight_bins; weight_bins &= weight_bins - 1) {
            const unsigned pair = unsigned(__ffs(weight_bins) - 1) * 0x08080808u;
            const unsigned w0 = a0 & __vcmpeq4(a0 & 0x70707070u, pair);
            const unsigned w1 = a1 & __vcmpeq4(a1 & 0x70707070u, pair);
            const unsigned w2 = a2 & __vcmpeq4(a2 & 0x70707070u, pair);
            const unsigned w3 = a3 & __vcmpeq4(a3 & 0x70707070u, pair);
            for (unsigned bins = input_bins; bins; bins &= bins - 1) {
                const unsigned exponent = unsigned(__ffs(bins) - 1) * 0x08080808u;
                const unsigned x0 = b0 & __vcmpeq4(b0 & 0x78787878u, exponent);
                const unsigned x1 = b1 & __vcmpeq4(b1 & 0x78787878u, exponent);
                // Never feed the running F32 sum back through the tensor core.
                float partial[4] = {};
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(partial[0]), "+f"(partial[1]), "+f"(partial[2]), "+f"(partial[3])
                    : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(x0), "r"(x1));
                #pragma unroll
                for (unsigned i = 0; i < 4; ++i) acc[i] += partial[i];
            }
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const size_t token = first + lane * 2 + i % 2;
        const size_t out = row + (i / 2) * 8;
        if (out < w.rows && token < op.batch) {
            op.output[token * op.output_ld + out] = float(double(acc[i]) * w.scale * scales[token]);
        }
    }
#else
    asm volatile("trap;");
#endif
}

void check_device(const void * ptr, int device) {
    cudaPointerAttributes attrs{};
    cuda_check(cudaPointerGetAttributes(&attrs, ptr), "pointer attributes");
    if (attrs.type != cudaMemoryTypeDevice || attrs.device != device) {
        throw std::runtime_error("AmphionLive FP8: expected memory on the current CUDA device");
    }
}

}  // namespace

Fp8CudaPlan fp8_cuda_plan(const Fp8Projection & op) {
    int device;
    cuda_check(cudaGetDevice(&device), "current device");
    cudaDeviceProp props{};
    cuda_check(cudaGetDeviceProperties(&props, device), "device capabilities");
    const int sm = props.major * 10 + props.minor;
    if (sm != 86 && sm != 89 && sm != 120) {
        throw std::runtime_error("AmphionLive FP8: unsupported SM" + std::to_string(sm));
    }
    const auto kernel = sm == 86 ? Fp8Kernel::WeightOnlyF32 : Fp8Kernel::DynamicE4M3Mma;
    const size_t bytes = fp8_workspace_bytes(op, kernel);
    if (op.batch > size_t(props.maxGridSize[1]) || op.weight.rows > size_t(props.maxGridSize[0])) {
        throw std::runtime_error("AmphionLive FP8: unsupported CUDA grid shape");
    }
    cudaFuncAttributes image{};
    if (kernel == Fp8Kernel::DynamicE4M3Mma) {
        cuda_check(cudaFuncGetAttributes(&image, dynamic_mma), "MMA kernel image");
        if (CUDART_VERSION < 12040 || image.ptxVersion < 89 || image.binaryVersion < 89) {
            throw std::runtime_error("AmphionLive FP8: build requires CUDA 12.4+ and an FP8 MMA device image");
        }
    } else if (op.batch == 1) {
        cuda_check(cudaFuncGetAttributes(&image, weight_only<1>), "weight-only GEMV image");
    } else {
        cuda_check(cudaFuncGetAttributes(&image, weight_only<4>), "weight-only GEMM image");
    }
    check_device(op.weight.codes, device);
    check_device(op.input, device);
    check_device(op.output, device);
    return {device, sm, kernel, bytes};
}

Fp8CudaPlan fp8_cuda(const Fp8Projection & op, void * workspace, size_t bytes, void * stream) {
    const auto plan = fp8_cuda_plan(op);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (!cuda_stream) throw std::runtime_error("AmphionLive FP8: missing CUDA stream");
    const unsigned rows = static_cast<unsigned>(op.weight.rows);
    const unsigned batch = static_cast<unsigned>(op.batch);
    if (plan.kernel == Fp8Kernel::WeightOnlyF32) {
        const dim3 block(32, warps_per_block);
        const unsigned blocks = (rows + warps_per_block - 1) / warps_per_block;
        if (batch == 1) {
            weight_only<1><<<blocks, block, 0, cuda_stream>>>(op);
        } else {
            weight_only<4><<<dim3(blocks, (batch + 3) / 4), block, 0, cuda_stream>>>(op);
        }
        cuda_check(cudaGetLastError(), "weight-only F32 launch");
    } else {
        const auto base = reinterpret_cast<uintptr_t>(workspace);
        if (!workspace || bytes < plan.workspace_bytes || base % alignof(float) ||
            plan.workspace_bytes > UINTPTR_MAX - base) {
            throw std::runtime_error("AmphionLive FP8: invalid CUDA workspace");
        }
        const auto overlaps = [&](const void * data, size_t span) {
            const auto start = reinterpret_cast<uintptr_t>(data);
            return base < start + span && start < base + plan.workspace_bytes;
        };
        const auto & w = op.weight;
        if (overlaps(w.codes, (w.rows - 1) * w.ld + w.columns) ||
            overlaps(op.input, ((op.batch - 1) * op.input_ld + w.columns) * sizeof(float)) ||
            overlaps(op.output, ((op.batch - 1) * op.output_ld + w.rows) * sizeof(float))) {
            throw std::runtime_error("AmphionLive FP8: overlapping CUDA workspace");
        }
        check_device(workspace, plan.device);
        auto * scales = static_cast<float *>(workspace);
        auto * codes = reinterpret_cast<uint8_t *>(scales + batch);
        scale_activations<<<batch, 256, 0, cuda_stream>>>(op, scales, codes);
        cuda_check(cudaGetLastError(), "activation scaling launch");
        const dim3 grid((rows + 15) / 16, (batch + 7) / 8);
        dynamic_mma<<<grid, 32, 0, cuda_stream>>>(op, scales, codes);
        cuda_check(cudaGetLastError(), "dynamic E4M3 MMA launch");
    }
    return plan;
}

}  // namespace engine::community_models::amphionlive
