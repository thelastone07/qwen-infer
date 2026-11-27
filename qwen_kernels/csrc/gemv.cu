#include <cuda_runtime.h>
#include <stdint.h>

#define GEMV_WARPS 8

__device__ __forceinline__ float bf16_lo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }

__global__ void gemv_kernel(const uint16_t* __restrict__ W,
                            const float* __restrict__ x,
                            float* __restrict__ y,
                            int in_dim, int out_dim) {
    extern __shared__ float xs[];

    const int tid = threadIdx.x;
    for (int i = tid; i < in_dim / 4; i += blockDim.x)
        reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();

    const int lane = tid % 32;
    const int row = blockIdx.x * GEMV_WARPS + (tid >> 5);
    if (row >= out_dim) return;

    const uint4* wrow = reinterpret_cast<const uint4*>(W + (size_t)row * in_dim);
    const int n = in_dim / 8;

    float acc = 0.f;
    for (int i = lane; i < n; i += 32) {
        uint4 w = wrow[i];
        const float4* xp = reinterpret_cast<const float4*>(xs + i * 8);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        acc = fmaf(bf16_lo(w.x), x0.x, acc);
        acc = fmaf(bf16_hi(w.x), x0.y, acc);
        acc = fmaf(bf16_lo(w.y), x0.z, acc);
        acc = fmaf(bf16_hi(w.y), x0.w, acc);
        acc = fmaf(bf16_lo(w.z), x1.x, acc);
        acc = fmaf(bf16_hi(w.z), x1.y, acc);
        acc = fmaf(bf16_lo(w.w), x1.z, acc);
        acc = fmaf(bf16_hi(w.w), x1.w, acc);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);

    if (lane == 0) y[row] = acc;
}

void gemv(const uint16_t* W, const float* x, float* y, int in_dim, int out_dim,
          cudaStream_t stream = 0) {
    int blocks = (out_dim + GEMV_WARPS - 1) / GEMV_WARPS;
    gemv_kernel<<<blocks, GEMV_WARPS * 32, in_dim * sizeof(float), stream>>>(W, x, y, in_dim, out_dim);
}
