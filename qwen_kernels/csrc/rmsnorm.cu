#include <cuda_runtime.h>
#include <stdint.h>

__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const uint16_t* __restrict__ w,
                               float* __restrict__ y,
                               int dim, float eps) {
    __shared__ float s[1024];
    const int tid = threadIdx.x;
    const int half_dim = blockDim.x;

    x += (size_t)blockIdx.x * dim;
    y += (size_t)blockIdx.x * dim;

    float a = x[tid];
    float b = x[tid + half_dim];
    s[tid] = a * a + b * b;
    __syncthreads();

    for (int stride = half_dim >> 1; stride >= 32; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }

    if (tid < 32) {
        float v = s[tid];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
        if (tid == 0) s[0] = rsqrtf(v / dim + eps);
    }
    __syncthreads();

    const float inv = s[0];
    float w0 = __uint_as_float((uint32_t)w[tid] << 16);
    float w1 = __uint_as_float((uint32_t)w[tid + half_dim] << 16);
    y[tid] = a * inv * w0;
    y[tid + half_dim] = b * inv * w1;
}

void rmsnorm(const float* x, const uint16_t* w, float* y, int rows, int dim, float eps,
             cudaStream_t stream = 0) {
    rmsnorm_kernel<<<rows, dim / 2, 0, stream>>>(x, w, y, dim, eps);
}
