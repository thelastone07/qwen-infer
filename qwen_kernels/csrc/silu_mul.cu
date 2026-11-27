#include <cuda_runtime.h>
#include <math.h>

#define SILU_THREADS 256

__global__ void silu_mul_kernel(const float* gate, const float* up, float* out, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;

    float4 g = reinterpret_cast<const float4*>(gate)[i];
    float4 u = reinterpret_cast<const float4*>(up)[i];

    float4 r;
    r.x = g.x / (1.0f + expf(-g.x)) * u.x;
    r.y = g.y / (1.0f + expf(-g.y)) * u.y;
    r.z = g.z / (1.0f + expf(-g.z)) * u.z;
    r.w = g.w / (1.0f + expf(-g.w)) * u.w;

    reinterpret_cast<float4*>(out)[i] = r;
}

void silu_mul(const float* gate, const float* up, float* out, int n, cudaStream_t stream) {
    int n4 = n / 4;
    int blocks = (n4 + SILU_THREADS - 1) / SILU_THREADS;
    silu_mul_kernel<<<blocks, SILU_THREADS, 0, stream>>>(gate, up, out, n4);
}
