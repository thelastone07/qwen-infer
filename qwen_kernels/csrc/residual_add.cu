#include <cuda_runtime.h>

#define RESIDUAL_THREADS 256

__global__ void residual_add_kernel(float* x, const float* y, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;

    float4 a = reinterpret_cast<float4*>(x)[i];
    float4 b = reinterpret_cast<const float4*>(y)[i];
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
    reinterpret_cast<float4*>(x)[i] = a;
}

void residual_add(float* x, const float* y, int n, cudaStream_t stream) {
    int n4 = n / 4;
    int blocks = (n4 + RESIDUAL_THREADS - 1) / RESIDUAL_THREADS;
    residual_add_kernel<<<blocks, RESIDUAL_THREADS, 0, stream>>>(x, y, n4);
}
