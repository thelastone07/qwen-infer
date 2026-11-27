#include <cuda_runtime.h>

#define KV_THREADS 256

__global__ void kv_cache_append_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                       float* __restrict__ k_cache, float* __restrict__ v_cache,
                                       int pos, int n_kv_heads, int head_dim, int max_seq) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_kv_heads * head_dim) return;

    const int h = idx / head_dim;
    const int d = idx % head_dim;
    const size_t dst = ((size_t)h * max_seq + pos) * head_dim + d;

    if (blockIdx.y == 0) k_cache[dst] = k[idx];
    else v_cache[dst] = v[idx];
}

void kv_cache_append(const float* k, const float* v, float* k_cache, float* v_cache,
                     int pos, int n_kv_heads, int head_dim, int max_seq, cudaStream_t stream) {
    int total = n_kv_heads * head_dim;
    dim3 grid((total + KV_THREADS - 1) / KV_THREADS, 2);
    kv_cache_append_kernel<<<grid, KV_THREADS, 0, stream>>>(k, v, k_cache, v_cache, pos, n_kv_heads, head_dim, max_seq);
}
