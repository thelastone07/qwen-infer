#include <cuda_runtime.h>

#define ROPE_WARPS 8

__global__ void rope_kernel(float* q, float* k, int pos, float theta,
                            int n_q_heads, int n_k_heads, int head_dim) {
    const int warp = blockIdx.x * ROPE_WARPS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= n_q_heads + n_k_heads) return;

    float* head = warp < n_q_heads ? q + (size_t)warp * head_dim
                                   : k + (size_t)(warp - n_q_heads) * head_dim;
    const int half_dim = head_dim / 2;

    for (int i = lane; i < half_dim; i += 32) {
        float inv_freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
        float s, c;
        sincosf((float)pos * inv_freq, &s, &c);
        float x1 = head[i];
        float x2 = head[i + half_dim];
        head[i] = x1 * c - x2 * s;
        head[i + half_dim] = x2 * c + x1 * s;
    }
}

void rope(float* q, float* k, int pos, float theta, int n_q_heads, int n_k_heads,
          int head_dim, cudaStream_t stream) {
    int heads = n_q_heads + n_k_heads;
    int blocks = (heads + ROPE_WARPS - 1) / ROPE_WARPS;
    rope_kernel<<<blocks, ROPE_WARPS * 32, 0, stream>>>(q, k, pos, theta, n_q_heads, n_k_heads, head_dim);
}
