#include <cuda_runtime.h>
#include <math.h>

#define ATTN_WARPS 8
#define ATTN_THREADS (ATTN_WARPS * 32)
#define ATTN_HEAD_DIM 128
#define ATTN_UNROLL 4

__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
    for (int i = 1; i < ATTN_WARPS; i++) r = fmaxf(r, red[i]);
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < ATTN_WARPS; i++) r += red[i];
    __syncthreads();
    return r;
}

__global__ void attention_decode_kernel(const float* __restrict__ q,
                                        const float* __restrict__ k_cache,
                                        const float* __restrict__ v_cache,
                                        float* __restrict__ out,
                                        int n_ctx, int max_seq, int group, float scale) {
    extern __shared__ float smem[];
    float* partial = smem;
    float* scores = smem + ATTN_WARPS * ATTN_HEAD_DIM;
    __shared__ float red[ATTN_WARPS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x;
    const int kvh = h / group;

    const float* K = k_cache + (size_t)kvh * max_seq * ATTN_HEAD_DIM;
    const float* V = v_cache + (size_t)kvh * max_seq * ATTN_HEAD_DIM;

    const float4 qv = reinterpret_cast<const float4*>(q + (size_t)h * ATTN_HEAD_DIM)[lane];

    for (int t0 = warp; t0 < n_ctx; t0 += ATTN_WARPS * ATTN_UNROLL) {
        float4 kk[ATTN_UNROLL];
#pragma unroll
        for (int u = 0; u < ATTN_UNROLL; u++) {
            int t = t0 + u * ATTN_WARPS;
            kk[u] = t < n_ctx ? reinterpret_cast<const float4*>(K + (size_t)t * ATTN_HEAD_DIM)[lane]
                              : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        float s[ATTN_UNROLL];
#pragma unroll
        for (int u = 0; u < ATTN_UNROLL; u++)
            s[u] = qv.x * kk[u].x + qv.y * kk[u].y + qv.z * kk[u].z + qv.w * kk[u].w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int u = 0; u < ATTN_UNROLL; u++) s[u] += __shfl_xor_sync(0xFFFFFFFFu, s[u], o);
        if (lane == 0) {
#pragma unroll
            for (int u = 0; u < ATTN_UNROLL; u++) {
                int t = t0 + u * ATTN_WARPS;
                if (t < n_ctx) scores[t] = s[u] * scale;
            }
        }
    }
    __syncthreads();

    float m = -INFINITY;
    for (int t = tid; t < n_ctx; t += ATTN_THREADS) m = fmaxf(m, scores[t]);
    m = block_max(m, red);

    float sum = 0.f;
    for (int t = tid; t < n_ctx; t += ATTN_THREADS) {
        float e = expf(scores[t] - m);
        scores[t] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    const float inv = 1.0f / sum;

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int t0 = warp; t0 < n_ctx; t0 += ATTN_WARPS * ATTN_UNROLL) {
        float4 vv[ATTN_UNROLL];
        float p[ATTN_UNROLL];
#pragma unroll
        for (int u = 0; u < ATTN_UNROLL; u++) {
            int t = t0 + u * ATTN_WARPS;
            bool valid = t < n_ctx;
            vv[u] = valid ? reinterpret_cast<const float4*>(V + (size_t)t * ATTN_HEAD_DIM)[lane]
                          : make_float4(0.f, 0.f, 0.f, 0.f);
            p[u] = valid ? scores[t] : 0.f;
        }
#pragma unroll
        for (int u = 0; u < ATTN_UNROLL; u++) {
            acc.x += p[u] * vv[u].x;
            acc.y += p[u] * vv[u].y;
            acc.z += p[u] * vv[u].z;
            acc.w += p[u] * vv[u].w;
        }
    }
    reinterpret_cast<float4*>(partial)[warp * 32 + lane] = acc;
    __syncthreads();

    if (tid < ATTN_HEAD_DIM) {
        float o = 0.f;
        for (int w = 0; w < ATTN_WARPS; w++) o += partial[w * ATTN_HEAD_DIM + tid];
        out[(size_t)h * ATTN_HEAD_DIM + tid] = o * inv;
    }
}

void attention_decode(const float* q, const float* k_cache, const float* v_cache, float* out,
                      int n_ctx, int max_seq, int n_q_heads, int n_kv_heads, cudaStream_t stream) {
    size_t smem = (ATTN_WARPS * ATTN_HEAD_DIM + (size_t)n_ctx) * sizeof(float);
    float scale = 1.0f / sqrtf((float)ATTN_HEAD_DIM);
    attention_decode_kernel<<<n_q_heads, ATTN_THREADS, smem, stream>>>(
        q, k_cache, v_cache, out, n_ctx, max_seq, n_q_heads / n_kv_heads, scale);
}
