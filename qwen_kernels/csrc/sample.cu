#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>

#define SAMPLE_THREADS 1024
#define SAMPLE_WARPS (SAMPLE_THREADS / 32)

__device__ __forceinline__ void take_better(float& v, int& idx, float ov, int oi) {
    if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
    }
}

__global__ void sample_argmax_kernel(const float* __restrict__ logits, int* __restrict__ out, int n4) {
    __shared__ float s_val[SAMPLE_WARPS];
    __shared__ int s_idx[SAMPLE_WARPS];

    const int tid = threadIdx.x;
    float best = -INFINITY;
    int best_i = INT_MAX;

    for (int i = tid; i < n4; i += SAMPLE_THREADS) {
        float4 v = reinterpret_cast<const float4*>(logits)[i];
        int base = i * 4;
        take_better(best, best_i, v.x, base);
        take_better(best, best_i, v.y, base + 1);
        take_better(best, best_i, v.z, base + 2);
        take_better(best, best_i, v.w, base + 3);
    }

    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, o);
        take_better(best, best_i, ov, oi);
    }
    if ((tid & 31) == 0) {
        s_val[tid >> 5] = best;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();

    if (tid < 32) {
        best = tid < SAMPLE_WARPS ? s_val[tid] : -INFINITY;
        best_i = tid < SAMPLE_WARPS ? s_idx[tid] : INT_MAX;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, o);
            take_better(best, best_i, ov, oi);
        }
        if (tid == 0) out[0] = best_i;
    }
}

void sample_argmax(const float* logits, int* out, int n, cudaStream_t stream) {
    sample_argmax_kernel<<<1, SAMPLE_THREADS, 0, stream>>>(logits, out, n / 4);
}
