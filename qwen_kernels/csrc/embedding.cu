#include <cuda_runtime.h>
#include <stdint.h>

__global__ void embedding_gather_kernel(const uint16_t* __restrict__ table,
                                        float* __restrict__ x,
                                        int token_id) {
    const uint32_t* row = reinterpret_cast<const uint32_t*>(table + (size_t)token_id * (2 * blockDim.x));

    uint32_t packed = row[threadIdx.x];
    float lo = __uint_as_float(packed << 16);
    float hi = __uint_as_float(packed & 0xFFFF0000u);

    reinterpret_cast<float2*>(x)[threadIdx.x] = make_float2(lo, hi);
}

void embedding_gather(const uint16_t* table, float* x, int token_id, int dim,
                      cudaStream_t stream = 0) {
    embedding_gather_kernel<<<1, dim / 2, 0, stream>>>(table, x, token_id);
}
