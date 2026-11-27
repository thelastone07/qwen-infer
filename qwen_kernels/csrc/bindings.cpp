#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <stdint.h>

void embedding_gather(const uint16_t* table, float* x, int token_id, int dim, cudaStream_t stream);
void rmsnorm(const float* x, const uint16_t* w, float* y, int rows, int dim, float eps, cudaStream_t stream);
void gemv(const uint16_t* W, const float* x, float* y, int in_dim, int out_dim, cudaStream_t stream);
void rope(float* q, float* k, int pos, float theta, int n_q_heads, int n_k_heads, int head_dim, cudaStream_t stream);
void kv_cache_append(const float* k, const float* v, float* k_cache, float* v_cache,
                     int pos, int n_kv_heads, int head_dim, int max_seq, cudaStream_t stream);
void attention_decode(const float* q, const float* k_cache, const float* v_cache, float* out,
                      int n_ctx, int max_seq, int n_q_heads, int n_kv_heads, cudaStream_t stream);
void silu_mul(const float* gate, const float* up, float* out, int n, cudaStream_t stream);
void residual_add(float* x, const float* y, int n, cudaStream_t stream);
void sample_argmax(const float* logits, int* out, int n, cudaStream_t stream);
void attention_decode(const float* q, const float* k_cache, const float* v_cache, float* out,
                      int n_ctx, int max_seq, int n_kv_heads, cudaStream_t stream);

static void check(const torch::Tensor& t, torch::ScalarType dtype, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

static const uint16_t* bf16_ptr(const torch::Tensor& t) {
    return reinterpret_cast<const uint16_t*>(t.data_ptr<at::BFloat16>());
}

static void embedding_gather_op(torch::Tensor table, torch::Tensor x, int64_t token_id) {
    check(table, torch::kBFloat16, "table");
    check(x, torch::kFloat32, "x");
    TORCH_CHECK(table.dim() == 2, "table must be [vocab, dim]");
    int dim = table.size(1);
    TORCH_CHECK(x.numel() == dim, "x must have dim elements");
    TORCH_CHECK(dim % 2 == 0 && dim / 2 <= 1024, "dim must be even and <= 2048");
    TORCH_CHECK(token_id >= 0 && token_id < table.size(0), "token_id out of range");
    embedding_gather(bf16_ptr(table), x.data_ptr<float>(), (int)token_id, dim,
                     c10::cuda::getCurrentCUDAStream().stream());
}

static void rmsnorm_op(torch::Tensor x, torch::Tensor w, torch::Tensor y, double eps) {
    check(x, torch::kFloat32, "x");
    check(w, torch::kBFloat16, "w");
    check(y, torch::kFloat32, "y");
    int dim = w.numel();
    int half = dim / 2;
    TORCH_CHECK(dim % 2 == 0 && half >= 64 && half <= 1024 && (half & (half - 1)) == 0,
                "dim/2 must be a power of 2 between 64 and 1024");
    TORCH_CHECK(x.numel() % dim == 0, "x size must be a multiple of dim");
    TORCH_CHECK(y.numel() == x.numel(), "y must match x in size");
    int rows = x.numel() / dim;
    rmsnorm(x.data_ptr<float>(), bf16_ptr(w), y.data_ptr<float>(), rows, dim, (float)eps,
            c10::cuda::getCurrentCUDAStream().stream());
}

static void gemv_op(torch::Tensor W, torch::Tensor x, torch::Tensor y) {
    check(W, torch::kBFloat16, "W");
    check(x, torch::kFloat32, "x");
    check(y, torch::kFloat32, "y");
    TORCH_CHECK(W.dim() == 2, "W must be [out, in]");
    int out_dim = W.size(0);
    int in_dim = W.size(1);
    TORCH_CHECK(in_dim % 8 == 0, "in_dim must be a multiple of 8");
    TORCH_CHECK(in_dim * sizeof(float) <= 48 * 1024, "in_dim too large for shared memory");
    TORCH_CHECK(x.numel() == in_dim, "x must have in_dim elements");
    TORCH_CHECK(y.numel() == out_dim, "y must have out_dim elements");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(W.data_ptr()) % 16 == 0, "W must be 16-byte aligned");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x must be 16-byte aligned");
    gemv(bf16_ptr(W), x.data_ptr<float>(), y.data_ptr<float>(), in_dim, out_dim,
         c10::cuda::getCurrentCUDAStream().stream());
}

static void rope_op(torch::Tensor q, torch::Tensor k, int64_t pos, double theta) {
    check(q, torch::kFloat32, "q");
    check(k, torch::kFloat32, "k");
    TORCH_CHECK(q.dim() == 2 && k.dim() == 2, "q and k must be [heads, head_dim]");
    TORCH_CHECK(q.size(1) == k.size(1), "q and k must have the same head_dim");
    int head_dim = q.size(1);
    TORCH_CHECK(head_dim % 2 == 0, "head_dim must be even");
    TORCH_CHECK(pos >= 0, "pos must be non-negative");
    rope(q.data_ptr<float>(), k.data_ptr<float>(), (int)pos, (float)theta, (int)q.size(0), (int)k.size(0),
         head_dim, c10::cuda::getCurrentCUDAStream().stream());
}

static void kv_cache_append_op(torch::Tensor k, torch::Tensor v, torch::Tensor k_cache,
                               torch::Tensor v_cache, int64_t pos) {
    check(k, torch::kFloat32, "k");
    check(v, torch::kFloat32, "v");
    check(k_cache, torch::kFloat32, "k_cache");
    check(v_cache, torch::kFloat32, "v_cache");
    TORCH_CHECK(k.dim() == 2 && v.sizes() == k.sizes(), "k and v must be [n_kv_heads, head_dim]");
    TORCH_CHECK(k_cache.dim() == 3 && v_cache.sizes() == k_cache.sizes(),
                "k_cache and v_cache must be [n_kv_heads, max_seq, head_dim]");
    TORCH_CHECK(k_cache.size(0) == k.size(0) && k_cache.size(2) == k.size(1),
                "cache shape does not match k");
    int max_seq = k_cache.size(1);
    TORCH_CHECK(pos >= 0 && pos < max_seq, "pos out of range for the cache");
    kv_cache_append(k.data_ptr<float>(), v.data_ptr<float>(), k_cache.data_ptr<float>(),
                    v_cache.data_ptr<float>(), (int)pos, (int)k.size(0), (int)k.size(1), max_seq,
                    c10::cuda::getCurrentCUDAStream().stream());
}

static void attention_decode_op(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                                torch::Tensor out, int64_t n_ctx) {
    check(q, torch::kFloat32, "q");
    check(k_cache, torch::kFloat32, "k_cache");
    check(v_cache, torch::kFloat32, "v_cache");
    check(out, torch::kFloat32, "out");
    TORCH_CHECK(k_cache.dim() == 3 && v_cache.sizes() == k_cache.sizes(),
                "k_cache and v_cache must be [n_kv_heads, max_seq, head_dim]");
    int n_kv_heads = k_cache.size(0);
    int max_seq = k_cache.size(1);
    TORCH_CHECK(k_cache.size(2) == 128, "head_dim must be 128");
    TORCH_CHECK(q.dim() == 2 && q.size(1) == 128 && q.size(0) % n_kv_heads == 0,
                "q must be [n_q_heads, 128] with n_q_heads a multiple of n_kv_heads");
    TORCH_CHECK(out.sizes() == q.sizes(), "out must match q in shape");
    TORCH_CHECK(n_ctx >= 1 && n_ctx <= max_seq, "n_ctx must be in [1, max_seq]");
    size_t smem = (8 * 128 + (size_t)n_ctx) * sizeof(float);
    TORCH_CHECK(smem <= 48 * 1024, "n_ctx too large for shared memory");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0, "q must be 16-byte aligned");
    attention_decode(q.data_ptr<float>(), k_cache.data_ptr<float>(), v_cache.data_ptr<float>(),
                     out.data_ptr<float>(), (int)n_ctx, max_seq, (int)q.size(0), n_kv_heads,
                     c10::cuda::getCurrentCUDAStream().stream());
}

static void silu_mul_op(torch::Tensor gate, torch::Tensor up, torch::Tensor out) {
    check(gate, torch::kFloat32, "gate");
    check(up, torch::kFloat32, "up");
    check(out, torch::kFloat32, "out");
    TORCH_CHECK(up.numel() == gate.numel() && out.numel() == gate.numel(), "gate, up and out must have the same size");
    TORCH_CHECK(gate.numel() % 4 == 0, "size must be a multiple of 4");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(gate.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(up.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "tensors must be 16-byte aligned");
    silu_mul(gate.data_ptr<float>(), up.data_ptr<float>(), out.data_ptr<float>(), (int)gate.numel(),
             c10::cuda::getCurrentCUDAStream().stream());
}

static void residual_add_op(torch::Tensor x, torch::Tensor y) {
    check(x, torch::kFloat32, "x");
    check(y, torch::kFloat32, "y");
    TORCH_CHECK(x.numel() == y.numel(), "x and y must have the same size");
    TORCH_CHECK(x.numel() % 4 == 0, "size must be a multiple of 4");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0, "tensors must be 16-byte aligned");
    residual_add(x.data_ptr<float>(), y.data_ptr<float>(), (int)x.numel(),
                 c10::cuda::getCurrentCUDAStream().stream());
}

static void sample_argmax_op(torch::Tensor logits, torch::Tensor out) {
    check(logits, torch::kFloat32, "logits");
    check(out, torch::kInt32, "out");
    TORCH_CHECK(logits.dim() == 1 && logits.numel() % 4 == 0, "logits must be 1D with a size that is a multiple of 4");
    TORCH_CHECK(out.numel() == 1, "out must have exactly one element");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0, "logits must be 16-byte aligned");
    sample_argmax(logits.data_ptr<float>(), out.data_ptr<int>(), (int)logits.numel(),
                  c10::cuda::getCurrentCUDAStream().stream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("embedding_gather", &embedding_gather_op, "embedding_gather(table, x_out, token_id)");
    m.def("rmsnorm", &rmsnorm_op, "rmsnorm(x, w, y_out, eps)");
    m.def("gemv", &gemv_op, "gemv(W, x, y_out)");
    m.def("rope", &rope_op, "rope(q, k, pos, theta) rotates q and k in place");
    m.def("kv_cache_append", &kv_cache_append_op, "kv_cache_append(k, v, k_cache, v_cache, pos)");
    m.def("attention_decode", &attention_decode_op, "attention_decode(q, k_cache, v_cache, out, n_ctx)");
    m.def("silu_mul", &silu_mul_op, "silu_mul(gate, up, out)");
    m.def("residual_add", &residual_add_op, "residual_add(x, y) computes x += y in place");
    m.def("sample_argmax", &sample_argmax_op, "sample_argmax(logits, out_int32) writes the argmax index");
}
