import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen_kernels import ops

N_Q, N_KV, HEAD_DIM, MAX_SEQ = 16, 8, 128, 4096


def reference(q, k_cache, v_cache, n_ctx):
    K = k_cache[:, :n_ctx].repeat_interleave(N_Q // N_KV, dim=0)
    V = v_cache[:, :n_ctx].repeat_interleave(N_Q // N_KV, dim=0)
    scores = torch.einsum("hd,htd->ht", q, K) / math.sqrt(HEAD_DIM)
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("ht,htd->hd", probs, V)


def run(n_ctx):
    torch.manual_seed(n_ctx)
    q = torch.randn(N_Q, HEAD_DIM, dtype=torch.float32, device="cuda")
    k_cache = torch.randn(N_KV, MAX_SEQ, HEAD_DIM, dtype=torch.float32, device="cuda")
    v_cache = torch.randn(N_KV, MAX_SEQ, HEAD_DIM, dtype=torch.float32, device="cuda")
    out = torch.empty(N_Q, HEAD_DIM, dtype=torch.float32, device="cuda")
    ops.attention_decode(q, k_cache, v_cache, out, n_ctx)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, reference(q, k_cache, v_cache, n_ctx), atol=1e-4, rtol=1e-4)


def test_attention():
    for n_ctx in [1, 2, 7, 100, 1000, 4096]:
        run(n_ctx)


if __name__ == "__main__":
    test_attention()
    print("attention OK")
