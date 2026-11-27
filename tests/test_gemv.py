import torch
import torch.nn.functional as F
from common import get_tensor
from qwen_kernels import ops


def run(name):
    W = get_tensor(name)
    out_dim, in_dim = W.shape
    torch.manual_seed(0)
    x = torch.randn(in_dim, dtype=torch.float32, device="cuda")
    y = torch.empty(out_dim, dtype=torch.float32, device="cuda")
    ops.gemv(W, x, y)
    torch.cuda.synchronize()
    ref = F.linear(x, W.float())
    torch.testing.assert_close(y, ref, atol=1e-3, rtol=1e-4)
    del W, ref
    torch.cuda.empty_cache()


def test_attention_projections():
    for n in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        run(f"model.layers.0.self_attn.{n}.weight")


def test_mlp_projections():
    for n in ["gate_proj", "up_proj", "down_proj"]:
        run(f"model.layers.0.mlp.{n}.weight")


def test_lm_head():
    run("model.embed_tokens.weight")


if __name__ == "__main__":
    test_attention_projections()
    test_mlp_projections()
    test_lm_head()
    print("gemv OK")
