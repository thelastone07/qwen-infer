import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from common import get_tensor
from qwen_kernels import ops

EPS = 1e-6


def reference(x, w):
    norm = Qwen3RMSNorm(w.numel(), eps=EPS).cuda()
    norm.weight.data = w.float()
    return norm(x)


def run(name, shape):
    w = get_tensor(name)
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    ops.rmsnorm(x, w, y, EPS)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, reference(x, w), atol=1e-5, rtol=1e-4)


def test_layer_norm():
    run("model.layers.0.input_layernorm.weight", (2048,))
    run("model.layers.0.post_attention_layernorm.weight", (2048,))
    run("model.norm.weight", (2048,))


def test_q_norm():
    run("model.layers.0.self_attn.q_norm.weight", (16, 128))


def test_k_norm():
    run("model.layers.0.self_attn.k_norm.weight", (8, 128))


if __name__ == "__main__":
    test_layer_norm()
    test_q_norm()
    test_k_norm()
    print("rmsnorm OK")
