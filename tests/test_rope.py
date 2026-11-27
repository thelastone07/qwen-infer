import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb
from common import MODEL_DIR
from qwen_kernels import ops

N_Q, N_K, HEAD_DIM = 16, 8, 128


def run(pos):
    config = Qwen3Config.from_pretrained(MODEL_DIR)
    rotary = Qwen3RotaryEmbedding(config).cuda()
    torch.manual_seed(pos)
    q = torch.randn(N_Q, HEAD_DIM, dtype=torch.float32, device="cuda")
    k = torch.randn(N_K, HEAD_DIM, dtype=torch.float32, device="cuda")

    position_ids = torch.tensor([[pos]], device="cuda")
    cos, sin = rotary(q, position_ids)
    q_ref, k_ref = apply_rotary_pos_emb(q.view(1, N_Q, 1, HEAD_DIM), k.view(1, N_K, 1, HEAD_DIM), cos, sin)

    ops.rope(q, k, pos, config.rope_parameters["rope_theta"])
    torch.cuda.synchronize()
    torch.testing.assert_close(q, q_ref.view(N_Q, HEAD_DIM), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(k, k_ref.view(N_K, HEAD_DIM), atol=1e-4, rtol=1e-4)


def test_rope():
    for pos in [0, 1, 7, 100, 4096, 30000]:
        run(pos)


if __name__ == "__main__":
    test_rope()
    print("rope OK")
