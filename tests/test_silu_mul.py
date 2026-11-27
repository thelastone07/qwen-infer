import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen_kernels import ops

N = 6144


def test_silu_mul():
    torch.manual_seed(0)
    for scale in [1.0, 5.0, 30.0]:
        gate = torch.randn(N, dtype=torch.float32, device="cuda") * scale
        up = torch.randn(N, dtype=torch.float32, device="cuda")
        out = torch.empty_like(gate)
        ops.silu_mul(gate, up, out)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, F.silu(gate) * up, atol=1e-5, rtol=1e-5)


def test_in_place():
    torch.manual_seed(1)
    gate = torch.randn(N, dtype=torch.float32, device="cuda")
    up = torch.randn(N, dtype=torch.float32, device="cuda")
    ref = F.silu(gate) * up
    ops.silu_mul(gate, up, gate)
    torch.cuda.synchronize()
    torch.testing.assert_close(gate, ref, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    test_silu_mul()
    test_in_place()
    print("silu_mul OK")
