import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen_kernels import ops


def test_residual_add():
    torch.manual_seed(0)
    for n in [4, 2048, 6144, 4100 * 4]:
        x = torch.randn(n, dtype=torch.float32, device="cuda")
        y = torch.randn(n, dtype=torch.float32, device="cuda")
        ref = x + y
        y_before = y.clone()
        ops.residual_add(x, y)
        torch.cuda.synchronize()
        assert torch.equal(x, ref), n
        assert torch.equal(y, y_before), n


if __name__ == "__main__":
    test_residual_add()
    print("residual_add OK")
