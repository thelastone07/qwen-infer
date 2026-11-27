import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen_kernels import ops

LAYERS, HEADS, MAX_SEQ, DIM = 3, 8, 64, 128


def test_kv_cache_append():
    torch.manual_seed(0)
    cache = torch.zeros(LAYERS, 2, HEADS, MAX_SEQ, DIM, dtype=torch.float32, device="cuda")
    ref = torch.zeros_like(cache)

    for layer, pos in [(0, 0), (1, 0), (1, 1), (1, 5), (2, 63), (0, 17)]:
        k = torch.randn(HEADS, DIM, dtype=torch.float32, device="cuda")
        v = torch.randn(HEADS, DIM, dtype=torch.float32, device="cuda")
        ops.kv_cache_append(k, v, cache[layer, 0], cache[layer, 1], pos)
        ref[layer, 0, :, pos, :] = k
        ref[layer, 1, :, pos, :] = v

    torch.cuda.synchronize()
    assert torch.equal(cache, ref)


def test_pos_out_of_range():
    cache = torch.zeros(1, 2, HEADS, MAX_SEQ, DIM, dtype=torch.float32, device="cuda")
    k = torch.zeros(HEADS, DIM, dtype=torch.float32, device="cuda")
    try:
        ops.kv_cache_append(k, k, cache[0, 0], cache[0, 1], MAX_SEQ)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError for pos == max_seq")


if __name__ == "__main__":
    test_kv_cache_append()
    test_pos_out_of_range()
    print("kv_cache OK")
