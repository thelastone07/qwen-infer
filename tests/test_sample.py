import torch
import torch.nn.functional as F
from common import get_tensor
from qwen_kernels import ops

VOCAB = 151936


def argmax(logits):
    out = torch.empty(1, dtype=torch.int32, device="cuda")
    ops.sample_argmax(logits, out)
    torch.cuda.synchronize()
    return out.item()


def test_random():
    for seed in range(20):
        torch.manual_seed(seed)
        logits = torch.randn(VOCAB, dtype=torch.float32, device="cuda") * 5
        assert argmax(logits) == torch.argmax(logits).item(), seed


def test_positions():
    for idx in [0, 1, 31, 32, 1023, 1024, 4095, 100000, VOCAB - 1]:
        logits = torch.randn(VOCAB, dtype=torch.float32, device="cuda")
        logits[idx] = 1000.0
        assert argmax(logits) == idx, idx


def test_ties_pick_lowest_index():
    logits = torch.zeros(VOCAB, dtype=torch.float32, device="cuda")
    logits[[5000, 100000, 151935]] = 10.0
    assert argmax(logits) == 5000
    logits[[7, 1031]] = 20.0
    assert argmax(logits) == 7
    assert argmax(torch.zeros(VOCAB, dtype=torch.float32, device="cuda")) == 0


def test_negative_logits():
    logits = -100.0 - torch.rand(VOCAB, dtype=torch.float32, device="cuda")
    assert argmax(logits) == torch.argmax(logits).item()


def test_real_logits():
    W = get_tensor("model.embed_tokens.weight")
    torch.manual_seed(0)
    x = torch.randn(2048, dtype=torch.float32, device="cuda")
    logits = torch.empty(VOCAB, dtype=torch.float32, device="cuda")
    ops.gemv(W, x, logits)
    ref = F.linear(x, W.float())
    assert argmax(logits) == torch.argmax(ref).item()


if __name__ == "__main__":
    test_random()
    test_positions()
    test_ties_pick_lowest_index()
    test_negative_logits()
    test_real_logits()
    print("sample OK")
