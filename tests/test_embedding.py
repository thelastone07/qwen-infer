import torch
from common import get_tensor
from qwen_kernels import ops


def test_embedding():
    table = get_tensor("model.embed_tokens.weight")
    dim = table.size(1)
    for token_id in [0, 1, 1000, 151643, table.size(0) - 1]:
        x = torch.empty(dim, dtype=torch.float32, device="cuda")
        ops.embedding_gather(table, x, token_id)
        torch.cuda.synchronize()
        assert torch.equal(x, table[token_id].float()), token_id


if __name__ == "__main__":
    test_embedding()
    print("embedding OK")
