from pathlib import Path

import torch
from safetensors import safe_open

MODEL_DIR = Path(__file__).resolve().parent.parent / "Qwen3-1.7B"


def load_weights(model_dir=MODEL_DIR, device="cuda"):
    weights = {}
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(shard, framework="pt", device=device) as f:
            for name in f.keys():
                weights[name] = f.get_tensor(name)

    for name, tensor in weights.items():
        assert tensor.dtype == torch.bfloat16, f"{name} is {tensor.dtype}, expected bfloat16"
        assert tensor.is_contiguous(), name

    embed = weights["model.embed_tokens.weight"]
    head = weights.get("lm_head.weight")
    if head is not None and head.shape == embed.shape and torch.equal(head, embed):
        weights["lm_head.weight"] = embed
    return weights
