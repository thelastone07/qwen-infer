import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "Qwen3-1.7B"
sys.path.insert(0, str(ROOT))

_weight_map = json.load(open(MODEL_DIR / "model.safetensors.index.json"))["weight_map"]


def get_tensor(name, device="cuda"):
    with safe_open(MODEL_DIR / _weight_map[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name).to(device)
