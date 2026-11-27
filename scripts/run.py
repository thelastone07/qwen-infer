import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from inference.generate import decode, prefill
from inference.model import Qwen3
from inference.tokenizer import QwenTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--max-seq", type=int, default=4096)
    args = ap.parse_args()

    tok = QwenTokenizer()
    model = Qwen3(max_seq=args.max_seq)
    prompt_ids = tok.chat_prompt(args.prompt)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    prefill(model, prompt_ids)
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    n = 0
    for next_id in decode(model, args.max_new):
        n += 1
        print(tok.decode([next_id]), end="", flush=True)
    torch.cuda.synchronize()
    t2 = time.perf_counter()

    print()
    print(f"prefill: {len(prompt_ids)} tokens, {len(prompt_ids) / (t1 - t0):.1f} tok/s")
    print(f"decode:  {n} tokens, {n / (t2 - t1):.1f} tok/s")


if __name__ == "__main__":
    main()
