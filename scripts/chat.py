import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.chat import Chat
from inference.model import Qwen3
from inference.tokenizer import QwenTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--max-seq", type=int, default=4096)
    args = ap.parse_args()

    tok = QwenTokenizer()
    model = Qwen3(max_seq=args.max_seq)
    chat = Chat(model, tok)
    print("Type a message. /reset starts a new chat, /quit exits.")

    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/reset":
            chat.reset()
            print("(new chat)")
            continue
        print("qwen> ", end="", flush=True)
        try:
            for token in chat.send(text, args.max_new):
                print(tok.decode([token]), end="", flush=True)
        except RuntimeError as e:
            print(f"[{e}]")
            continue
        print(f"\n[{model.cache.pos}/{model.cache.max_seq} tokens in cache]")


if __name__ == "__main__":
    main()
