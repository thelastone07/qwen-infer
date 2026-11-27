import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import MODEL_DIR
from inference.model import Qwen3

PROMPT = "The capital of France is"


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    ids = tok(PROMPT, return_tensors="pt").input_ids
    print("prompt ids:", ids[0].tolist())

    model = Qwen3(max_seq=256)

    hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
    with torch.no_grad():
        ref = hf(ids).logits[0]
    del hf

    for t, token in enumerate(ids[0].tolist()):
        logits = model.forward(token).clone()
        torch.cuda.synchronize()
        want = ref[t].cuda()
        diff = (logits - want).abs().max().item()
        ours_top = torch.argmax(logits).item()
        ref_top = torch.argmax(want).item()
        print(f"pos {t}: max|diff|={diff:.4f} top ours={ours_top} ref={ref_top}")
        assert ours_top == ref_top, t

    print("next token:", repr(tok.decode([model.greedy()])))
    print("model OK")


if __name__ == "__main__":
    main()
