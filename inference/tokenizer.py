from tokenizers import Tokenizer

from .weights import MODEL_DIR

EOS_ID = 151645


class QwenTokenizer:
    def __init__(self, model_dir=MODEL_DIR):
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def chat_prompt(self, user_text):
        text = (
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        return self.encode(text)
