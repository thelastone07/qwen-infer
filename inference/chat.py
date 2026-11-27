from .generate import decode, prefill
from .tokenizer import QwenTokenizer


class Chat:
    def __init__(self, model, tokenizer=None):
        self.model = model
        self.tok = tokenizer or QwenTokenizer()
        self.started = False

    def reset(self):
        self.model.reset()
        self.started = False

    def send(self, text, max_new_tokens=256):
        new_ids = self.tok.chat_prompt(text)
        if self.started:
            new_ids = self.tok.encode("<|im_end|>\n") + new_ids
        cache = self.model.cache
        if cache.pos + len(new_ids) >= cache.max_seq:
            raise RuntimeError("KV cache is full, call reset()")
        prefill(self.model, new_ids, reset=not self.started)
        self.started = True
        for token in decode(self.model, max_new_tokens):
            yield token

    def reply(self, text, max_new_tokens=256):
        ids = list(self.send(text, max_new_tokens))
        return self.tok.decode(ids)
