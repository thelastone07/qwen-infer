from .tokenizer import EOS_ID


def prefill(model, prompt_ids, reset=True):
    if reset:
        model.reset()
    for token in prompt_ids:
        model.forward(token)


def decode(model, max_new_tokens=256):
    for _ in range(max_new_tokens):
        if model.cache.pos >= model.cache.max_seq:
            return
        next_id = model.greedy()
        if next_id == EOS_ID:
            return
        yield next_id
        model.forward(next_id)


def generate(model, prompt_ids, max_new_tokens=256):
    prefill(model, prompt_ids)
    yield from decode(model, max_new_tokens)
