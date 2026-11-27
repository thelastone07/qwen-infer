from qwen_kernels import ops

from .kv_cache import KVCache, Buffers, N_LAYERS
from .weights import load_weights

EPS = 1e-6
ROPE_THETA = 1000000.0


class Qwen3:
    def __init__(self, weights=None, max_seq=4096):
        w = weights if weights is not None else load_weights()
        self.embed = w["model.embed_tokens.weight"]
        self.head = w["lm_head.weight"]
        self.final_norm = w["model.norm.weight"]
        self.layers = []
        for i in range(N_LAYERS):
            p = f"model.layers.{i}."
            self.layers.append({
                "ln1": w[p + "input_layernorm.weight"],
                "q_proj": w[p + "self_attn.q_proj.weight"],
                "k_proj": w[p + "self_attn.k_proj.weight"],
                "v_proj": w[p + "self_attn.v_proj.weight"],
                "q_norm": w[p + "self_attn.q_norm.weight"],
                "k_norm": w[p + "self_attn.k_norm.weight"],
                "o_proj": w[p + "self_attn.o_proj.weight"],
                "ln2": w[p + "post_attention_layernorm.weight"],
                "gate_proj": w[p + "mlp.gate_proj.weight"],
                "up_proj": w[p + "mlp.up_proj.weight"],
                "down_proj": w[p + "mlp.down_proj.weight"],
            })
        self.cache = KVCache(max_seq)
        self.buf = Buffers()
        self.attn_flat = self.buf.attn.view(-1)
        self.q_flat = self.buf.q.view(-1)
        self.k_flat = self.buf.k.view(-1)
        self.v_flat = self.buf.v.view(-1)

    def forward(self, token_id):
        b = self.buf
        cache = self.cache
        pos = cache.pos
        assert pos < cache.max_seq, "KV cache is full"

        ops.embedding_gather(self.embed, b.x, token_id)

        for i, L in enumerate(self.layers):
            ops.rmsnorm(b.x, L["ln1"], b.xn, EPS)
            ops.gemv(L["q_proj"], b.xn, self.q_flat)
            ops.gemv(L["k_proj"], b.xn, self.k_flat)
            ops.gemv(L["v_proj"], b.xn, self.v_flat)
            ops.rmsnorm(b.q, L["q_norm"], b.qn, EPS)
            ops.rmsnorm(b.k, L["k_norm"], b.kn, EPS)
            ops.rope(b.qn, b.kn, pos, ROPE_THETA)
            ops.kv_cache_append(b.kn, b.v, cache.k(i), cache.v(i), pos)
            ops.attention_decode(b.qn, cache.k(i), cache.v(i), b.attn, pos + 1)
            ops.gemv(L["o_proj"], self.attn_flat, b.o)
            ops.residual_add(b.x, b.o)

            ops.rmsnorm(b.x, L["ln2"], b.xn, EPS)
            ops.gemv(L["gate_proj"], b.xn, b.gate)
            ops.gemv(L["up_proj"], b.xn, b.up)
            ops.silu_mul(b.gate, b.up, b.gate)
            ops.gemv(L["down_proj"], b.gate, b.down)
            ops.residual_add(b.x, b.down)

        ops.rmsnorm(b.x, self.final_norm, b.xn, EPS)
        ops.gemv(self.head, b.xn, b.logits)
        cache.pos += 1
        return b.logits

    def greedy(self):
        ops.sample_argmax(self.buf.logits, self.buf.token)
        return int(self.buf.token.item())

    def reset(self):
        self.cache.reset()
