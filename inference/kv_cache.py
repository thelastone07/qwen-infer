import torch

N_LAYERS = 28
N_KV_HEADS = 8
N_Q_HEADS = 16
HEAD_DIM = 128
HIDDEN = 2048
INTERMEDIATE = 6144
VOCAB = 151936


class KVCache:
    def __init__(self, max_seq=4096, device="cuda"):
        self.max_seq = max_seq
        self.data = torch.zeros(N_LAYERS, 2, N_KV_HEADS, max_seq, HEAD_DIM,
                                dtype=torch.float32, device=device)
        self.pos = 0

    def k(self, layer):
        return self.data[layer, 0]

    def v(self, layer):
        return self.data[layer, 1]

    def reset(self):
        self.pos = 0


class Buffers:
    def __init__(self, device="cuda"):
        f32 = dict(dtype=torch.float32, device=device)
        self.x = torch.empty(HIDDEN, **f32)
        self.xn = torch.empty(HIDDEN, **f32)
        self.q = torch.empty(N_Q_HEADS, HEAD_DIM, **f32)
        self.qn = torch.empty(N_Q_HEADS, HEAD_DIM, **f32)
        self.k = torch.empty(N_KV_HEADS, HEAD_DIM, **f32)
        self.kn = torch.empty(N_KV_HEADS, HEAD_DIM, **f32)
        self.v = torch.empty(N_KV_HEADS, HEAD_DIM, **f32)
        self.attn = torch.empty(N_Q_HEADS, HEAD_DIM, **f32)
        self.o = torch.empty(HIDDEN, **f32)
        self.gate = torch.empty(INTERMEDIATE, **f32)
        self.up = torch.empty(INTERMEDIATE, **f32)
        self.down = torch.empty(HIDDEN, **f32)
        self.logits = torch.empty(VOCAB, **f32)
        self.token = torch.empty(1, dtype=torch.int32, device=device)
