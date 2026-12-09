"""A tiny random Qwen3, a word-level tokenizer and a lens extracted from it: plumbing checks on CPU, no meaning."""
import re

import numpy as np
import torch

from . import tasks as T


class FakeTok:
    """Every ' word', digit, punctuation mark and newline run is one token."""

    def __init__(self, vocab_size, seed_words=()):
        self.re = re.compile(r" ?[A-Za-z]+| ?\d| ?[^\sA-Za-z\d]|\s+")
        self.V = vocab_size
        self.s2i, self.i2s = {}, {}
        for w in seed_words:
            self._id(w)

    def _id(self, s):
        if s not in self.s2i:
            if len(self.s2i) < self.V:
                i = len(self.s2i)
                self.s2i[s] = i
                self.i2s[i] = s
            else:
                return hash(s) % self.V
        return self.s2i[s]

    def encode(self, s, add_special_tokens=False):
        return [self._id(p) for p in self.re.findall(s)]

    def decode(self, ids):
        return "".join(self.i2s.get(int(i), f"<{int(i)}>") for i in ids)

    def __len__(self):
        return self.V


def setup(seed=0, vocab=900, d=32, L=8, Hn=4):
    import transformers
    from .offsets import extract
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=vocab, hidden_size=d, intermediate_size=2 * d, num_hidden_layers=L,
                                   num_attention_heads=Hn, num_key_value_heads=Hn // 2,
                                   max_position_embeddings=1024, head_dim=d // Hn)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    text = " ".join([T.USER, T.judge_prompt("x", "a", "b")] + [T.opener(t) + " " + T.paragraph(t) + " " + T.label(t)
                                                                 for t in T.TOPICS])
    seeds = []
    for p in re.findall(r" ?[A-Za-z]+", text):
        for s in (p if p.startswith(" ") else " " + p, p.strip()):
            if s not in seeds:
                seeds.append(s)
    tok = FakeTok(vocab, seeds)
    g = np.random.default_rng(seed)
    ctx = [list(map(int, g.integers(0, vocab, 144))) for _ in range(4)]
    depths = np.round(np.linspace(0.10, 0.95, 12), 3)
    layers = [int(round(f * (L - 1))) for f in depths]
    tot, A, n, nA = extract(model, ctx, layers, rows=16, log=lambda s: None)
    nb = 6
    sl = {"JwA": (A[:, :nb] / nA).half(), "JwB": ((tot[:, :nb] - A[:, :nb]) / (n - nA)).half(),
          "Ju": (tot[:, nb:] / n).half(), "nA": nA, "nB": n - nA, "layers": layers}
    relay = [(3, 1), (4, 0), (4, 2), (5, 3), (5, 1), (6, 0), (6, 2), (7, 1)]
    return model, tok, sl, relay
