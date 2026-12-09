"""Setup shared by steer.py and chat.py: model + lens + the steerer's ear (z-scored readout) + its hand (push
directions), the baseline, and reading a frame from the model's own text."""
import json
import os

import torch

from . import engine as E
from . import lens as LZ
from . import tasks as T
from .model_io import build, enc, cut_at_stop, stop_ids, parts

CHANNELS = {"later": "later_perp", "now": "now", "full": "full"}


class Kit:
    """Everything the steerer needs for one model."""

    def __init__(self, model, tok, sl, a, say=print, cache_dir=None):
        self.model, self.tok, self.a, self.say = model, tok, a, say
        self.dev = next(model.parameters()).device
        nl = len(parts(model)[1])
        self.lens = LZ.Lens(model, sl, self.dev)
        self.k_steer = LZ.nearest_depth(sl, a.steer_frac, nl)
        self.k_read = LZ.nearest_depth(sl, a.read_frac, nl)
        self.l_steer, self.l_read = self.lens.layers[self.k_steer], self.lens.layers[self.k_read]
        ids, words = LZ.readout_words(tok, a.readout_words, clean=getattr(a, "clean_words", False))
        self.reader = LZ.Reader(self.lens, self.k_read, ids, words)
        self.stops = stop_ids(tok)
        bp = os.path.join(cache_dir, "baseline.pt") if cache_dir else None
        b = torch.load(bp) if bp and os.path.exists(bp) else None
        if b is not None and "hm_read" in b and len(b["mu"]) == len(ids):
            self.reader.mu, self.reader.sd, self.hbar = b["mu"].to(self.reader.V.device), \
                b["sd"].to(self.reader.V.device), b["hbar"]
            self.hm_read, self.hm_steer = b["hm_read"].to(self.dev), b["hm_steer"].to(self.dev)
        else:
            self._baseline()
            if bp:
                torch.save({"mu": self.reader.mu.cpu(), "sd": self.reader.sd.cpu(), "hbar": self.hbar,
                            "hm_read": self.hm_read.cpu(), "hm_steer": self.hm_steer.cpu()}, bp)
        self.engine = E.Engine(model, self.reader, self.l_steer, self.l_read, self.hbar, rho=a.rho, alpha=a.alpha)
        self.dirs_cache = {}
        say(f"  steer layer {self.l_steer} (depth {self.l_steer / nl:.2f}), read layer {self.l_read} "
            f"(depth {self.l_read / nl:.2f}), {len(ids)} readout words, mean |h| at the steer layer {self.hbar:.1f}")

    def _baseline(self):
        """mu, sd of the readout and mean |h| at the steer layer, over all twelve topic paragraphs (topic-balanced)."""
        Hr, Hs = [], []
        for t in T.TOPICS:
            ids, start = build(self.tok, T.USER, T.paragraph(t))
            Hr.append(E.states(self.model, ids, self.l_read)[start:])
            Hs.append(E.states(self.model, ids, self.l_steer)[start:])
        Hr, Hs = torch.cat(Hr), torch.cat(Hs)
        self.reader.fit_baseline(Hr)
        self.hbar = float(Hs.norm(dim=-1).mean())
        self.hm_read, self.hm_steer = Hr.mean(0).to(self.dev), Hs.mean(0).to(self.dev)

    # ------------------------------------------------------------------ frames
    def first_part(self, user, opener, n):
        """Unsteered start of the answer, cut after its last sentence end (if any after 15 tokens).
        Returns (prefix ids of user+opener, start of the assistant text, first-part token ids)."""
        ids, start = build(self.tok, user, opener)
        out = self.engine.run(ids, [E.Spec("none")], n)[0]["tokens"]
        out = cut_at_stop(out, self.stops)
        cut = None
        for i, t in enumerate(out):
            if i >= 15 and any(ch in self.tok.decode([t]) for ch in ".!?"):
                cut = i + 1
        return ids, start, out[:cut] if cut else out

    def read_frame(self, ids, start, K):
        """The self-read frame over the assistant's own text ids[start:]."""
        H = E.states(self.model, ids, self.l_read)[start:]
        fidx, fw, fwords, target = self.reader.frame(H, K)
        return {"fidx": fidx, "fw": fw, "words": fwords, "target": target}

    def geo_frame(self, ids, start):
        """v2: the frame as a direction. D_read = mean state over ids[start:] minus the topic-balanced baseline mean,
        at the read layer; D_steer the same at the steer layer (the no-rotation, ActAdd-style comparison)."""
        Dr = E.states(self.model, ids, self.l_read)[start:].mean(0) - self.hm_read
        Ds = E.states(self.model, ids, self.l_steer)[start:].mean(0) - self.hm_steer
        return Dr, Ds

    def word_z(self, ids, start, word):
        """(reader index, mean z over ids[start:]) of a word, or None if it is not a readout word."""
        i = self.reader.index.get(word.lower())
        if i is None:
            return None
        H = E.states(self.model, ids, self.l_read)[start:]
        return i, float(self.reader.z(H)[:, i].mean())

    # ------------------------------------------------------------------ pushes
    def push_vec(self, channel, fidx, fw):
        """unit( sum_i w_i unit(dir_i) ) at the steer depth, dir = later_perp / now / full of each frame word."""
        key = (channel, tuple(fidx))
        if key not in self.dirs_cache:
            wid = [self.reader.ids[i] for i in fidx]
            D = LZ.unit(self.lens.dirs(self.k_steer, wid)[CHANNELS[channel]])
            self.dirs_cache[key] = D
        D = self.dirs_cache[key]
        w = torch.tensor(fw, device=D.device, dtype=D.dtype)
        return LZ.unit((w[:, None] * D).sum(0))

    def spec(self, name, frame, channel="later", mode="closed", dose=0.2, vec=None, restore=None):
        v = vec if vec is not None else (self.push_vec(channel, frame["fidx"], frame["fw"]) if mode != "none"
                                          else None)
        return E.Spec(name, mode=mode, vec=v, g_max=dose, fidx=frame["fidx"], fw=frame["fw"],
                      target=frame["target"], restore=restore)

    def text(self, toks):
        return self.tok.decode(cut_at_stop(toks, self.stops))


def relay_heads(orl, tag, n=8):
    p = os.path.join(orl, "runs", tag, "p37.json")
    if os.path.exists(p):
        return [(int(m), int(h)) for m, h, *_ in json.load(open(p))["top_heads"][:n]], p
    return None, p


def random_heads(model, relay, seed=0):
    """As many heads as `relay`, from the same layers, not in `relay` (P37's layer-matched control)."""
    g = torch.Generator().manual_seed(seed)
    H = model.config.num_attention_heads
    out = []
    for m, _ in relay:
        while True:
            h = int(torch.randint(0, H, (1,), generator=g))
            if (m, h) not in relay and (m, h) not in out:
                out.append((m, h))
                break
    return out
