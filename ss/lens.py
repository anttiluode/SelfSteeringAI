"""The offset-resolved J-lens (OffsetResolvedJspaceLens, runs/<model>/slices.pt), word directions, and the
z-scored readout the steerer listens with.

At 12 depths k (layer l = sl["layers"][k]) the lens holds the mean Jacobian d h_L / d h_l split by token offset
(bins 0 | 1 | 2-4 | 5-16 | 17-48 | 49-95). For a word w with readout row u_w (unembedding row x final-norm gain):
    now_w     = u_w J_0                       the push that most raises w as the very next token
    later_w   = u_w sum_{bins>=1} J_b         the push that most raises w over the next 1..95 tokens
    later⊥_w  = later_w minus its now_w part  (P35b's "later_perp": the later direction with no next-token pull)
    full_w    = now_w + later_w               the ordinary J-lens vector
Readout of a state h at depth k: s_w = <h, full_w(k)>. Raw scores carry a per-word offset (frequent words score
high everywhere), so the steerer uses z_w = (s_w - mu_w) / sd_w with mu, sd taken over a topic-balanced baseline
(all twelve topic paragraphs in ss/tasks.py): z says what is UNUSUALLY present, which is what a frame should hold.
"""
import torch

from .model_io import readout_vectors


def unit(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-12)


def load_slices(path):
    sl = torch.load(path, map_location="cpu")
    for key in ("JwA", "JwB", "Ju", "nA", "nB", "layers"):
        if key not in sl:
            raise ValueError(f"{path} has no '{key}': not an OffsetResolvedJspaceLens slices.pt")
    return sl


def nearest_depth(sl, frac, n_layers):
    """Index k of the lens depth whose layer is closest to frac * n_layers."""
    layers = [int(x) for x in sl["layers"]]
    return min(range(len(layers)), key=lambda k: abs(layers[k] - frac * n_layers))


class Lens:
    def __init__(self, model, sl, device):
        self.model, self.sl, self.dev = model, sl, device
        self.layers = [int(x) for x in sl["layers"]]
        self._J = {}

    def J(self, k, part):
        """(d, d) float32: 'now', 'later' or 'full' at depth k (weighted bins, halves A and B pooled)."""
        key = (k, part)
        if key not in self._J:
            sl = self.sl
            nA, nB = float(sl["nA"]), float(sl["nB"])
            Jw = (nA * sl["JwA"][k].float() + nB * sl["JwB"][k].float()) / (nA + nB)
            self._J[key] = {"now": Jw[0], "later": Jw[1:].sum(0), "full": Jw.sum(0)}[part].to(self.dev)
        return self._J[key]

    def dirs(self, k, ids):
        """dict now / later / later_perp / full -> (N, d) float32 raw word directions at depth k."""
        U = readout_vectors(self.model, torch.as_tensor(ids, device=self.model.device)).to(self.dev).float()
        now, later = U @ self.J(k, "now"), U @ self.J(k, "later")
        nu = unit(now)
        perp = later - (later * nu).sum(-1, keepdim=True) * nu
        return {"now": now, "later": later, "later_perp": perp, "full": now + later}

    def drop(self):
        self._J.clear()


def readout_words(tok, limit=30000, clean=False):
    """Single tokens that are a space plus 3-14 ASCII letters, lowest ids first (low id ~ common word).
    clean=True (v2) also drops code-like and acronym tokens: only all-lowercase or Capitalised words
    (no 'currentPlayer', 'iconName', 'LGBT', 'UEFA')."""
    ids, words, seen = [], [], set()
    for i in range(len(tok)):
        s = tok.decode([i])
        if s.startswith(" ") and s[1:].isascii() and s[1:].isalpha() and 3 <= len(s) - 1 <= 14:
            w = s[1:]
            if clean and not (w.islower() or (w[0].isupper() and w[1:].islower())):
                continue
            if w.lower() in seen:
                continue
            seen.add(w.lower())
            ids.append(i)
            words.append(w)
            if len(ids) >= limit:
                break
    return ids, words


class Reader:
    """The z-scored J-lens readout over a word list at one depth (the steerer's ear)."""

    def __init__(self, lens, k, ids, words):
        self.k, self.ids, self.words = k, list(ids), list(words)
        self.V = lens.dirs(k, self.ids)["full"].half()            # (N, d) on the lens device
        self.mu = torch.zeros(len(self.ids), device=self.V.device)
        self.sd = torch.ones(len(self.ids), device=self.V.device)
        self.index = {w.lower(): i for i, w in enumerate(self.words)}

    def raw(self, h):
        """h (..., d) -> (..., N) raw scores."""
        return h.float() @ self.V.float().T

    def fit_baseline(self, H):
        """H (n, d): states at the read layer over the baseline text. Sets mu, sd (sd floored at half its median,
        so a word that barely moves cannot get a huge z)."""
        S = self.raw(H.to(self.V.device))
        self.mu = S.mean(0)
        sd = S.std(0)
        self.sd = sd.clamp_min(0.5 * sd.median())

    def z(self, h):
        return (self.raw(h.to(self.V.device)) - self.mu) / self.sd

    def z_sub(self, h, idx):
        """h (B, d), idx (B, K) -> (B, K) z-scores of the chosen words only (cheap)."""
        V = self.V[idx].float()                                 # (B, K, d)
        s = torch.einsum("bkd,bd->bk", V, h.to(V.device).float())
        return (s - self.mu[idx]) / self.sd[idx]

    def frame(self, H, K=12):
        """The self-read frame: the K words with the highest mean z over the states H (n, d). Returns
        (idx list, weights list summing to 1, words, target = weighted mean z = the frame's own level)."""
        zm = self.z(H).mean(0)
        v, i = torch.topk(zm, K)
        w = v.clamp_min(1e-3)
        w = w / w.sum()
        target = float((w * v).sum())
        return [int(x) for x in i], [float(x) for x in w], [self.words[int(x)] for x in i], target
