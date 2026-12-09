"""The self-steering loop: greedy generation on a frozen model, where each row may push its own frame into its own
residual stream every token, with a gain set by listening to what it has written.

One batch holds several conditions of the same item (same prefix, so no padding). For every steered row r there is a
clean TWIN row t: the same tokens (t is forced to copy r's choices), never pushed. The twin is the ear:
    presence_r(step) = sum_i w_i z_i(twin's state at the read layer, current position)
i.e. how strongly the frame shows in an unsteered reading of the text r has written so far. Reading the twin, not r
itself, keeps the steerer from hearing its own push (C2 in InnerSpeech2: "about to say" is not "was here").
The twin is also the source for restoring heads (P37's test, here during generation): with restore=[(layer, head)],
those heads' outputs in row r are replaced, at every generated position, by the twin's (= their no-push outputs).

Gain (fraction of hbar, the mean |h| at the steer layer):
    none    0
    open    g_max every token
    closed  g_max * clip(1 - p_ema / (rho * target), 0, 1)
where p_ema is an exponential average of presence over recent tokens (alpha) and target is the frame's own level when
it was read. A thermostat: push while the frame is fading from the text, ease off while it is there.

Timing: the gain for the token at position t uses presence read at position t-1 (the read layer is deeper than the
steer layer, so position t's own reading cannot exist yet). The prefix is run without its last token, then the last
prefix token is the first pushed position: every token the model writes comes out of a pushed position.
"""
from dataclasses import dataclass, field

import torch

from .model_io import parts, resid_module, out_tensor, replace_out, head_dim


@dataclass
class Spec:
    name: str
    mode: str = "none"                      # none | open | closed
    vec: torch.Tensor = None                # (d,) unit push direction
    g_max: float = 0.0                      # fraction of hbar
    fidx: list = field(default_factory=list)   # frame word indices in the reader
    fw: list = field(default_factory=list)     # frame weights
    target: float = 1.0
    restore: list = None                    # [(layer, head)] whose outputs are restored from the twin
    fdir: torch.Tensor = None               # (d,) geometric frame at the read layer (v2): presence =
    fmu: torch.Tensor = None                #   <h - fmu, fdir> / <fdir, fdir>  instead of word z-scores


class Engine:
    def __init__(self, model, reader, l_steer, l_read, hbar, rho=0.8, alpha=0.3):
        self.model, self.reader = model, reader
        self.l_steer, self.l_read, self.hbar = l_steer, l_read, float(hbar)
        self.rho, self.alpha = rho, alpha
        self.dev = next(model.parameters()).device

    @torch.no_grad()
    def run(self, prefix, specs, n_new):
        model, dev = self.model, self.dev
        d = model.config.hidden_size
        twin = {}
        R = len(specs)
        for i, s in enumerate(specs):
            if s.mode != "none" or s.restore:
                twin[i] = R
                R += 1
        B = R
        partner = {t: i for i, t in twin.items()}
        ear = [twin.get(i, i) for i in range(len(specs))]

        K = max([len(s.fidx) for s in specs] + [1])
        fidx = torch.zeros(len(specs), K, dtype=torch.long, device=self.reader.V.device)
        fw = torch.zeros(len(specs), K, device=self.reader.V.device)
        for i, s in enumerate(specs):
            if s.fidx:
                fidx[i, :len(s.fidx)] = torch.as_tensor(s.fidx)
                fw[i, :len(s.fw)] = torch.as_tensor(s.fw)
        geo = torch.tensor([s.fdir is not None for s in specs], device=dev)
        Fd = torch.zeros(len(specs), d, device=dev)
        Fm = torch.zeros(len(specs), d, device=dev)
        for i, s in enumerate(specs):
            if s.fdir is not None:
                Fd[i] = s.fdir.to(dev).float()
                Fm[i] = s.fmu.to(dev).float()
        self._geo = (geo, Fd, Fm)
        vec = torch.zeros(B, d, device=dev)
        for i, s in enumerate(specs):
            if s.vec is not None:
                vec[i] = s.vec.to(dev).float()
        gmax = torch.tensor([s.g_max for s in specs], device=dev)
        closed = torch.tensor([s.mode == "closed" for s in specs], device=dev)
        active = torch.tensor([s.mode != "none" for s in specs], device=dev)
        target = torch.tensor([max(s.target, 1e-3) for s in specs], device=dev)

        st = {"push": None, "h": None}

        def steer_hook(m, i, o):
            if st["push"] is None:
                return o
            h = out_tensor(o).clone()
            h[:, -1, :] = h[:, -1, :] + st["push"].to(h.dtype)
            return replace_out(o, h)

        def read_hook(m, i, o):
            st["h"] = out_tensor(o)[:, -1, :].float()

        hooks = [resid_module(model, self.l_steer).register_forward_hook(steer_hook),
                 resid_module(model, self.l_read).register_forward_hook(read_hook)]
        dh = head_dim(model)
        by_layer = {}
        for i, s in enumerate(specs):
            for (m, h) in (s.restore or []):
                by_layer.setdefault(int(m), []).append((i, twin[i], int(h)))
        layers = parts(model)[1]
        for m, lst in by_layer.items():
            def pre(mod, args, lst=lst):
                if st["push"] is None:
                    return None
                x = args[0].clone()
                for r, t, h in lst:
                    x[r, :, h * dh:(h + 1) * dh] = x[t, :, h * dh:(h + 1) * dh]
                return (x,) + tuple(args[1:])
            hooks.append(layers[m].self_attn.o_proj.register_forward_pre_hook(pre))

        out = [{"tokens": [], "gain": [], "presence": []} for _ in specs]
        try:
            ids = torch.tensor([prefix] * B, device=dev)
            res, past = fwd(model, ids[:, :-1], None)
            cur = ids[:, -1:]
            p_ema = None
            for step in range(n_new):
                p = self._presence(st["h"], ear, fidx, fw)
                p_ema = p if p_ema is None else self.alpha * p + (1 - self.alpha) * p_ema
                g = torch.where(closed, gmax * (1 - p_ema / (self.rho * target)).clamp(0, 1), gmax)
                g = torch.where(active, g, torch.zeros_like(g))
                push = torch.zeros(B, d, device=dev)
                push[:len(specs)] = (g * self.hbar)[:, None] * vec[:len(specs)]
                st["push"] = push
                res, past = fwd(model, cur, past)
                nxt = res.logits[:, -1, :].argmax(-1)
                for t, i in partner.items():
                    nxt[t] = nxt[i]
                for i in range(len(specs)):
                    out[i]["tokens"].append(int(nxt[i]))
                    out[i]["gain"].append(float(g[i]))
                    out[i]["presence"].append(float(p[i]))
                cur = nxt[:, None]
        finally:
            for h in hooks:
                h.remove()
        return out

    def _presence(self, h, ear, fidx, fw):
        he = h[ear]
        p = (self.reader.z_sub(he, fidx) * fw).sum(1).to(self.dev)         # word frames (v1)
        geo, Fd, Fm = self._geo
        if bool(geo.any()):
            pg = ((he.to(self.dev) - Fm) * Fd).sum(1) / (Fd * Fd).sum(1).clamp_min(1e-12)
            p = torch.where(geo, pg, p)
        return p


_CACHE_KW = None


def fwd(model, ids, past):
    """One cached forward; works with the old (past_key_values) and new (cache) transformers argument names."""
    global _CACHE_KW
    if _CACHE_KW is None:
        import inspect
        _CACHE_KW = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    kw = {} if past is None else {_CACHE_KW: past}
    res = model(input_ids=ids, use_cache=True, **kw)
    nxt = res.get("cache", None)
    if nxt is None:
        nxt = res.past_key_values
    return res, nxt


@torch.no_grad()
def states(model, ids, layer, positions=None):
    """h_layer (n, d) float32 at the given positions of one sequence (all positions if None)."""
    st = {}
    hk = resid_module(model, layer).register_forward_hook(lambda m, i, o: st.__setitem__("h", out_tensor(o)[0]))
    try:
        model(input_ids=torch.tensor([ids], device=next(model.parameters()).device), use_cache=False)
    finally:
        hk.remove()
    h = st["h"].float()
    return h if positions is None else h[positions]
