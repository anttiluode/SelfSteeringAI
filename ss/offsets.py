"""(Copied from anttiluode/OffsetResolvedJspaceLens ol/offsets.py via InnerSpeech2; used here only to build a lens for the
tiny CPU test models. The real runs load the lens that repo already extracted, runs/<model>/slices.pt.)

The offset-resolved J-lens.

The broad J-lens of MathematicalQualiaClaude2 (passages of T = 144 tokens, sources p = 16..143) is
    J_l = E_p  sum_{tau >= 0}  d h_{L, p+tau} / d h_{l, p}
i.e. a word's lens vector adds up its pull on the output NOW (tau = 0, the next token) and at every
LATER position (tau >= 1). Here the same Jacobian is split by tau into bins:
    tau = 0 | 1 | 2-4 | 5-16 | 17-48 | 49-95
Two versions of each bin are kept:
    weighted    sum_{tau in bin} w_tau m_tau,   w_tau = (128 - tau) / 128
                (its share of the ORIGINAL broad lens, which has fewer sources at long offsets)
    unweighted  sum_{tau in bin} m_tau           (divide by the bin width: average pull per position)
where m_tau = E_c d h_{L, t} / d h_{l, t - tau} is the mean Jacobian at offset tau. Offsets above 95
are left out; they carry about 6% of the broad lens's weight (the sanity check reports how close the
sum of the slices comes to the broad lens).

One backward pass from one output position t gives every offset at once: a cotangent e_i on h_{L,t}
(one row i of the identity per batch row) lands on h_{l, t - tau} for all tau and all layers. Each
context = (passage, output position t); t in {111, 143}, so tau <= 95 always reaches a source >= 16.
"""
import os
import time

import torch

BINS = [(0, 0), (1, 1), (2, 4), (5, 16), (17, 48), (49, 95)]
BIN_NAMES = ["now(0)", "1", "2-4", "5-16", "17-48", "49-95"]
TAU_MAX = 95
TOUTS = (111, 143)
BROAD_SOURCES = 128          # sources 16..143 in the broad lens


def broad_weight(tau):
    return max(0.0, (BROAD_SOURCES - tau) / BROAD_SOURCES)


def weight_matrix(tout, T, device):
    """(2 * nbins, T): rows 0..nb-1 weighted bins, rows nb..2nb-1 unweighted, as functions of the
    SOURCE position s (tau = tout - s)."""
    nb = len(BINS)
    W = torch.zeros(2 * nb, T)
    for b, (lo, hi) in enumerate(BINS):
        for tau in range(lo, hi + 1):
            s = tout - tau
            if 0 <= s < T:
                W[b, s] = broad_weight(tau)
                W[nb + b, s] = 1.0
    return W.to(device)


def contexts(n_passages, touts=TOUTS):
    """Passage-major list of (passage index, output position); even passages are half A."""
    return [(p, t) for p in range(n_passages) for t in touts]


def extract(model, ctx_ids, depth_layers, rows=16, touts=TOUTS, ckpt=None, log=print, save_every=4):
    """Returns (acc_tot, acc_A, n_tot, n_A): CPU float32 tensors of shape (n_depths, 2*nbins, d, d),
    SUMS over contexts. acc[k, j] row i = sum over contexts of the row-i Jacobian slice j at depth k.
    Half A = even passages. Resumes from `ckpt` if it exists."""
    from .model_io import parts, out_tensor
    base, layers, emb, _, _ = parts(model)
    dev = next(model.parameters()).device
    d = model.config.hidden_size
    nb2 = 2 * len(BINS)
    K = len(depth_layers)
    ctxs = [(p, t) for p, t in contexts(len(ctx_ids), touts) if t < len(ctx_ids[p])]
    start, n_tot, n_A = 0, 0, 0
    acc_tot = acc_A = None
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt)
        acc_tot, acc_A, start, n_tot, n_A = st["tot"], st["A"], st["done"], st["n"], st["nA"]
        log(f"    resumed from {ckpt}: {start}/{len(ctxs)} contexts done")
    if acc_tot is None:
        acc_tot = torch.zeros(K, nb2, d, d)
        acc_A = torch.zeros(K, nb2, d, d)
    outs = []
    hooks = [lay.register_forward_hook(lambda m, i, o: outs.append(out_tensor(o))) for lay in layers]
    t0 = time.time()
    best, slow = None, 0
    try:
        for ci in range(start, len(ctxs)):
            p, tout = ctxs[ci]
            ids = torch.tensor([ctx_ids[p][:tout + 1]], device=dev)
            with torch.no_grad():
                e = emb(ids)
            T = e.shape[1]
            W = weight_matrix(tout, T, dev)
            i0 = 0
            while i0 < d:
                r = min(rows, d - i0)
                tp = time.time()
                try:
                    x = e.expand(r, T, d).clone().requires_grad_(True)
                    outs.clear()
                    base(inputs_embeds=x, use_cache=False)
                    hs = [x] + outs[:-1]
                    idx = torch.arange(r, device=dev)
                    loss = outs[-1][idx, tout, i0 + idx].float().sum()
                    grads = torch.autograd.grad(loss, [hs[l] for l in depth_layers])
                    sums = [torch.einsum("rtd,ct->crd", g.float(), W).cpu() for g in grads]
                except torch.cuda.OutOfMemoryError:
                    outs.clear()
                    torch.cuda.empty_cache()
                    if rows <= 1:
                        raise
                    rows = max(1, rows // 2)
                    log(f"    out of GPU memory: rows per pass -> {rows} (same result, more passes)")
                    continue
                outs.clear()
                for k, sk in enumerate(sums):
                    acc_tot[k, :, i0:i0 + r, :] += sk
                    if p % 2 == 0:
                        acc_A[k, :, i0:i0 + r, :] += sk
                i0 += r
                # Watchdog: on Windows a GPU that runs out of its own memory silently borrows system RAM
                # and gets ~40x slower. Rows per pass do not change the result, only memory and speed,
                # so if a pass is far slower per row than the best seen, halve the rows.
                per_row = (time.time() - tp) / r
                best = per_row if best is None else min(best, per_row)
                slow = slow + 1 if per_row > 4 * best else 0
                if slow >= 3 and rows > 2:
                    rows //= 2
                    slow = 0
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    log(f"    passes became {per_row / best:.0f}x slower per row than the best so far "
                        f"(GPU memory spilling into system RAM, or another program using the GPU): rows per "
                        f"pass -> {rows}. Same result. Closing other GPU programs helps.")
            n_tot += 1
            n_A += int(p % 2 == 0)
            done = ci + 1
            el = (time.time() - t0) / 60
            eta = el / (done - start) * (len(ctxs) - done)
            log(f"    context {done}/{len(ctxs)} (passage {p}, output position {tout})  "
                f"{el:.1f} min this session, eta {eta:.0f} min, rows per pass {rows}")
            if ckpt and (done % save_every == 0 or done == len(ctxs)):
                torch.save({"tot": acc_tot, "A": acc_A, "done": done, "n": n_tot, "nA": n_A}, ckpt + ".tmp")
                os.replace(ckpt + ".tmp", ckpt)
    finally:
        for h in hooks:
            h.remove()
    return acc_tot, acc_A, n_tot, n_A
