"""The layer-to-layer rotation (MathematicalQualiaClaude2 P22/P23; Murphy & Brostow 2026, Eq. 8), used to carry
the model's own frame from the read layer down to the steer layer without going through words.

R is the orthogonal Procrustes map from unit J-lens vectors at the read depth to unit vectors at the steer depth,
fitted on words that never occur in any topic text (vectors centred over the fit vocabulary, as in Murphy & Brostow):
    U S V^T = A^T B,   R = U V^T,   A R ~ B     (rows of A, B = centred unit lens vectors of the fit words)
Target channel: 'full' (MQC2's exact map), 'later_perp' (read the whole lens at 15, write the later part at 9) or
'now'. Because R is orthogonal it preserves every pairing (Murphy & Brostow Eq. 3): for the frame difference D,
    < D R , v_w(steer) >  ~  < D R , v_w(read) R >  =  < D , v_w(read) >  = how strongly D reads word w at the read
layer. So the push D R replays the frame's whole readout profile at the steer layer, every word at once, weighted by
how present it was. No word list is chosen.
Wrong planes (MQC2's control): Q = O R O^T with a random orthogonal O, the same rotation angles in random planes.
"""
import torch

from .lens import unit


def procrustes(A, B):
    U, _, Vt = torch.linalg.svd(A.T @ B)
    return U @ Vt


def fit(lens, k_src, k_dst, fit_ids, channel, held_ids=None, seed=0):
    """Returns dict R, Q (d, d float32), fit_cos, raw_cos, held_cos, held_raw (mean cosines, uncentred unit rows)."""
    src = unit(lens.dirs(k_src, fit_ids)["full"])
    dst = unit(lens.dirs(k_dst, fit_ids)[channel])
    A, B = src - src.mean(0), dst - dst.mean(0)
    R = procrustes(A.double(), B.double()).float()
    g = torch.Generator().manual_seed(seed)
    d = R.shape[0]
    O, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    Q = (O.to(R.device) @ R.double() @ O.T.to(R.device)).float()
    out = {"R": R, "Q": Q, "channel": channel, "n_fit": len(fit_ids),
           "fit_cos": float((unit(src @ R) * dst).sum(1).mean()), "fit_raw": float((src * dst).sum(1).mean())}
    if held_ids:
        hs = unit(lens.dirs(k_src, held_ids)["full"])
        hd = unit(lens.dirs(k_dst, held_ids)[channel])
        out.update({"n_held": len(held_ids), "held_cos": float((unit(hs @ R) * hd).sum(1).mean()),
                    "held_raw": float((hs * hd).sum(1).mean()),
                    "held_wrong": float((unit(hs @ Q) * hd).sum(1).mean())})
    return out
