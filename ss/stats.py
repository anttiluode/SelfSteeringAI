"""Bootstrap intervals (percentile, over items) and small helpers."""
import numpy as np


def mean_ci(d, seed=0, n=5000):
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return [float("nan")] * 3
    g = np.random.default_rng(seed)
    b = d[g.integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return [float(d.mean()), float(lo), float(hi)]


def ratio_ci(num, den, seed=0, n=5000):
    """mean(num) / mean(den) with a paired bootstrap interval."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    if len(num) == 0 or abs(den.mean()) < 1e-12:
        return [float("nan")] * 3
    g = np.random.default_rng(seed)
    i = g.integers(0, len(num), (n, len(num)))
    b = num[i].mean(1) / np.where(np.abs(den[i].mean(1)) < 1e-12, np.nan, den[i].mean(1))
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return [float(num.mean() / den.mean()), float(lo), float(hi)]


def fmt(ci, nd=3):
    m, lo, hi = ci
    return f"{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def above(ci):
    return bool(np.isfinite(ci[1]) and ci[1] > 0)
