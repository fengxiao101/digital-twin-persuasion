"""Statistics shared by every study in this repo: bootstrap CIs, correlations
with CIs, Holm correction, split-half reliability. One definition each."""
from __future__ import annotations

import numpy as np
from scipy import stats

RNG = np.random.default_rng(0)


def boot_ci(f, *arrays, n: int = 2000) -> tuple[float, float]:
    """Percentile bootstrap CI over rows (players), resampling all arrays together."""
    m = len(arrays[0])
    vals = []
    for _ in range(n):
        idx = RNG.integers(0, m, m)
        try:
            v = f(*(a[idx] for a in arrays))
        except Exception:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def corr(x, y, method: str = "pearson") -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
        return {"r": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "n": int(len(x))}
    fn = stats.pearsonr if method == "pearson" else stats.spearmanr
    r, p = fn(x, y)
    lo, hi = boot_ci(lambda a, b: fn(a, b)[0] if np.std(a) > 0 and np.std(b) > 0 else np.nan, x, y)
    return {"r": float(r), "lo": lo, "hi": hi, "p": float(p), "n": int(len(x))}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    items = sorted((p, k) for k, p in pvals.items() if np.isfinite(p))
    m, out, running = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def spearman_brown(r: float) -> float:
    """Reliability of the full measure from a split-half correlation. Only
    defined for r > 0; a non-positive split-half means no measurable reliability."""
    return 2 * r / (1 + r) if np.isfinite(r) and r > 0 else float("nan")
