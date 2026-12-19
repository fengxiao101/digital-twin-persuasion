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


def icc1(groups: list[np.ndarray]) -> float:
    """One-way random-effects ICC(1): the share of variance that lies between
    people rather than between one person's repeated measurements."""
    groups = [np.asarray(g, float) for g in groups if len(g) >= 2]
    k = np.mean([len(g) for g in groups])
    allv = np.concatenate(groups)
    grand = allv.mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (len(groups) - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (len(allv) - len(groups))
    return float((msb - msw) / (msb + (k - 1) * msw))


def n_for_r(r: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """People needed to detect a correlation r (two-sided), by Fisher's z."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil((z / np.arctanh(abs(r))) ** 2 + 3))


# Ridge penalties tried, on standardized features. Wide on purpose: the inner
# cross-validation picks one per training fold, so the grid only has to bracket it.
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0)


def _ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, float]:
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    sd[sd == 0] = 1.0
    Z = np.nan_to_num((X - mu) / sd)  # missing answers sit at the training mean
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return w, np.vstack([mu, sd]), float(y.mean())


def _ridge_predict(X: np.ndarray, fit) -> np.ndarray:
    w, (mu, sd), b = fit
    return np.nan_to_num((X - mu) / sd) @ w + b


def _group_folds(groups: np.ndarray, k: int, rng: np.random.Generator) -> list[np.ndarray]:
    """k folds that never split one group (one person) between train and test."""
    uniq = rng.permutation(np.unique(groups))
    return [np.isin(groups, part) for part in np.array_split(uniq, k)]


def ridge_cv_predict(X, y, groups=None, folds: int = 10, repeats: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-sample ridge predictions of y from X, averaged over repeated k-fold
    splits; the penalty is chosen by an inner 5-fold split of each training set.

    Used as a "survey predictability" benchmark: how well a plain linear model
    predicts a behavior from the same answers a twin is shown. Not a strict
    ceiling (an LLM can also use free text and nonlinear structure), but a twin
    that falls far below it is not using what its persona contains.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    rng = np.random.default_rng(seed)
    pred = np.zeros((repeats, len(y)))
    for r in range(repeats):
        for test in _group_folds(groups, folds, rng):
            tr = ~test
            inner = _group_folds(groups[tr], 5, rng)
            Xtr, ytr = X[tr], y[tr]
            err = [sum(np.mean((_ridge_predict(Xtr[f], _ridge_fit(Xtr[~f], ytr[~f], a)) - ytr[f]) ** 2)
                       for f in inner) for a in RIDGE_ALPHAS]
            best = RIDGE_ALPHAS[int(np.argmin(err))]
            pred[r, test] = _ridge_predict(X[test], _ridge_fit(Xtr, ytr, best))
    return pred.mean(0)


def cluster_boot(f, frame, cluster: str, n: int = 2000, seed: int = 0) -> np.ndarray:
    """Bootstrap draws of f(frame) resampling whole clusters (e.g. one person's
    chats together), so repeated measures of one person are not counted as
    independent evidence. Draws where f fails or is not finite are dropped."""
    rng = np.random.default_rng(seed)
    idx = frame.groupby(cluster).indices
    keys = list(idx)
    draws = []
    for _ in range(n):
        picks = rng.integers(0, len(keys), len(keys))
        rows = np.concatenate([idx[keys[i]] for i in picks])
        sample = frame.iloc[rows].copy()
        # GOTCHA: a person drawn twice must count as two people. Without new
        # labels, a statistic that groups by person (e.g. "first vs second chat")
        # would pair a chat with its own copy.
        sample[cluster] = np.repeat(np.arange(len(picks)), [len(idx[keys[i]]) for i in picks])
        try:
            v = f(sample)
        except Exception:
            continue
        if v is not None and np.isfinite(v):
            draws.append(v)
    return np.asarray(draws)


def summarize(point: float, draws: np.ndarray) -> dict:
    """Point estimate, 95% percentile interval and a two-sided bootstrap p-value for 'differs from 0'."""
    if len(draws) == 0 or not np.isfinite(point):
        return {"est": float(point), "lo": float("nan"), "hi": float("nan"), "p": float("nan")}
    p = min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))
    return {"est": float(point), "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)), "p": float(max(p, 1 / len(draws)))}
