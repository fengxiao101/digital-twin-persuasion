"""How many people does the past-choices test need? A simulation, before any data.

Uses the real Twin-2K people's answers in the four generosity measures. Simulated
twin answers load on the person's real answer, share a component across the two
conditions (same model, same persona), and are squeezed into the few middle
options real twins favour. The question: with a true gain of `delta` in pooled
rho, how often does the pre-registered test (people-level bootstrap, 95%
interval above zero) find it, and how often does it "find" a gain of zero?

    python scripts/power_choices.py      -> results/power_choices.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from twins.choices_analysis import TARGETS  # noqa: E402
from twins.data import Twin2K  # noqa: E402

SURVEY_RHO = 0.22  # twins' survey-only match on these games in the round-robin (0.17-0.29)
SHARED = 0.6       # weight of the condition-shared component (same model and persona)
LEVELS = (1, 2, 2, 3, 3, 3)  # twins crowd the middle options: a coarse 6-to-3 squeeze


def squeeze(x: np.ndarray) -> np.ndarray:
    ranks = stats.rankdata(x) / (len(x) + 1)
    return np.asarray(LEVELS, float)[np.minimum((ranks * len(LEVELS)).astype(int), len(LEVELS) - 1)]


def loading_for(target_rho: float, rng, human: np.ndarray) -> float:
    """The loading on the person's answer that yields roughly `target_rho` after squeezing."""
    z = stats.zscore(stats.rankdata(human))
    for a in np.linspace(0.02, 3, 300):
        x = squeeze(a * z + SHARED * rng.normal(size=len(z)) + rng.normal(size=len(z)))
        if stats.spearmanr(x, human).statistic >= target_rho:
            return float(a)
    return 3.0


def simulate(humans: pd.DataFrame, n: int, delta: float, rng, loads: dict) -> pd.DataFrame:
    pick = humans.sample(n, random_state=int(rng.integers(1 << 31)))
    w = pick.add_prefix("human_").reset_index(drop=True)
    for t in TARGETS:
        z = stats.zscore(stats.rankdata(pick[t]))
        shared = SHARED * rng.normal(size=n)
        w[f"survey_{t}"] = squeeze(loads[(t, 0.0)] * z + shared + rng.normal(size=n))
        w[f"survey_own_{t}"] = squeeze(loads[(t, delta)] * z + shared + rng.normal(size=n))
    w["person"] = np.arange(n)
    return w


REPS, BOOTS = 300, 400  # simulated studies per setting; bootstrap draws per study


def _row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of each row pair (rows are bootstrap resamples)."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def fast_boot_diff(w: pd.DataFrame, rng) -> np.ndarray:
    """Bootstrap draws of pooled rho(own) - pooled rho(survey), resampling people.
    Approximation for speed (power only): Spearman as Pearson on full-sample
    ranks, which differs from re-ranking each resample by well under 0.01."""
    idx = rng.integers(0, len(w), (BOOTS, len(w)))
    diffs = np.zeros(BOOTS)
    for t in TARGETS:
        h = stats.rankdata(w[f"human_{t}"])[idx]
        own = stats.rankdata(w[f"survey_own_{t}"])[idx]
        sur = stats.rankdata(w[f"survey_{t}"])[idx]
        diffs += (_row_corr(own, h) - _row_corr(sur, h)) / len(TARGETS)
    return diffs


def main() -> None:
    data = Twin2K()
    pids = data.eligible_pids()
    humans = pd.DataFrame({p: {t: data.human_profile(p)[t] for t in TARGETS} for p in pids}).T.astype(float)
    rng = np.random.default_rng(0)
    out = {"survey_rho": SURVEY_RHO, "runs": []}
    for delta in (0.0, 0.10, 0.15):
        loads = {}
        for t in TARGETS:
            loads[(t, 0.0)] = loading_for(SURVEY_RHO, rng, humans[t].values)
            loads[(t, delta)] = loading_for(SURVEY_RHO + delta, rng, humans[t].values)
        for n in (200, 400, 600, 900):
            hits = []
            for _ in range(REPS):
                w = simulate(humans, n, delta, rng, loads)
                draws = fast_boot_diff(w, rng)
                hits.append(np.percentile(draws, 2.5) > 0)
            row = {"delta": delta, "n_people": n, "share_detected": float(np.mean(hits))}
            out["runs"].append(row)
            print(row, flush=True)
    (ROOT / "results" / "power_choices.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
