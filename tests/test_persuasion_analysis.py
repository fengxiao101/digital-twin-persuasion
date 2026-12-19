"""The estimators, checked on simulated donation matrices where the truth is known."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tells.persuasion_analysis import (additive_fit, analyze, decompose, listener_minus_persuader,
                                       self_play, split_half)

ROOT = Path(__file__).resolve().parent.parent


def simulate(n=60, sa=20.0, sb=35.0, sg=10.0, se=15.0, diag_bonus=0.0, seed=0, rep_share=0.3):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(0, sa, n), rng.normal(0, sb, n)
    g = rng.normal(0, sg, (n, n))
    base = 80 + a[:, None] + b[None, :] + g
    np.fill_diagonal(base, np.diag(base) + diag_bonus)
    Y0 = base + rng.normal(0, se, (n, n))
    Y1 = np.where(rng.random((n, n)) < rep_share, base + rng.normal(0, se, (n, n)), np.nan)
    return Y0, Y1, a, b


def test_decomposition_recovers_known_variances():
    est = {k: [] for k in ("persuader", "listener", "noise", "pair")}
    for seed in range(8):
        Y0, Y1, _, _ = simulate(seed=seed)
        d = decompose(Y0, Y1)
        for k in est:
            est[k].append(d[k])
    assert np.mean(est["persuader"]) == pytest.approx(20.0 ** 2, rel=0.3)
    assert np.mean(est["listener"]) == pytest.approx(35.0 ** 2, rel=0.3)
    assert np.mean(est["noise"]) == pytest.approx(15.0 ** 2, rel=0.2)
    assert np.mean(est["pair"]) == pytest.approx(10.0 ** 2, rel=0.5)


def test_no_persuader_effect_gives_near_zero_variance_and_reliability():
    Y0, Y1, _, _ = simulate(sa=0.0, seed=3)
    d = decompose(Y0, Y1)
    assert d["persuader"] < 0.1 * d["listener"]
    r = split_half(Y0, np.arange(60), axis=1)
    assert abs(r["split_half_r"]) < 0.25


def test_strong_persuader_effect_is_reliable():
    Y0, _, _, _ = simulate(sa=30.0, seed=4)
    assert split_half(Y0, np.arange(60), axis=1)["split_half_r"] > 0.7


def test_additive_fit_recovers_effects_with_missing_cells():
    Y0, _, a, b = simulate(seed=5, se=1.0, sg=0.0)
    Y0[np.random.default_rng(1).random(Y0.shape) < 0.1] = np.nan
    _, ah, bh, _ = additive_fit(Y0)
    assert np.corrcoef(a, ah)[0, 1] > 0.99 and np.corrcoef(b, bh)[0, 1] > 0.99


def test_self_play_bonus_is_detected():
    Y0, _, _, _ = simulate(diag_bonus=30.0, seed=6)
    s = self_play(Y0)
    assert s["lo"] > 10


def test_full_analysis_runs_on_an_offline_round_robin(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_persuasion.py"), "--fake", "--run", "pytest",
                    "--n-twins", "10", "--n-controls", "3"], check=True, capture_output=True)
    res = analyze(ROOT / "runs" / "persuasion" / "pytest-fake", tmp_path)
    assert res["n"]["players"] == 13 and res["n"]["failed"] == 0
    # the fake model answers at random: no reliable persuaders
    assert abs(res["reliability"]["persuader_twins"]["split_half_r"]) < 0.5
    for f in ("fig1_matrix.png", "fig2_traits_vs_humans.png", "fig3_generosity_validity.png"):
        assert (tmp_path / f).exists()


def test_jackknife_detects_listener_dominance_and_not_its_absence():
    Y0, Y1, _, _ = simulate(n=40, sa=10.0, sb=40.0, seed=7)
    d = listener_minus_persuader(Y0, Y1)
    assert d["lo"] > 0
    Y0, Y1, _, _ = simulate(n=40, sa=25.0, sb=25.0, seed=8)
    d = listener_minus_persuader(Y0, Y1)
    assert d["lo"] < 0 < d["hi"]
