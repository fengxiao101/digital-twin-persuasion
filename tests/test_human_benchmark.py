"""The human benchmark's reliability statistic, checked where the answer is known."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from twins.p4g import BONUS_DOLLARS
from twins.stats import icc1

spec = importlib.util.spec_from_file_location(
    "human_benchmark", Path(__file__).resolve().parent.parent / "scripts" / "human_benchmark.py")
hb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hb)


def groups(icc, n_people=400, per=3, seed=0):
    rng = np.random.default_rng(seed)
    sb, sw = np.sqrt(icc), np.sqrt(1 - icc)
    return [rng.normal(rng.normal(0, sb), sw, per) for _ in range(n_people)]


@pytest.mark.parametrize("true", [0.0, 0.2, 0.5])
def test_icc_recovers_known_values(true):
    est = np.mean([icc1(groups(true, seed=s)) for s in range(5)])
    assert est == pytest.approx(true, abs=0.05)


def test_impossible_donations_are_excluded_not_kept():
    d = hb.load()
    assert d.donation.max() <= BONUS_DOLLARS
    assert d.donation.isna().sum() == 35
    assert d.gave_any.notna().all()
