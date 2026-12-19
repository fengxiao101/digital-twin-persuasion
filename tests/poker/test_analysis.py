"""The statistics are checked on data where the right answer is known."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tells.poker.analysis import analyze
from tells.stats import holm, spearman_brown

ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture(scope="module")
def fake_run(tmp_path_factory):
    # A full offline run where every "LLM" answers at random: personas cannot
    # matter, so the analysis must report no real differences between players.
    name = "pytest"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "poker" / "run.py"), "--fake", "--run", name,
                    "--n-twins", "40", "--n-controls", "6", "--rounds", "4",
                    "--exam-deal-pairs", "4"], check=True, capture_output=True)
    run_dir = ROOT / "runs" / "poker" / f"{name}-fake"
    return run_dir, analyze(run_dir, tmp_path_factory.mktemp("analysis"))


def test_random_players_show_no_overdispersion(fake_run):
    _, res = fake_run
    od = res["overdispersion"]["twin"]
    assert od["lo"] < 1.0 < od["hi"]  # chance alone gives variance ~1


def test_random_players_have_no_reliable_skill(fake_run):
    _, res = fake_run
    sh = res["reliability"]["tournament_split_half"]
    assert sh["lo"] < 0 < sh["hi"]


def test_fake_surveys_carry_no_fidelity(fake_run):
    _, res = fake_run
    hits = sum(1 for v in res["fidelity"].values() if v["lo"] is not None and v["lo"] > 0)
    assert hits <= 1  # at most a chance false positive among six traits


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)


def test_spearman_brown():
    assert spearman_brown(0.5) == pytest.approx(2 / 3)
