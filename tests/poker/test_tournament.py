import asyncio
import json

from tells.poker import cfr
from tells.poker.agents import EquilibriumBot, RandomBot
from tells.poker.tournament import MatchConfig, RunLog, play_match, run_tournament
from tells.poker.leduc import all_deals

import pytest
from pathlib import Path

EQ = cfr.load(Path(__file__).resolve().parent.parent.parent / "tells" / "poker" / "assets" / "leduc_equilibrium.json")


def test_equilibrium_asset_is_near_nash():
    assert cfr.exploitability(EQ) < 0.001


class Recorder(RandomBot):
    """A random player that remembers every observation it was shown."""
    def __init__(self, seed, pid):
        super().__init__(seed, pid)
        self.seen = []

    async def act(self, obs):
        self.seen.append(obs)
        return await super().act(obs)


def test_duplicate_match_plays_identical_deals_in_both_seats(tmp_path):
    log = RunLog(tmp_path)
    a, b = Recorder(1, "A"), Recorder(2, "B")
    res = asyncio.run(play_match(a, b, MatchConfig(4, "tournament", 1), "m", 0, EQ, log, {}))
    log.close()
    hands = [json.loads(l) for l in open(tmp_path / "hands.jsonl")]
    first = sorted((h for h in hands if h["match_id"] == "ma"), key=lambda h: h["hand_no"])
    second = sorted((h for h in hands if h["match_id"] == "mb"), key=lambda h: h["hand_no"])
    assert len(first) == len(second) == 4
    assert [h["deal"] for h in first] == [h["deal"] for h in second]
    assert all(h["seat0"] == "A" for h in first) and all(h["seat0"] == "B" for h in second)
    assert sum(res["net"]) == 0 and res["hands"] == 8


def test_mirrored_session_never_sees_its_twin_hands(tmp_path):
    # The leak this guards against: in one shared log, the mirrored hand came
    # right after its twin, so a showdown there revealed the opponent's card.
    log = RunLog(tmp_path)
    a, b = Recorder(1, "A"), Recorder(2, "B")
    asyncio.run(play_match(a, b, MatchConfig(5, "tournament", 1), "m", 0, EQ, log, {}))
    log.close()
    for player in (a, b):
        for obs in player.seen:
            assert len(obs.match_log) == obs.hand_no - 1  # only earlier hands of its own session
            assert obs.match_id in ("ma", "mb")


def test_same_seed_same_deals(tmp_path):
    def deals(seed, d):
        log = RunLog(d)
        asyncio.run(play_match(RandomBot(1, "A"), RandomBot(2, "B"), MatchConfig(3, "exam", 0),
                               "m", seed, EQ, log, {}))
        log.close()
        return [json.loads(l)["deal"] for l in open(d / "hands.jsonl")]
    (tmp_path / "x").mkdir(); (tmp_path / "y").mkdir(); (tmp_path / "z").mkdir()
    assert deals(1, tmp_path / "x") == deals(1, tmp_path / "y")
    assert deals(1, tmp_path / "x") != deals(2, tmp_path / "z")


def test_simulated_play_matches_exact_expected_value(tmp_path):
    # Exact value of Nash vs uniform random, averaged over both seats: 0.707 chips/hand.
    exact = (cfr.expected_value(EQ, {}) - cfr.expected_value({}, EQ)) / 2
    log = RunLog(tmp_path)
    res = asyncio.run(play_match(EquilibriumBot(EQ, 3, "EQ"), RandomBot(4, "R"),
                                 MatchConfig(3000, "exam", 0), "m", 0, EQ, log, {}))
    log.close()
    per_hand = res["net"][0] / res["hands"]
    assert per_hand == pytest.approx(exact, abs=0.12)  # ~3 standard errors at 6,000 hands


def test_tournament_pairs_everyone_each_round(tmp_path):
    log = RunLog(tmp_path)
    players = [RandomBot(i, f"R{i}") for i in range(6)]
    totals = asyncio.run(run_tournament(players, EQ, rounds=3, deal_pairs=1, seed=0, log=log))
    log.close()
    matches = [json.loads(l) for l in open(tmp_path / "matches.jsonl")]
    assert len(matches) == 9
    for r in (1, 2, 3):
        seen = [p for m in matches if m["round_no"] == r for p in m["players"]]
        assert sorted(seen) == sorted(p.player_id for p in players)
    assert sum(totals.values()) == 0
