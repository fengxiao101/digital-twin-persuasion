import asyncio
import json

from tells import cfr
from tells.agents import EquilibriumBot, RandomBot
from tells.tournament import MatchConfig, RunLog, play_match, run_tournament
from tells.leduc import all_deals

import pytest
from pathlib import Path

EQ = cfr.load(Path(__file__).resolve().parent.parent / "tells" / "assets" / "leduc_equilibrium.json")


def test_equilibrium_asset_is_near_nash():
    assert cfr.exploitability(EQ) < 0.001


def test_duplicate_match_swaps_seats_on_identical_deals(tmp_path):
    log = RunLog(tmp_path)
    a, b = RandomBot(1, "A"), RandomBot(2, "B")
    res = asyncio.run(play_match(a, b, MatchConfig(4, "tournament", 1), "m", 0, EQ, log, {}))
    log.close()
    hands = [json.loads(l) for l in open(tmp_path / "hands.jsonl")]
    assert len(hands) == 8
    for first, second in zip(hands[::2], hands[1::2]):
        assert first["deal"] == second["deal"]
        assert (first["seat0"], second["seat0"]) == ("A", "B")
    assert sum(res["net"]) == 0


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


def test_equilibrium_bot_beats_random_bot_over_many_hands(tmp_path):
    log = RunLog(tmp_path)
    res = asyncio.run(play_match(EquilibriumBot(EQ, 3, "EQ"), RandomBot(4, "R"),
                                 MatchConfig(400, "exam", 0), "m", 0, EQ, log, {}))
    log.close()
    per_hand = res["net"][0] / res["hands"]
    assert per_hand > 0.5  # uniform random is exploitable by ~2.4/hand; Nash wins less but clearly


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
