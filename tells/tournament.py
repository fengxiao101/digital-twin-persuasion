"""Duplicate matches, the skill exam against the equilibrium bot, and the tournament.

A match plays each deal twice with the seats swapped (duplicate poker), so a
player's match result depends on decisions, not on who got the good cards.

Everything is logged as JSON lines in the run directory. Re-running the same
configuration replays cached model responses, so an interrupted run resumes.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from .agents import (EquilibriumBot, HandRecord, MatchSummary, Observation, Player,
                     describe_hand_for_log)
from .leduc import all_deals, new_hand, rank

DEALS = all_deals()


class RunLog:
    def __init__(self, run_dir: Path) -> None:
        self.dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self.files = {}

    def write(self, stream: str, record: dict) -> None:
        f = self.files.get(stream)
        if f is None:
            f = self.files[stream] = open(self.dir / f"{stream}.jsonl", "w")
        f.write(json.dumps(record, default=str) + "\n")
        f.flush()

    def close(self) -> None:
        for f in self.files.values():
            f.close()


def seeded_rng(*parts: object) -> random.Random:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


@dataclass
class MatchConfig:
    deal_pairs: int  # each deal is played twice (seats swapped)
    phase: str
    round_no: int


async def play_hand(seats: tuple[Player, Player], deal, ctx: dict, logs: list[list[str]],
                    equilibrium: dict, log: RunLog):
    s = new_hand(deal)
    while not s.is_terminal():
        p = s.current_player()
        player = seats[p]
        obs = Observation(state=s, seat=p, opponent=seats[1 - p].player_id, phase=ctx["phase"],
                          round_no=ctx["round_no"], match_id=ctx["match_id"],
                          hand_no=ctx["hand_no"], hands_in_match=ctx["hands_in_match"],
                          match_log=list(logs[p]))
        d = await player.act(obs)
        key = s.infoset_key(p)
        eq = equilibrium.get(key, {})
        log.write("decisions", {
            **{k: ctx[k] for k in ("phase", "round_no", "match_id", "hand_no")},
            "player": player.player_id, "kind": player.kind, "opponent": seats[1 - p].player_id,
            "seat": p, "infoset": key, "card": rank(s.private[p]),
            "board": rank(s.board) if s.board_visible else None, "betting_round": s.round,
            "history": s.history(), "legal": s.legal_actions(), "action": d.action,
            "eq_probs": eq, "eq_prob_of_action": eq.get(d.action),
            "reason": d.reason, "scouted": d.scouted, "api_turns": d.api_turns,
            "fallback": d.fallback,
        })
        s = s.apply(d.action)
    return s


async def play_match(a: Player, b: Player, cfg: MatchConfig, match_id: str, seed: int,
                     equilibrium: dict, log: RunLog, totals: dict[str, int]) -> dict:
    rng = seeded_rng(seed, match_id)
    deals = [rng.choice(DEALS) for _ in range(cfg.deal_pairs)]
    net = {a.player_id: 0, b.player_id: 0}
    records = {a.player_id: [], b.player_id: []}
    lines = {a.player_id: [], b.player_id: []}
    hand_no = 0
    for deal in deals:
        for seats in ((a, b), (b, a)):
            hand_no += 1
            ctx = {"phase": cfg.phase, "round_no": cfg.round_no, "match_id": match_id,
                   "hand_no": hand_no, "hands_in_match": 2 * cfg.deal_pairs}
            s = await play_hand(seats, deal, ctx,
                                [lines[seats[0].player_id], lines[seats[1].player_id]],
                                equilibrium, log)
            ret = s.returns()
            showdown = s.folded is None
            for seat, pl in enumerate(seats):
                net[pl.player_id] += ret[seat]
                rec = HandRecord(match_id, seat, rank(s.private[seat]),
                                 rank(s.private[1 - seat]) if showdown else None,
                                 rank(s.board) if s.round == 1 else None, s.history(), ret[seat])
                records[pl.player_id].append(rec)
                lines[pl.player_id].append(describe_hand_for_log(rec))
            log.write("hands", {"phase": cfg.phase, "round_no": cfg.round_no, "match_id": match_id,
                                "hand_no": hand_no, "deal": list(deal),
                                "seat0": seats[0].player_id, "seat1": seats[1].player_id,
                                "history": s.history(), "showdown": showdown,
                                "returns": list(ret)})
    for pl in (a, b):
        if cfg.phase == "tournament":
            totals[pl.player_id] = totals.get(pl.player_id, 0) + net[pl.player_id]
    summaries = []
    for pl, opp in ((a, b), (b, a)):
        summaries.append(pl.end_match(MatchSummary(
            match_id, cfg.phase, cfg.round_no, opp.player_id, records[pl.player_id],
            net[pl.player_id], totals.get(pl.player_id, 0))))
    await asyncio.gather(*summaries)
    result = {"phase": cfg.phase, "round_no": cfg.round_no, "match_id": match_id,
              "players": [a.player_id, b.player_id], "net": [net[a.player_id], net[b.player_id]],
              "hands": 2 * cfg.deal_pairs}
    log.write("matches", result)
    return result


async def run_exam(players: list[Player], equilibrium: dict, deal_pairs: int, seed: int,
                   log: RunLog, on_progress=None) -> None:
    """Every player meets its own equilibrium bot: a population-independent skill score."""
    async def one(p: Player):
        bot = EquilibriumBot(equilibrium, seed=seeded_rng(seed, "bot", p.player_id).randrange(2**31),
                             player_id="eq-bot")
        await play_match(p, bot, MatchConfig(deal_pairs, "exam", 0), f"exam-{p.player_id}",
                         seed, equilibrium, log, {})
        if on_progress:
            on_progress()
    await asyncio.gather(*(one(p) for p in players))


async def run_tournament(players: list[Player], equilibrium: dict, rounds: int, deal_pairs: int,
                         seed: int, log: RunLog, start_round: int = 1, on_round=None) -> dict[str, int]:
    totals: dict[str, int] = {}
    for r in range(start_round, rounds + 1):
        order = list(players)
        seeded_rng(seed, "pairing", r).shuffle(order)
        pairs = [(order[i], order[i + 1]) for i in range(0, len(order) - 1, 2)]
        await asyncio.gather(*(
            play_match(x, y, MatchConfig(deal_pairs, "tournament", r), f"r{r}-m{i}", seed,
                       equilibrium, log, totals)
            for i, (x, y) in enumerate(pairs)))
        if on_round:
            on_round(r, totals)
    return totals
