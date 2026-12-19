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
# A neutral name for the exam opponent: calling it "eq-bot" would tell the
# agent it faces a solver. Player ids are P100-P999, so this cannot collide.
EXAM_OPPONENT_ID = "P050"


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
    deal_pairs: int  # deals per match; each is played once in each seat, in separate sessions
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


async def _play_session(seats: tuple[Player, Player], deals, cfg: MatchConfig, session_id: str,
                        equilibrium: dict, log: RunLog) -> dict[str, list[HandRecord]]:
    """Play every deal once with fixed seats. Each player's in-match log holds
    only this session's hands."""
    records = {seats[0].player_id: [], seats[1].player_id: []}
    lines = {seats[0].player_id: [], seats[1].player_id: []}
    for hand_no, deal in enumerate(deals, start=1):
        ctx = {"phase": cfg.phase, "round_no": cfg.round_no, "match_id": session_id,
               "hand_no": hand_no, "hands_in_match": len(deals)}
        s = await play_hand(seats, deal, ctx, [lines[seats[0].player_id], lines[seats[1].player_id]],
                            equilibrium, log)
        ret = s.returns()
        showdown = s.folded is None
        for seat, pl in enumerate(seats):
            rec = HandRecord(session_id, seat, rank(s.private[seat]),
                             rank(s.private[1 - seat]) if showdown else None,
                             rank(s.board) if s.round == 1 else None, s.history(), ret[seat])
            records[pl.player_id].append(rec)
            lines[pl.player_id].append(describe_hand_for_log(rec))
        log.write("hands", {"phase": cfg.phase, "round_no": cfg.round_no, "match_id": session_id,
                            "hand_no": hand_no, "deal": list(deal),
                            "seat0": seats[0].player_id, "seat1": seats[1].player_id,
                            "history": s.history(), "showdown": showdown, "returns": list(ret)})
    return records


async def play_match(a: Player, b: Player, cfg: MatchConfig, match_id: str, seed: int,
                     equilibrium: dict, log: RunLog, totals: dict[str, int]) -> dict:
    """A duplicate match: the same deals are played in two separate sessions,
    once with `a` in the first seat and once with `b` there.

    GOTCHA: the two sessions must not share an in-match log. If the mirrored
    hand followed its twin in the same log, a player could read the earlier
    showdown and know the opponent's card and the board (an early version of
    this file had exactly that leak). Separate sessions, played concurrently,
    see only their own hands; both are summarized together after the match.
    """
    rng = seeded_rng(seed, match_id)
    deals = [rng.choice(DEALS) for _ in range(cfg.deal_pairs)]
    first, second = await asyncio.gather(
        _play_session((a, b), deals, cfg, f"{match_id}a", equilibrium, log),
        _play_session((b, a), deals, cfg, f"{match_id}b", equilibrium, log))
    records = {pid: first[pid] + second[pid] for pid in (a.player_id, b.player_id)}
    net = {pid: sum(r.net for r in recs) for pid, recs in records.items()}
    if cfg.phase == "tournament":
        for pid in net:
            totals[pid] = totals.get(pid, 0) + net[pid]
    await asyncio.gather(*(
        pl.end_match(MatchSummary(match_id, cfg.phase, cfg.round_no, opp.player_id,
                                  records[pl.player_id], net[pl.player_id], totals.get(pl.player_id, 0)))
        for pl, opp in ((a, b), (b, a))))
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
                             player_id=EXAM_OPPONENT_ID)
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
