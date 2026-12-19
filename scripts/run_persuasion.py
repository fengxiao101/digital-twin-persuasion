"""Run the persuasion round-robin.

    python scripts/run_persuasion.py --fake --n-twins 6 --n-controls 2      # offline dry run
    python scripts/run_persuasion.py --run pilot --n-twins 12 --n-controls 4
    python scripts/run_persuasion.py --run main --n-twins 54 --n-controls 6

Phases: (1) every player takes the Big Five and the held-out money games,
(2) every player's baseline donation with no chat, (3) every ordered pair of
players (self-pairs included) has one conversation, and a random 10% a second.
Interrupted? Run the same command again: cached responses replay instantly.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tells.data import Twin2K, generosity, score_bfi  # noqa: E402
from tells.llm import LLM, FakeLLM, has_credentials  # noqa: E402
from tells.persuasion import (Conversation, Player, baseline_decision, conv_id,  # noqa: E402
                              schedule, system_prompt)
from tells.survey import administer  # noqa: E402

SURVEY_TASK = "YOUR TASK: Answer the questionnaires you are given, as yourself."


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n-twins", type=int, default=54)
    ap.add_argument("--n-controls", type=int, default=6)
    ap.add_argument("--replicate-share", type=float, default=0.10)
    ap.add_argument("--baselines", type=int, default=3)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--conversations-in-flight", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fake", action="store_true", help="offline fake model, no API key needed")
    return ap.parse_args()


class SurveyTaker:
    """The minimal Respondent the survey module needs."""
    def __init__(self, p: Player, llm, model: str, effort: str) -> None:
        self.player_id, self.llm, self.model, self.effort = p.player_id, llm, model, effort
        self.system = system_prompt(p.persona, SURVEY_TASK)


def build_players(data: Twin2K, n_twins: int, n_controls: int, seed: int) -> list[Player]:
    import random
    pids = data.sample(n_twins, seed)
    ids = random.Random(f"{seed}|ids").sample(range(100, 1000), n_twins + n_controls)
    twins = [Player(f"P{ids[i]}", "twin", data.persona(pid), pid) for i, pid in enumerate(pids)]
    controls = [Player(f"P{ids[n_twins + j]}", "control", None) for j in range(n_controls)]
    return twins + controls


async def main() -> None:
    a = parse()
    run_dir = ROOT / "runs" / "persuasion" / (a.run + ("-fake" if a.fake else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    if not a.fake and not has_credentials():
        sys.exit("No API key: put ANTHROPIC_API_KEY=... in .env (git-ignored), or use --fake.")
    llm = FakeLLM(a.seed) if a.fake else LLM(ROOT / "cache" / "responses.sqlite", concurrency=a.concurrency)
    data = Twin2K()
    players = build_players(data, a.n_twins, a.n_controls, a.seed)
    t0 = time.time()

    def say(msg: str) -> None:
        line = (f"[{time.time() - t0:7.0f}s] {msg} | calls={llm.ledger.calls} "
                f"replayed={llm.ledger.cached_calls} usd={llm.ledger.cost():.2f}")
        print(line, flush=True)
        (run_dir / "progress.txt").write_text(line + "\n")

    meta = [{"player": p.player_id, "group": p.group, "pid": p.pid,
             "human": data.human_profile(p.pid) if p.pid else None} for p in players]
    (run_dir / "players.json").write_text(json.dumps(meta, indent=1))
    (run_dir / "config.json").write_text(json.dumps(vars(a), indent=1))
    say(f"{len(players)} players ({a.n_twins} twins, {a.n_controls} controls), model {a.model}")

    # 1. Surveys: Big Five and the held-out money games.
    bfi, games = data.bfi_items(), data.game_items()
    surveys = []

    async def survey(p: Player):
        taker = SurveyTaker(p, llm, a.model, a.effort)
        b, g = await asyncio.gather(administer(taker, bfi), administer(taker, games))
        surveys.append({"player": p.player_id, "bfi": b, "games": g, "big5": score_bfi(b),
                        "generosity": generosity(g), "n_bfi": len(b), "n_games": len(g)})
    await asyncio.gather(*(survey(p) for p in players))
    with open(run_dir / "surveys.jsonl", "w") as f:
        for s in sorted(surveys, key=lambda s: s["player"]):
            f.write(json.dumps(s) + "\n")
    say("surveys done")

    # 2. Baseline generosity with no chat.
    base = []

    async def baseline(p: Player, rep: int):
        cents = await baseline_decision(llm, a.model, a.effort, p, rep)
        base.append({"player": p.player_id, "rep": rep, "cents": cents})
    await asyncio.gather(*(baseline(p, r) for p in players for r in range(a.baselines)))
    with open(run_dir / "baselines.jsonl", "w") as f:
        for b in sorted(base, key=lambda b: (b["player"], b["rep"])):
            f.write(json.dumps(b) + "\n")
    say("baselines done")

    # 3. The round-robin.
    plan = schedule(players, a.replicate_share, a.seed)
    gate = asyncio.Semaphore(a.conversations_in_flight)
    done = {"n": 0}
    out = open(run_dir / "conversations.jsonl", "w")

    async def converse(p: Player, l: Player, rep: int):
        async with gate:
            t = await Conversation(llm, a.model, a.effort, p, l, conv_id(p, l, rep), rep).run()
        out.write(json.dumps(asdict(t)) + "\n")
        out.flush()
        done["n"] += 1
        if done["n"] % max(1, len(plan) // 20) == 0:
            say(f"conversations {done['n']}/{len(plan)}")
    say(f"round-robin: {len(plan)} conversations")
    await asyncio.gather(*(converse(p, l, rep) for p, l, rep in plan))
    out.close()
    (run_dir / "cost.json").write_text(json.dumps(llm.ledger.summary(), indent=1))
    say("finished")


if __name__ == "__main__":
    asyncio.run(main())
