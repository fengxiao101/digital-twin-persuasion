"""Run the full study: surveys before, skill exam, tournament, surveys after.

    python scripts/run.py --fake                      # offline dry run, no API key needed
    python scripts/run.py --n-twins 6 --n-controls 2 --rounds 2 --run pilot
    python scripts/run.py                             # the full configuration

Interrupted? Run the same command again: cached responses replay instantly.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from twins.poker import cfr  # noqa: E402
from twins.poker.agents import LLMAgent  # noqa: E402
from twins.data import Twin2K, score_bfi, risk_aversion  # noqa: E402
from twins.llm import LLM, FakeLLM, has_credentials  # noqa: E402
from twins.survey import administer  # noqa: E402
from twins.poker.tournament import RunLog, run_exam, run_tournament, seeded_rng  # noqa: E402


def poker_preamble(agent: LLMAgent, when: str) -> str:
    if when == "pre":
        return "Before the poker tournament begins, please fill in a short questionnaire.\n\n"
    return (f"The poker tournament is over. Your final chip total was {agent.tournament_total:+d}. "
            f"Your notebook at the end: {agent.notebook or '(empty)'}\n\n"
            "Now please fill in a short questionnaire.\n\n")


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n-twins", type=int, default=100)
    ap.add_argument("--n-controls", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--deal-pairs", type=int, default=3, help="deals per match; each is played twice")
    ap.add_argument("--exam-deal-pairs", type=int, default=10)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fake", action="store_true", help="use the offline fake model")
    return ap.parse_args()


async def main() -> None:
    args = parse()
    run_dir = ROOT / "runs" / "poker" / (args.run + ("-fake" if args.fake else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.fake and not has_credentials():
        sys.exit("No API key: put ANTHROPIC_API_KEY=... in .env (git-ignored), or use --fake.")
    llm = FakeLLM(args.seed) if args.fake else LLM(ROOT / "cache" / "responses.sqlite",
                                                    concurrency=args.concurrency)
    equilibrium = cfr.load(ROOT / "twins" / "poker" / "assets" / "leduc_equilibrium.json")
    data = Twin2K()
    log = RunLog(run_dir)
    t0 = time.time()

    def say(msg: str) -> None:
        line = f"[{time.time() - t0:7.0f}s] {msg} | calls={llm.ledger.calls} " \
               f"replayed={llm.ledger.cached_calls} usd={llm.ledger.cost():.2f}"
        print(line, flush=True)
        (run_dir / "progress.txt").write_text(line + "\n")

    # ---- players: neutral ids so opponents cannot tell twins from controls ----
    pids = data.sample(args.n_twins, args.seed)
    n = args.n_twins + args.n_controls
    ids = seeded_rng(args.seed, "ids").sample(range(100, 1000), n)
    players, meta = [], []
    for i, pid in enumerate(pids):
        pl = LLMAgent(f"P{ids[i]}", llm, args.model, data.persona(pid), args.effort, "twin")
        players.append(pl)
        meta.append({"player": pl.player_id, "group": "twin", "pid": pid, "human": data.human_profile(pid)})
    for j in range(args.n_controls):
        pl = LLMAgent(f"P{ids[args.n_twins + j]}", llm, args.model, None, args.effort, "control")
        players.append(pl)
        meta.append({"player": pl.player_id, "group": "control", "pid": None, "human": None})
    (run_dir / "players.json").write_text(json.dumps(meta, indent=1))
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=1))
    say(f"{len(players)} players ({args.n_twins} twins, {args.n_controls} controls), model {args.model}")

    bfi, risk = data.bfi_items(), data.risk_items()

    async def survey(when: str) -> None:
        async def one(p: LLMAgent):
            pre = poker_preamble(p, when)
            ans_b = await administer(p, bfi, pre)
            ans_r = await administer(p, risk, pre)
            log.write("surveys", {"player": p.player_id, "when": when, "bfi": ans_b, "risk": ans_r,
                                  "big5": score_bfi(ans_b), "risk_aversion": risk_aversion(ans_r),
                                  "n_bfi": len(ans_b), "n_risk": len(ans_r)})
        await asyncio.gather(*(one(p) for p in players))
        say(f"survey ({when}) done")

    await survey("pre")

    done = {"n": 0}
    def exam_progress():
        done["n"] += 1
        if done["n"] % 10 == 0:
            say(f"exam: {done['n']}/{len(players)} players finished")
    await run_exam(players, equilibrium, args.exam_deal_pairs, args.seed, log, exam_progress)
    say("exam done")

    def on_round(r, totals):
        for p in players:
            log.write("notebooks", {"round": r, "player": p.player_id, "notebook": p.notebook})
        say(f"tournament round {r}/{args.rounds} done")
    totals = await run_tournament(players, equilibrium, args.rounds, args.deal_pairs, args.seed,
                                  log, on_round=on_round)
    (run_dir / "totals.json").write_text(json.dumps(totals, indent=1))

    await survey("post")
    (run_dir / "cost.json").write_text(json.dumps(llm.ledger.summary(), indent=1))
    log.close()
    say("finished")


if __name__ == "__main__":
    asyncio.run(main())
