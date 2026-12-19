"""Run the replay test (HYPOTHESES-replay.md).

    python scripts/run_replay.py --fake --n-chats 40         # offline dry run, no key
    python scripts/run_replay.py --run pilot --n-chats 60    # go/no-go pilot
    python scripts/run_replay.py --run main                  # every chat with a valid donation

For each chat: the persuadee's twin replays it, a persona-less control replays
it, a seeded 10% are replayed a second time by the twin, and each person's
twin also decides once with no chat. Interrupted? Run the same command again:
cached responses replay instantly.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from twins.llm import LLM, FakeLLM, has_credentials  # noqa: E402
from twins.p4g import P4G  # noqa: E402
from twins.persuasion import Player  # noqa: E402
from twins.replay import player_ids, replay, replay_baseline  # noqa: E402


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n-chats", type=int, default=0, help="0 = every chat with a valid donation")
    ap.add_argument("--replicate-share", type=float, default=0.10)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--chats-in-flight", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fake", action="store_true", help="offline fake model, no API key needed")
    return ap.parse_args()


async def main() -> None:
    a = parse()
    run_dir = ROOT / "runs" / "replay" / (a.run + ("-fake" if a.fake else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    if not a.fake and not has_credentials():
        sys.exit("No API key: put ANTHROPIC_API_KEY=... in .env (git-ignored), or use --fake.")
    llm = FakeLLM(a.seed) if a.fake else LLM(ROOT / "cache" / "responses.sqlite", concurrency=a.concurrency)
    p4g = P4G()
    chats = sorted((c for c in p4g.chats() if c.human_cents is not None), key=lambda c: c.dialog_id)
    rng = random.Random(f"{a.seed}|replay")
    if a.n_chats:
        chats = sorted(rng.sample(chats, a.n_chats), key=lambda c: c.dialog_id)
    twin_ids = player_ids([c.persuadee for c in chats], "R", a.seed)
    control_ids = player_ids([c.dialog_id for c in chats], "C", a.seed)
    twins = {u: Player(pid, "twin", p4g.persona(u)) for u, pid in twin_ids.items()}
    replicated = {c.dialog_id for c in chats if rng.random() < a.replicate_share}
    first_chat = {}
    for c in chats:
        first_chat.setdefault(c.persuadee, c)

    jobs = []
    for c in chats:
        jobs.append(("twin", c, twins[c.persuadee], 0))
        jobs.append(("control", c, Player(control_ids[c.dialog_id], "control", None), 0))
        if c.dialog_id in replicated:
            jobs.append(("twin", c, twins[c.persuadee], 1))
    for u, c in first_chat.items():
        jobs.append(("baseline", c, twins[u], 0))
    random.Random(f"{a.seed}|order").shuffle(jobs)  # spreads any API drift evenly over conditions

    (run_dir / "config.json").write_text(json.dumps(vars(a), indent=1))
    t0, done = time.time(), {"n": 0}

    def say(msg: str) -> None:
        line = (f"[{time.time() - t0:6.0f}s] {msg} | calls={llm.ledger.calls} "
                f"replayed={llm.ledger.cached_calls} usd={llm.ledger.cost():.2f}")
        print(line, flush=True)
        (run_dir / "progress.txt").write_text(line + "\n")

    say(f"{len(chats)} chats, {len(first_chat)} people, {len(replicated)} replicated, {len(jobs)} jobs, "
        f"model {a.model}")
    gate = asyncio.Semaphore(a.chats_in_flight)
    out = open(run_dir / "records.jsonl", "w")

    async def run(kind, chat, player, rep):
        async with gate:
            if kind == "baseline":
                rec = await replay_baseline(llm, a.model, a.effort, chat, player)
            else:
                rec = await replay(llm, a.model, a.effort, chat, player, kind, rep)
        out.write(json.dumps(asdict(rec)) + "\n")
        out.flush()
        done["n"] += 1
        if done["n"] % max(1, len(jobs) // 20) == 0:
            say(f"jobs {done['n']}/{len(jobs)}")

    await asyncio.gather(*(run(*j) for j in jobs))
    out.close()
    (run_dir / "cost.json").write_text(json.dumps(llm.ledger.summary(), indent=1))
    say("finished")


if __name__ == "__main__":
    asyncio.run(main())
