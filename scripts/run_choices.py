"""Run the past-choices test (HYPOTHESES-choices.md).

    python scripts/run_choices.py --fake --n-people 40          # offline dry run, no key
    python scripts/run_choices.py --run pilot --n-people 40     # go/no-go pilot
    python scripts/run_choices.py --run main --n-people 600

Per person: for each of the three money games held out in turn, the twin plays
it under each condition (twins/choices.py); a seeded share also plays it in the
`leak` manipulation check; and it makes the no-chat charity donation under
three conditions. Interrupted? Run the same command again: cached responses
replay instantly.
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

from twins.choices import CONDITIONS, DONATION_CONDITIONS, donate, other_person, play_game  # noqa: E402
from twins.data import GAMES, Twin2K  # noqa: E402
from twins.llm import LLM, FakeLLM, has_credentials  # noqa: E402
from twins.replay import player_ids  # noqa: E402


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n-people", type=int, default=600)
    ap.add_argument("--leak-share", type=float, default=0.2, help="share of people in the manipulation check")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--jobs-in-flight", type=int, default=64)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--fake", action="store_true", help="offline fake model, no API key needed")
    return ap.parse_args()


async def main() -> None:
    a = parse()
    run_dir = ROOT / "runs" / "choices" / (a.run + ("-fake" if a.fake else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    if not a.fake and not has_credentials():
        sys.exit("No API key: put ANTHROPIC_API_KEY=... in .env (git-ignored), or use --fake.")
    llm = FakeLLM(a.seed) if a.fake else LLM(ROOT / "cache" / "responses.sqlite", concurrency=a.concurrency)
    data = Twin2K()
    people = data.sample(a.n_people, a.seed)
    ids = player_ids([str(p) for p in people], "T", a.seed)
    other = other_person(people, a.seed)
    rng = random.Random(f"{a.seed}|leak")
    leak = {p for p in people if rng.random() < a.leak_share}

    jobs = []
    for p in people:
        pid = ids[str(p)]
        for game in GAMES:
            for c in CONDITIONS:
                jobs.append(("game", p, pid, c, game))
            if p in leak:
                jobs.append(("game", p, pid, "leak", game))
        for c in DONATION_CONDITIONS:
            jobs.append(("donation", p, pid, c, None))
    # Keep each person's jobs together (people in random order, conditions shuffled
    # within a person): any API drift over time still hits all conditions evenly,
    # and a persona's repeat uses land inside the 5-minute cache window.
    order = random.Random(f"{a.seed}|order")
    by_person: dict[int, list] = {}
    for j in jobs:
        by_person.setdefault(j[1], []).append(j)
    jobs = []
    for p in order.sample(sorted(by_person), len(by_person)):
        group = by_person[p]
        order.shuffle(group)
        jobs.extend(group)

    (run_dir / "config.json").write_text(json.dumps(vars(a), indent=1))
    (run_dir / "people.json").write_text(json.dumps({"people": people, "other": other,
                                                     "leak": sorted(leak)}, indent=1))
    t0, done = time.time(), {"n": 0}

    def say(msg: str) -> None:
        line = (f"[{time.time() - t0:6.0f}s] {msg} | calls={llm.ledger.calls} "
                f"replayed={llm.ledger.cached_calls} usd={llm.ledger.cost():.2f}")
        print(line, flush=True)
        (run_dir / "progress.txt").write_text(line + "\n")

    say(f"{len(people)} people ({len(leak)} in the manipulation check), {len(jobs)} jobs, model {a.model}")
    gate = asyncio.Semaphore(a.jobs_in_flight)
    out = open(run_dir / "records.jsonl", "w")

    async def run(kind, p, pid, c, game):
        async with gate:
            if kind == "game":
                rec = await play_game(llm, a.model, a.effort, data, p, pid, c, game, other[p])
            else:
                rec = await donate(llm, a.model, a.effort, data, p, pid, c, other[p])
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
