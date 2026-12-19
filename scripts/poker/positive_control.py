"""Positive control for the risk measure: can a twin's lottery answers move at all?

If twins' risk answers do not track their humans, either the persona lacks the
information or the pipeline cannot express it. This rules out the second: we
append an explicit statement about gambling to real personas and check that
the twin's lottery choices move in the stated direction.

    python scripts/positive_control.py
"""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from tells.poker.agents import LLMAgent  # noqa: E402
from tells.data import Twin2K, risk_aversion  # noqa: E402
from tells.llm import LLM  # noqa: E402
from tells.survey import administer  # noqa: E402

STATEMENTS = {
    "none": "",
    "averse": ("\n\n### A note I wrote about money\n\n\"I hate gambling. I will always take "
               "guaranteed money over a bet, even when the bet pays more on average.\""),
    "seeking": ("\n\n### A note I wrote about money\n\n\"I love taking chances. A sure thing bores "
                "me, and I would almost always rather take the bet.\""),
}


async def main(n_people: int = 5) -> None:
    llm = LLM(ROOT / "cache" / "positive_control.sqlite", concurrency=6,
              input_tokens_per_minute=60_000)
    data = Twin2K()
    items = data.risk_items()
    pids = data.sample(n_people, seed=11)
    out = {k: [] for k in STATEMENTS}

    async def one(pid: int, label: str):
        agent = LLMAgent(f"PC{pid}{label}", llm, "claude-haiku-5-5",
                         data.persona(pid) + STATEMENTS[label])
        ans = await administer(agent, items)
        out[label].append(risk_aversion(ans))

    await asyncio.gather(*(one(p, lab) for p in pids for lab in STATEMENTS))
    summary = {k: {"mean": sum(v) / len(v), "values": [round(x, 2) for x in v]} for k, v in out.items()}
    summary["cost"] = llm.ledger.summary()
    path = ROOT / "runs" / "poker" / "positive_control.json"
    path.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
