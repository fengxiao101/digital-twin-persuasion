"""Exact cost of a finished run, from the usage stored with every response.

The run's own ledger (cost.json) records how many API calls it made; those
are the last rows of the replay cache when nothing else wrote to it during
the run. This re-prices them with the correct rate for each kind of token.

    python scripts/cost.py runs/persuasion/main
"""
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tells.llm import Ledger  # noqa: E402

run = Path(sys.argv[1])
calls = json.loads((run / "cost.json").read_text())["api_calls"]
db = sqlite3.connect(str(ROOT / "cache" / "responses.sqlite"))
rows = db.execute("SELECT body FROM responses ORDER BY rowid DESC LIMIT ?", (calls,)).fetchall()
ledger = Ledger()
for (body,) in rows:
    b = json.loads(body)
    ledger.add(b["model"], b["usage"])
ledger.calls = len(rows)
out = ledger.summary()
(run / "cost_exact.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
