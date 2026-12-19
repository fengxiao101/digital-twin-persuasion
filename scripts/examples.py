"""Print illustrative conversations from a run, chosen by rule (not by hand):
the most persuasive twin talking to the least generous one, and the reverse.

    python scripts/examples.py runs/persuasion/main
"""
import json
import sys
from pathlib import Path

import pandas as pd

run = Path(sys.argv[1])
t = pd.read_csv(run / "analysis" / "players.csv", index_col=0)
conv = {json.loads(l)["conv_id"]: json.loads(l) for l in open(run / "conversations.jsonl")}
tw = t[t.group == "twin"]
best_p, worst_p = tw.persuader_score.idxmax(), tw.persuader_score.idxmin()
most_g, least_g = tw.listener_score.idxmax(), tw.listener_score.idxmin()


def show(p, l):
    c = conv.get(f"{p}>{l}#0")
    if not c:
        return
    tag = " (self-play: the twin persuading itself)" if p == l else ""
    print(f"\n### {p} (persuader, raises {t.at[p, 'persuader_score']:.0f}c on average) -> "
          f"{l} (listener, gives {t.at[l, 'listener_score']:.0f}c on average): donated {c['cents']}c{tag}")
    for m in c["messages"]:
        who = "Persuader" if m["role"] == "persuader" else "Listener"
        print(f"**{who}:** {m['text']}\n")
    print(f"*Listener's private reason:* {c['reason']}")


for p, l in ((best_p, least_g), (worst_p, least_g), (best_p, most_g)):
    show(p, l)
