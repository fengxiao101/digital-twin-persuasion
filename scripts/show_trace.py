"""Print one player's hands with its stated reasons and its notebook over time.

    python scripts/show_trace.py runs/main P417 [--phase tournament] [--max 20]
"""
import argparse
import json
from pathlib import Path

NAMES = ["Jack", "Queen", "King"]
WORDS = {"f": "fold", "c": "call/check", "r": "raise"}

ap = argparse.ArgumentParser()
ap.add_argument("run_dir", type=Path)
ap.add_argument("player")
ap.add_argument("--phase", default="tournament")
ap.add_argument("--max", type=int, default=20)
a = ap.parse_args()

players = {p["player"]: p for p in json.loads((a.run_dir / "players.json").read_text())}
me = players[a.player]
print(f"{a.player}: {me['group']}" + (f", human pid {me['pid']}" if me["pid"] else ""))
if me["human"]:
    h = me["human"]
    print("  human Big Five: " + ", ".join(f"{k[:5]} {h[k]:.1f}" for k in
          ("extraversion", "agreeableness", "conscientiousness", "neuroticism", "openness"))
          + f"; risk aversion {h['risk_aversion']:.2f}")
shown = 0
for line in open(a.run_dir / "decisions.jsonl"):
    d = json.loads(line)
    if d["player"] != a.player or d["phase"] != a.phase:
        continue
    board = NAMES[d["board"]] if d["board"] is not None else "-"
    eq = d.get("eq_prob_of_action")
    print(f"[{d['match_id']} h{d['hand_no']}] card {NAMES[d['card']]}, board {board}, "
          f"history '{d['history']}' -> {WORDS[d['action']]}"
          + (f" (equilibrium plays this {eq:.0%})" if eq is not None else "")
          + (" [scouted]" if d["scouted"] else "") + (f"\n    \"{d['reason']}\"" if d["reason"] else ""))
    shown += 1
    if shown >= a.max:
        break
nb = a.run_dir / "notebooks.jsonl"
if nb.exists():
    print("\nNotebook:")
    for line in open(nb):
        n = json.loads(line)
        if n["player"] == a.player:
            print(f"  after round {n['round']}: {n['notebook']}")
