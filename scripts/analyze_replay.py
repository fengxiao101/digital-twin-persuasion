"""Analyze a replay run:  python scripts/analyze_replay.py runs/replay/main"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from twins.replay_analysis import analyze  # noqa: E402

if __name__ == "__main__":
    run_dir = Path(sys.argv[1])
    res = analyze(run_dir)
    keys = ("n_chats", "n_people", "status", "clamped", "rho_with_human", "predictions", "spread",
            "consistency", "exploratory")
    print(json.dumps({k: res.get(k) for k in keys}, indent=1, default=str))
    print(f"wrote {run_dir / 'analysis'}")
