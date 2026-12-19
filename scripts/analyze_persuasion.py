"""Analyze a persuasion run:  python scripts/analyze_persuasion.py runs/persuasion/main"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from twins.persuasion_analysis import analyze  # noqa: E402

if __name__ == "__main__":
    run_dir = Path(sys.argv[1])
    res = analyze(run_dir)
    keys = ("n", "mean_donation_cents", "baseline_cents", "reliability", "variance", "self_play", "similarity")
    print(json.dumps({k: res.get(k) for k in keys}, indent=1, default=str))
    print(f"wrote {run_dir / 'analysis'}")
