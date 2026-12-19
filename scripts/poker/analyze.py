"""Analyze a run:  python scripts/analyze.py runs/main"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from tells.poker.analysis import analyze  # noqa: E402

if __name__ == "__main__":
    run_dir = Path(sys.argv[1])
    res = analyze(run_dir)
    print(json.dumps({k: res[k] for k in ("n", "reliability", "exam", "overdispersion")}, indent=1, default=str))
    print(f"wrote {run_dir / 'analysis'}")
