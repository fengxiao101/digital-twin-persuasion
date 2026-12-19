"""Analyze a past-choices run:  python scripts/analyze_choices.py runs/choices/main"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from twins.choices_analysis import analyze  # noqa: E402

if __name__ == "__main__":
    run_dir = Path(sys.argv[1])
    res = analyze(run_dir)
    print(json.dumps(res, indent=1, default=str))
    print(f"wrote {run_dir / 'analysis'}")
