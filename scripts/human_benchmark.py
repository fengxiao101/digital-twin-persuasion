"""What predicts persuasion among real people? The human benchmark for the twins.

Data: PersuasionForGood (Wang et al., 2019; Apache-2.0), 1,017 chats in which one
crowdworker tried to talk another into donating part of a $2 task bonus to
Save the Children. Both people took Big Five, moral-foundations, values and
demographic surveys.

Questions, in order:
  1. Is persuading a stable skill? People who persuaded in several chats: do
     their results agree across chats more than chance? (intraclass correlation)
  2. Which persuader traits predict the donation they got?
  3. Which persuadee traits predict how much they gave?

Donations above the $2 bonus are impossible (35 of 1,017, e.g. 50 or 700).
Main analysis: excluded. Robustness: read as cents. Binary "gave anything"
uses every chat.

    python scripts/human_benchmark.py      -> results/human_benchmark.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from twins.p4g import P4G  # noqa: E402
from twins.stats import holm, icc1  # noqa: E402

BIG5 = ["extrovert", "agreeable", "conscientious", "neurotic", "open"]
OTHER = ["care", "fairness", "loyalty", "authority", "purity", "benevolence", "universalism",
         "power", "achievement", "rational", "intuitive"]
RNG = np.random.default_rng(0)


def load() -> pd.DataFrame:
    return P4G().pairs()


def reliability(d: pd.DataFrame, outcome: str) -> dict:
    sub = d.dropna(subset=[outcome])
    groups = [g[outcome].values for _, g in sub.groupby("er_B3") if len(g) >= 2]
    point = icc1(groups)
    # bootstrap over persuaders
    boots = []
    for _ in range(2000):
        pick = RNG.integers(0, len(groups), len(groups))
        try:
            boots.append(icc1([groups[i] for i in pick]))
        except ZeroDivisionError:
            continue
    return {"icc": point, "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "persuaders": len(groups), "chats": int(sum(len(g) for g in groups))}


def trait_effects(d: pd.DataFrame, prefix: str, outcome: str, traits: list[str]) -> dict:
    """Spearman rho at the chat level, CI by bootstrapping persuaders (chats by the
    same persuader are not independent), Holm-adjusted within the trait family."""
    sub = d.dropna(subset=[outcome])
    clusters = sub.groupby("er_B3").indices
    keys = list(clusters)
    res = {}
    for t in traits:
        col = f"{prefix}{t}"
        r = stats.spearmanr(sub[col], sub[outcome], nan_policy="omit")
        boots = []
        for _ in range(1000):
            idx = np.concatenate([clusters[keys[i]] for i in RNG.integers(0, len(keys), len(keys))])
            b = sub.iloc[idx]
            boots.append(stats.spearmanr(b[col], b[outcome], nan_policy="omit").statistic)
        res[t] = {"rho": float(r.statistic), "p": float(r.pvalue),
                  "lo": float(np.nanpercentile(boots, 2.5)), "hi": float(np.nanpercentile(boots, 97.5)),
                  "n": int(sub[col].notna().sum())}
    adj = holm({k: v["p"] for k, v in res.items()})
    for k in res:
        res[k]["p_holm"] = adj[k]
    return res


def main() -> None:
    d = load()
    out = {
        "n_chats": len(d), "n_valid_donation": int(d.donation.notna().sum()),
        "excluded_impossible": int(d.donation.isna().sum()),
        "donation": {"mean": float(d.donation.mean()), "median": float(d.donation.median()),
                     "share_gave_any": float(d.gave_any.mean())},
        "persuasion_is_a_skill": {o: reliability(d, o) for o in ("donation", "gave_any", "donation_cents_rule")},
        "persuader_traits": {o: trait_effects(d, "er_", o, BIG5 + OTHER) for o in ("donation", "gave_any")},
        "persuadee_traits": {o: trait_effects(d, "ee_", o, BIG5 + OTHER) for o in ("donation", "gave_any")},
        "persuadee_traits_cents_rule": trait_effects(d, "ee_", "donation_cents_rule", BIG5),
    }
    path = ROOT / "results" / "human_benchmark.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))

    def show(title, res):
        print(f"\n{title}")
        for k, v in sorted(res.items(), key=lambda kv: -abs(kv[1]["rho"])):
            flag = " *" if v["p_holm"] < 0.05 else ""
            print(f"  {k:15s} rho {v['rho']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]  p_holm {v['p_holm']:.3f}{flag}")
    print(json.dumps({k: out[k] for k in ("n_chats", "n_valid_donation", "excluded_impossible", "donation")}, indent=1))
    print("\nIs persuading a stable skill? ICC across a persuader's chats:")
    for k, v in out["persuasion_is_a_skill"].items():
        print(f"  {k:20s} ICC {v['icc']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]  ({v['persuaders']} persuaders, {v['chats']} chats)")
    show("Persuader traits -> donation obtained", out["persuader_traits"]["donation"])
    show("Persuader traits -> persuadee gave anything", out["persuader_traits"]["gave_any"])
    show("Persuadee traits -> donation given", out["persuadee_traits"]["donation"])
    show("Persuadee traits -> gave anything", out["persuadee_traits"]["gave_any"])
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
