"""How much can a twin possibly know? Free checks to run before any redesign.

For each behavior a twin is scored on, three numbers that need no API calls:

  1. Survey predictability: a cross-validated ridge regression predicts the
     behavior from the same structured answers the twin's persona contains.
     A twin far below this is wasting its persona; one at it is doing what the
     data allow. (A lower bound on what the persona holds: free-text answers
     are left out of the regression.)
  2. Human consistency: how well real people agree with themselves. For money
     games, the correlation between two different games (Twin-2K has no repeat
     of them); for PersuasionForGood, the same person's donations across their
     several chats.
  3. Power: how many people a study needs to detect a correlation of that size.

    python scripts/ceiling.py      -> results/ceiling.json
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
from twins.data import BIG5, GAME_TARGETS, GAMES, Twin2K  # noqa: E402
from twins.p4g import P4G, features  # noqa: E402
from twins.stats import icc1, n_for_r, ridge_cv_predict  # noqa: E402

GENEROSITY = ["dictator_given", "trust_sent", "ultimatum_offered", "trust_returned_share"]


def scored(y: np.ndarray, pred: np.ndarray, current: float | None = None) -> dict:
    rho = float(stats.spearmanr(pred, y).statistic)
    r = float(np.corrcoef(pred, y)[0, 1])
    out = {"pearson_r": round(r, 3), "spearman_rho": round(rho, 3), "n": int(len(y)),
           "n_to_detect_rho": n_for_r(rho) if rho > 0.01 else None}
    if current is not None:
        out["twins_in_main_run"] = round(current, 3)
    return out


def twin2k(results_main: dict) -> dict:
    data = Twin2K()
    pids = data.eligible_pids()
    prof = pd.DataFrame({p: data.human_profile(p) for p in pids}).T
    X = data.persona_features(pids).values
    fid = results_main.get("fidelity", {})
    out = {"n_people": len(pids), "n_features": int(X.shape[1]), "predictability": {}}
    saved = []  # out-of-sample predictions per person, read by the past-choices analysis

    def keep(target: str, features: str, pred: np.ndarray, ok: np.ndarray) -> None:
        saved.append(pd.DataFrame({"pid": np.asarray(pids)[ok], "target": target,
                                   "features": features, "prediction": pred}))

    for target in list(BIG5) + GENEROSITY + ["risk_aversion"]:
        y = prof[target].astype(float).values
        ok = np.isfinite(y)
        pred = ridge_cv_predict(X[ok], y[ok])
        twin = (fid.get(target) or {}).get("r")
        out["predictability"][target] = scored(y[ok], pred, twin)
        keep(target, "survey", pred, ok)
    # Past choices: what a regression gains from the person's choices in the other
    # two games (the target game stays out), with and without the survey answers.
    # GOTCHA: survey + games scores below games alone; one ridge penalty for ~150
    # survey features and 13 game answers over-shrinks the few strong ones.
    out["with_other_games"] = {}
    for game, targets in GAME_TARGETS.items():
        others = [q for g2, qids in GAMES.items() if g2 != game for q in qids]
        G = data.num.loc[pids, others].astype(float).values
        for target in targets:
            y = prof[target].astype(float).values
            ok = np.isfinite(y)
            only = ridge_cv_predict(G[ok], y[ok])
            both = ridge_cv_predict(np.hstack([X, G])[ok], y[ok])
            out["with_other_games"][target] = {"other_games_only": scored(y[ok], only),
                                               "survey_plus_other_games": scored(y[ok], both)}
            keep(target, "other_games", only, ok)
            keep(target, "survey_plus_other_games", both, ok)
    pd.concat(saved).to_csv(ROOT / "results" / "ridge_predictions.csv", index=False)
    g = prof[GENEROSITY].astype(float)
    out["human_cross_game_spearman"] = g.corr(method="spearman").round(3).to_dict()
    # The chat donation is a different task from the dictator game; its match is
    # read against the survey benchmark for the dictator game above.
    out["twin_chat_donation_vs_human_dictator_main_run"] = round(
        results_main["listener_traits"]["human_dictator_given"]["r"], 3)
    return out


def p4g() -> dict:
    d = P4G().pairs()
    valid = d.dropna(subset=["donation"])
    y = (100 * valid["donation"]).values
    groups = valid["ee_B3"].values
    own = features(valid, "ee_").values
    both = np.hstack([own, features(valid, "er_").values])
    out = {"n_chats": int(len(valid)), "n_persuadees": int(valid["ee_B3"].nunique()),
           "predictability": {
               "donation_from_persuadee_answers": scored(y, ridge_cv_predict(own, y, groups)),
               "donation_from_both_peoples_answers": scored(y, ridge_cv_predict(both, y, groups)),
               "gave_any_from_persuadee_answers": scored(
                   valid["gave_any"].values, ridge_cv_predict(own, valid["gave_any"].values, groups))}}
    # The same person, several chats: how consistent is a real person's giving?
    # Dialog ids start with a timestamp, so sorting by id puts each person's chats
    # in the order they happened (the replay analysis uses the same rule).
    repeat = [g["donation"].values for _, g in valid.sort_index().groupby("ee_B3") if len(g) >= 2]
    first_two = np.array([g[:2] for g in repeat])
    out["human_retest"] = {
        "people_with_2plus_chats": len(repeat),
        "icc_all_their_chats": round(icc1(repeat), 3),
        "spearman_first_vs_second_chat": round(float(stats.spearmanr(first_two[:, 0], first_two[:, 1]).statistic), 3),
    }
    return out


def main() -> None:
    main_results = json.loads((ROOT / "runs/persuasion/main/analysis/results.json").read_text())
    out = {"twin2k": twin2k(main_results), "p4g": p4g()}
    path = ROOT / "results" / "ceiling.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
