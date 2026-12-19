"""Numbers and figures for the past-choices test (HYPOTHESES-choices.md, C1-C5).

The unit is a person. For each held-out generosity measure, Spearman's rho
across people between the twin's answer and the person's real, never-shown
answer. "Pooled" is the mean rho over the four measures; intervals resample
people (a person's four measures stay together).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .choices import CONDITIONS, DONATION_CONDITIONS
from .data import GAME_TARGETS, Twin2K
from .persuasion_analysis import COLORS, INK2, _style
from .stats import cluster_boot, holm, summarize

warnings.filterwarnings("ignore", message="An input array is constant", category=stats.ConstantInputWarning)
ROOT = Path(__file__).resolve().parent.parent
TARGETS = [t for ts in GAME_TARGETS.values() for t in ts]
BENCHMARKS = ("survey", "other_games", "survey_plus_other_games")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p)] if p.exists() else []


def rho(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(stats.spearmanr(x[ok], y[ok]).statistic)


def wide(records: pd.DataFrame, humans: pd.DataFrame, ridge: pd.DataFrame | None) -> pd.DataFrame:
    """One row per person: human_<t>, <condition>_<t>, ridge_<features>_<t>, donation_<condition>."""
    out = humans.add_prefix("human_")
    games = records[(records.kind == "game") & (records.status == "ok")]
    for _, r in games.iterrows():
        for t, v in r["measures"].items():
            out.loc[r.person, f"{r.condition}_{t}"] = v
    don = records[(records.kind == "donation") & records.cents.notna()]
    for _, r in don.iterrows():
        out.loc[r.person, f"donation_{r.condition}"] = r.cents
    if ridge is not None:
        sub = ridge[ridge.pid.isin(out.index)]
        for (t, f), g in sub.groupby(["target", "features"]):
            out[f"ridge_{f}_{t}"] = g.set_index("pid").prediction.reindex(out.index)
    out.index.name = "person"
    return out.reset_index()


def pooled(f: pd.DataFrame, source: str) -> float:
    """Mean rho over the four measures; NaN if any measure is missing for this source."""
    vals = [rho(f.get(f"{source}_{t}"), f[f"human_{t}"]) if f"{source}_{t}" in f else np.nan for t in TARGETS]
    return float(np.mean(vals)) if np.all(np.isfinite(vals)) else float("nan")


def best_ridge(f: pd.DataFrame) -> float:
    """The stronger of the two past-choice regressions (pooled), as the benchmark."""
    return max(pooled(f, "ridge_other_games"), pooled(f, "ridge_survey_plus_other_games"))


def spread_ratio(f: pd.DataFrame, source: str) -> float:
    """Mean over measures of SD(twin) / SD(human): 1 = as varied as people."""
    return float(np.mean([f[f"{source}_{t}"].std() / f[f"human_{t}"].std() for t in TARGETS]))


def analyze(run_dir: Path, data: Twin2K | None = None, ridge_path: Path = ROOT / "results" / "ridge_predictions.csv",
            n_boot: int = 2000) -> dict:
    records = pd.DataFrame(_jsonl(run_dir / "records.jsonl"))
    data = data or Twin2K()
    people = sorted(records.person.unique())
    humans = pd.DataFrame({p: {t: data.human_profile(int(p))[t] for t in TARGETS} for p in people}).T
    ridge = pd.read_csv(ridge_path) if ridge_path.exists() else None
    w = wide(records, humans, ridge)
    boot = lambda fn: summarize(fn(w), cluster_boot(fn, w, "person", n=n_boot))  # noqa: E731

    res: dict = {"n_people": int(len(w)),
                 "status": records.status.str.split(":").str[0].value_counts().to_dict(),
                 "rho": {}, "pooled": {}, "predictions": {}}
    sources = [c for c in CONDITIONS + ("leak",) if f"{c}_{TARGETS[0]}" in w]
    if ridge is not None:
        sources += [f"ridge_{b}" for b in BENCHMARKS]
    for s in sources:
        res["rho"][s] = {t: rho(w[f"{s}_{t}"], w[f"human_{t}"]) for t in TARGETS}
        res["pooled"][s] = boot(lambda f, s=s: pooled(f, s))

    diff = lambda a, b: (lambda f: pooled(f, a) - pooled(f, b))  # noqa: E731
    P = res["predictions"]
    # C1: seeing its person's real choices makes a twin match that person better.
    P["C1_own_minus_survey"] = boot(diff("survey_own", "survey"))
    # C2: the gain is about the person: someone else's choices do not give it.
    P["C2_own_minus_other"] = boot(diff("survey_own", "survey_other"))
    # C3: the donation now tracks the person's real dictator giving.
    don = lambda c: (lambda f: rho(f[f"donation_{c}"], f.human_dictator_given))  # noqa: E731
    res["donation_rho_with_human_dictator"] = {c: boot(don(c)) for c in DONATION_CONDITIONS
                                               if f"donation_{c}" in w}
    P["C3_donation_own_minus_survey"] = boot(lambda f: don("survey_own")(f) - don("survey")(f))
    # C4: twins with choices are less homogenized (spread closer to people's).
    res["spread_ratio"] = {s: spread_ratio(w, s) for s in ("survey", "survey_own", "survey_other", "own_only")
                           if f"{s}_{TARGETS[0]}" in w}
    P["C4_spread_gap_survey_minus_own"] = boot(
        lambda f: abs(1 - spread_ratio(f, "survey")) - abs(1 - spread_ratio(f, "survey_own")))
    # C5 (estimation, no direction): twin with choices vs the best regression on the same information.
    if ridge is not None:
        P["C5_own_minus_best_regression"] = boot(lambda f: pooled(f, "survey_own") - best_ridge(f))
    adj = holm({k: v["p"] for k, v in P.items() if not k.startswith("C5")})
    for k, v in P.items():
        v["p_holm"] = adj.get(k, float("nan"))

    # Exploratory: what the questionnaires add to choices; copying.
    res["exploratory"] = {
        "own_minus_own_only": boot(diff("survey_own", "own_only")) if "own_only_dictator_given" in w else None,
        "twin_dictator_vs_shown_ultimatum_offer": rho(w.get("survey_own_dictator_given"), w.human_ultimatum_offered),
        "human_dictator_vs_ultimatum_offer": rho(w.human_dictator_given, w.human_ultimatum_offered),
    }
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    w.to_csv(out / "people.csv", index=False)
    figures(res, out)
    return res


LABELS = {"survey": "Questionnaires only", "survey_other": "+ someone else's choices",
          "survey_own": "+ their own choices", "own_only": "Their own choices only",
          "ridge_survey": "Regression: questionnaires", "ridge_other_games": "Regression: other games",
          "ridge_survey_plus_other_games": "Regression: both", "leak": "Check: shown the answer itself"}


def figures(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["survey", "survey_other", "survey_own", "own_only", "ridge_survey", "ridge_other_games",
             "ridge_survey_plus_other_games"]
    rows = [(LABELS[s], res["pooled"][s], s.startswith("ridge")) for s in order if s in res["pooled"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, (name, v, is_ridge) in enumerate(rows):
        color = COLORS["human"] if is_ridge else (COLORS["control"] if "else" in name else COLORS["twin"])
        if np.isfinite(v["lo"]):
            ax.plot([v["lo"], v["hi"]], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.scatter([v["est"]], [i], s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Match with the person's held-out game choices (mean Spearman ρ, 95% CI)")
    ax.set_title("Twins shown what their person did", loc="left", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig1_choices.png", dpi=160)
    plt.close(fig)

    # 2. Each held-out measure separately: is the gain broad or driven by one game?
    names = {"dictator_given": "Dictator: given", "ultimatum_offered": "Ultimatum: offered",
             "trust_sent": "Trust: sent", "trust_returned_share": "Trust: share returned"}
    series = [("survey", COLORS["twin"], "o", "Questionnaires only"),
              ("survey_other", COLORS["control"], "s", "+ someone else's choices"),
              ("survey_own", COLORS["twin"], "D", "+ their own choices"),
              ("ridge_other_games", COLORS["human"], "^", "Regression: other games")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for k, (s, color, marker, label) in enumerate(series):
        if s not in res["rho"]:
            continue
        ys = [res["rho"][s][t] for t in TARGETS]
        filled = s != "survey"
        ax.scatter(ys, np.arange(len(TARGETS)) + (k - 1.5) * 0.14, s=38, marker=marker, zorder=3, label=label,
                   color=color if filled else "white", edgecolor=color, linewidth=1.5)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(range(len(TARGETS)), [names[t] for t in TARGETS])
    ax.invert_yaxis()
    ax.set_xlabel("Spearman ρ with the person's real answer")
    ax.set_title("Each held-out game", loc="left", fontsize=10)
    _style(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "fig2_by_measure.png", dpi=160)
    plt.close(fig)

    # 3. The round-robin's failed hypothesis, revisited: does the charity donation
    #    now follow the person's real dictator giving?
    don = res.get("donation_rho_with_human_dictator", {})
    rows = [(LABELS[c], don[c]) for c in ("survey", "survey_other", "survey_own") if c in don]
    if rows:
        fig, ax = plt.subplots(figsize=(6.5, 2.4))
        for i, (name, v) in enumerate(rows):
            color = COLORS["control"] if "else" in name else COLORS["twin"]
            if np.isfinite(v["lo"]):
                ax.plot([v["lo"], v["hi"]], [i, i], color=color, linewidth=2, solid_capstyle="round")
            ax.scatter([v["est"]], [i], s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel("ρ between the charity donation and real dictator giving (95% CI)")
        ax.set_title("Charity donation, dictator game held out", loc="left", fontsize=10)
        _style(ax)
        fig.tight_layout()
        fig.savefig(out / "fig3_donation.png", dpi=160)
        plt.close(fig)
