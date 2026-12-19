"""Numbers and figures for the replay test (HYPOTHESES-replay.md, R1-R5).

One row per (chat, condition). The question throughout: across real
PersuasionForGood chats, does the twin's donation rank the way its human's
real donation ranked? All intervals resample people (a person's chats
together); all correlations are Spearman's rho across chats.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .p4g import P4G, TRAITS, features
from .persuasion_analysis import COLORS, INK2, _style
from .stats import cluster_boot, holm, ridge_cv_predict, summarize

warnings.filterwarnings("ignore", message="An input array is constant", category=stats.ConstantInputWarning)
PRIMARY_TRAITS = ("agreeable", "care")  # the two clearest human effects (results/human_benchmark.json)


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p)] if p.exists() else []


def rho(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(stats.spearmanr(x[ok], y[ok]).statistic)


def table(records: pd.DataFrame, survey_pred: pd.Series, people: pd.DataFrame) -> pd.DataFrame:
    """One row per chat: the human's donation, each condition's, the survey benchmark and traits."""
    ok = records[records.cents.notna()]
    first = ok[ok.rep == 0]
    wide = first.pivot_table(index="dialog_id", columns="condition", values="cents", aggfunc="first")
    # Chat facts from chat records only: a baseline record carries no script.
    chat_rows = records[(records.rep == 0) & (records.condition != "baseline")]
    meta = chat_rows.drop_duplicates("dialog_id").set_index("dialog_id")[
        ["persuadee", "human_cents", "asked", "script_len"]]
    t = meta.join(wide, how="left")
    # The baseline is per person, recorded on that person's first chat; give it to all their chats.
    if "baseline" in t:
        t["baseline"] = t.groupby("persuadee")["baseline"].transform("first")
    t["survey"] = survey_pred.reindex(t.index)
    t = t.join(people, on="persuadee")
    rep1 = ok[(ok.rep == 1) & (ok.condition == "twin")].set_index("dialog_id").cents
    t["twin_rep1"] = rep1.reindex(t.index)
    return t[t.human_cents.notna()]


def survey_benchmark(p4g: P4G) -> tuple[pd.Series, pd.DataFrame]:
    """Out-of-sample ridge prediction of each chat's donation from the persuadee's
    answers (all 982 chats, people kept within folds), and each person's traits."""
    d = p4g.pairs().dropna(subset=["donation"])
    pred = ridge_cv_predict(features(d, "ee_").values, 100 * d["donation"].values, d["ee_B3"].values)
    people = d.drop_duplicates("ee_B3").set_index("ee_B3")[[f"ee_{t}" for t in TRAITS]]
    people.columns = TRAITS
    return pd.Series(pred, index=d.index), people


def _diff_rho(a: str, b: str):
    return lambda f: rho(f[a], f.human_cents) - rho(f[b], f.human_cents)


def _spread(t: pd.DataFrame, col: str) -> dict:
    v = t[col].dropna()
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(v.median()),
            "sd": float(v.std()), "share_gave_any": float((v > 0).mean())}


def trait_profile(t: pd.DataFrame, col: str) -> pd.Series:
    return pd.Series({tr: rho(t[tr], t[col]) for tr in TRAITS})


def first_two_chats(t: pd.DataFrame, col: str) -> pd.DataFrame:
    """For people in two or more chats: their first and second chat (by dialog id), side by side."""
    sub = t.dropna(subset=[col]).sort_index()
    sub = sub[sub.groupby("persuadee")[col].transform("size") >= 2]
    g = sub.groupby("persuadee")[col]
    # GOTCHA: groupby.nth keeps original row order, which interleaves people;
    # agg keeps one row per person, so first and second stay aligned.
    return pd.DataFrame({"first": g.agg(lambda s: s.iloc[0]), "second": g.agg(lambda s: s.iloc[1])})


def analyze(run_dir: Path, p4g: P4G | None = None) -> dict:
    records = pd.DataFrame(_jsonl(run_dir / "records.jsonl"))
    p4g = p4g or P4G()
    survey_pred, people = survey_benchmark(p4g)
    t = table(records, survey_pred, people)
    both = t.dropna(subset=["twin", "control"])
    res: dict = {"n_chats": int(len(t)), "n_people": int(t.persuadee.nunique()),
                 "status": records.status.str.split(":").str[0].value_counts().to_dict(),
                 "clamped": int(records.clamped.sum()),
                 "rho_with_human": {}, "predictions": {}}

    # How well each source ranks chats the way the humans' donations ranked.
    for col in ("twin", "control", "baseline", "survey"):
        if col in t:
            f = t.dropna(subset=[col])
            res["rho_with_human"][col] = summarize(rho(f[col], f.human_cents),
                                                   cluster_boot(lambda x: rho(x[col], x.human_cents), f, "persuadee"))

    # R1: the persona adds individual information beyond the script.
    res["predictions"]["R1_twin_minus_control"] = summarize(
        _diff_rho("twin", "control")(both), cluster_boot(_diff_rho("twin", "control"), both, "persuadee"))
    # R2: twins vs the survey benchmark on the same chats (prediction: not above it).
    tw = t.dropna(subset=["twin"])
    res["predictions"]["R2_twin_minus_survey"] = summarize(
        _diff_rho("twin", "survey")(tw), cluster_boot(_diff_rho("twin", "survey"), tw, "persuadee"))
    # R3: too alike, too generous.
    res["spread"] = {c: _spread(t, c) for c in ("human_cents", "twin", "control", "baseline") if c in t}
    sd_diff = lambda f: f.twin.std() - f.human_cents.std()  # noqa: E731
    med_diff = lambda f: f.twin.median() - f.human_cents.median()  # noqa: E731
    res["predictions"]["R3_sd_twin_minus_human"] = summarize(sd_diff(tw), cluster_boot(sd_diff, tw, "persuadee"))
    res["predictions"]["R3_median_twin_minus_human"] = summarize(med_diff(tw), cluster_boot(med_diff, tw, "persuadee"))
    # R4: trait effects, twin vs human, on the same chats.
    twin_prof, human_prof = trait_profile(tw, "twin"), trait_profile(tw, "human_cents")
    prof_corr = lambda f: rho(trait_profile(f, "twin"), trait_profile(f, "human_cents"))  # noqa: E731
    res["trait_profile"] = {tr: {"twin": twin_prof[tr], "human": human_prof[tr]} for tr in TRAITS}
    res["predictions"]["R4_profile_correlation"] = summarize(
        prof_corr(tw), cluster_boot(prof_corr, tw, "persuadee", n=500))
    for tr in PRIMARY_TRAITS:
        amp = lambda f, tr=tr: rho(f[tr], f.twin) - rho(f[tr], f.human_cents)  # noqa: E731
        res["predictions"][f"R4_{tr}_twin_minus_human"] = summarize(amp(tw), cluster_boot(amp, tw, "persuadee"))
    # R5: twins more consistent across one person's chats than the person was.
    pair_t, pair_h = first_two_chats(tw, "twin"), first_two_chats(tw, "human_cents")
    res["consistency"] = {"people": int(len(pair_t)),
                          "twin": rho(pair_t["first"], pair_t["second"]),
                          "human": rho(pair_h["first"], pair_h["second"])}
    cons = lambda f: (rho(*first_two_chats(f, "twin")[["first", "second"]].values.T)  # noqa: E731
                      - rho(*first_two_chats(f, "human_cents")[["first", "second"]].values.T))
    res["predictions"]["R5_twin_minus_human_consistency"] = summarize(
        res["consistency"]["twin"] - res["consistency"]["human"], cluster_boot(cons, tw, "persuadee", n=1000))
    adj = holm({k: v["p"] for k, v in res["predictions"].items()})
    for k, v in res["predictions"].items():
        v["p_holm"] = adj.get(k, float("nan"))

    # Exploratory: noise, scripts that reach the ask, giving anything at all.
    rep = t.dropna(subset=["twin", "twin_rep1"])
    res["exploratory"] = {
        "twin_replicate_rho": rho(rep.twin, rep.twin_rep1), "replicated_chats": int(len(rep)),
        "rho_twin_when_script_has_ask": rho(tw[tw.asked].twin, tw[tw.asked].human_cents),
        "rho_twin_when_script_has_no_ask": rho(tw[~tw.asked].twin, tw[~tw.asked].human_cents),
        "gave_any_agreement": float(((tw.twin > 0) == (tw.human_cents > 0)).mean()),
    }
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    t.to_csv(out / "chats.csv")
    figures(t, res, out)
    return res


def figures(t: pd.DataFrame, res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Who ranks the chats like the real donations did?
    labels = {"survey": "Survey benchmark (ridge on the same answers)", "baseline": "Twin, no chat",
              "control": "No-persona agent, same script", "twin": "Twin, same script"}
    rows = [(labels[k], res["rho_with_human"][k]) for k in ("survey", "baseline", "control", "twin")
            if k in res["rho_with_human"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for i, (name, v) in enumerate(rows):
        color = COLORS["human"] if name.startswith("Survey") else (
            COLORS["control"] if name.startswith("No-persona") else COLORS["twin"])
        ax.plot([v["lo"], v["hi"]], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.scatter([v["est"]], [i], s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3)
    hum = res["consistency"]["human"]
    if np.isfinite(hum):
        ax.axvline(hum, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
        ax.text(hum - 0.01, len(rows) - 1.5, "real people vs\nthemselves\n(two chats)", fontsize=8,
                color=INK2, ha="right", va="center")
        ax.set_xlim(right=max(hum + 0.08, ax.get_xlim()[1]))
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Spearman ρ with the person's real donation (95% CI)")
    ax.set_title("Does the twin give the way its person gave?", loc="left", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig1_match.png", dpi=160)
    plt.close(fig)

    # 2. What the donations look like: real people vs twins vs no-persona agents.
    bins = np.arange(0, 211, 10)  # the last bin, [200, 210), holds full $2 donations
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for col, name, color in (("human_cents", "Real people", COLORS["human"]),
                             ("twin", "Twins", COLORS["twin"]), ("control", "No-persona agents", COLORS["control"])):
        v = t[col].dropna()
        if len(v):
            share, _ = np.histogram(v.clip(0, 200), bins=bins)
            ax.stairs(share / len(v), bins, color=color, linewidth=2, label=name)
    ax.set_xlabel("Cents donated (of 200), in 10-cent bins")
    ax.set_ylabel("Share of chats")
    ax.set_title("How much was given", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig2_distribution.png", dpi=160)
    plt.close(fig)

    # 3. Trait effects: does a trait push twins the way it pushes people?
    prof = pd.DataFrame(res["trait_profile"]).T
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    lim = float(np.nanmax(np.abs(prof.values))) * 1.15 or 0.3
    ax.plot([-lim, lim], [-lim, lim], color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.axhline(0, color="#e6e6e6", linewidth=1); ax.axvline(0, color="#e6e6e6", linewidth=1)
    ax.scatter(prof.human, prof.twin, s=36, color=COLORS["twin"], edgecolor="white", linewidth=1.2, zorder=3)
    # Label the six largest twin effects, alternating sides so neighbours don't collide.
    top = prof.twin.abs().sort_values(ascending=False).index[:6]
    for k, tr in enumerate(sorted(top, key=lambda x: (-prof.at[x, "twin"]))):
        left = k % 2 == 0
        ax.annotate(tr.replace("_", " "), (prof.at[tr, "human"], prof.at[tr, "twin"]), fontsize=8,
                    color=INK2, xytext=(-6 if left else 6, 0), textcoords="offset points",
                    ha="right" if left else "left", va="center")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Trait vs donation, real people (ρ)")
    ax.set_ylabel("Trait vs donation, twins (ρ)")
    ax.set_title("Same people, same messages: trait effects\n(dashed line: twins match people)",
                 loc="left", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig3_traits.png", dpi=160)
    plt.close(fig)
