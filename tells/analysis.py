"""Turn a run directory into numbers and figures.

Every claim in the README comes from `analyze(run_dir)`. The order of the
questions matters: before asking *which* personalities win, we check whether
winning is a stable property of a player at all (split-half reliability).
If it is not, "winners" and "losers" differ by chance and any personality gap
between them would be noise.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .data import BIG5

COLORS = {"twin": "#257de0", "control": "#f47230", "human": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TRAITS = list(BIG5) + ["risk_aversion"]
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path)] if path.exists() else []


def load(run_dir: Path) -> dict:
    players = json.loads((run_dir / "players.json").read_text())
    dec = pd.DataFrame(_jsonl(run_dir / "decisions.jsonl"))
    matches = pd.DataFrame(_jsonl(run_dir / "matches.jsonl"))
    surveys = pd.DataFrame(_jsonl(run_dir / "surveys.jsonl"))
    return {"players": players, "decisions": dec, "matches": matches, "surveys": surveys,
            "cost": json.loads((run_dir / "cost.json").read_text()) if (run_dir / "cost.json").exists() else {}}


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def boot_ci(f, *arrays, n: int = 2000) -> tuple[float, float]:
    """Percentile bootstrap CI over rows (players), resampling all arrays together."""
    m = len(arrays[0])
    vals = []
    for _ in range(n):
        idx = RNG.integers(0, m, m)
        try:
            v = f(*(a[idx] for a in arrays))
        except Exception:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def corr(x, y, method: str = "pearson") -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
        return {"r": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "n": int(len(x))}
    fn = stats.pearsonr if method == "pearson" else stats.spearmanr
    r, p = fn(x, y)
    lo, hi = boot_ci(lambda a, b: fn(a, b)[0] if np.std(a) > 0 and np.std(b) > 0 else np.nan, x, y)
    return {"r": float(r), "lo": lo, "hi": hi, "p": float(p), "n": int(len(x))}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    items = sorted((p, k) for k, p in pvals.items() if np.isfinite(p))
    m, out, running = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def spearman_brown(r: float) -> float:
    """Reliability of the full measure from a split-half correlation. Only
    defined for r > 0; a non-positive split-half means no measurable reliability."""
    return 2 * r / (1 + r) if np.isfinite(r) and r > 0 else float("nan")


# ---------------------------------------------------------------------------
# Per-player tables
# ---------------------------------------------------------------------------

def outcomes(matches: pd.DataFrame, phase: str) -> pd.DataFrame:
    rows = []
    for _, m in matches[matches.phase == phase].iterrows():
        for i, p in enumerate(m.players):
            rows.append({"player": p, "round_no": m.round_no, "net": m.net[i], "hands": m.hands})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df


def chips_per_hand(o: pd.DataFrame) -> pd.Series:
    g = o.groupby("player")
    return g.net.sum() / g.hands.sum()


def split_half(o: pd.DataFrame) -> dict:
    """Correlate odd-round and even-round results across players."""
    odd = chips_per_hand(o[o.round_no % 2 == 1])
    even = chips_per_hand(o[o.round_no % 2 == 0])
    both = pd.concat([odd.rename("odd"), even.rename("even")], axis=1).dropna()
    c = corr(both.odd.values, both.even.values)
    c["spearman_brown"] = spearman_brown(c["r"])
    return c


def behavior(dec: pd.DataFrame, phase: str | None = None) -> pd.DataFrame:
    d = dec[dec.kind == "llm"].copy()
    if phase:
        d = d[d.phase == phase]
    d["raise"] = (d.action == "r").astype(float)
    d["facing_bet"] = d.legal.apply(lambda l: "f" in l)
    d["fold"] = (d.action == "f").astype(float)
    paired = d.board.notna() & (d.card == d.board)
    d["bluff_spot"] = (d.card == 0) & ~paired  # an unpaired Jack: the weakest holding
    # Pooled raise rate at each information set: what an average player does here.
    base = d.groupby("infoset")["raise"].transform("mean")
    d["raise_excess"] = d["raise"] - base
    d["null_var"] = base * (1 - base)
    g = d.groupby("player")
    out = pd.DataFrame({
        "decisions": g.size(),
        "raise_rate": g["raise"].mean(),
        "aggression": g["raise_excess"].mean(),  # card-adjusted: + raises more than others in the same spot
        "aggression_z": g["raise_excess"].sum() / np.sqrt(g["null_var"].sum().clip(lower=1e-9)),
        "fold_to_bet": d[d.facing_bet].groupby("player")["fold"].mean(),
        "bluff_rate": d[d.bluff_spot].groupby("player")["raise"].mean(),
        "eq_agreement": g["eq_prob_of_action"].mean(),
        "scout_rate": g["scouted"].mean(),
        "fallback_rate": g["fallback"].mean(),
        "api_turns": g["api_turns"].mean(),
    })
    return out


def survey_table(surveys: pd.DataFrame, when: str) -> pd.DataFrame:
    s = surveys[surveys.when == when].set_index("player")
    big5 = pd.DataFrame(s.big5.tolist(), index=s.index)
    big5["risk_aversion"] = s.risk_aversion
    big5["n_bfi"], big5["n_risk"] = s.n_bfi, s.n_risk
    return big5


def build_table(run: dict) -> pd.DataFrame:
    meta = pd.DataFrame([{"player": p["player"], "group": p["group"], "pid": p["pid"],
                          **{f"human_{k}": v for k, v in (p["human"] or {}).items()}}
                         for p in run["players"]]).set_index("player")
    t = meta
    t = t.join(survey_table(run["surveys"], "pre").add_prefix("self_"))
    post = survey_table(run["surveys"], "post")
    if not post.empty:
        t = t.join(post.add_prefix("post_"))
    t = t.join(behavior(run["decisions"], "tournament").add_prefix("tb_"))
    t = t.join(behavior(run["decisions"], "exam").add_prefix("eb_"))
    t["tournament_cph"] = chips_per_hand(outcomes(run["matches"], "tournament"))
    t["exam_cph"] = chips_per_hand(outcomes(run["matches"], "exam"))
    return t


# ---------------------------------------------------------------------------
# The analyses
# ---------------------------------------------------------------------------

def overdispersion(t: pd.DataFrame, col: str = "tb_aggression_z") -> dict:
    """Var of card-adjusted aggression z-scores. ~1 if players differ only by chance."""
    out = {}
    for g in ("twin", "control"):
        z = t.loc[t.group == g, col].dropna().values
        if len(z) >= 3:
            v = float(np.var(z, ddof=1))
            lo, hi = boot_ci(lambda a: np.var(a, ddof=1), z)
            out[g] = {"var": v, "lo": lo, "hi": hi, "n": len(z)}
    return out


def fidelity(t: pd.DataFrame) -> dict:
    tw = t[t.group == "twin"]
    out = {}
    for tr in TRAITS:
        h, s = tw[f"human_{tr}"].values, tw[f"self_{tr}"].values
        c = corr(s, h)
        ok = np.isfinite(h) & np.isfinite(s)
        c["mae"] = float(np.mean(np.abs(s[ok] - h[ok]))) if ok.any() else float("nan")
        c["mae_baseline_mean"] = float(np.mean(np.abs(np.mean(h[ok]) - h[ok]))) if ok.any() else float("nan")
        c["sd_twin"], c["sd_human"] = float(np.nanstd(s)), float(np.nanstd(h))
        c["mean_twin"], c["mean_human"] = float(np.nanmean(s)), float(np.nanmean(h))
        ctrl = t.loc[t.group == "control", f"self_{tr}"]
        c["mean_control"] = float(ctrl.mean()) if len(ctrl) else float("nan")
        out[tr] = c
    return out


PREDICTORS_HUMAN = [f"human_{x}" for x in TRAITS] + [
    "human_crt", "human_fluid_intelligence", "human_numeracy", "human_overconfidence",
    "human_need_for_cognition"]
PREDICTORS_SELF = [f"self_{x}" for x in TRAITS]
PREDICTORS_BEHAVIOR = ["tb_aggression", "tb_fold_to_bet", "tb_bluff_rate", "tb_eq_agreement", "tb_scout_rate"]


def predictors_of(t: pd.DataFrame, outcome: str, cols: list[str]) -> dict:
    tw = t[t.group == "twin"]
    res = {c: corr(tw[c].values, tw[outcome].values, "spearman") for c in cols if c in tw}
    adj = holm({k: v["p"] for k, v in res.items()})
    for k in res:
        res[k]["p_holm"] = adj.get(k, float("nan"))
    return res


def trait_behavior(t: pd.DataFrame) -> dict:
    """Which traits show up in play? Human-measured and twin-reported traits
    against card-adjusted aggression and folding to bets (Spearman, Holm within
    each source). If self-reports track behavior but human traits do not, the
    twin is consistent with itself rather than with its person."""
    tw = t[t.group == "twin"]
    out = {}
    for source in ("human", "self"):
        res = {}
        for tr in TRAITS:
            for beh in ("tb_aggression", "tb_fold_to_bet", "tb_bluff_rate"):
                res[f"{tr}~{beh[3:]}"] = corr(tw[f"{source}_{tr}"].values, tw[beh].values, "spearman")
        adj = holm({k: v["p"] for k, v in res.items()})
        for k in res:
            res[k]["p_holm"] = adj.get(k, float("nan"))
        out[source] = res
    return out


def winners_vs_losers(t: pd.DataFrame, outcome: str = "tournament_cph") -> dict:
    tw = t[t.group == "twin"].dropna(subset=[outcome])
    q = tw[outcome].quantile([0.25, 0.75])
    top, bot = tw[tw[outcome] >= q[0.75]], tw[tw[outcome] <= q[0.25]]
    out = {}
    for c in [f"human_{x}" for x in TRAITS] + [f"self_{x}" for x in TRAITS] + ["tb_aggression", "tb_fold_to_bet", "tb_bluff_rate"]:
        if c not in tw:
            continue
        z = (tw[c] - tw[c].mean()) / tw[c].std()
        a, b = z[top.index].dropna().values, z[bot.index].dropna().values
        if len(a) < 3 or len(b) < 3:
            continue
        d = float(np.mean(a) - np.mean(b))
        u = stats.mannwhitneyu(a, b)
        diffs = [np.mean(RNG.choice(a, len(a))) - np.mean(RNG.choice(b, len(b))) for _ in range(2000)]
        out[c] = {"diff_sd": d, "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)),
                  "p": float(u.pvalue), "n_top": len(a), "n_bottom": len(b)}
    adj = holm({k: v["p"] for k, v in out.items() if k.startswith("human_")})
    for k in out:
        out[k]["p_holm_human"] = adj.get(k, float("nan"))
    return out


def experience_shift(t: pd.DataFrame) -> dict:
    tw = t[t.group == "twin"]
    out = {}
    for tr in TRAITS:
        if f"post_{tr}" not in tw:
            continue
        delta = tw[f"post_{tr}"] - tw[f"self_{tr}"]
        out[tr] = {"mean_shift": float(delta.mean()),
                   "shift_vs_result": corr(delta.values, tw.tournament_cph.values, "spearman")}
    return out


def learning_curve(matches: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    o = outcomes(matches, "tournament")
    o["group"] = o.player.map(t.group)
    o["cph"] = o.net / o.hands
    return o.groupby(["round_no", "group"]).cph.mean().unstack()


def item_level(run: dict) -> dict:
    """Twin's 44 Big Five answers against its own human's, item by item.

    Two yardsticks:
      * baseline: always answering the most common answer among all 2,058 humans
      * lineup: rank of the twin's own human among all sampled humans when
        humans are sorted by how closely their 44 answers match the twin's
        (rank 1 = the twin is closest to its own person; chance = middle)
    """
    from .data import Twin2K
    data = Twin2K()
    items = [it.item_id for it in data.bfi_items()]
    pre = run["surveys"][run["surveys"].when == "pre"].set_index("player")
    twins = [p for p in run["players"] if p["group"] == "twin" and p["player"] in pre.index]
    if not twins:
        return {}
    human = {p["player"]: np.array([data.num.at[p["pid"], i] for i in items], float) for p in twins}
    twin = {p["player"]: np.array([pre.at[p["player"], "bfi"].get(i, np.nan) for i in items], float)
            for p in twins}
    mode = data.num[items].mode().iloc[0].values.astype(float)
    exact = np.mean([np.nanmean(twin[k] == human[k]) for k in human])
    within1 = np.mean([np.nanmean(np.abs(twin[k] - human[k]) <= 1) for k in human])
    base_exact = np.mean([np.mean(mode == human[k]) for k in human])
    base_within1 = np.mean([np.mean(np.abs(mode - human[k]) <= 1) for k in human])
    keys = list(human)
    H = np.vstack([human[k] for k in keys])
    ranks = []
    for i, k in enumerate(keys):
        t = twin[k]
        ok = np.isfinite(t)
        if ok.sum() < 10:
            continue
        dist = np.abs(H[:, ok] - t[ok]).mean(axis=1)  # mean absolute difference per human
        ranks.append(int((dist < dist[i]).sum() + 1))
    ranks = np.array(ranks)
    # controls (no persona) answer the same for everyone, so they set the floor
    ctrl = [p["player"] for p in run["players"] if p["group"] == "control" and p["player"] in pre.index]
    ctrl_exact = (np.mean([np.mean([np.nanmean(np.array([pre.at[c, "bfi"].get(i, np.nan) for i in items], float)
                                                     == human[k]) for k in human]) for c in ctrl])
                  if ctrl else float("nan"))
    return {"exact": float(exact), "within_one": float(within1),
            "baseline_mode_exact": float(base_exact), "baseline_mode_within_one": float(base_within1),
            "control_exact": float(ctrl_exact),
            "lineup_size": len(keys), "lineup_median_rank": float(np.median(ranks)),
            "lineup_top1": float(np.mean(ranks == 1)), "lineup_top10pct": float(np.mean(ranks <= max(1, len(keys) // 10))),
            "lineup_chance_median": (len(keys) + 1) / 2,
            "twin_distinct_profiles": int(len({tuple(np.nan_to_num(v)) for v in twin.values()}))}


def analyze(run_dir: Path, out_dir: Path | None = None) -> dict:
    run = load(run_dir)
    t = build_table(run)
    out_dir = out_dir or run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_dir / "players.csv")

    tour = outcomes(run["matches"], "tournament")
    ex = run["decisions"]
    res = {
        "n": {"twins": int((t.group == "twin").sum()), "controls": int((t.group == "control").sum()),
              "tournament_hands": int(run["matches"].loc[run["matches"].phase == "tournament", "hands"].sum()),
              "exam_hands": int(run["matches"].loc[run["matches"].phase == "exam", "hands"].sum()),
              "llm_decisions": int((ex.kind == "llm").sum())},
        "reliability": {"tournament_split_half": split_half(tour)},
        "exam": {g: {"mean_cph": float(t.loc[t.group == g, "exam_cph"].mean()),
                     "ci": boot_ci(np.mean, t.loc[t.group == g, "exam_cph"].dropna().values),
                     "share_beating_nash": float((t.loc[t.group == g, "exam_cph"] > 0).mean())}
                 for g in ("twin", "control")},
        "agreement_with_nash": {g: float(t.loc[t.group == g, "tb_eq_agreement"].mean()) for g in ("twin", "control")},
        "overdispersion": overdispersion(t),
        "fidelity": fidelity(t),
        "item_level": item_level(run),
        "behavioral_validity": {
            "human_risk_vs_aggression": corr(t.loc[t.group == "twin", "human_risk_aversion"],
                                             t.loc[t.group == "twin", "tb_aggression"], "spearman"),
            "self_risk_vs_aggression": corr(t.loc[t.group == "twin", "self_risk_aversion"],
                                            t.loc[t.group == "twin", "tb_aggression"], "spearman"),
            "human_risk_vs_fold_to_bet": corr(t.loc[t.group == "twin", "human_risk_aversion"],
                                              t.loc[t.group == "twin", "tb_fold_to_bet"], "spearman"),
        },
        "trait_behavior": trait_behavior(t),
        "predictors_tournament": {
            "human": predictors_of(t, "tournament_cph", PREDICTORS_HUMAN),
            "self_report": predictors_of(t, "tournament_cph", PREDICTORS_SELF),
            "behavior": predictors_of(t, "tournament_cph", PREDICTORS_BEHAVIOR),
        },
        "predictors_exam": {
            "human": predictors_of(t, "exam_cph", PREDICTORS_HUMAN),
            "behavior": predictors_of(t, "exam_cph", ["eb_aggression", "eb_fold_to_bet", "eb_bluff_rate", "eb_eq_agreement"]),
        },
        "exam_vs_tournament": corr(t.loc[t.group != "x", "exam_cph"], t.loc[t.group != "x", "tournament_cph"], "spearman"),
        "winners_vs_losers": winners_vs_losers(t),
        "experience_shift": experience_shift(t),
        "process": {g: {k: float(t.loc[t.group == g, f"tb_{k}"].mean()) for k in
                        ("scout_rate", "fallback_rate", "api_turns", "raise_rate", "fold_to_bet", "bluff_rate")}
                    for g in ("twin", "control")},
        "cost": run["cost"],
    }
    lc = learning_curve(run["matches"], t)
    res["learning_curve"] = {str(k): v for k, v in lc.round(4).to_dict(orient="index").items()}
    (out_dir / "results.json").write_text(json.dumps(_clean(res), indent=1))
    figures(t, res, lc, out_dir)
    return res


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (np.floating,)):
        return _clean(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def figures(t: pd.DataFrame, res: dict, lc: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tw = t[t.group == "twin"]
    names = {"extraversion": "Extraversion", "agreeableness": "Agreeableness",
             "conscientiousness": "Conscientiousness", "neuroticism": "Neuroticism",
             "openness": "Openness", "risk_aversion": "Risk aversion"}

    # 1. Fidelity: does the twin describe itself the way its human did?
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.4))
    for ax, tr in zip(axes.flat, TRAITS):
        h, s = tw[f"human_{tr}"], tw[f"self_{tr}"]
        ax.scatter(h, s, s=22, color=COLORS["twin"], edgecolor="white", linewidth=0.8, zorder=3)
        lims = (min(h.min(), s.min()), max(h.max(), s.max()))
        ax.plot(lims, lims, color=INK2, linewidth=1, linestyle="--", zorder=2)
        f = res["fidelity"][tr]
        ax.set_title(f"{names[tr]}   r = {f['r']:.2f}", fontsize=10, loc="left")
        ax.set_xlabel("Human (their own survey)", fontsize=9)
        ax.set_ylabel("Twin (same survey)", fontsize=9)
        _style(ax)
    fig.suptitle("Do twins describe themselves the way their humans did?", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig1_fidelity.png", dpi=160)
    plt.close(fig)

    # 2. Winners vs losers: standardized difference, human-measured vs twin-reported traits
    wl = res["winners_vs_losers"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ys = np.arange(len(TRAITS))
    for off, prefix, label, color in ((-0.17, "human_", "Measured in the human", COLORS["human"]),
                                      (0.17, "self_", "Reported by the twin", COLORS["twin"])):
        for i, tr in enumerate(TRAITS):
            k = prefix + tr
            if k not in wl:
                continue
            v = wl[k]
            ax.plot([v["lo"], v["hi"]], [i + off, i + off], color=color, linewidth=2, solid_capstyle="round")
            ax.scatter([v["diff_sd"]], [i + off], s=40, color=color, edgecolor="white", linewidth=1.5,
                       zorder=3, label=label if i == 0 else None)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(ys, [names[x] for x in TRAITS])
    ax.invert_yaxis()
    ax.set_xlabel("Top quarter minus bottom quarter of tournament results (in SDs, 95% CI)")
    ax.set_title("Do the winners have a different personality from the losers?", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig2_winners_vs_losers.png", dpi=160)
    plt.close(fig)

    # 3. Behavior: is a twin's aggression tied to its human's measured risk attitude?
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    allz = t["tb_aggression_z"].dropna()
    edge = max(4.0, float(np.ceil(allz.abs().max()))) if len(allz) else 4.0
    bins = np.linspace(-edge, edge, 33)
    for g, style in (("twin", "stepfilled"), ("control", "step")):
        z = t.loc[t.group == g, "tb_aggression_z"].dropna()
        ax.hist(z, bins=bins, density=True, histtype=style, color=COLORS[g],
                alpha=0.55 if style == "stepfilled" else 1.0, linewidth=2,
                label=f"{g}s (n={len(z)}, variance {np.var(z, ddof=1):.1f})")
    xs = np.linspace(-edge, edge, 200)
    ax.plot(xs, stats.norm.pdf(xs), color=INK2, linestyle="--", linewidth=1, label="chance only")
    ax.set_xlabel("Card-adjusted aggression (z; chance alone gives SD ≈ 1)")
    ax.set_ylabel("Density")
    ax.set_title("Do personas make players differ?", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax = axes[1]
    ax.scatter(tw.human_risk_aversion, tw.tb_aggression, s=22, color=COLORS["twin"],
               edgecolor="white", linewidth=0.8, zorder=3)
    c = res["behavioral_validity"]["human_risk_vs_aggression"]
    ax.set_title(f"Risk-averse human → cautious twin?\nSpearman ρ = {c['r']:.2f}, 95% CI "
                 f"[{c['lo']:.2f}, {c['hi']:.2f}]", loc="left", fontsize=11)
    ax.set_xlabel("Human's risk aversion (held-out lottery choices)")
    ax.set_ylabel("Twin's card-adjusted aggression")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig3_behavior.png", dpi=160)
    plt.close(fig)

    # 4. Learning across rounds
    if not lc.empty:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for g in lc.columns:
            ax.plot(lc.index, lc[g], color=COLORS.get(g, INK2), linewidth=2, marker="o", markersize=5,
                    label=f"{g}s")
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xlabel("Tournament round")
        ax.set_ylabel("Mean chips per hand")
        ax.set_title("Results by round", loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=9)
        _style(ax)
        fig.tight_layout()
        fig.savefig(out / "fig4_rounds.png", dpi=160)
        plt.close(fig)
