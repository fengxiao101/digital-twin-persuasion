"""Numbers and figures for the persuasion round-robin.

The donation matrix Y[i, j] holds the cents listener j gave after persuader i
talked to them. Every claim in the README comes from `analyze(run_dir)`.

Order of questions:
  1. Reliability: do persuaders (and listeners) rank the same on two random
     halves of their partners? Without it, nothing below is interpreted.
  2. Where the variance lives: persuader vs listener vs pair vs noise
     (a Social-Relations-Model style decomposition, self-pairs excluded).
  3. Which human traits make a twin persuasive, or generous; compared with the
     human benchmark from PersuasionForGood.
  4. Individual validity: a listener-twin's generosity vs its human's real,
     held-out generosity in money games.
  5. Self-play, similarity, message style (exploratory).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .data import BIG5
from .stats import boot_ci, corr, holm, spearman_brown

ROOT = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(0)
# A row or column with no observed cell (possible in partial runs) is expected
# and handled as NaN; numpy's warning about it adds nothing.
warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
COLORS = {"twin": "#257de0", "control": "#f47230", "human": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
HUMAN_TRAITS = list(BIG5) + ["crt", "fluid_intelligence", "numeracy", "need_for_cognition"]
GENEROSITY = ["dictator_given", "trust_sent", "ultimatum_offered", "trust_returned_share"]
P4G_NAME = {"extraversion": "extrovert", "agreeableness": "agreeable",
            "conscientiousness": "conscientious", "neuroticism": "neurotic", "openness": "open"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p)] if p.exists() else []


def load(run_dir: Path) -> dict:
    players = json.loads((run_dir / "players.json").read_text())
    conv = pd.DataFrame(_jsonl(run_dir / "conversations.jsonl"))
    return {"players": players, "conversations": conv,
            "surveys": pd.DataFrame(_jsonl(run_dir / "surveys.jsonl")),
            "baselines": pd.DataFrame(_jsonl(run_dir / "baselines.jsonl")),
            "cost": json.loads((run_dir / "cost.json").read_text()) if (run_dir / "cost.json").exists() else {}}


def donation_matrix(conv: pd.DataFrame, ids: list[str], replicate: int = 0) -> pd.DataFrame:
    """Persuader x listener matrix of cents; failed conversations stay missing (NaN)."""
    c = conv[(conv.replicate == replicate) & (conv.status == "ok")]
    m = c.pivot_table(index="persuader", columns="listener", values="cents", aggfunc="mean")
    return m.reindex(index=ids, columns=ids)


# ---------------------------------------------------------------------------
# Estimators (checked on simulated data in tests/test_persuasion_analysis.py)
# ---------------------------------------------------------------------------

def off_diagonal(Y: np.ndarray) -> np.ndarray:
    Y = Y.astype(float).copy()
    np.fill_diagonal(Y, np.nan)
    return Y


def additive_fit(Y: np.ndarray, iters: int = 200) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares fit of y_ij = mu + a_i + b_j on the observed off-diagonal cells.

    Alternating updates handle missing cells (the diagonal, failed chats).
    Returns mu, persuader effects a, listener effects b, residual matrix.
    """
    Y = off_diagonal(Y)
    obs = ~np.isnan(Y)
    mu = np.nanmean(Y)
    a = np.zeros(Y.shape[0])
    b = np.zeros(Y.shape[1])
    for _ in range(iters):
        a = np.nanmean(Y - mu - b[None, :], axis=1)
        a -= np.nanmean(a)
        b = np.nanmean(Y - mu - a[:, None], axis=0)
        b -= np.nanmean(b)
    resid = np.where(obs, Y - mu - a[:, None] - b[None, :], np.nan)
    return float(mu), a, b, resid


def decompose(Y: np.ndarray, Y_rep: np.ndarray | None = None) -> dict:
    """Variance of donations split into persuader, listener, pair and noise parts.

    Method of moments: the spread of the fitted effects minus what the residual
    noise alone would add to them. With replicated pairs, noise is estimated
    directly from repeat conversations, and pair "chemistry" = residual - noise.
    """
    mu, a, b, resid = additive_fit(Y)
    n_obs = np.sum(~np.isnan(resid))
    k_row = np.sum(~np.isnan(resid), axis=1).mean()
    k_col = np.sum(~np.isnan(resid), axis=0).mean()
    dof = n_obs - len(a) - len(b) + 1
    var_resid = float(np.nansum(resid ** 2) / dof)
    var_a = max(0.0, float(np.var(a, ddof=1) - var_resid / k_row))
    var_b = max(0.0, float(np.var(b, ddof=1) - var_resid / k_col))
    out = {"mean": mu, "persuader": var_a, "listener": var_b, "residual": var_resid}
    if Y_rep is not None:
        Y0, Y1 = off_diagonal(Y), off_diagonal(Y_rep)
        both = ~np.isnan(Y0) & ~np.isnan(Y1)
        if both.sum() >= 5:
            noise = float(np.mean((Y0[both] - Y1[both]) ** 2) / 2)
            out["noise"] = noise
            out["pair"] = max(0.0, var_resid - noise)
            out["n_replicated_pairs"] = int(both.sum())
    total = out["persuader"] + out["listener"] + out["residual"]
    out["share"] = {k: out[k] / total for k in ("persuader", "listener", "residual")} if total > 0 else {}
    return out


def listener_minus_persuader(Y: np.ndarray, Y_rep: np.ndarray | None = None) -> dict:
    """Listener variance minus persuader variance, with a leave-one-agent-out
    jackknife standard error (removing an agent drops its row and column)."""
    full = decompose(Y, Y_rep)
    est = full["listener"] - full["persuader"]
    n = Y.shape[0]
    reps = []
    for k in range(n):
        keep = np.r_[0:k, k + 1:n]
        sub_rep = Y_rep[np.ix_(keep, keep)] if Y_rep is not None else None
        d = decompose(Y[np.ix_(keep, keep)], sub_rep)
        reps.append(d["listener"] - d["persuader"])
    reps = np.array(reps)
    se = float(np.sqrt((n - 1) / n * np.sum((reps - reps.mean()) ** 2)))
    return {"difference": float(est), "se": se, "lo": float(est - 1.96 * se), "hi": float(est + 1.96 * se),
            "listener": full["listener"], "persuader": full["persuader"]}


def split_half(Y: np.ndarray, rows: np.ndarray, axis: int, n_splits: int = 200) -> dict:
    """Reliability of row scores (axis=1: persuaders over listeners) or column
    scores (axis=0: listeners over persuaders), averaged over random splits."""
    Y = off_diagonal(Y)
    M = Y if axis == 1 else Y.T
    partners = M.shape[1]
    rs = []
    for _ in range(n_splits):
        mask = RNG.permutation(partners) < partners // 2
        h1 = np.nanmean(M[:, mask], axis=1)[rows]
        h2 = np.nanmean(M[:, ~mask], axis=1)[rows]
        ok = np.isfinite(h1) & np.isfinite(h2)
        if ok.sum() >= 4 and np.std(h1[ok]) > 0 and np.std(h2[ok]) > 0:
            rs.append(np.corrcoef(h1[ok], h2[ok])[0, 1])
    r = float(np.mean(rs)) if rs else float("nan")
    return {"split_half_r": r, "reliability": spearman_brown(r), "n": int(len(rows))}


# ---------------------------------------------------------------------------
# The study's analyses
# ---------------------------------------------------------------------------

def player_table(run: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = [p["player"] for p in run["players"]]
    Y = donation_matrix(run["conversations"], ids, 0)
    t = pd.DataFrame([{"player": p["player"], "group": p["group"], "pid": p["pid"],
                       **{f"human_{k}": v for k, v in (p["human"] or {}).items()}}
                      for p in run["players"]]).set_index("player")
    Yo = off_diagonal(Y.values)
    t["persuader_score"] = np.nanmean(Yo, axis=1)     # cents raised, averaged over all other listeners
    t["listener_score"] = np.nanmean(Yo, axis=0)      # cents given, averaged over all other persuaders
    t["self_play"] = np.diag(Y.values)
    s = run["surveys"].set_index("player")
    if not s.empty:
        big5 = pd.DataFrame(s.big5.tolist(), index=s.index).add_prefix("self_")
        gen = pd.DataFrame(s.generosity.tolist(), index=s.index).add_prefix("self_")
        t = t.join(big5).join(gen)
    b = run["baselines"]
    if not b.empty:
        t["baseline_cents"] = b.groupby("player").cents.mean()
    conv = run["conversations"]
    ok = conv[(conv.status == "ok") & (conv.replicate == 0) & (conv.persuader != conv.listener)]
    feats = []
    for _, c in ok.iterrows():
        mine = [m for m in c.messages if m["role"] == "persuader"]
        feats.append({"player": c.persuader,
                      "words": np.mean([len(m["text"].split()) for m in mine]),
                      "questions": np.mean([m["text"].count("?") for m in mine]),
                      "lookups": len(c.lookups), "truncated": np.mean([m["truncated"] for m in mine])})
    if feats:
        t = t.join(pd.DataFrame(feats).groupby("player").mean().add_prefix("style_"))
    return t, Y


def trait_effects(t: pd.DataFrame, outcome: str, cols: list[str]) -> dict:
    tw = t[t.group == "twin"]
    res = {c: corr(tw[c].values, tw[outcome].values, "spearman") for c in cols if c in tw}
    adj = holm({k: v["p"] for k, v in res.items() if v["p"] is not None and np.isfinite(v["p"])})
    for k in res:
        res[k]["p_holm"] = adj.get(k, float("nan"))
    return res


def winners_vs_losers(t: pd.DataFrame, outcome: str, cols: list[str]) -> dict:
    tw = t[t.group == "twin"].dropna(subset=[outcome])
    q = tw[outcome].quantile([0.25, 0.75])
    top, bot = tw[tw[outcome] >= q[0.75]], tw[tw[outcome] <= q[0.25]]
    out = {}
    for c in cols:
        if c not in tw:
            continue
        z = (tw[c] - tw[c].mean()) / tw[c].std()
        x, y = z[top.index].dropna().values, z[bot.index].dropna().values
        if len(x) < 3 or len(y) < 3:
            continue
        diffs = [np.mean(RNG.choice(x, len(x))) - np.mean(RNG.choice(y, len(y))) for _ in range(2000)]
        out[c] = {"diff_sd": float(np.mean(x) - np.mean(y)), "lo": float(np.percentile(diffs, 2.5)),
                  "hi": float(np.percentile(diffs, 97.5)), "p": float(stats.mannwhitneyu(x, y).pvalue),
                  "n_top": len(x), "n_bottom": len(y)}
    adj = holm({k: v["p"] for k, v in out.items()})
    for k in out:
        out[k]["p_holm"] = adj[k]
    return out


def self_play(Y: np.ndarray) -> dict:
    """Do agents persuade their own twin more than the additive model predicts?"""
    mu, a, b, _ = additive_fit(Y)
    d = np.diag(Y.astype(float))
    pred = mu + a + b
    dev = d - pred
    ok = np.isfinite(dev)
    lo, hi = boot_ci(np.mean, dev[ok])
    return {"mean_deviation_cents": float(np.mean(dev[ok])), "lo": lo, "hi": hi, "n": int(ok.sum())}


def similarity(t: pd.DataFrame, Y: pd.DataFrame, n_perm: int = 2000) -> dict:
    """Pair residual vs Big Five distance between the two humans (twins only),
    with a permutation test that shuffles which person is which (QAP)."""
    tw = t[t.group == "twin"].index
    sub = Y.loc[tw, tw].values
    _, _, _, resid = additive_fit(sub)
    traits = t.loc[tw, [f"human_{x}" for x in BIG5]].values
    traits = (traits - traits.mean(0)) / traits.std(0)

    def stat(order):
        T = traits[order]
        dist = np.sqrt(((T[:, None, :] - T[None, :, :]) ** 2).sum(-1))
        ok = np.isfinite(resid)
        return np.corrcoef(-dist[ok], resid[ok])[0, 1]  # positive = similar pairs give more
    obs = stat(np.arange(len(tw)))
    null = [stat(RNG.permutation(len(tw))) for _ in range(n_perm)]
    return {"r_similarity_vs_pair_effect": float(obs),
            "p_permutation": float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1))}


def fidelity(t: pd.DataFrame) -> dict:
    tw = t[t.group == "twin"]
    out = {}
    for x in list(BIG5) + GENEROSITY:
        if f"self_{x}" in tw and f"human_{x}" in tw:
            c = corr(tw[f"self_{x}"].values, tw[f"human_{x}"].values)
            c["sd_twin"], c["sd_human"] = float(tw[f"self_{x}"].std()), float(tw[f"human_{x}"].std())
            out[x] = c
    return out


def human_comparison(res_twin: dict, role: str) -> list[dict]:
    """Big Five effects side by side: twins here vs humans in PersuasionForGood."""
    path = ROOT / "results" / "human_benchmark.json"
    if not path.exists():
        return []
    hb = json.loads(path.read_text())
    human = hb["persuader_traits" if role == "persuader" else "persuadee_traits"]["donation"]
    rows = []
    for trait in BIG5:
        h = human.get(P4G_NAME[trait], {})
        tw = res_twin.get(f"human_{trait}", {})
        rows.append({"trait": trait, "human_rho": h.get("rho"), "human_lo": h.get("lo"), "human_hi": h.get("hi"),
                     "twin_rho": tw.get("r"), "twin_lo": tw.get("lo"), "twin_hi": tw.get("hi")})
    return rows


def analyze(run_dir: Path, out_dir: Path | None = None) -> dict:
    run = load(run_dir)
    t, Y = player_table(run)
    out_dir = out_dir or run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_dir / "players.csv")
    ids = list(Y.index)
    conv = run["conversations"]
    Y_rep = donation_matrix(conv, ids, 1).values
    twins = np.array([t.at[i, "group"] == "twin" for i in ids])
    ctrls = ~twins
    human_cols = [f"human_{x}" for x in HUMAN_TRAITS if f"human_{x}" in t]

    res = {
        "n": {"players": len(ids), "twins": int(twins.sum()), "controls": int(ctrls.sum()),
              "conversations": int(len(conv)), "failed": int((conv.status != "ok").sum()),
              "clamped": int(conv.clamped.sum()) if "clamped" in conv else 0,
              "truncated_messages": int(sum(m["truncated"] for ms in conv.messages for m in ms))},
        "mean_donation_cents": {g: float(np.nanmean(off_diagonal(Y.values)[np.ix_(mask, np.ones(len(ids), bool))]))
                                for g, mask in (("persuader_twin", twins), ("persuader_control", ctrls))},
        "baseline_cents": {g: float(t.loc[t.group == g, "baseline_cents"].mean()) for g in ("twin", "control")}
        if "baseline_cents" in t else {},
        # H4: mean donation a twin listener gives after a chat, CI over listeners.
        "twin_listener_mean_cents": _mean_ci(t.loc[t.group == "twin", "listener_score"].values),
        # Persuasion lift: giving after a chat minus giving with no chat, per twin listener.
        "twin_persuasion_lift_cents": _mean_ci((t.loc[t.group == "twin", "listener_score"]
                                                - t.loc[t.group == "twin", "baseline_cents"]).values)
        if "baseline_cents" in t else {},
        "listener_minus_persuader_variance": listener_minus_persuader(
            Y.values[np.ix_(twins, twins)], Y_rep[np.ix_(twins, twins)]),
        "reliability": {
            "persuader_twins": split_half(Y.values, np.where(twins)[0], axis=1),
            "persuader_controls": split_half(Y.values, np.where(ctrls)[0], axis=1),
            "listener_twins": split_half(Y.values, np.where(twins)[0], axis=0),
            "listener_controls": split_half(Y.values, np.where(ctrls)[0], axis=0),
        },
        "variance": {"all": decompose(Y.values, Y_rep),
                     "twins_only": decompose(Y.values[np.ix_(twins, twins)], Y_rep[np.ix_(twins, twins)])},
        "persuader_traits": trait_effects(t, "persuader_score", human_cols),
        "listener_traits": trait_effects(t, "listener_score", human_cols + [f"human_{g}" for g in GENEROSITY]),
        "persuader_style": trait_effects(t, "persuader_score",
                                         ["style_words", "style_questions", "style_lookups", "style_truncated"]),
        "listener_vs_own_survey_generosity": trait_effects(t, "listener_score", [f"self_{g}" for g in GENEROSITY]),
        "winners_vs_losers": winners_vs_losers(t, "persuader_score", [f"human_{x}" for x in BIG5]),
        "most_vs_least_generous": winners_vs_losers(t, "listener_score", [f"human_{x}" for x in BIG5]),
        "fidelity": fidelity(t),
        "self_play": self_play(Y.values),
        "similarity": similarity(t, Y) if twins.sum() >= 6 else {},
        "cost": run["cost"],
    }
    res["vs_humans"] = {"persuader": human_comparison(res["persuader_traits"], "persuader"),
                        "listener": human_comparison(res["listener_traits"], "listener")}
    (out_dir / "results.json").write_text(json.dumps(_clean(res), indent=1))
    figures(t, Y, res, out_dir)
    return res


def _mean_ci(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {}
    lo, hi = boot_ci(np.mean, x)
    return {"mean": float(np.mean(x)), "lo": lo, "hi": hi, "n": int(len(x))}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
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


def figures(t: pd.DataFrame, Y: pd.DataFrame, res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # 1. The donation matrix, persuaders and listeners sorted by their scores.
    order_p = t.sort_values("persuader_score", ascending=False).index
    order_l = t.sort_values("listener_score", ascending=False).index
    M = Y.loc[order_p, order_l].values
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#519ced", "#1b64be", "#0e3d7e"])
    cmap.set_bad("#d9d9d9")  # a failed conversation must not look like a $0 donation
    fig, ax = plt.subplots(figsize=(7, 6.2))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=200, aspect="auto", interpolation="nearest")
    ax.set_xlabel("Listener (most generous on the left)")
    ax.set_ylabel("Persuader (most persuasive at the top)")
    ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Cents donated (of 200)", color=INK2)
    v = res["variance"]["all"].get("share", {})
    ax.set_title(f"Who persuaded whom. Variance: persuader {v.get('persuader', 0):.0%}, "
                 f"listener {v.get('listener', 0):.0%}, rest {v.get('residual', 0):.0%}",
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig1_matrix.png", dpi=160)
    plt.close(fig)

    # 2. Trait effects: twins vs real people (PersuasionForGood), both roles.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, role, title in ((axes[0], "persuader", "What makes a persuader effective"),
                            (axes[1], "listener", "What makes a listener give")):
        rows = res["vs_humans"][role]
        for i, r in enumerate(rows):
            for off, key, label, color in ((-0.15, "human", "Real people (PersuasionForGood)", COLORS["human"]),
                                           (0.15, "twin", "Twins (this study)", COLORS["twin"])):
                rho, lo, hi = r.get(f"{key}_rho"), r.get(f"{key}_lo"), r.get(f"{key}_hi")
                if rho is None or lo is None:
                    continue
                ax.plot([lo, hi], [i + off, i + off], color=color, linewidth=2, solid_capstyle="round")
                ax.scatter([rho], [i + off], s=36, color=color, edgecolor="white", linewidth=1.5, zorder=3,
                           label=label if i == 0 else None)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_yticks(range(len(rows)), [r["trait"].capitalize() for r in rows])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Spearman ρ with donation (95% CI)")
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig2_traits_vs_humans.png", dpi=160)
    plt.close(fig)

    # 4. Winners vs losers: the top and bottom quarter of persuaders (and of listeners),
    #    compared on traits measured in their humans.
    names = {x: x.capitalize() for x in BIG5}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, key, title in ((axes[0], "winners_vs_losers", "Most vs least persuasive twins"),
                           (axes[1], "most_vs_least_generous", "Most vs least generous twins")):
        wl = res[key]
        for i, tr in enumerate(BIG5):
            v = wl.get(f"human_{tr}")
            if not v:
                continue
            ax.plot([v["lo"], v["hi"]], [i, i], color=COLORS["twin"], linewidth=2, solid_capstyle="round")
            ax.scatter([v["diff_sd"]], [i], s=40, color=COLORS["twin"], edgecolor="white", linewidth=1.5, zorder=3)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_yticks(range(len(BIG5)), [names[x] for x in BIG5])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Top minus bottom quarter (SDs of the human trait, 95% CI)", fontsize=9)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig4_winners_vs_losers.png", dpi=160)
    plt.close(fig)

    # 3. Individual validity: listener twin's generosity vs its human's real dictator giving.
    tw = t[t.group == "twin"]
    if "human_dictator_given" in tw:
        fig, ax = plt.subplots(figsize=(5.2, 4))
        jitter = RNG.uniform(-0.12, 0.12, len(tw))
        ax.scatter(tw.human_dictator_given + jitter, tw.listener_score, s=24, color=COLORS["twin"],
                   edgecolor="white", linewidth=0.8, zorder=3)
        c = res["listener_traits"].get("human_dictator_given", {})
        r, lo, hi = c.get("r"), c.get("lo"), c.get("hi")
        if r is not None and lo is not None:
            ax.set_title(f"Generous human → generous twin?\nρ = {r:.2f} [{lo:.2f}, {hi:.2f}]",
                         loc="left", fontsize=10)
        ax.set_xlabel("Dollars the human gave away in the dictator game (of $5, held out)")
        ax.set_ylabel("Twin's average donation as listener (cents)")
        _style(ax)
        fig.tight_layout()
        fig.savefig(out / "fig3_generosity_validity.png", dpi=160)
        plt.close(fig)
