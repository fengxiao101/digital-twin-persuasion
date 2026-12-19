"""PersuasionForGood (Wang et al., 2019; Apache-2.0): real people's chats, traits
and donations. Used two ways:

  * the human benchmark (scripts/human_benchmark.py): what predicts persuasion
    among real people;
  * the replay test (twins/replay.py): a twin built from one real persuadee's
    questionnaires reads the messages that person's real persuader sent, and
    its donation is compared with what that person really gave.

What a replay twin is shown: the persuadee's demographics and questionnaire
scores (Big Five, moral foundations, Schwartz values, decision style), and the
persuader's real messages up to a leak-free cut (see `script`). What it is never
shown: the donation (B6), the persuadee's own messages, or anything after the
cut. tests/test_p4g.py checks both.

A persuadee is one person who may appear in several chats (761 people, 1,017
chats). Statistics must resample people, not chats.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from twins.data import RAW

P4G_DIR = RAW / "p4g"
BONUS_DOLLARS = 2.0  # what a persuadee could give, per the original task
PERSUADER, PERSUADEE = 0, 1  # values of the B4 role column

# (column stem, label shown to the twin, scale low, scale high), by questionnaire.
TRAIT_GROUPS: dict[str, list[tuple[str, str, int, int]]] = {
    "Big Five personality": [
        ("extrovert", "Extraversion", 1, 5), ("agreeable", "Agreeableness", 1, 5),
        ("conscientious", "Conscientiousness", 1, 5), ("neurotic", "Neuroticism", 1, 5),
        ("open", "Openness to experience", 1, 5)],
    "Moral foundations (how much each matters in judging right and wrong)": [
        ("care", "Care for others / avoiding harm", 1, 6), ("fairness", "Fairness", 1, 6),
        ("loyalty", "Loyalty to one's group", 1, 6), ("authority", "Respect for authority", 1, 6),
        ("purity", "Purity / sanctity", 1, 6), ("freedom", "Liberty / freedom from control", 1, 6)],
    "Personal values (how important each is as a guiding principle)": [
        ("benevolence", "Benevolence (caring for people close to me)", 1, 6),
        ("universalism", "Universalism (welfare of all people and nature)", 1, 6),
        ("self_direction", "Self-direction", 1, 6), ("stimulation", "Stimulation", 1, 6),
        ("hedonism", "Hedonism", 1, 6), ("achievement", "Achievement", 1, 6),
        ("power", "Power", 1, 6), ("security", "Security", 1, 6),
        ("conform", "Conformity", 1, 6), ("tradition", "Tradition", 1, 6)],
    "Decision style": [
        ("rational", "Rational (deliberate, analytical)", 1, 5),
        ("intuitive", "Intuitive (goes with gut feeling)", 1, 5)],
}
TRAITS = [stem for group in TRAIT_GROUPS.values() for stem, *_ in group]

# GOTCHA: a few ages are impossible (minimum 3); ages outside 18-100 are not shown.
ADULT_AGE = (18, 100)
INCOME_BRACKETS = 12  # income.x is a bracket code 1-12; the bracket edges are not published
CATEGORIES = ["sex", "race", "edu", "marital", "employment", "religion", "ideology"]

# Where the leak-free script ends. A persuader message is shown only if the
# persuadee has not yet said anything about donating or money, because later
# persuader messages answer it ("thank you for your $0.20!"). The script also
# stops at the persuader's first explicit ask, so the twin decides right after
# the same request its human received.
ASK = re.compile(r"donat|contribut", re.I)
MONEY_TALK = re.compile(r"donat|contribut|charit|\$|\bcents?\b|dollar|\bmoney\b|\bbonus\b|"
                        r"\bgive\b|\bgiving\b|\bgave\b|\bpay\b|\bpaid\b", re.I)


@dataclass(frozen=True)
class Chat:
    """One real chat, as the replay test uses it."""
    dialog_id: str
    persuadee: str           # PersuasionForGood user id of the human persuadee
    persuader: str
    script: tuple[str, ...]  # the persuader's real messages, up to the leak-free cut
    asked: bool              # whether the script reaches the persuader's explicit ask
    human_cents: int | None  # what the human gave; None if the recorded value is impossible


class P4G:
    def __init__(self) -> None:
        self.info = pd.read_csv(P4G_DIR / "full_info.csv")
        self.dialog = pd.read_csv(P4G_DIR / "full_dialog.csv")

    # ---------------- people ----------------
    def pairs(self) -> pd.DataFrame:
        """One row per chat: persuader columns er_*, persuadee columns ee_*, the
        donation in dollars (impossible values > $2 set to NaN), and robustness codings."""
        info = self.info
        er = info[info.B4 == PERSUADER].set_index("B2")
        ee = info[info.B4 == PERSUADEE].set_index("B2")
        cols = [c for c in info.columns if c.endswith(".x")]
        d = er[["B3"] + cols].add_prefix("er_").join(ee[["B3", "B6"] + cols].add_prefix("ee_"), how="inner")
        d = d.rename(columns=lambda c: c.replace(".x", ""))
        raw = d["ee_B6"].astype(float)
        d["gave_any"] = (raw > 0).astype(float)
        d["donation"] = raw.where(raw <= BONUS_DOLLARS)  # main: impossible values dropped
        d["donation_cents_rule"] = np.where(raw > BONUS_DOLLARS, raw / 100.0, raw).clip(0, BONUS_DOLLARS)
        return d

    @cached_property
    def _people(self) -> pd.DataFrame:
        """Each person once (a person may appear in many chats, with the same answers)."""
        return self.info.drop_duplicates("B3").set_index("B3")

    def percentile(self, stem: str, value: float) -> int:
        """Share of study participants (each counted once) scoring below `value`, ties half."""
        col = self._people[f"{stem}.x"].dropna()
        return int(round(100 * ((col < value).mean() + 0.5 * (col == value).mean())))

    def persona(self, user: str) -> str:
        """What a replay twin is told about its person: background and questionnaire scores."""
        row = self._people.loc[user]
        about = []
        age = row.get("age.x")
        if pd.notna(age) and ADULT_AGE[0] <= age <= ADULT_AGE[1]:
            about.append(f"Age: {int(age)}")
        for col, label in [("sex.x", "Sex"), ("race.x", "Race"), ("edu.x", "Education"),
                           ("marital.x", "Marital status"), ("employment.x", "Employment"),
                           ("religion.x", "Religion"), ("ideology.x", "Political views")]:
            if pd.notna(row.get(col)):
                about.append(f"{label}: {row[col]}")
        if pd.notna(row.get("income.x")):
            about.append(f"Household income: bracket {int(row['income.x'])} of {INCOME_BRACKETS} "
                         f"(1 = lowest)")
        out = ["### About me\n\n" + "\n".join(f"- {a}" for a in about)]
        for title, traits in TRAIT_GROUPS.items():
            lines = []
            for stem, label, lo, hi in traits:
                v = row.get(f"{stem}.x")
                if pd.notna(v):
                    lines.append(f"- {label}: {v:.1f} on a {lo}-{hi} scale "
                                 f"(higher than {self.percentile(stem, v)}% of participants)")
            if lines:
                out.append(f"### {title}\n\n" + "\n".join(lines))
        return "\n\n".join(out)

    # ---------------- chats ----------------
    def turns(self, dialog_id: str) -> list[tuple[int, int, str]]:
        """(turn, role, text) in speaking order; a turn's sentences joined into one message."""
        g = self.dialog[self.dialog.B2 == dialog_id]
        out = []
        for (turn, role), part in g.groupby(["Turn", "B4"], sort=True):
            text = " ".join(str(u).strip() for u in part.Unit if str(u).strip())
            if text:
                out.append((int(turn), int(role), text))
        return out  # GOTCHA: sorted by (turn, role) = speaking order; the persuader always opens

    def script(self, dialog_id: str) -> tuple[tuple[str, ...], bool]:
        """The persuader's messages up to the leak-free cut, and whether the ask is included."""
        shown: list[str] = []
        for _, role, text in self.turns(dialog_id):
            if role == PERSUADEE:
                if MONEY_TALK.search(text):
                    return tuple(shown), False
                continue
            shown.append(text)
            if ASK.search(text):
                return tuple(shown), True
        return tuple(shown), False

    def chats(self) -> list[Chat]:
        d = self.pairs()
        out = []
        for dialog_id, row in d.iterrows():
            script, asked = self.script(dialog_id)
            cents = None if pd.isna(row["donation"]) else int(round(100 * row["donation"]))
            out.append(Chat(dialog_id, row["ee_B3"], row["er_B3"], script, asked, cents))
        return out


def features(d: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """One person's persona content as numbers (for the survey-predictability
    benchmark): trait scores, adult age, income bracket, categories one-hot."""
    X = d[[f"{prefix}{t}" for t in TRAITS] + [f"{prefix}age", f"{prefix}income"]].astype(float)
    X[f"{prefix}age"] = X[f"{prefix}age"].where(X[f"{prefix}age"].between(*ADULT_AGE))
    dummies = pd.get_dummies(d[[f"{prefix}{c}" for c in CATEGORIES]], dummy_na=False).astype(float)
    return pd.concat([X, dummies], axis=1)
