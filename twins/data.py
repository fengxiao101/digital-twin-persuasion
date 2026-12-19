"""Twin-2K-500 → personas for the twins, and held-out ground truth about each human.

The split that keeps the study honest:

  * PERSONA (what the twin is shown): demographics, 14 personality and values
    questionnaires other than the Big Five, spending habits, three free-text
    self-descriptions, time preferences and mental accounting.
  * HELD OUT (never shown to the twin, used only for scoring):
      - the Big Five inventory (BFI-44, QID25), which the twin later takes itself
      - the money games with another person (ultimatum, dictator, trust): the
        human's real generosity, against which a twin's donations are checked
      - the gain lotteries (QID250-252) used to measure risk attitude
      - the loss lotteries, the depression and anxiety inventories and all
        cognitive tests (left out of the persona; cognitive scores are
        covariates only)

Dataset: Toubia et al. 2025, https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500
(CC BY 4.0). TWIN_ID in the score files equals pid in the response files; the
test suite checks this by re-scoring the Big Five from raw answers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CSV_DIR = RAW / "question_catalog_and_human_response_csv"
REPO_ID = "LLM-Digital-Twin/Twin-2K-500"
RAW_FILES = [
    "question_catalog_and_human_response_csv/question_catalog.json",
    "question_catalog_and_human_response_csv/wave1_3_response.csv",
    "question_catalog_and_human_response_csv/wave1_3_response_label.csv",
    "raw_data/wave 1 scores.csv",
    "raw_data/wave 2 scores.csv",
    "raw_data/wave 3 scores.csv",
]

BIG5 = ("extraversion", "agreeableness", "conscientiousness", "neuroticism", "openness")
# BFI-44 scoring key (John & Srivastava, 1999). Negative = reverse-scored item.
BFI_KEY = {
    "extraversion": [1, -6, 11, 16, -21, 26, -31, 36],
    "agreeableness": [-2, 7, -12, 17, 22, -27, 32, -37, 42],
    "conscientiousness": [3, -8, 13, -18, -23, 28, 33, 38, -43],
    "neuroticism": [4, -9, 14, 19, -24, 29, -34, 39],
    "openness": [5, 10, 15, 20, 25, 30, -35, 40, -41, 44],
}
BFI_QID = "QID25"
RISK_GAIN_QIDS = ("QID250", "QID251", "QID252")
LOSS_QIDS = ("QID276", "QID277", "QID278", "QID279")

# Persona content, by QuestionID (all from the wave 1-3 persona source).
DEMOGRAPHIC_QIDS = [f"QID{i}" for i in range(11, 25)]
PERSONALITY_QIDS = ["QID26", "QID29", "QID35", "QID232", "QID235", "QID27", "QID30",
                    "QID233", "QID28", "QID234", "QID236", "QID237", "QID238", "QID239",
                    "QID31", "QID32", "QID33", "QID34"]
SELF_DESCRIPTION_QIDS = ["QID268", "QID269", "QID270"]  # TE versions only
ECONOMIC_QIDS = ["QID149", "QID150", "QID151", "QID152",              # mental accounting
                 "QID84", "QID244", "QID245", "QID246", "QID247", "QID248"]  # time preferences
# Money games with another person: held out as ground truth for generosity.
ULTIMATUM_QIDS = ["QID224"] + [f"QID{i}" for i in range(225, 231)]  # proposer, then responder per offer
DICTATOR_QID = "QID231"
TRUST_QIDS = ["QID117"] + [f"QID{i}" for i in range(118, 123)]      # sender, then receiver per amount
GAME_QIDS = ULTIMATUM_QIDS + [DICTATOR_QID] + TRUST_QIDS
# The three games as blocks, for the past-choices test: a twin may be shown its
# person's choices in two games while the third stays held out (leave one game out).
GAMES = {"ultimatum": ULTIMATUM_QIDS, "dictator": [DICTATOR_QID], "trust": TRUST_QIDS}
# Which generosity measure each game yields (see `generosity`).
GAME_TARGETS = {"ultimatum": ["ultimatum_offered"], "dictator": ["dictator_given"],
                "trust": ["trust_sent", "trust_returned_share"]}

HUMAN_COVARIATES = {
    # column in score files -> friendly name
    "score_riskaversion": "risk_aversion_dataset",
    "score_lossaversion": "loss_aversion",
    "crt2_score": "crt",
    "score_fluid": "fluid_intelligence",
    "score_crystallized": "crystallized_intelligence",
    "score_numeracy": "numeracy",
    "score_finliteracy": "financial_literacy",
    "score_overconfidence": "overconfidence",
    "score_trustgame_sender": "trust_sent_dataset_score",
    "score_needforcognition": "need_for_cognition",
    "score_maximization": "maximization",
    "score_selfmonitor": "self_monitoring",
}


P4G_URL = "https://gitlab.com/ucdavisnlp/persuasionforgood/-/raw/master/data/FullData/{}"
P4G_FILES = ["full_info.csv", "full_dialog.csv"]


def download() -> None:
    """Fetch Twin-2K-500 (Hugging Face) and PersuasionForGood (GitLab) into
    data/raw. Idempotent: files already present are skipped."""
    from urllib.request import urlretrieve

    from huggingface_hub import hf_hub_download
    for f in RAW_FILES:
        if not (RAW / f).exists():
            hf_hub_download(REPO_ID, f, repo_type="dataset", local_dir=str(RAW))
    (RAW / "p4g").mkdir(parents=True, exist_ok=True)
    for f in P4G_FILES:
        if not (RAW / "p4g" / f).exists():
            urlretrieve(P4G_URL.format(f), RAW / "p4g" / f)


@dataclass(frozen=True)
class SurveyItem:
    """One question the twins answer after the round-robin."""
    item_id: str          # csv column, e.g. QID25_14
    instrument: str       # "bfi" or "risk"
    stem: str             # shared instruction text
    text: str             # the row / statement
    options: tuple[str, ...]


class Twin2K:
    def __init__(self) -> None:
        self.catalog = json.loads((CSV_DIR / "question_catalog.json").read_text())
        self.num = pd.read_csv(CSV_DIR / "wave1_3_response.csv").set_index("pid")
        self.lab = pd.read_csv(CSV_DIR / "wave1_3_response_label.csv", dtype=str,
                               keep_default_na=False)
        self.lab["pid"] = self.lab["pid"].astype(int)
        self.lab = self.lab.set_index("pid")
        scores = [pd.read_csv(RAW / "raw_data" / f"wave {w} scores.csv").set_index("TWIN_ID")
                  for w in (1, 2, 3)]
        # wave 2 re-measures conscientiousness with another scale; keep wave 1's (BFI)
        scores[1] = scores[1].drop(columns=["score_conscientiousness"])
        self.scores = pd.concat(scores, axis=1)

    # ---------------- catalog helpers ----------------
    def question(self, qid: str, *, qtype: str | None = None) -> dict:
        """Catalog entry from the persona source (some QIDs are reused across blocks)."""
        hits = [q for q in self.catalog if q["QuestionID"] == qid
                and q["source"] == "wave1_3_persona_json"
                and (qtype is None or q["QuestionType"] == qtype)]
        if not hits:
            raise KeyError(qid)
        # Prefer the answerable, non-cognitive version of reused QIDs.
        hits.sort(key=lambda q: q["BlockName"].strip() == "Cognitive tests")
        return hits[0]

    def _answer_label(self, q: dict, col: str, pid: int) -> str | None:
        v = self.num.at[pid, col] if col in self.num.columns else np.nan
        qt = q["QuestionType"]
        if qt == "TE":
            text = self.lab.at[pid, col].strip()
            return text or None
        if pd.isna(v):
            return None
        idx = int(v) - 1
        if qt == "Matrix":
            cols = q["Columns"]
            return cols[idx] if 0 <= idx < len(cols) else None
        if qt == "MC":
            opts = q["Options"]
            return opts[idx] if 0 <= idx < len(opts) else None
        return str(v)

    # ---------------- persona rendering ----------------
    def _render_question(self, q: dict, pid: int) -> str | None:
        stem = " ".join(q["QuestionText"].split())
        qt = q["QuestionType"]
        if qt == "MC":
            a = self._answer_label(q, q["csv_columns"][0], pid)
            return f"Q: {stem}\nA: {a}" if a else None
        if qt == "TE":
            col = next(c for c in q["csv_columns"] if c.endswith("_TEXT"))
            a = self._answer_label(q, col, pid)
            return f"Q: {stem}\nA: \"{a}\"" if a else None
        if qt == "Matrix":
            if q["Settings"].get("Selector") == "Bipolar":
                return self._render_choice_list(q, pid)
            lines = []
            for row, col in zip(q["Rows"], q["csv_columns"]):
                a = self._answer_label(q, col, pid)
                if a is not None:
                    lines.append(f"  - {row.strip()}: {a}")
            if not lines:
                return None
            return f"Q: {stem[:400]}\n" + "\n".join(lines)
        return None

    def _render_choice_list(self, q: dict, pid: int) -> str | None:
        """A price list ("$6 in 6 weeks" vs "$3 in 5 weeks", "$4 in 5 weeks", ...) as one line."""
        left = None
        took_left, took_right = [], []
        for row, col in zip(q["Rows"], q["csv_columns"]):
            a = self._answer_label(q, col, pid)
            if a is None or ":" not in row:
                continue
            l, r = (x.strip() for x in row.split(":", 1))
            left = l
            (took_left if a == "1" else took_right).append(r)
        if left is None:
            return None
        parts = [f"Choice list: {left} versus each alternative below."]
        if took_left:
            parts.append(f"Kept {left} instead of: {', '.join(took_left)}.")
        if took_right:
            parts.append(f"Gave up {left} for: {', '.join(took_right)}.")
        return " ".join(parts)

    def persona(self, pid: int) -> str:
        sections = [
            ("About me", DEMOGRAPHIC_QIDS, None),
            ("How I describe myself, in my own words", SELF_DESCRIPTION_QIDS, "TE"),
            ("My personality, values and habits (questionnaires I answered)", PERSONALITY_QIDS, None),
            ("Decisions I made about money over time", ECONOMIC_QIDS, None),
        ]
        out = []
        for title, qids, qtype in sections:
            blocks = []
            for qid in qids:
                q = self.question(qid, qtype=qtype)
                r = self._render_question(q, pid)
                if r:
                    blocks.append(r)
            out.append(f"### {title}\n\n" + "\n\n".join(blocks))
        return "\n\n".join(out)

    CHOICES_TITLE = "Decisions I made in money games with another (anonymous) person"

    def choices_section(self, pid: int, games: list[str]) -> str:
        """The person's own answers in the named money games, as the questions read.

        Used only by the past-choices test (twins/choices.py), which always holds
        at least one game out. The round-robin persona never includes this.
        """
        blocks = []
        for game in games:
            for qid in GAMES[game]:
                r = self._render_question(self.question(qid, qtype="MC"), pid)
                if r:
                    blocks.append(r)
        return f"### {self.CHOICES_TITLE}\n\n" + "\n\n".join(blocks)

    def persona_features(self, pids: list[int]) -> pd.DataFrame:
        """The structured persona answers as numbers (for the survey regression
        benchmark): rating scales as their codes, multiple-choice demographics
        one-hot. Free-text self-descriptions are left out."""
        cols = {}
        for qid in PERSONALITY_QIDS + ECONOMIC_QIDS + DEMOGRAPHIC_QIDS:
            q = self.question(qid)
            if q["QuestionType"] == "MC":
                codes = self.num.loc[pids, q["csv_columns"][0]]
                for code in sorted(codes.dropna().unique()):
                    cols[f"{qid}={int(code)}"] = (codes == code).astype(float).where(codes.notna())
            elif q["QuestionType"] == "Matrix":
                for c in q["csv_columns"]:
                    if c in self.num.columns:
                        cols[c] = self.num.loc[pids, c].astype(float)
        X = pd.DataFrame(cols, index=pids)
        return X.loc[:, X.notna().mean() > 0.5]  # drop items most people were not shown

    # ---------------- held-out ground truth ----------------
    def bfi_items(self) -> list[SurveyItem]:
        q = self.question(BFI_QID)
        stem = " ".join(q["QuestionText"].split())
        return [SurveyItem(col, "bfi", stem, row, tuple(q["Columns"]))
                for row, col in zip(q["Rows"], q["csv_columns"])]

    def risk_items(self) -> list[SurveyItem]:
        items = []
        for qid in RISK_GAIN_QIDS:
            q = self.question(qid, qtype="Matrix")
            stem = " ".join(q["QuestionText"].split())
            for row, col in zip(q["Rows"], q["csv_columns"]):
                sure = row.split(":", 1)[1]
                items.append(SurveyItem(col, "risk", stem, f"the LOTTERY or {sure} for sure",
                                        ("the LOTTERY", f"{sure} for sure")))
        return items

    def game_items(self) -> list[SurveyItem]:
        """The held-out money games, asked exactly as the humans saw them."""
        items = []
        for qid in GAME_QIDS:
            q = self.question(qid, qtype="MC")
            items.append(SurveyItem(qid, "games", "", " ".join(q["QuestionText"].split()),
                                    tuple(q["Options"])))
        return items

    def human_answers(self, pid: int, items: list[SurveyItem]) -> dict[str, int]:
        """1-based option index the human chose for each item."""
        return {it.item_id: int(self.num.at[pid, it.item_id]) for it in items
                if not pd.isna(self.num.at[pid, it.item_id])}

    def human_profile(self, pid: int) -> dict[str, float]:
        prof = {t: float(self.scores.at[pid, f"score_{t}"]) for t in BIG5}
        prof.update(generosity(self.human_answers(pid, self.game_items())))
        prof["risk_aversion"] = risk_aversion(self.human_answers(pid, self.risk_items()))
        for col, name in HUMAN_COVARIATES.items():
            v = self.scores.at[pid, col] if col in self.scores.columns else np.nan
            prof[name] = float(pd.to_numeric(v, errors="coerce"))
        age = self._answer_label(self.question("QID13"), "QID13", pid)
        sex = self._answer_label(self.question("QID12"), "QID12", pid)
        prof["age_band"] = age
        prof["female"] = float(sex == "Female") if sex else float("nan")
        return prof

    def eligible_pids(self) -> list[int]:
        items = [it.item_id for it in self.bfi_items() + self.risk_items() + self.game_items()]
        ok = self.num[items].notna().all(axis=1)
        return sorted(int(p) for p in self.num.index[ok])

    def sample(self, n: int, seed: int) -> list[int]:
        rng = np.random.default_rng(seed)
        pids = self.eligible_pids()
        return sorted(int(p) for p in rng.choice(pids, size=n, replace=False))


def score_bfi(answers: dict[str, int]) -> dict[str, float]:
    """Big Five means (1-5) from BFI-44 answers keyed by csv column (QID25_n)."""
    out = {}
    for trait, key in BFI_KEY.items():
        vals = []
        for i in key:
            a = answers.get(f"{BFI_QID}_{abs(i)}")
            if a is None:
                continue
            vals.append(a if i > 0 else 6 - a)
        out[trait] = float(np.mean(vals)) if vals else float("nan")
    return out


def generosity(answers: dict[str, int]) -> dict[str, float]:
    """Dollars given away in the one-shot money games (answers are 1-based options).

    dictator_given: of $5, how much went to the other person (option n keeps n-1).
    trust_sent: of $5, how much was sent to be tripled.
    ultimatum_offered: of $5, how much was offered to the responder.
    trust_returned_share: average share of the tripled amount sent back.
    """
    out = {}
    if DICTATOR_QID in answers:
        out["dictator_given"] = 5.0 - (answers[DICTATOR_QID] - 1)
    if "QID117" in answers:
        out["trust_sent"] = 5.0 - (answers["QID117"] - 1)
    if "QID224" in answers:
        out["ultimatum_offered"] = 5.0 - (answers["QID224"] - 1)
    shares = [1 - (answers[f"QID{q}"] - 1) / (3 * s)
              for q, s in zip(range(118, 123), (5, 4, 3, 2, 1)) if f"QID{q}" in answers]
    if shares:
        out["trust_returned_share"] = float(np.mean(shares))
    return out


def risk_aversion(answers: dict[str, int]) -> float:
    """Share of lottery-vs-sure-amount choices where the sure amount was taken (0-1).

    Each list offers a 50/50 lottery against sure amounts from well below to
    above its expected value, so a higher share means more risk aversion.
    """
    vals = [1.0 if a == 2 else 0.0 for k, a in answers.items()
            if k.split("_")[0] in RISK_GAIN_QIDS]
    return float(np.mean(vals)) if vals else float("nan")
