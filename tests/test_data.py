import numpy as np
import pytest

from twins.data import BIG5, Twin2K, risk_aversion, score_bfi


@pytest.fixture(scope="module")
def data():
    return Twin2K()


def test_bfi_scoring_reproduces_dataset_scores(data):
    # Also proves TWIN_ID in the score files is the same person as pid in the responses.
    for pid in data.sample(25, seed=1):
        mine = score_bfi(data.human_answers(pid, data.bfi_items()))
        for t in BIG5:
            assert mine[t] == pytest.approx(data.scores.at[pid, f"score_{t}"], abs=1e-9)


HELD_OUT_PHRASES = [
    "Is depressed, blue", "Is ingenious, a deep thinker", "Starts quarrels with others",
    "Is sophisticated in art, music, or literature",        # BFI-44 rows
    "50% chance of winning $6", "50% chance of winning $10",  # gain lotteries
    "chance of LOSING",                                       # loss lotteries
    "I feel sad", "Numbness or tingling",                    # depression / anxiety inventories
    "had to offer to another (anonymous) person",             # ultimatum game
    "You and you only would decide",                          # dictator game
    "would then be tripled", "which would become $15",        # trust game
]


def test_persona_never_contains_held_out_items(data):
    catalog = str(data.catalog)
    for phrase in HELD_OUT_PHRASES:  # guard against a vacuous test: each phrase is real
        assert phrase in catalog, phrase
    for pid in data.sample(40, seed=2):
        persona = data.persona(pid)
        for phrase in HELD_OUT_PHRASES:
            assert phrase not in persona, (pid, phrase)


def test_persona_contains_expected_sections(data):
    p = data.persona(data.sample(1, seed=3)[0])
    for title in ("About me", "in my own words", "personality, values", "money over time"):
        assert title in p


def test_sample_is_deterministic(data):
    assert data.sample(10, seed=5) == data.sample(10, seed=5)
    assert data.sample(10, seed=5) != data.sample(10, seed=6)


def test_survey_items(data):
    assert len(data.bfi_items()) == 44
    assert len(data.risk_items()) == 42
    assert all(len(it.options) == 2 for it in data.risk_items())


def test_risk_aversion_measure():
    assert risk_aversion({"QID250_1": 2, "QID250_2": 2, "QID251_1": 1, "QID251_2": 1}) == 0.5
    assert np.isnan(risk_aversion({}))


def test_human_risk_measure_tracks_dataset_score(data):
    import pandas as pd
    pids = data.sample(300, seed=4)
    mine = pd.Series([data.human_profile(p)["risk_aversion"] for p in pids])
    theirs = pd.Series([data.human_profile(p)["risk_aversion_dataset"] for p in pids])
    assert mine.corr(theirs) > 0.5


def test_game_items_and_generosity(data):
    items = data.game_items()
    assert [it.item_id for it in items][:2] == ["QID224", "QID225"] and len(items) == 14
    from twins.data import generosity
    g = generosity({"QID231": 6, "QID117": 1, "QID224": 4, "QID118": 1, "QID122": 4})
    assert g["dictator_given"] == 0 and g["trust_sent"] == 5 and g["ultimatum_offered"] == 2
    assert g["trust_returned_share"] == 0.5  # returned all of 15, nothing of 3


def test_generosity_matches_dataset_trust_score(data):
    import numpy as np
    ps = data.sample(200, seed=8)
    mine = [data.human_profile(p)["trust_sent"] for p in ps]
    theirs = [data.human_profile(p)["trust_sent_dataset_score"] for p in ps]
    assert np.corrcoef(mine, theirs)[0, 1] > 0.99
    # Regression: the dataset's 0-100 score once overwrote the dollars sent. Correlation
    # ignores scale, so check the range too.
    assert 0 <= min(mine) and max(mine) <= 5 < max(theirs)
