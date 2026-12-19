"""PersuasionForGood replay data: the twin sees the person's questionnaires and the
persuader's words up to a leak-free cut, and never the person's donation or answers."""
import re

import numpy as np
import pytest

from twins.p4g import ASK, MONEY_TALK, PERSUADEE, PERSUADER, P4G


@pytest.fixture(scope="module")
def p4g():
    return P4G()


@pytest.fixture(scope="module")
def chats(p4g):
    return p4g.chats()


def test_every_chat_has_a_script_and_impossible_donations_are_missing(chats):
    assert len(chats) == 1017
    assert all(len(c.script) >= 1 for c in chats)
    assert sum(c.human_cents is None for c in chats) == 35          # recorded donations above $2
    assert all(0 <= c.human_cents <= 200 for c in chats if c.human_cents is not None)


def test_script_is_a_prefix_of_the_persuaders_real_messages(p4g, chats):
    for c in chats[:300]:
        real = [text for _, role, text in p4g.turns(c.dialog_id) if role == PERSUADER]
        assert list(c.script) == real[:len(c.script)]


def test_script_never_follows_anything_the_person_said_about_money(p4g, chats):
    """Re-derive the cut independently: no shown persuader message may come after
    a persuadee message that mentions money, donating or charity."""
    for c in chats:
        turns = p4g.turns(c.dialog_id)
        shown_turns = [t for t, role, _ in turns if role == PERSUADER][:len(c.script)]
        money_turns = [t for t, role, text in turns if role == PERSUADEE and MONEY_TALK.search(text)]
        if money_turns:
            # the persuader's message in turn t is written before the persuadee's turn-t reply
            assert max(shown_turns) <= min(money_turns), c.dialog_id


def test_script_stops_at_the_first_ask(chats):
    for c in chats:
        asks = [i for i, m in enumerate(c.script) if ASK.search(m)]
        if c.asked:
            assert asks == [len(c.script) - 1]
        else:
            assert asks == []


def test_persona_never_contains_the_donation(p4g, chats):
    """Change every donation: personas must not change. And no money words at all."""
    before = {c.persuadee: p4g.persona(c.persuadee) for c in chats[:50]}
    p4g.info["B6"] = np.random.default_rng(0).uniform(0, 2, len(p4g.info))
    p4g.__dict__.pop("_people", None)  # drop the cached per-person table
    for user, text in before.items():
        assert p4g.persona(user) == text
        assert not re.search(r"donat|\$|cents|bonus|charit", text, re.I)


def test_persona_shows_scores_with_their_scales(p4g, chats):
    text = p4g.persona(chats[0].persuadee)
    for heading in ("Big Five personality", "Moral foundations", "Personal values", "Decision style"):
        assert heading in text
    assert re.search(r"Agreeableness: \d\.\d on a 1-5 scale \(higher than \d+% of participants\)", text)


def test_impossible_ages_are_not_shown(p4g):
    bad = p4g.info[(p4g.info["age.x"] < 18)].B3
    for user in bad.unique()[:3]:
        assert "Age:" not in p4g.persona(user)
