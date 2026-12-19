"""The past-choices test: the held-out game never reaches the twin (except in the
labelled manipulation check), each condition shows exactly what it says, failures
are missing, and the analysis finds a real gain and no fake one."""
import asyncio
import json

import numpy as np
import pandas as pd
import pytest
from anthropic.types import Message

from twins.choices import (CONDITIONS, FRAME_CHOICES, donate, other_person, persona_for, play_game)
from twins.choices_analysis import TARGETS, pooled, rho
from twins.data import GAMES, Twin2K
from twins.stats import cluster_boot, summarize


@pytest.fixture(scope="module")
def data():
    return Twin2K()


@pytest.fixture(scope="module")
def pids(data):
    return data.sample(12, seed=5)


def stems(data, game):
    """Every question in a game, whole, as the persona would render it.
    GOTCHA: the ultimatum responder and trust receiver questions open with the
    same sentence, so a prefix is not distinctive; the whole text is."""
    return [" ".join(data.question(q, qtype="MC")["QuestionText"].split()) for q in GAMES[game]]


@pytest.mark.parametrize("held_out", list(GAMES))
def test_held_out_game_never_appears_outside_the_manipulation_check(data, pids, held_out):
    other = other_person(pids, 1)
    for pid in pids:
        for c in CONDITIONS:
            text = persona_for(data, pid, c, held_out, other[pid])
            for s in stems(data, held_out):
                assert s not in text, (c, held_out, s)
        leak = persona_for(data, pid, "leak", held_out)
        assert all(s in leak for s in stems(data, held_out))


@pytest.mark.parametrize("held_out", list(GAMES))
def test_each_condition_shows_what_it_says(data, pids, held_out):
    other = other_person(pids, 1)
    shown = [g for g in GAMES if g != held_out]
    pid = pids[0]
    survey = data.persona(pid)
    own = data.choices_section(pid, shown)
    assert persona_for(data, pid, "survey", held_out) == survey
    assert persona_for(data, pid, "survey_own", held_out) == survey + "\n\n" + own
    assert persona_for(data, pid, "survey_other", held_out, other[pid]) == (
        survey + "\n\n" + data.choices_section(other[pid], shown))
    assert persona_for(data, pid, "own_only", held_out) == own
    assert "About me" not in own
    for g in shown:
        assert all(s in own for s in stems(data, g))


def test_shown_answers_are_the_persons_real_answers(data, pids):
    pid = pids[0]
    q = data.question("QID231", qtype="MC")
    real = q["Options"][int(data.num.at[pid, "QID231"]) - 1]
    assert f"A: {real}" in data.choices_section(pid, ["dictator"])


def test_other_person_is_a_seeded_derangement(pids):
    m = other_person(pids, 3)
    assert m == other_person(list(reversed(pids)), 3)
    assert sorted(m) == sorted(m.values()) == sorted(pids)
    assert all(a != b for a, b in m.items())
    with pytest.raises(ValueError):
        persona_for(Twin2K.__new__(Twin2K), pids[0], "survey_other", "dictator", pids[0])


class Scripted:
    def __init__(self, answers=None, cents=40):
        self.answers, self.cents, self.requests = answers, cents, []

    async def create(self, **params):
        self.requests.append(json.loads(json.dumps(params)))
        schema = params["output_config"]["format"]["schema"]
        if "cents" in schema["properties"]:
            body = {"cents": self.cents, "reason": "r"}
        else:
            keys = list(schema["properties"])
            body = self.answers if self.answers is not None else {k: 2 for k in keys}
        return Message.model_validate({"id": "m", "type": "message", "role": "assistant", "model": params["model"],
                                       "content": [{"type": "text", "text": json.dumps(body)}],
                                       "stop_reason": "end_turn", "stop_sequence": None,
                                       "usage": {"input_tokens": 1, "output_tokens": 1}})


def play(data, pid, cond, game, llm, other=None):
    return asyncio.run(play_game(llm, "claude-haiku-5-5", "low", data, pid, "T12345", cond, game, other))


def test_game_answers_become_only_the_target_measures(data, pids):
    rec = play(data, pids[0], "survey_own", "trust", Scripted())
    assert rec.status == "ok" and set(rec.measures) == {"trust_sent", "trust_returned_share"}
    assert rec.measures["trust_sent"] == 4.0  # option 2 keeps $1, sends $4
    rec = play(data, pids[0], "survey", "dictator", Scripted())
    assert rec.measures == {"dictator_given": 4.0}


def test_partial_answers_are_missing_not_scored(data, pids):
    rec = play(data, pids[0], "survey", "trust", Scripted(answers={"QID117": 2}))
    assert rec.status.startswith("failed") and rec.measures == {}


def test_requests_carry_the_player_id_and_conditions_differ(data, pids):
    other = other_person(pids, 1)
    llms = {c: Scripted() for c in CONDITIONS}
    for c, llm in llms.items():
        play(data, pids[0], c, "dictator", llm, other[pids[0]])
    firsts = {c: json.dumps(l.requests[0], sort_keys=True) for c, l in llms.items()}
    assert len(set(firsts.values())) == len(CONDITIONS)
    assert all("T12345" in l.requests[0]["messages"][0]["content"] for l in llms.values())
    assert FRAME_CHOICES in llms["own_only"].requests[0]["system"][0]["text"]
    assert FRAME_CHOICES not in llms["survey_own"].requests[0]["system"][0]["text"]


def test_donation_failure_is_missing(data, pids):
    class Refuses(Scripted):
        async def create(self, **params):
            m = await super().create(**params)
            return m.model_copy(update={"stop_reason": "refusal"})
    rec = asyncio.run(donate(Refuses(), "claude-haiku-5-5", "low", data, pids[0], "T1", "survey_own"))
    assert rec.cents is None and rec.status.startswith("failed")


# ---------------- the analysis, on simulated people ----------------

def simulated(n=400, gain=0.3, seed=0):
    """Each person has a latent generosity per measure; the human answer and both
    twins load on it. `gain` is how much more the own-choices twin loads."""
    rng = np.random.default_rng(seed)
    rows = {}
    g = rng.normal(size=(n, 1)) * 0.8 + rng.normal(size=(n, len(TARGETS))) * 0.6
    for k, t in enumerate(TARGETS):
        rows[f"human_{t}"] = g[:, k] + rng.normal(size=n)
        shared = rng.normal(size=n)  # the same model and persona in both conditions
        rows[f"survey_{t}"] = 0.25 * g[:, k] + shared + rng.normal(size=n)
        rows[f"survey_own_{t}"] = (0.25 + gain) * g[:, k] + shared + rng.normal(size=n)
    w = pd.DataFrame(rows)
    w["person"] = np.arange(n)
    return w


def test_analysis_finds_a_real_gain_and_not_a_fake_one():
    diff = lambda f: pooled(f, "survey_own") - pooled(f, "survey")  # noqa: E731
    w = simulated(gain=0.3)
    s = summarize(diff(w), cluster_boot(diff, w, "person", n=300))
    assert s["lo"] > 0
    w0 = simulated(gain=0.0, seed=1)
    s0 = summarize(diff(w0), cluster_boot(diff, w0, "person", n=300))
    assert s0["lo"] < 0 < s0["hi"]


def test_pooled_is_missing_when_a_measure_is_missing():
    w = simulated(n=50)
    w = w.drop(columns=["survey_own_trust_sent"])
    assert np.isnan(pooled(w, "survey_own"))
    assert np.isfinite(rho(w.survey_dictator_given, w.human_dictator_given))


def test_choices_test_uses_the_short_cache_and_the_round_robin_keeps_the_long_one(data, pids):
    llm = Scripted()
    play(data, pids[0], "survey", "dictator", llm)
    assert llm.requests[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
    from twins.persuasion import system_prompt
    assert system_prompt("X", "T")[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
