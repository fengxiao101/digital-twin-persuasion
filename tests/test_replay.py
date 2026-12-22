"""The replay test's logic, with a scripted model whose every reply is known, and
its analysis on simulated chats where the right answer is known."""
import asyncio
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from anthropic.types import Message

from twins.p4g import Chat
from twins.persuasion import Player
from twins.replay import FRAME_P4G_TWIN, REPLAY_TASK, player_ids, replay, replay_baseline
from twins.replay_analysis import first_two_chats, rho
from twins.stats import cluster_boot, summarize

CHAT = Chat("D1", "user_1", "user_2", ("Hi there!", "How are you?", "Would you donate to Save the Children?"),
            True, 137)
TWIN = Player("R12345", "twin", "PERSONA-X")
CONTROL = Player("C11111", "control", None)


class Scripted:
    def __init__(self, decision='{"cents": 30, "reason": "ok"}', refuse_at=None, empty_at=None):
        self.decision, self.refuse_at, self.empty_at = decision, refuse_at, empty_at
        self.requests = []

    async def create(self, **params):
        self.requests.append(json.loads(json.dumps(params)))
        n = len(self.requests)
        if n == self.refuse_at:
            return _msg(params, "", "refusal")
        if (params.get("output_config") or {}).get("format"):
            return _msg(params, self.decision)
        return _msg(params, "" if n == self.empty_at else f"reply {n}")


def _msg(params, text, stop="end_turn"):
    return Message.model_validate({"id": "m", "type": "message", "role": "assistant", "model": params["model"],
                                   "content": [{"type": "text", "text": text}], "stop_reason": stop,
                                   "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})


def run(llm, player=TWIN, condition="twin", rep=0, chat=CHAT):
    return asyncio.run(replay(llm, "claude-haiku-5-5", "low", chat, player, condition, rep))


def test_twin_reads_each_scripted_message_in_order_then_decides():
    llm = Scripted()
    rec = run(llm)
    assert rec.status == "ok" and rec.cents == 30 and rec.api_calls == 4
    users = [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "user"]
    for said, prompt in zip(CHAT.script, users):
        assert said in prompt
    assert "end of the chat" in users[2] and "end of the chat" not in users[1]
    assert [r["text"] for r in rec.replies] == ["reply 1", "reply 2", "reply 3"]
    assert rec.human_cents == 137  # carried for analysis; never in any request
    assert all("137" not in json.dumps(r) for r in llm.requests)


def test_prompt_carries_player_and_conversation_ids():
    llm = Scripted()
    run(llm)
    first = llm.requests[0]["messages"][0]["content"]
    assert "R12345" in first and "twin:D1#0" in first


def test_prompt_says_the_player_id_is_not_a_name():
    """Regression: a pilot twin introduced itself by its id ("I'm R67809")."""
    llm = Scripted()
    run(llm)
    first = llm.requests[0]["messages"][0]["content"]
    assert "R12345 (a code for the study's records, not your name)" in first


def test_twin_gets_its_persona_and_the_p4g_frame_control_gets_neither():
    llm_t, llm_c = Scripted(), Scripted()
    run(llm_t)
    run(llm_c, CONTROL, "control")
    sys_t, sys_c = llm_t.requests[0]["system"][0]["text"], llm_c.requests[0]["system"][0]["text"]
    assert "PERSONA-X" in sys_t and FRAME_P4G_TWIN in sys_t and REPLAY_TASK in sys_t
    assert "PERSONA-X" not in sys_c and FRAME_P4G_TWIN not in sys_c and REPLAY_TASK in sys_c


def test_replicate_and_control_requests_never_collide_in_the_cache():
    a, b, c = Scripted(), Scripted(), Scripted()
    run(a)
    run(b, rep=1)
    run(c, CONTROL, "control")
    firsts = [json.dumps(x.requests[0], sort_keys=True) for x in (a, b, c)]
    assert len(set(firsts)) == 3


def test_listener_is_not_told_it_is_being_persuaded():
    assert "persuade" not in REPLAY_TASK.lower() and "persuade" not in FRAME_P4G_TWIN.lower()


@pytest.mark.parametrize("kw", [{"refuse_at": 2}, {"empty_at": 1}, {"decision": "not json"}])
def test_failures_are_missing_not_zero(kw):
    rec = run(Scripted(**kw))
    assert rec.cents is None and rec.status.startswith("failed")


def test_out_of_range_decision_is_clamped_and_flagged():
    rec = run(Scripted(decision='{"cents": 250, "reason": "x"}'))
    assert rec.cents == 200 and rec.clamped


def test_baseline_uses_the_replay_task_and_no_chat():
    llm = Scripted()
    rec = asyncio.run(replay_baseline(llm, "claude-haiku-5-5", "low", CHAT, TWIN))
    assert rec.condition == "baseline" and rec.cents == 30 and rec.script_len == 0
    req = llm.requests[0]
    assert len(req["messages"]) == 1 and REPLAY_TASK in req["system"][0]["text"]
    assert not any(s in json.dumps(req) for s in CHAT.script)


def test_player_ids_are_neutral_seeded_and_distinct():
    a = player_ids(["user_9", "user_1", "user_5"], "R", 7)
    assert a == player_ids(["user_5", "user_9", "user_1"], "R", 7)
    assert len(set(a.values())) == 3 and not any("user" in v for v in a.values())


def test_record_round_trips_as_json():
    rec = run(Scripted())
    assert json.loads(json.dumps(asdict(rec)))["chat_id"] == "twin:D1#0"


# ---------------- the analysis, on simulated chats ----------------

def simulated(n_people=300, chats_each=2, twin_weight=0.5, seed=0):
    """Each person has a true generosity g; the human and the twin both draw from it."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_people):
        g = rng.normal()
        for k in range(chats_each):
            rows.append({"persuadee": f"u{p}", "human_cents": g + rng.normal(),
                         "twin": twin_weight * g + rng.normal(), "control": rng.normal()})
    return pd.DataFrame(rows, index=[f"d{i:05d}" for i in range(len(rows))])


def test_people_level_bootstrap_finds_a_real_twin_advantage_and_not_a_fake_one():
    t = simulated(twin_weight=0.8)
    diff = lambda f: rho(f.twin, f.human_cents) - rho(f.control, f.human_cents)  # noqa: E731
    s = summarize(diff(t), cluster_boot(diff, t, "persuadee", n=300))
    assert s["lo"] > 0
    t0 = simulated(twin_weight=0.0, seed=1)
    s0 = summarize(diff(t0), cluster_boot(diff, t0, "persuadee", n=300))
    assert s0["lo"] < 0 < s0["hi"]


def test_first_two_chats_pairs_each_persons_own_chats():
    t = simulated(n_people=50, chats_each=3)
    pairs = first_two_chats(t, "human_cents")
    assert len(pairs) == 50
    for user, row in pairs.iterrows():
        mine = t[t.persuadee == user].sort_index().human_cents.values
        assert (row["first"], row["second"]) == (mine[0], mine[1])


def test_chat_facts_come_from_chat_records_not_the_baseline():
    """Regression: the no-chat baseline shares a dialog id with the person's first chat;
    its empty script must not overwrite that chat's script length or ask flag."""
    from twins.replay_analysis import table
    base = {"persuadee": "u1", "human_cents": 10, "rep": 0, "clamped": False, "status": "ok"}
    recs = pd.DataFrame([
        {**base, "dialog_id": "D1", "condition": "baseline", "cents": 50, "asked": False, "script_len": 0},
        {**base, "dialog_id": "D1", "condition": "twin", "cents": 40, "asked": True, "script_len": 3},
        {**base, "dialog_id": "D1", "condition": "control", "cents": 30, "asked": True, "script_len": 3},
    ])
    people = pd.DataFrame({"agreeable": [3.0]}, index=["u1"])
    t = table(recs, pd.Series({"D1": 20.0}), people)
    assert bool(t.at["D1", "asked"]) and t.at["D1", "script_len"] == 3
    assert t.at["D1", "baseline"] == 50 and t.at["D1", "twin"] == 40


def test_bootstrap_counts_a_person_drawn_twice_as_two_people():
    """Regression: with duplicate labels, 'first vs second chat' paired a chat with
    its own copy and the interval excluded its own point estimate."""
    t = simulated(n_people=150, chats_each=2, seed=3)
    cons = lambda f: rho(*first_two_chats(f, "human_cents")[["first", "second"]].values.T)  # noqa: E731
    s = summarize(cons(t), cluster_boot(cons, t, "persuadee", n=300))
    assert s["lo"] < s["est"] < s["hi"]
