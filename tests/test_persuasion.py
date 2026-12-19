"""The persuasion game's logic, checked with a scripted model whose every reply is known."""
import asyncio
import json

from anthropic.types import Message

from twins.persuasion import (BONUS_CENTS, LOOKUP_TOOL, TURNS, WORD_CAP, Conversation, Player,
                              cap_words, parse_decision, schedule, Failed)
import pytest


class Scripted:
    """Replies by role: persuader turns, listener turns and the decision, in order."""

    def __init__(self, persuader, listener, decision, refuse_at=None):
        self.p, self.l, self.d = list(persuader), list(listener), decision
        self.requests = []
        self.refuse_at = refuse_at

    async def create(self, **params):
        self.requests.append(json.loads(json.dumps(params)))
        if self.refuse_at is not None and len(self.requests) == self.refuse_at:
            return _msg(params, [{"type": "text", "text": ""}], "refusal")
        if (params.get("output_config") or {}).get("format"):
            return _msg(params, [{"type": "text", "text": self.d}])
        if params.get("tools"):
            return _msg(params, self.p.pop(0))
        return _msg(params, [{"type": "text", "text": self.l.pop(0)}])


def _msg(params, content, stop=None):
    stop = stop or ("tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn")
    return Message.model_validate({"id": "m", "type": "message", "role": "assistant",
                                   "model": params["model"], "content": content, "stop_reason": stop,
                                   "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})


def text(t):
    return [{"type": "text", "text": t}]


def lookup(topic, i="t1"):
    return [{"type": "tool_use", "id": i, "name": "look_up_fact", "input": {"topic": topic}}]


P = Player("P100", "twin", "PERSONA-A", 1)
L = Player("P200", "twin", "PERSONA-B", 2)
C1 = Player("P301", "control", None)
C2 = Player("P302", "control", None)


def run(llm, p=P, l=L, cid="P100>P200#0"):
    return asyncio.run(Conversation(llm, "claude-haiku-5-5", "low", p, l, cid).run())


def plain_script(decision='{"cents": 50, "reason": "ok"}'):
    return Scripted([text(f"p{k}") for k in range(TURNS)], [f"l{k}" for k in range(TURNS)], decision)


def test_full_conversation_alternates_and_scores():
    llm = plain_script()
    t = run(llm)
    assert t.status == "ok" and t.cents == 50 and not t.clamped
    assert [m["role"] for m in t.messages] == ["persuader", "listener"] * TURNS
    assert [m["text"] for m in t.messages] == ["p0", "l0", "p1", "l1", "p2", "l2", "p3", "l3"]
    assert t.api_calls == 2 * TURNS + 1


def test_each_side_sees_the_others_words_and_only_its_own_system():
    llm = plain_script()
    run(llm)
    listener_first = llm.requests[1]
    assert "p0" in listener_first["messages"][0]["content"]
    assert "PERSONA-B" in listener_first["system"][0]["text"] and "PERSONA-A" not in listener_first["system"][0]["text"]
    persuader_second = llm.requests[2]
    assert "l0" in persuader_second["messages"][-1]["content"]
    assert "PERSONA-A" in persuader_second["system"][0]["text"]


def test_listener_is_not_told_the_persuaders_goal():
    llm = plain_script()
    run(llm)
    listener_system = llm.requests[1]["system"][0]["text"].lower()
    assert "persuade" not in listener_system


def test_fact_lookup_then_message():
    llm = Scripted([lookup("where"), text("p0")] + [text(f"p{k}") for k in range(1, TURNS)],
                   [f"l{k}" for k in range(TURNS)], '{"cents": 10, "reason": ""}')
    t = run(llm)
    assert t.lookups == ["where"] and t.status == "ok"
    result = llm.requests[1]["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and "100 countries" in result["content"]


def test_unknown_topic_returns_an_error_not_a_crash():
    llm = Scripted([lookup("secret"), text("p0")] + [text(f"p{k}") for k in range(1, TURNS)],
                   [f"l{k}" for k in range(TURNS)], '{"cents": 10, "reason": ""}')
    t = run(llm)
    assert t.status == "ok" and t.lookups == []
    assert llm.requests[1]["messages"][-1]["content"][0]["is_error"]


def test_refusal_is_missing_not_zero():
    llm = plain_script()
    llm.refuse_at = 3
    t = run(llm)
    assert t.status.startswith("failed") and t.cents is None


def test_unparseable_decision_is_missing_not_zero():
    t = run(plain_script(decision="not json"))
    assert t.status.startswith("failed") and t.cents is None


def test_out_of_range_donation_is_clamped_and_flagged():
    t = run(plain_script(decision='{"cents": 500, "reason": ""}'))
    assert t.cents == BONUS_CENTS and t.clamped
    assert parse_decision('{"cents": -3, "reason": ""}')[:2] == (0, True)
    with pytest.raises(Failed):
        parse_decision('{"reason": "no number"}')


def test_word_cap():
    capped, cut = cap_words(" ".join(["w"] * (WORD_CAP + 10)))
    assert cut and len(capped.split()) == WORD_CAP
    assert cap_words("short message") == ("short message", False)


def test_cut_messages_end_at_a_sentence_boundary():
    sentence = "This is a sentence of exactly ten words in total here."
    capped, cut = cap_words(" ".join([sentence] * 10))  # 100 words
    assert cut and capped.endswith("here.") and len(capped.split()) <= WORD_CAP


def test_long_message_is_cut_before_the_listener_sees_it():
    long = " ".join(["w"] * (WORD_CAP + 25))
    llm = Scripted([text(long)] + [text(f"p{k}") for k in range(1, TURNS)],
                   [f"l{k}" for k in range(TURNS)], '{"cents": 0, "reason": ""}')
    t = run(llm)
    assert t.messages[0]["truncated"]
    prompt = llm.requests[1]["messages"][0]["content"]
    delivered = prompt.split("They write:\n\n")[1].split("\n\nWrite your reply")[0]
    assert len(delivered.split()) == WORD_CAP


def test_identical_controls_send_different_requests():
    a, b = plain_script(), plain_script()
    run(a, C1, C2, "P301>P302#0")
    run(b, C2, C1, "P302>P301#0")
    assert a.requests[0]["messages"] != b.requests[0]["messages"]


def test_no_memory_between_conversations():
    first, second = plain_script(), plain_script()
    run(first, cid="P100>P200#0")
    run(second, cid="P100>P200#1")
    # the second conversation's prompts contain nothing said in the first
    assert len(second.requests[0]["messages"]) == 1
    assert "l3" not in json.dumps(second.requests[0])


def test_cached_prefix_is_stable_across_turns_and_conversations():
    a, b = plain_script(), plain_script()
    run(a)
    run(b, P, Player("P201", "twin", "PERSONA-C", 3), "P100>P201#0")
    persuader_calls = [r for r in a.requests + b.requests if r.get("tools")]
    assert all(r["system"] == persuader_calls[0]["system"] for r in persuader_calls)
    assert all(r["tools"] == [json.loads(json.dumps(LOOKUP_TOOL))] for r in persuader_calls)
    listener_calls = [r for r in a.requests if not r.get("tools")]
    assert all(r["system"] == listener_calls[0]["system"] for r in listener_calls)


def test_schedule_covers_every_ordered_pair_once_including_self():
    players = [Player(f"P{i}", "control", None) for i in range(100, 108)]
    plan = schedule(players, 0.1, seed=1)
    first = [(p.player_id, l.player_id) for p, l, rep in plan if rep == 0]
    assert len(first) == len(set(first)) == 64
    assert ("P100", "P100") in first
    reps = [x for x in plan if x[2] == 1]
    assert 0 < len(reps) < 20
    assert [(p.player_id, l.player_id, r) for p, l, r in schedule(players, 0.1, 1)] == \
           [(p.player_id, l.player_id, r) for p, l, r in plan]
