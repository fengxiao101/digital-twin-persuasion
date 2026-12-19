import asyncio
import json

from anthropic.types import Message

from twins.poker.agents import (TOOLS, HandRecord, LLMAgent, MatchSummary, Observation,
                          describe_situation, system_prompt)
from twins.poker.leduc import new_hand

J1, J2, Q1, Q2, K1, K2 = range(6)


class ScriptedLLM:
    """Returns pre-written assistant turns in order and records every request."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.requests = []

    async def create(self, **params):
        self.requests.append(json.loads(json.dumps(params)))
        content = self.turns.pop(0)
        stop = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
        return Message.model_validate({
            "id": "m", "type": "message", "role": "assistant", "model": params["model"],
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})


def tool(name, inp, i="t1"):
    return [{"type": "tool_use", "id": i, "name": name, "input": inp}]


def obs_for(state, seat=0, opponent="P200"):
    return Observation(state=state, seat=seat, opponent=opponent, phase="tournament", round_no=1,
                       match_id="r1-m0", hand_no=1, hands_in_match=6, match_log=[])


def run(coro):
    return asyncio.run(coro)


def test_situation_text_hides_board_in_round_one_and_names_options():
    s = new_hand((K1, J1, Q1)).apply("r")
    text = describe_situation(obs_for(s, seat=1))
    assert "Your card: Jack" in text
    assert "not been revealed" in text
    assert "Opponent bet 2" in text
    assert "fold" in text and "call 2" in text and "raise 2" in text
    assert "King" not in text  # never the opponent's card


def test_illegal_action_is_rejected_then_legal_action_taken():
    llm = ScriptedLLM([tool("act", {"action": "fold", "reason": "x"}),
                       tool("act", {"action": "raise", "reason": "y"}, "t2")])
    agent = LLMAgent("P100", llm, "claude-haiku-5-5", persona="persona text")
    d = run(agent.act(obs_for(new_hand((K1, J1, Q1)))))  # fold is illegal with no bet
    assert d.action == "r" and d.api_turns == 2 and not d.fallback
    err = llm.requests[1]["messages"][-1]["content"][0]
    assert err["is_error"] and "not allowed" in err["content"]


def test_scout_then_act_and_scout_report_uses_observed_history():
    llm = ScriptedLLM([tool("scout_opponent", {}), tool("act", {"action": "call", "reason": "z"}, "t2")])
    agent = LLMAgent("P100", llm, "claude-haiku-5-5", persona=None, group="control")
    agent.observed["P200"] = [HandRecord("m0", 0, 2, 0, 1, "rc/rf", 5)]
    d = run(agent.act(obs_for(new_hand((K1, J1, Q1)))))
    assert d.scouted and d.action == "c"
    report = llm.requests[1]["messages"][-1]["content"][0]["content"]
    assert "1 hands observed" in report


def test_fallback_when_model_never_acts():
    llm = ScriptedLLM([[{"type": "text", "text": "hmm"}]] * LLMAgent.MAX_TURNS)
    agent = LLMAgent("P100", llm, "claude-haiku-5-5", persona="p")
    d = run(agent.act(obs_for(new_hand((K1, J1, Q1)))))
    assert d.fallback and d.action == "c"


def test_prefix_is_stable_for_prompt_caching():
    # tools + system must be byte-identical across decisions or the cache misses
    llm = ScriptedLLM([tool("act", {"action": "call", "reason": ""}, f"t{i}") for i in range(2)])
    agent = LLMAgent("P100", llm, "claude-haiku-5-5", persona="p")
    run(agent.act(obs_for(new_hand((K1, J1, Q1)))))
    run(agent.act(obs_for(new_hand((Q1, J1, K1)))))
    a, b = llm.requests
    assert a["tools"] == b["tools"] == json.loads(json.dumps(TOOLS))
    assert a["system"] == b["system"]


def test_reflection_rewrites_notebook():
    llm = ScriptedLLM([[{"type": "text", "text": json.dumps({"notebook": "P200 bluffs a lot."})}]])
    agent = LLMAgent("P100", llm, "claude-haiku-5-5", persona="p")
    rec = HandRecord("r1-m0", 0, 2, 1, 0, "rc/c", 3)
    run(agent.end_match(MatchSummary("r1-m0", "tournament", 1, "P200", [rec], 3, 3)))
    assert agent.notebook == "P200 bluffs a lot."
    assert agent.tournament_total == 3
    assert agent.observed["P200"] == [rec]


def test_twin_and_control_prompts_differ_only_in_frame_and_persona():
    twin, control = system_prompt("PERSONA"), system_prompt(None)
    assert "PERSONA" in twin and "you ARE this person" in twin
    assert "PERSONA" not in control and "Play as yourself" in control


def test_identical_personas_send_different_requests():
    # Otherwise the replay cache would hand every persona-less control the same answer.
    llm = ScriptedLLM([tool("act", {"action": "call", "reason": ""}, f"t{i}") for i in range(2)])
    a = LLMAgent("P101", llm, "claude-haiku-5-5", persona=None, group="control")
    b = LLMAgent("P102", llm, "claude-haiku-5-5", persona=None, group="control")
    run(a.act(obs_for(new_hand((K1, J1, Q1)))))
    run(b.act(obs_for(new_hand((K1, J1, Q1)))))
    assert llm.requests[0]["messages"] != llm.requests[1]["messages"]


def test_rules_never_reveal_that_deals_repeat():
    text = system_prompt(None).lower()
    assert "twice" not in text and "duplicate" not in text
