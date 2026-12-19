"""Give an agent the same questionnaires its human took: BFI-44 and the risk lotteries.

`when="pre"`  : before any poker; the agent knows only its persona.
`when="post"` : after the tournament; the agent also sees its notebook and its
                result, so we can ask whether experience shifts self-report.
"""
from __future__ import annotations

import json
from typing import Any

from .agents import LLMAgent
from .data import SurveyItem

BFI_SCALE = "1 = Disagree strongly, 2 = Disagree a little, 3 = Neither agree nor disagree, 4 = Agree a little, 5 = Agree strongly"


def _schema(items: list[SurveyItem], choices: list[int]) -> dict:
    return {"type": "object",
            "properties": {it.item_id: {"type": "integer", "enum": choices} for it in items},
            "required": [it.item_id for it in items], "additionalProperties": False}


def _bfi_prompt(items: list[SurveyItem]) -> str:
    rows = "\n".join(f"{it.item_id}: {it.text}" for it in items)
    return (f"Questionnaire. {items[0].stem}\n\nUse this scale: {BFI_SCALE}.\n\n{rows}\n\n"
            f"Answer every item, as yourself. Return the number you choose for each item id.")


def _risk_prompt(items: list[SurveyItem]) -> str:
    blocks, last = [], None
    for it in items:
        if it.stem != last:
            blocks.append(f"\n{it.stem}\nFor each line, answer 1 for the LOTTERY or 2 for the sure amount.")
            last = it.stem
        blocks.append(f"{it.item_id}: {it.text}")
    return ("Questionnaire about choices with money." + "\n".join(blocks)
            + "\n\nAnswer every line, as yourself.")


def _preamble(agent: LLMAgent, when: str) -> str:
    me = f"You are player {agent.player_id}. "  # keeps identical personas from sharing a cached answer
    if when == "pre":
        return me + "Before the poker tournament begins, please fill in a short questionnaire.\n\n"
    return (me + f"The poker tournament is over. Your final chip total was {agent.tournament_total:+d}. "
            f"Your notebook at the end: {agent.notebook or '(empty)'}\n\n"
            "Now please fill in a short questionnaire.\n\n")


async def administer(agent: LLMAgent, items: list[SurveyItem], when: str) -> dict[str, int]:
    instrument = items[0].instrument
    if instrument == "bfi":
        body, choices = _bfi_prompt(items), [1, 2, 3, 4, 5]
    else:
        body, choices = _risk_prompt(items), [1, 2]
    msg = await agent.llm.create(
        model=agent.model, max_tokens=8000, system=agent.system,
        messages=[{"role": "user", "content": _preamble(agent, when) + body}],
        output_config={"effort": agent.effort,
                       "format": {"type": "json_schema", "schema": _schema(items, choices)}})
    text = next((b.text for b in msg.content if b.type == "text"), "{}")
    try:
        raw: dict[str, Any] = json.loads(text)
    except json.JSONDecodeError:
        raw = {}
    return {k: int(v) for k, v in raw.items() if isinstance(v, int) and v in choices}
