"""Give an agent the questionnaires its human took: BFI-44, risk lotteries, money games.

Works for any agent that exposes the few attributes in `Respondent`, so the
poker and persuasion studies share one implementation.
"""
from __future__ import annotations

import json
from typing import Any, Protocol

from .data import SurveyItem

BFI_SCALE = ("1 = Disagree strongly, 2 = Disagree a little, 3 = Neither agree nor disagree, "
             "4 = Agree a little, 5 = Agree strongly")
DEFAULT_PREAMBLE = "Before the study begins, please fill in a short questionnaire.\n\n"


class Respondent(Protocol):
    player_id: str
    llm: Any
    model: str
    system: list
    effort: str


def _schema(items: list[SurveyItem], choices_for) -> dict:
    return {"type": "object",
            "properties": {it.item_id: {"type": "integer", "enum": choices_for(it)} for it in items},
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


def _games_prompt(items: list[SurveyItem]) -> str:
    blocks = []
    for it in items:
        opts = "\n".join(f"  {i}. {o}" for i, o in enumerate(it.options, start=1))
        blocks.append(f"{it.item_id}: {it.text}\n{opts}")
    return ("Questionnaire about decisions involving money and another (anonymous) person. "
            "Imagine each situation is real.\n\n" + "\n\n".join(blocks)
            + "\n\nAnswer every question, as yourself, with the number of the option you choose.")


PROMPTS = {"bfi": _bfi_prompt, "risk": _risk_prompt, "games": _games_prompt}


async def administer(agent: Respondent, items: list[SurveyItem], preamble: str = DEFAULT_PREAMBLE
                     ) -> dict[str, int]:
    """Ask every item in one call; return the 1-based option chosen per item id.

    The agent's own id opens the prompt so two agents with identical personas
    never send byte-identical requests (the replay cache would merge them).
    Items the model leaves out or answers out of range are simply absent.
    """
    instrument = items[0].instrument
    choices_for = ((lambda it: [1, 2, 3, 4, 5]) if instrument == "bfi"
                   else (lambda it: list(range(1, len(it.options) + 1))))
    body = PROMPTS[instrument](items)
    msg = await agent.llm.create(
        model=agent.model, max_tokens=8000, system=agent.system,
        messages=[{"role": "user", "content": f"You are player {agent.player_id}. {preamble}{body}"}],
        output_config={"effort": agent.effort,
                       "format": {"type": "json_schema", "schema": _schema(items, choices_for)}})
    if msg.stop_reason != "end_turn":
        return {}
    text = next((b.text for b in msg.content if b.type == "text"), "{}")
    try:
        raw: dict[str, Any] = json.loads(text)
    except json.JSONDecodeError:
        return {}
    allowed = {it.item_id: set(choices_for(it)) for it in items}
    return {k: int(v) for k, v in raw.items()
            if k in allowed and isinstance(v, int) and v in allowed[k]}
