"""The past-choices test: does showing a twin what its person actually did make it
behave more like that person? (HYPOTHESES-choices.md)

Leave one game out. Of the three money games with another person (ultimatum,
dictator, trust), one is held out as the target; the twin may be shown its
person's real choices in the other two, then plays the target game. Its answer
is compared with the person's real, never-shown answer.

Conditions, per person and target game:
  survey        the round-robin persona (questionnaires, self-descriptions), no choices
  survey_own    the same persona plus the person's own choices in the other two games
  survey_other  the same persona plus ANOTHER person's choices in those games:
                any gain that survives this is not about the person (CONFOUND check)
  own_only      the person's own choices in the other two games, nothing else
  leak          survey + choices in ALL three games, target included: a manipulation
                check that twins read the section (they should mostly copy it).
                Never a result; run on a subset only.

Plus the charity donation from the round-robin, decided with no chat, under
survey, survey_own and survey_other with the dictator game held out: does a
twin's giving now track its person's real dictator giving (the round-robin's
failed H3)?

Failures are missing, never zero.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from twins.data import GAME_TARGETS, GAMES, Twin2K, generosity
from twins.persuasion import FRAME_TWIN, LISTENER_TASK, Player, baseline_decision, system_prompt
from twins.survey import administer

CONDITIONS = ("survey", "survey_own", "survey_other", "own_only")
DONATION_CONDITIONS = ("survey", "survey_own", "survey_other")
DONATION_HELD_OUT = "dictator"  # the donation is compared with real dictator giving, so that game stays out
SURVEY_TASK = "YOUR TASK: Answer the questionnaires you are given, as yourself."

FRAME_CHOICES = """\
You are taking part in a research study as a stand-in for a specific real person. Below are
decisions that person really made in earlier money games with other people: each question as
they saw it, and the answer they gave.

For this entire study, you ARE this person. Decide the way someone who made exactly these
decisions would. Do not act as an idealized version of them."""


def other_person(pids: list[int], seed: int) -> dict[int, int]:
    """A seeded derangement: each person is paired with a different person whose
    choices the survey_other condition shows."""
    order = sorted(pids)
    rng = random.Random(f"{seed}|other")
    while True:
        shuffled = order[:]
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(order, shuffled)):
            return dict(zip(order, shuffled))


def persona_for(data: Twin2K, pid: int, condition: str, held_out: str, other: int | None = None) -> str:
    """What the twin is shown. The held-out game never appears except in `leak`."""
    shown_games = [g for g in GAMES if g != held_out]
    if condition == "survey":
        return data.persona(pid)
    if condition == "survey_own":
        return data.persona(pid) + "\n\n" + data.choices_section(pid, shown_games)
    if condition == "survey_other":
        if other is None or other == pid:
            raise ValueError("survey_other needs a different person")
        return data.persona(pid) + "\n\n" + data.choices_section(other, shown_games)
    if condition == "own_only":
        return data.choices_section(pid, shown_games)
    if condition == "leak":
        return data.persona(pid) + "\n\n" + data.choices_section(pid, list(GAMES))
    raise ValueError(condition)


def frame_for(condition: str) -> str:
    return FRAME_CHOICES if condition == "own_only" else FRAME_TWIN


@dataclass
class ChoiceRecord:
    person: int          # Twin-2K pid (never shown to the agent)
    player: str          # the neutral id the agent sees
    condition: str
    held_out: str        # the target game
    kind: str            # "game" or "donation"
    answers: dict = field(default_factory=dict)
    measures: dict = field(default_factory=dict)  # generosity measures from the answers
    cents: int | None = None
    status: str = "ok"


class Taker:
    """The minimal Respondent the survey module needs."""
    def __init__(self, player_id: str, system: list, llm: Any, model: str, effort: str) -> None:
        self.player_id, self.system, self.llm, self.model, self.effort = player_id, system, llm, model, effort


async def play_game(llm: Any, model: str, effort: str, data: Twin2K, pid: int, player_id: str,
                    condition: str, held_out: str, other: int | None = None) -> ChoiceRecord:
    """The twin plays the held-out game; its answers become generosity measures."""
    rec = ChoiceRecord(pid, player_id, condition, held_out, "game")
    persona = persona_for(data, pid, condition, held_out, other)
    # Each persona variant is used a few times at most: the 5-minute cache is cheaper.
    system = system_prompt(persona, SURVEY_TASK, frame_for(condition), long_cache=False)
    items = [it for it in data.game_items() if it.item_id in GAMES[held_out]]
    rec.answers = await administer(Taker(player_id, system, llm, model, effort), items)
    rec.measures = {k: v for k, v in generosity(rec.answers).items() if k in GAME_TARGETS[held_out]}
    if len(rec.answers) < len(items):
        rec.status = f"failed: {len(rec.answers)} of {len(items)} answered"
        rec.measures = {}
    return rec


async def donate(llm: Any, model: str, effort: str, data: Twin2K, pid: int, player_id: str,
                 condition: str, other: int | None = None) -> ChoiceRecord:
    """The round-robin's no-chat charity donation, under a choice condition."""
    rec = ChoiceRecord(pid, player_id, condition, DONATION_HELD_OUT, "donation")
    persona = persona_for(data, pid, condition, DONATION_HELD_OUT, other)
    player = Player(player_id, "twin", persona, pid)
    rec.cents = await baseline_decision(llm, model, effort, player, 0, LISTENER_TASK, frame_for(condition),
                                        long_cache=False)
    if rec.cents is None:
        rec.status = "failed: donation"
    return rec
