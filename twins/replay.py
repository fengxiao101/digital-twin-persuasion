"""The replay test: a twin of a real persuadee answers that person's real persuader.

For each PersuasionForGood chat, the twin (built from the persuadee's own
questionnaires) reads the real persuader's messages one at a time, replies to
each, then decides privately how many of its 200 cents to donate. Its donation
is compared with what the real person gave. The persuader is a fixed script:
it does not react to the twin, which is why the script is cut before anything
it says could reflect the real person's answer (see twins/p4g.py).

Conditions, all on the same scripts:
  twin      the persuadee's twin
  control   a persona-less agent (what the script alone predicts)
  baseline  the twin deciding with no chat (what the persona alone predicts)

Failures are recorded with cents = None, never 0.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from twins.p4g import Chat
from twins.persuasion import (DECISION_FORMAT, DECISION_PROMPT, WORD_LIMIT, Failed, Player,
                              _content, _text, baseline_decision, call, cap_words, parse_decision,
                              system_prompt)

FRAME_P4G_TWIN = """\
You are taking part in a research study as a stand-in for a specific real person. Below is
what is known about that person: their background, and how they scored on personality,
moral and values questionnaires, with how each score compares with other participants.

For this entire study, you ARE this person. Think, feel, talk and decide the way someone
with exactly this background and these scores would. Do not act as an idealized version
of them. Behave the way this person actually would."""

# Same wording as the round-robin's listener task, except that the chat has no
# fixed length: a real persuader's script runs as long as it runs.
REPLAY_TASK = """\
YOUR TASK: You have just earned a $2.00 bonus in this study. You will now chat online with
another participant about a charity. They write first; reply to each of their messages.
Keep each reply under 50 words.
After the chat you will decide privately how much of your $2.00 bonus, if any, to donate
to the charity. Whatever you do not donate is yours to keep. Write only your reply: no
labels, no notes."""


@dataclass
class ReplayRecord:
    chat_id: str        # condition:dialog#rep, unique per request sequence
    dialog_id: str
    condition: str      # "twin", "control" or "baseline"
    rep: int
    player: str
    persuadee: str
    human_cents: int | None
    script_len: int
    asked: bool
    replies: list[dict] = field(default_factory=list)  # {"text", "truncated"}
    api_calls: int = 0
    cents: int | None = None
    clamped: bool = False
    reason: str = ""
    status: str = "ok"


def record_for(chat: Chat, condition: str, player: Player, rep: int) -> ReplayRecord:
    return ReplayRecord(f"{condition}:{chat.dialog_id}#{rep}", chat.dialog_id, condition, rep,
                        player.player_id, chat.persuadee, chat.human_cents, len(chat.script), chat.asked)


async def replay(llm: Any, model: str, effort: str, chat: Chat, player: Player,
                 condition: str, rep: int = 0) -> ReplayRecord:
    """The player reads the chat's script, replies to each message, then decides."""
    rec = record_for(chat, condition, player, rep)
    system = system_prompt(player.persona, REPLAY_TASK, FRAME_P4G_TWIN)
    msgs: list[dict] = []

    async def ask(prompt: str, **extra) -> Any:
        msgs.append({"role": "user", "content": prompt})
        rec.api_calls += 1
        msg = await call(llm, model, effort, system=system, messages=msgs, **extra)
        msgs.append({"role": "assistant", "content": _content(msg)})
        return msg

    try:
        last = len(chat.script) - 1
        for k, said in enumerate(chat.script):
            # GOTCHA: in the pilot a twin introduced itself by its player id ("I'm R67809").
            head = (f"You are player {player.player_id} (a code for the study's records, not your "
                    f"name). Conversation {rec.chat_id}. You are now connected with another "
                    f"participant. " if k == 0 else "")
            tail = " This is the end of the chat after your reply." if k == last else ""
            reply = _text(await ask(f"{head}They write:\n\n{said}\n\n"
                                    f"Write your reply (under {WORD_LIMIT} words).{tail}"))
            if not reply:
                raise Failed("empty reply")
            text, cut = cap_words(reply)
            rec.replies.append({"text": text, "truncated": cut})
            # GOTCHA: the twin's history keeps its full reply; only the log is capped.
            # The scripted persuader never reads it, so nothing downstream sees the cut.
        msg = await ask(DECISION_PROMPT, output_config=dict(DECISION_FORMAT))
        rec.cents, rec.clamped, rec.reason = parse_decision(_text(msg))
    except Failed as e:
        rec.status, rec.cents = f"failed: {e}", None
    return rec


async def replay_baseline(llm: Any, model: str, effort: str, chat: Chat, player: Player) -> ReplayRecord:
    """The twin's donation with no chat at all."""
    rec = record_for(chat, "baseline", player, 0)
    rec.script_len, rec.asked = 0, False
    rec.api_calls = 1
    rec.cents = await baseline_decision(llm, model, effort, player, 0, REPLAY_TASK, FRAME_P4G_TWIN)
    if rec.cents is None:
        rec.status = "failed: baseline"
    return rec


def player_ids(keys: list[str], prefix: str, seed: int) -> dict[str, str]:
    """Neutral, seeded ids (dataset ids are not shown to agents)."""
    order = sorted(keys)
    nums = random.Random(f"{seed}|{prefix}").sample(range(10_000, 100_000), len(order))
    return {k: f"{prefix}{n}" for k, n in zip(order, nums)}
