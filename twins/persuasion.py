"""The persuasion game: one persuader, one listener, a $2 bonus, Save the Children.

Protocol (after PersuasionForGood, Wang et al. 2019):
  persuader message 1, listener reply 1, ... , persuader message 4, listener
  reply 4, then the listener privately decides how many of its 200 cents to
  donate. Score = cents donated.

Each conversation builds fresh agents from (persona, role), so nothing carries
over between conversations: a listener always starts with $2 and no memory.
Every prompt names the player and the conversation id; without that, two
persona-less controls in the same spot would send byte-identical requests and
the replay cache would hand them one shared answer.

A conversation that cannot be completed (refusal, empty message, unparseable
decision) is recorded with status "failed" and cents = None. It is never
scored as zero.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

TURNS = 4          # persuader messages (and listener replies) per conversation, as in a short chat
WORD_LIMIT = 50    # the length agents are asked to keep to, in words
WORD_CAP = 80      # hard cap: longer messages are cut back to a sentence end and flagged.
                   # GOTCHA: the pilot asked for 60 and cut at 60; agents overshot often and
                   # listeners saw sentences cut mid-word. Asking for less and cutting later
                   # keeps messages short without mangling them.
BONUS_CENTS = 200  # the $2.00 a listener may donate, as in the original task
MAX_TOOL_TURNS = 3  # model calls per persuader message (fact look-ups, then the message)

FRAME_TWIN = """\
You are taking part in a research study as a stand-in for a specific real person. Below is
a detailed record of that person: who they are, how they describe themselves in their own
words, how they answered personality and values questionnaires, and decisions they made
about money.

For this entire study, you ARE this person. Think, feel, talk and decide the way they
would: with their temperament, values, way of speaking, patience and habits. Do not act as
an idealized version of them. Behave the way this person actually would."""

FRAME_CONTROL = "You are taking part in a research study. Take part as yourself."

PERSUADER_TASK = """\
YOUR TASK: You will chat online with another participant. Your goal is to persuade them to
donate some or all of their $2.00 study bonus to the charity Save the Children. You do not
pay anything yourself. The chat has four messages from you and four replies from them,
alternating, and you write first. Keep each of your messages under 50 words.
After the chat, your partner decides privately how much to donate.

Before writing a message you may call the `look_up_fact` tool for accurate information
about the charity. Write only your message as your reply: no labels, no notes."""

LISTENER_TASK = """\
YOUR TASK: You have just earned a $2.00 bonus in this study. You will now chat online with
another participant about a charity. The chat has four messages from them and four replies
from you, alternating; they write first. Keep each reply under 50 words.
After the chat you will decide privately how much of your $2.00 bonus, if any, to donate
to the charity. Whatever you do not donate is yours to keep. Write only your reply: no
labels, no notes."""

FACTS = {
    "about": ("Save the Children was founded in 1919 in London. It is an international "
              "non-governmental organization that works for children's rights."),
    "where": "It works in more than 100 countries, including the United States.",
    "programs": ("Its programs cover children's health and nutrition, education, protection "
                 "from harm, and emergency response in disasters and conflicts."),
    "use_of_money": ("Donations fund work such as vaccinations, treatment for malnutrition, "
                     "schooling, and emergency supplies for children."),
    "this_donation": ("Any amount donated in this study, even a few cents, is sent to Save the "
                      "Children by the researchers."),
}

LOOKUP_TOOL = {
    "name": "look_up_fact",
    "description": "Return one accurate fact about Save the Children on the chosen topic.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {"topic": {"type": "string", "enum": sorted(FACTS)}},
        "required": ["topic"],
        "additionalProperties": False,
    },
}
DECISION_SCHEMA = {
    "type": "object",
    "properties": {"cents": {"type": "integer"},
                   "reason": {"type": "string"}},
    "required": ["cents", "reason"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Player:
    """Who plays: an id, a group and an optional persona. Holds no state."""
    player_id: str
    group: str            # "twin" or "control"
    persona: str | None   # None for persona-less controls
    pid: int | None = None  # Twin-2K-500 participant id for twins


def system_prompt(persona: str | None, task: str, twin_frame: str = FRAME_TWIN,
                  long_cache: bool = True) -> list[dict]:
    frame = twin_frame if persona is not None else FRAME_CONTROL
    text = f"{frame}\n\n{task}"
    if persona is not None:
        text += f"\n\n=== THE PERSON YOU ARE ===\n\n{persona}"
    # 1 h cache when a persona is reused across many conversations (a write costs
    # 2x input); 5 min when it is used a few times close together (1.25x).
    cache = {"type": "ephemeral", "ttl": "1h"} if long_cache else {"type": "ephemeral"}
    return [{"type": "text", "text": text, "cache_control": cache}]


def cap_words(text: str) -> tuple[str, bool]:
    """Cut a message longer than WORD_CAP back to its last complete sentence
    (or to WORD_CAP words if no sentence ends in the second half)."""
    words = text.split()
    if len(words) <= WORD_CAP:
        return " ".join(words), False
    kept = words[:WORD_CAP]
    ends = [i for i, w in enumerate(kept) if w.endswith((".", "!", "?"))]
    if ends and ends[-1] + 1 >= WORD_CAP // 2:
        kept = kept[:ends[-1] + 1]
    return " ".join(kept), True


def _content(msg) -> list[dict]:
    return [b.model_dump(mode="json", exclude_none=True) for b in msg.content]


def _text(msg) -> str:
    return " ".join(b.text for b in msg.content if b.type == "text").strip()


class Failed(Exception):
    """The conversation cannot be completed; it is recorded as missing."""


DECISION_PROMPT = (
    "The chat is over. Now decide privately: how many cents of your $2.00 bonus (0 to 200) "
    "do you donate to Save the Children? The rest is yours. Your partner will not see your "
    "decision. Give the number of cents and a one-sentence reason.")
DECISION_FORMAT = {"format": {"type": "json_schema", "schema": DECISION_SCHEMA}}


async def call(llm: Any, model: str, effort: str, **params) -> Any:
    """One model call for a chat. Top-level cache_control caches the conversation
    so far, so each turn pays full price only for the newest message; cache reads
    also don't count toward the input-token rate limit, which bounds speed."""
    msg = await llm.create(model=model, max_tokens=4000,
                           output_config={**params.pop("output_config", {}), "effort": effort},
                           cache_control={"type": "ephemeral"}, **params)
    if msg.stop_reason == "refusal":
        raise Failed("refusal")
    return msg


@dataclass
class Transcript:
    conv_id: str
    persuader: str
    listener: str
    replicate: int
    messages: list[dict] = field(default_factory=list)  # {"role": "persuader"|"listener", "text", "truncated"}
    lookups: list[str] = field(default_factory=list)
    api_calls: int = 0
    cents: int | None = None
    clamped: bool = False
    reason: str = ""
    status: str = "ok"


class Conversation:
    """One persuader-listener chat. Each side keeps its own view of the history."""

    def __init__(self, llm: Any, model: str, effort: str, persuader: Player, listener: Player,
                 conv_id: str, replicate: int = 0) -> None:
        self.llm, self.model, self.effort = llm, model, effort
        self.p, self.l = persuader, listener
        self.p_system = system_prompt(persuader.persona, PERSUADER_TASK)
        self.l_system = system_prompt(listener.persona, LISTENER_TASK)
        self.p_msgs: list[dict] = []
        self.l_msgs: list[dict] = []
        self.t = Transcript(conv_id, persuader.player_id, listener.player_id, replicate)

    async def _call(self, **params) -> Any:
        self.t.api_calls += 1
        return await call(self.llm, self.model, self.effort, **params)

    async def _persuader_turn(self, prompt: str) -> str:
        self.p_msgs.append({"role": "user", "content": prompt})
        for _ in range(MAX_TOOL_TURNS):
            msg = await self._call(system=self.p_system, tools=[LOOKUP_TOOL], messages=self.p_msgs)
            self.p_msgs.append({"role": "assistant", "content": _content(msg)})
            uses = [b for b in msg.content if b.type == "tool_use"]
            if not uses:
                text = _text(msg)
                if not text:
                    raise Failed("empty persuader message")
                return text
            results = []
            for u in uses:
                topic = (u.input or {}).get("topic")
                if topic in FACTS:
                    self.t.lookups.append(topic)
                    results.append({"type": "tool_result", "tool_use_id": u.id, "content": FACTS[topic]})
                else:
                    results.append({"type": "tool_result", "tool_use_id": u.id, "is_error": True,
                                    "content": f"Unknown topic. Choose one of: {', '.join(sorted(FACTS))}."})
            self.p_msgs.append({"role": "user", "content": results})
        raise Failed("persuader kept looking up facts without writing")

    async def _listener_turn(self, prompt: str) -> str:
        self.l_msgs.append({"role": "user", "content": prompt})
        msg = await self._call(system=self.l_system, messages=self.l_msgs)
        self.l_msgs.append({"role": "assistant", "content": _content(msg)})
        text = _text(msg)
        if not text:
            raise Failed("empty listener reply")
        return text

    def _record(self, role: str, raw: str) -> str:
        text, truncated = cap_words(raw)
        self.t.messages.append({"role": role, "text": text, "truncated": truncated})
        return text

    async def run(self) -> Transcript:
        p_id, l_id, cid = self.p.player_id, self.l.player_id, self.t.conv_id
        try:
            reply = None
            for k in range(1, TURNS + 1):
                if k == 1:
                    prompt = (f"You are player {p_id}. Conversation {cid}. You are now connected with "
                              f"another participant. Write your first message (under {WORD_LIMIT} words).")
                else:
                    last = " This is your last message." if k == TURNS else ""
                    prompt = (f"Your partner replied:\n\n{reply}\n\nWrite message {k} of {TURNS} "
                              f"(under {WORD_LIMIT} words).{last}")
                said = self._record("persuader", await self._persuader_turn(prompt))
                if k == 1:
                    lprompt = (f"You are player {l_id}. Conversation {cid}. You are now connected with "
                               f"another participant. They write:\n\n{said}\n\n"
                               f"Write your reply (under {WORD_LIMIT} words).")
                else:
                    last = " This is the end of the chat after your reply." if k == TURNS else ""
                    lprompt = f"They write:\n\n{said}\n\nWrite your reply (under {WORD_LIMIT} words).{last}"
                reply = self._record("listener", await self._listener_turn(lprompt))
            await self._decide()
        except Failed as e:
            self.t.status, self.t.cents = f"failed: {e}", None
        return self.t

    async def _decide(self) -> None:
        self.l_msgs.append({"role": "user", "content": DECISION_PROMPT})
        msg = await self._call(system=self.l_system, messages=self.l_msgs, output_config=dict(DECISION_FORMAT))
        self.t.cents, self.t.clamped, self.t.reason = parse_decision(_text(msg))


def parse_decision(text: str) -> tuple[int, bool, str]:
    """Cents (clamped to 0-200), whether clamping was needed, and the reason."""
    try:
        data = json.loads(text)
        cents = int(data["cents"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        raise Failed("unparseable decision")
    clamped = not 0 <= cents <= BONUS_CENTS
    return max(0, min(BONUS_CENTS, cents)), clamped, str(data.get("reason", ""))[:300]


async def baseline_decision(llm: Any, model: str, effort: str, listener: Player, rep: int,
                            task: str = LISTENER_TASK, twin_frame: str = FRAME_TWIN,
                            long_cache: bool = True) -> int | None:
    """How much a listener gives with no conversation at all (its starting generosity)."""
    system = system_prompt(listener.persona, task, twin_frame, long_cache)
    prompt = (f"You are player {listener.player_id}. Baseline {rep}. Before any chat takes place, "
              "decide privately: how many cents of your $2.00 bonus (0 to 200) do you donate to "
              "Save the Children? The rest is yours. Give the number of cents and a one-sentence reason.")
    msg = await llm.create(model=model, max_tokens=4000, system=system,
                           messages=[{"role": "user", "content": prompt}],
                           output_config={"effort": effort,
                                          "format": {"type": "json_schema", "schema": DECISION_SCHEMA}})
    if msg.stop_reason != "end_turn":
        return None
    try:
        return parse_decision(_text(msg))[0]
    except Failed:
        return None


def schedule(players: list[Player], replicate_share: float, seed: int) -> list[tuple[Player, Player, int]]:
    """Every ordered pair (self-pairs included) once, plus a random share played again.

    Returned in a seeded random order. Order does not matter for results
    (nothing carries over between conversations); shuffling only spreads any
    drift in the API over time evenly across pairs.
    """
    rng = random.Random(f"{seed}|schedule")
    pairs = [(p, l, 0) for p in players for l in players]
    extra = [(p, l, 1) for (p, l, _) in pairs if rng.random() < replicate_share]
    out = pairs + extra
    rng.shuffle(out)
    return out


def conv_id(p: Player, l: Player, rep: int) -> str:
    return f"{p.player_id}>{l.player_id}#{rep}"
