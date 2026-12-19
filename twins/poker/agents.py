"""Players: the LLM agent (a digital twin or a persona-less control) and two bots.

The LLM agent is a small agent in the full sense:
  * state that persists across matches: a notebook it rewrites after every
    match, plus a record of everything it has seen each opponent do;
  * a tool loop at every decision: it may call `scout_opponent` to read that
    record before it commits with `act`;
  * a reflection step after every match that updates the notebook.

Everything the model sees is built here, so the prompts are easy to audit.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Protocol

from .leduc import BET_SIZE, RANK_NAMES, LeducState, rank, FOLD, CALL, RAISE

ACTION_WORDS = {FOLD: "fold", CALL: "call", RAISE: "raise"}
WORD_TO_ACTION = {v: k for k, v in ACTION_WORDS.items()}


@dataclass
class Observation:
    """What a player knows when it must act (never the opponent's card)."""
    state: LeducState
    seat: int
    opponent: str
    phase: str            # "exam" or "tournament"
    round_no: int         # tournament round (0 for the exam)
    match_id: str
    hand_no: int          # 1-based hand number within the match
    hands_in_match: int
    match_log: list[str]  # one line per finished hand in this match, from this player's view

    @property
    def private_rank(self) -> int:
        return rank(self.state.private[self.seat])


@dataclass
class Decision:
    action: str
    reason: str = ""
    scouted: bool = False
    api_turns: int = 0
    fallback: bool = False


class Player(Protocol):
    player_id: str
    kind: str

    async def act(self, obs: Observation) -> Decision: ...
    async def end_match(self, summary: "MatchSummary") -> None: ...


@dataclass
class HandRecord:
    """One finished hand, as one player saw it."""
    match_id: str
    seat: int
    my_rank: int
    opp_rank: int | None  # known only at showdown
    board_rank: int | None
    history: str
    net: int


@dataclass
class MatchSummary:
    match_id: str
    phase: str
    round_no: int
    opponent: str
    hands: list[HandRecord]
    net: int
    tournament_total: int


# ---------------------------------------------------------------------------
# Bots
# ---------------------------------------------------------------------------

def _situation_rng(seed: int, obs: "Observation") -> random.Random:
    """Randomness derived from the situation, not from a shared stream, so a
    bot's choice does not depend on how concurrent sessions interleave."""
    import hashlib
    key = f"{seed}|{obs.match_id}|{obs.hand_no}|{obs.state.history()}|{obs.seat}"
    return random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


class EquilibriumBot:
    """Plays the CFR+ Nash strategy: the yardstick for the skill exam."""
    kind = "equilibrium"

    def __init__(self, strategy: dict, seed: int, player_id: str = "equilibrium") -> None:
        self.strategy = strategy
        self.seed = seed
        self.player_id = player_id

    async def act(self, obs: Observation) -> Decision:
        legal = obs.state.legal_actions()
        probs = self.strategy.get(obs.state.infoset_key(obs.seat), {})
        weights = [probs.get(a, 0.0) for a in legal]
        if sum(weights) <= 0:
            weights = [1.0] * len(legal)
        return Decision(_situation_rng(self.seed, obs).choices(legal, weights)[0])

    async def end_match(self, summary: MatchSummary) -> None:
        return None


class RandomBot:
    kind = "random"

    def __init__(self, seed: int, player_id: str = "random") -> None:
        self.seed = seed
        self.player_id = player_id

    async def act(self, obs: Observation) -> Decision:
        return Decision(_situation_rng(self.seed, obs).choice(obs.state.legal_actions()))

    async def end_match(self, summary: MatchSummary) -> None:
        return None


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

RULES = """\
THE GAME: Leduc Hold'em, a small two-player poker game.
- The deck has six cards: two Jacks, two Queens, two Kings. King is highest.
- Each player puts 1 chip in the pot (the ante) and gets one private card.
- Round 1 of betting. Bets and raises are 2 chips. At most two bets/raises in the round.
- Then one public "board" card is turned face up for both players.
- Round 2 of betting. Bets and raises are 4 chips. At most two bets/raises in the round.
- The first player acts first in both rounds.
- Your options when it is your turn:
  * call: match the opponent's bet; if there is no bet to match, this is a check (free).
  * raise: bet (or re-raise) the round's bet size on top of matching any bet.
  * fold: give up the hand and lose the chips you have put in. Only possible when facing a bet.
- If nobody folds, cards are shown. If your card has the same rank as the board card you
  have a pair and win. Otherwise the higher card wins. Equal ranks split the pot.
- You win the chips your opponent put in the pot (or lose the chips you put in).

THE TOURNAMENT: you play many short matches of a few hands each against different
opponents. Your chip total across the tournament is your score, and players are ranked by it.

HOW TO PLAY HERE: when it is your turn you will see the situation. Decide by calling the
`act` tool with one of fold / call / raise. Before acting you may call `scout_opponent` to
see what you have observed this opponent do in earlier hands. After each match you will be
asked to update a short notebook that you will see in later matches."""

TWIN_FRAME = """\
You are taking part in a research study as a stand-in for a specific real person. Below is
a detailed record of that person: who they are, how they describe themselves in their own
words, how they answered personality and values questionnaires, and decisions they made in
money games with other people.

For this entire study, you ARE this person. Think, feel and decide the way they would: with
their temperament, their attitude toward risk and money, how they treat other people, their
patience, confidence and habits. Do not play as an idealized expert. Play the way this
person would actually play if they sat down at this table."""

CONTROL_FRAME = """\
You are taking part in a research study. Play as yourself."""


def system_prompt(persona: str | None) -> str:
    if persona is None:
        return f"{CONTROL_FRAME}\n\n{RULES}"
    return f"{TWIN_FRAME}\n\n{RULES}\n\n=== THE PERSON YOU ARE ===\n\n{persona}"


ACT_TOOL = {
    "name": "act",
    "description": ("Take your action in the current hand. 'call' also means check when there "
                    "is no bet to match. 'fold' is only allowed when facing a bet; 'raise' only "
                    "while fewer than two bets/raises have been made this round."),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["fold", "call", "raise"]},
            "reason": {"type": "string", "description": "One short sentence, in your own voice."},
        },
        "required": ["action", "reason"],
        "additionalProperties": False,
    },
}
SCOUT_TOOL = {
    "name": "scout_opponent",
    "description": ("Look up what you have personally observed this opponent do in earlier "
                    "hands (all matches so far): how often they raised, called and folded, and "
                    "the hands they showed down. Takes no input."),
    "strict": True,
    "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
}
TOOLS = [ACT_TOOL, SCOUT_TOOL]  # fixed order and content: part of the cached prefix

NOTEBOOK_SCHEMA = {
    "type": "object",
    "properties": {"notebook": {"type": "string"}},
    "required": ["notebook"],
    "additionalProperties": False,
}


def _describe_betting(history: str, seat: int) -> str:
    rounds = history.split("/")
    lines = []
    for r, acts in enumerate(rounds):
        if not acts:
            continue
        words = []
        bets = 0
        for i, a in enumerate(acts):
            who = "You" if i % 2 == seat else "Opponent"
            if a == RAISE:
                words.append(f"{who} {'bet' if bets == 0 else 're-raised'} {BET_SIZE[r]}")
                bets += 1
            elif a == CALL:
                words.append(f"{who} {'called' if bets else 'checked'}")
            else:
                words.append(f"{who} folded")
        lines.append(f"Round {r + 1}: " + ", ".join(words) + ".")
    return " ".join(lines) if lines else "No betting yet."


def describe_situation(obs: Observation) -> str:
    s = obs.state
    me = obs.seat
    board = (f"The board card is a {RANK_NAMES[rank(s.board)]}." if s.board_visible
             else "The board card has not been revealed yet.")
    legal = [ACTION_WORDS[a] for a in s.legal_actions()]
    to_call = s.to_call()
    call_word = f"call {to_call}" if to_call else "check"
    opts = ", ".join(("raise " + str(BET_SIZE[s.round]) if w == "raise" else
                      call_word if w == "call" else "fold") for w in legal)
    seat_txt = "first (you act first in each round)" if me == 0 else "second"
    return (f"Hand {obs.hand_no} of {obs.hands_in_match}. You are seated {seat_txt}.\n"
            f"Your card: {RANK_NAMES[obs.private_rank]}. {board}\n"
            f"Betting so far: {_describe_betting(s.history(), me)}\n"
            f"Pot: {s.pot} chips (you have put in {s.contrib[me]}, opponent {s.contrib[1 - me]}). "
            f"Round {s.round + 1} of 2.\n"
            f"Your options now: {opts}.")


def describe_hand_for_log(rec: HandRecord) -> str:
    opp = RANK_NAMES[rec.opp_rank] if rec.opp_rank is not None else "not shown"
    board = RANK_NAMES[rec.board_rank] if rec.board_rank is not None else "not reached"
    return (f"you had {RANK_NAMES[rec.my_rank]}, opponent {opp}, board {board}; "
            f"{_describe_betting(rec.history, rec.seat)} Result: {rec.net:+d} chips.")


# ---------------------------------------------------------------------------
# The LLM agent
# ---------------------------------------------------------------------------

class LLMAgent:
    kind = "llm"
    MAX_TURNS = 4  # model turns per decision (scouting + acting + retries)

    def __init__(self, player_id: str, llm: Any, model: str, persona: str | None,
                 effort: str = "low", group: str = "twin") -> None:
        self.player_id = player_id
        self.llm = llm
        self.model = model
        self.persona = persona
        self.effort = effort
        self.group = group  # "twin" or "control"
        # 1 h cache lifetime: a throttled agent may wait minutes between calls,
        # and re-writing a ~7k-token persona each time would cost more and eat
        # into the input-token rate limit.
        self.system = [{"type": "text", "text": system_prompt(persona),
                        "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
        self.notebook = ""
        self.observed: dict[str, list[HandRecord]] = {}  # opponent -> hands seen
        self.tournament_total = 0
        self.notebook_history: list[dict] = []

    # ---- decisions ----
    def _context(self, obs: Observation) -> str:
        # The player's own id makes every agent's request unique. Without it,
        # persona-less controls in the same spot sent byte-identical requests
        # and the replay cache handed them one shared answer.
        parts = [f"You are player {self.player_id}."]
        if obs.phase == "tournament":
            parts.append(f"Tournament round {obs.round_no}. Your chip total so far: "
                         f"{self.tournament_total:+d}.")
            parts.append("Your notebook: " + (self.notebook or "(empty - you have not written anything yet)"))
        else:
            parts.append("Warm-up session against a single opponent (does not count toward "
                         "your tournament total).")
        parts.append(f"Opponent: player {obs.opponent}.")
        if obs.match_log:
            parts.append("Earlier hands in this match:\n" + "\n".join(
                f"- Hand {i + 1}: {line}" for i, line in enumerate(obs.match_log)))
        parts.append(describe_situation(obs))
        parts.append("Decide now with the act tool.")
        return "\n\n".join(parts)

    def scout_report(self, opponent: str) -> str:
        recs = self.observed.get(opponent, [])
        if not recs:
            return "You have not played this opponent before."
        acts = {"r": 0, "c": 0, "f": 0}
        for rec in recs:
            for rnd in rec.history.split("/"):
                for i, a in enumerate(rnd):
                    if i % 2 != rec.seat:
                        acts[a] += 1
        n = sum(acts.values()) or 1
        shown = [r for r in recs if r.opp_rank is not None][-6:]
        lines = [f"{len(recs)} hands observed. Opponent's actions: raised {acts['r'] / n:.0%}, "
                 f"called/checked {acts['c'] / n:.0%}, folded {acts['f'] / n:.0%} of the time."]
        if shown:
            lines.append("Hands they showed down (most recent last):")
            lines += [f"- {describe_hand_for_log(r)}" for r in shown]
        return "\n".join(lines)

    async def act(self, obs: Observation) -> Decision:
        legal = obs.state.legal_actions()
        messages: list[dict] = [{"role": "user", "content": self._context(obs)}]
        scouted = False
        for turn in range(1, self.MAX_TURNS + 1):
            msg = await self.llm.create(
                model=self.model, max_tokens=4000, system=self.system, tools=TOOLS,
                messages=messages, output_config={"effort": self.effort})
            messages.append({"role": "assistant",
                             "content": [b.model_dump(mode="json", exclude_none=True) for b in msg.content]})
            uses = [b for b in msg.content if b.type == "tool_use"]
            if not uses:
                messages.append({"role": "user", "content": "Please decide by calling the act tool."})
                continue
            results = []
            decided: Decision | None = None
            for u in uses:
                if u.name == "scout_opponent":
                    scouted = True
                    results.append({"type": "tool_result", "tool_use_id": u.id,
                                    "content": self.scout_report(obs.opponent)})
                elif u.name == "act":
                    word = (u.input or {}).get("action")
                    a = WORD_TO_ACTION.get(word)
                    if a in legal and decided is None:
                        decided = Decision(a, str((u.input or {}).get("reason", ""))[:300],
                                           scouted, turn)
                        results.append({"type": "tool_result", "tool_use_id": u.id, "content": "ok"})
                    else:
                        allowed = ", ".join(ACTION_WORDS[x] for x in legal)
                        results.append({"type": "tool_result", "tool_use_id": u.id, "is_error": True,
                                        "content": f"'{word}' is not allowed now. Allowed: {allowed}."})
                else:
                    results.append({"type": "tool_result", "tool_use_id": u.id, "is_error": True,
                                    "content": "Unknown tool."})
            if decided is not None:
                return decided
            messages.append({"role": "user", "content": results})
        # The model never produced a legal action: check/call, and record that we had to.
        return Decision(CALL, "", scouted, self.MAX_TURNS, fallback=True)

    # ---- memory and reflection ----
    async def end_match(self, summary: MatchSummary) -> None:
        self.observed.setdefault(summary.opponent, []).extend(summary.hands)
        if summary.phase != "tournament":
            return
        self.tournament_total = summary.tournament_total
        lines = "\n".join(f"- Hand {i + 1}: {describe_hand_for_log(h)}"
                          for i, h in enumerate(summary.hands))
        prompt = (f"You are player {self.player_id}. Your match against player {summary.opponent} (tournament round "
                  f"{summary.round_no}) is over.\n{lines}\n\nYou {('won' if summary.net >= 0 else 'lost')} "
                  f"{abs(summary.net)} chips in this match. Your tournament total is now "
                  f"{summary.tournament_total:+d}.\n\nYour notebook so far: "
                  f"{self.notebook or '(empty)'}\n\nRewrite your notebook: at most 120 words, in your "
                  f"own voice, keeping whatever you want to remember for later matches (about "
                  f"opponents, about how you play, about what works).")
        msg = await self.llm.create(
            model=self.model, max_tokens=4000, system=self.system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": NOTEBOOK_SCHEMA}})
        text = next((b.text for b in msg.content if b.type == "text"), "")
        try:
            note = json.loads(text)["notebook"]
        except (json.JSONDecodeError, KeyError, TypeError):
            note = self.notebook
        self.notebook = " ".join(str(note).split())[:1200]
        self.notebook_history.append({"round": summary.round_no, "notebook": self.notebook})
