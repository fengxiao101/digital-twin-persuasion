"""Leduc Hold'em: a two-player poker game small enough to solve exactly.

Rules (Southey et al., 2005):
  * Deck of six cards: two Jacks, two Queens, two Kings.
  * Each player antes 1 chip and gets one private card.
  * Round 1: bets and raises are 2 chips. At most 2 bets/raises in the round.
  * One public (board) card is revealed.
  * Round 2: bets and raises are 4 chips. At most 2 bets/raises in the round.
  * Showdown: a player whose private card pairs the board wins; otherwise the
    higher rank wins; equal ranks split the pot.
  * Player 0 acts first in both rounds.

Actions are single characters: 'f' fold, 'c' check/call, 'r' bet/raise.
Folding is only legal when facing a bet (folding for free is never sensible).

Cards are integers 0..5; rank = card // 2 (0 = Jack, 1 = Queen, 2 = King).
The state is immutable: apply() returns a new state, which keeps the CFR
solver and the tournament code free of shared-mutation bugs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

RANK_NAMES = ("Jack", "Queen", "King")
RANK_LETTERS = ("J", "Q", "K")
BET_SIZE = (2, 4)
MAX_RAISES = 2
ANTE = 1
FOLD, CALL, RAISE = "f", "c", "r"


def rank(card: int) -> int:
    return card // 2


@dataclass(frozen=True)
class LeducState:
    """A node in the game. `rounds` holds one action string per betting round."""

    private: tuple[int, int]
    board: int  # dealt up front so a deal is fully specified; hidden until round 2
    rounds: tuple[str, ...] = ("",)
    contrib: tuple[int, int] = (ANTE, ANTE)
    folded: int | None = None  # the player who folded, if any
    _done: bool = field(default=False, repr=False)

    # ---------- queries ----------
    @property
    def round(self) -> int:
        return len(self.rounds) - 1

    @property
    def board_visible(self) -> bool:
        return self.round == 1

    def is_terminal(self) -> bool:
        return self._done

    def current_player(self) -> int:
        """Players alternate within a round, starting with player 0."""
        return len(self.rounds[-1]) % 2

    def _raises_this_round(self) -> int:
        return self.rounds[-1].count(RAISE)

    def _facing_bet(self) -> bool:
        return self.contrib[0] != self.contrib[1]

    def legal_actions(self) -> list[str]:
        if self._done:
            return []
        acts = []
        if self._facing_bet():
            acts.append(FOLD)
        acts.append(CALL)
        if self._raises_this_round() < MAX_RAISES:
            acts.append(RAISE)
        return acts

    def to_call(self) -> int:
        p = self.current_player()
        return self.contrib[1 - p] - self.contrib[p]

    @property
    def pot(self) -> int:
        return self.contrib[0] + self.contrib[1]

    def history(self) -> str:
        """Betting history, rounds separated by '/'. Used in information-set keys."""
        return "/".join(self.rounds)

    def infoset_key(self, player: int) -> str:
        """What `player` knows: own rank, visible board rank, betting history."""
        b = RANK_LETTERS[rank(self.board)] if self.board_visible else "-"
        return f"{RANK_LETTERS[rank(self.private[player])]}{b}:{self.history()}"

    # ---------- transitions ----------
    def apply(self, action: str) -> "LeducState":
        if action not in self.legal_actions():
            raise ValueError(f"illegal action {action!r} at {self.history()!r}")
        p = self.current_player()
        contrib = list(self.contrib)
        cur = self.rounds[-1] + action

        if action == FOLD:
            return LeducState(self.private, self.board, self.rounds[:-1] + (cur,),
                              tuple(contrib), folded=p, _done=True)
        if action == RAISE:
            contrib[p] = contrib[1 - p] + BET_SIZE[self.round]
        else:  # call / check
            contrib[p] = contrib[1 - p]

        rounds = self.rounds[:-1] + (cur,)
        # A round ends after a call that matches a bet, or after check-check.
        round_over = action == CALL and (len(cur) >= 2)
        if round_over:
            if self.round == 0:
                return LeducState(self.private, self.board, rounds + ("",), tuple(contrib))
            return LeducState(self.private, self.board, rounds, tuple(contrib), _done=True)
        return LeducState(self.private, self.board, rounds, tuple(contrib))

    # ---------- payoff ----------
    def returns(self) -> tuple[int, int]:
        """Net chips won by each player (zero-sum)."""
        if not self._done:
            raise ValueError("returns() called on a non-terminal state")
        if self.folded is not None:
            loser = self.folded
        else:
            w = showdown_winner(self.private, self.board)
            if w is None:
                return (0, 0)
            loser = 1 - w
        amount = self.contrib[loser]
        return (amount, -amount) if loser == 1 else (-amount, amount)


def showdown_winner(private: tuple[int, int], board: int) -> int | None:
    """Index of the winning player at showdown, or None for a split pot."""
    r0, r1, rb = rank(private[0]), rank(private[1]), rank(board)
    if r0 == rb and r1 != rb:
        return 0
    if r1 == rb and r0 != rb:
        return 1
    if r0 > r1:
        return 0
    if r1 > r0:
        return 1
    return None


def all_deals() -> list[tuple[int, int, int]]:
    """Every ordered (card for player 0, card for player 1, board) - 120 equally likely deals."""
    return [(a, b, c) for a in range(6) for b in range(6) for c in range(6)
            if len({a, b, c}) == 3]


def new_hand(deal: tuple[int, int, int]) -> LeducState:
    a, b, c = deal
    return LeducState(private=(a, b), board=c)


def describe_card(card: int) -> str:
    return RANK_NAMES[rank(card)]
