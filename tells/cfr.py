"""Solve Leduc Hold'em with CFR+ and measure how exploitable any strategy is.

Why this exists: an LLM's poker results are only meaningful next to a known
standard. CFR+ (Tammelin, 2014) converges to a Nash equilibrium strategy, which
gives us (1) an unexploitable opponent for a population-independent skill exam
and (2) a reference for each decision an agent makes.

A strategy is a dict: infoset key -> {action: probability}.
"""
from __future__ import annotations

import json
from pathlib import Path

from .leduc import LeducState, all_deals, new_hand, rank, FOLD, CALL, RAISE

Strategy = dict[str, dict[str, float]]


class CFRPlusSolver:
    def __init__(self) -> None:
        self.regret: dict[str, dict[str, float]] = {}
        self.strategy_sum: dict[str, dict[str, float]] = {}
        self.deals = all_deals()
        self.iterations = 0

    def _current(self, key: str, actions: list[str]) -> dict[str, float]:
        reg = self.regret.setdefault(key, {a: 0.0 for a in actions})
        pos = {a: max(reg[a], 0.0) for a in actions}
        total = sum(pos.values())
        if total > 0:
            return {a: pos[a] / total for a in actions}
        return {a: 1.0 / len(actions) for a in actions}

    def _cfr(self, s: LeducState, reach: list[float], updating: int, weight: float) -> float:
        """Expected value for `updating` player; updates that player's regrets."""
        if s.is_terminal():
            return float(s.returns()[updating])
        p = s.current_player()
        actions = s.legal_actions()
        key = s.infoset_key(p)
        sigma = self._current(key, actions)

        values = {}
        node_value = 0.0
        for a in actions:
            nr = reach.copy()
            nr[p] *= sigma[a]
            values[a] = self._cfr(s.apply(a), nr, updating, weight)
            node_value += sigma[a] * values[a]

        if p == updating:
            # Instantaneous regrets are summed over all deals first; the CFR+
            # floor is applied once per iteration (in iterate), so the current
            # strategy stays fixed for the whole iteration.
            delta = self._delta.setdefault(key, {a: 0.0 for a in actions})
            for a in actions:
                delta[a] += reach[1 - p] * (values[a] - node_value)
            ssum = self.strategy_sum.setdefault(key, {a: 0.0 for a in actions})
            for a in actions:
                ssum[a] += weight * reach[p] * sigma[a]  # linear averaging
        return node_value

    def iterate(self, n: int) -> None:
        for _ in range(n):
            self.iterations += 1
            for updating in (0, 1):  # alternating updates, as in CFR+
                self._delta: dict[str, dict[str, float]] = {}
                for d in self.deals:
                    self._cfr(new_hand(d), [1.0, 1.0], updating, float(self.iterations))
                for key, delta in self._delta.items():
                    reg = self.regret[key]
                    for a, v in delta.items():
                        reg[a] = max(reg[a] + v, 0.0)  # CFR+ regret floor

    def average_strategy(self) -> Strategy:
        out: Strategy = {}
        for key, ssum in self.strategy_sum.items():
            total = sum(ssum.values())
            out[key] = ({a: v / total for a, v in ssum.items()} if total > 0
                        else {a: 1.0 / len(ssum) for a in ssum})
        return out


# ---------------------------------------------------------------------------
# Best response and exploitability
# ---------------------------------------------------------------------------

def _policy(strategy: Strategy, key: str, actions: list[str]) -> dict[str, float]:
    probs = strategy.get(key)
    if not probs:
        return {a: 1.0 / len(actions) for a in actions}
    return {a: probs.get(a, 0.0) for a in actions}


def best_response_value(strategy: Strategy, br_player: int) -> float:
    """Value `br_player` gets by best-responding to `strategy` played by the other seat.

    The best responder knows its own card, the visible board and the betting, but
    not the opponent's card. So we walk the *public* tree once per own card,
    carrying a weight for every possible hidden (opponent card, board) pair.
    """
    opp = 1 - br_player
    total = 0.0
    for own in range(6):
        # weights over hidden (opp_card, board); board kept hidden until round 2
        weights = {(o, b): 1.0 / 20.0 for o in range(6) for b in range(6)
                   if len({own, o, b}) == 3}
        total += (1.0 / 6.0) * _br(strategy, br_player, own, opp, (("",), (1, 1)), weights, None)
    return total


def _state_for(own: int, opp_card: int, board: int, br_player: int, rounds, contrib) -> LeducState:
    priv = (own, opp_card) if br_player == 0 else (opp_card, own)
    return LeducState(priv, board, rounds, contrib)


def _br(strategy, br_player, own, opp, node, weights, board_rank_shown) -> float:
    rounds, contrib = node
    if not weights:
        return 0.0
    # Use one representative concrete state to read public structure.
    (o0, b0) = next(iter(weights))
    s = _state_for(own, o0, b0, br_player, rounds, contrib)

    if s.round == 1 and board_rank_shown is None:
        # Chance node: the board becomes public. Branch on its rank.
        value = 0.0
        for br in range(3):
            sub = {(o, b): w for (o, b), w in weights.items() if rank(b) == br}
            if sub:
                value += _br(strategy, br_player, own, opp, node, sub, br)
        return value

    p = s.current_player()
    actions = s.legal_actions()
    if p == br_player:
        best = None
        for a in actions:
            v = _br_child(strategy, br_player, own, opp, rounds, contrib, a, weights, board_rank_shown)
            best = v if best is None else max(best, v)
        return best
    # Opponent node: split weight by the opponent's own policy (depends on its card).
    value = 0.0
    for a in actions:
        sub = {}
        for (o, b), w in weights.items():
            st = _state_for(own, o, b, br_player, rounds, contrib)
            pa = _policy(strategy, st.infoset_key(opp), actions)[a]
            if pa > 0:
                sub[(o, b)] = w * pa
        value += _br_child(strategy, br_player, own, opp, rounds, contrib, a, sub, board_rank_shown)
    return value


def _br_child(strategy, br_player, own, opp, rounds, contrib, a, weights, board_rank_shown) -> float:
    if not weights:
        return 0.0
    (o0, b0) = next(iter(weights))
    child = _state_for(own, o0, b0, br_player, rounds, contrib).apply(a)
    if child.is_terminal():
        total = 0.0
        for (o, b), w in weights.items():
            st = _state_for(own, o, b, br_player, rounds, contrib).apply(a)
            total += w * st.returns()[br_player]
        return total
    return _br(strategy, br_player, own, opp, (child.rounds, child.contrib), weights, board_rank_shown)


def exploitability(strategy: Strategy) -> float:
    """Average chips per hand a perfect opponent wins against `strategy` (0 = Nash)."""
    return (best_response_value(strategy, 0) + best_response_value(strategy, 1)) / 2.0


def expected_value(strat0: Strategy, strat1: Strategy) -> float:
    """Exact expected chips per hand for seat 0 when strat0 (seat 0) meets strat1 (seat 1)."""
    def ev(s: LeducState, reach: float) -> float:
        if s.is_terminal():
            return reach * s.returns()[0]
        p = s.current_player()
        actions = s.legal_actions()
        pol = _policy(strat0 if p == 0 else strat1, s.infoset_key(p), actions)
        return sum(ev(s.apply(a), reach * pol[a]) for a in actions if pol[a] > 0)
    deals = all_deals()
    return sum(ev(new_hand(d), 1.0) for d in deals) / len(deals)


def uniform_strategy() -> Strategy:
    return {}  # _policy falls back to uniform for unknown keys


def solve(iterations: int = 1000, path: Path | None = None) -> Strategy:
    solver = CFRPlusSolver()
    solver.iterate(iterations)
    strat = solver.average_strategy()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(strat, indent=1, sort_keys=True))
    return strat


def load(path: Path) -> Strategy:
    return json.loads(path.read_text())
