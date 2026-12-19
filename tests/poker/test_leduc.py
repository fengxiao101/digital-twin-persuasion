import pytest

from tells.poker.leduc import LeducState, all_deals, new_hand, showdown_winner, FOLD, CALL, RAISE
from tells.poker import cfr

J1, J2, Q1, Q2, K1, K2 = range(6)


def play(s, actions):
    for a in actions:
        s = s.apply(a)
    return s


def test_deal_count():
    assert len(all_deals()) == 120


def test_check_check_moves_to_round_two_then_showdown():
    s = play(new_hand((K1, J1, Q1)), "cc")
    assert s.round == 1 and not s.is_terminal() and s.board_visible
    s = play(s, "cc")
    assert s.is_terminal()
    assert s.returns() == (1, -1)  # king beats jack, only antes in the pot


def test_pair_beats_higher_card():
    s = play(new_hand((J1, K1, J2)), "cccc")
    assert s.returns() == (1, -1)


def test_split_pot():
    s = play(new_hand((Q1, Q2, K1)), "crc" + "rc")
    assert s.returns() == (0, 0)


def test_raise_sizes_and_fold():
    # round 1: p0 raises to 3, p1 re-raises to 5, p0 calls -> 5 each
    s = play(new_hand((J1, K1, Q1)), "rrc")
    assert s.contrib == (5, 5) and s.round == 1
    # round 2: p0 bets 4 (to 9), p1 folds -> p1 loses its 5
    s = play(s, "rf")
    assert s.is_terminal() and s.returns() == (5, -5)


def test_max_two_raises_per_round():
    s = play(new_hand((J1, K1, Q1)), "rr")
    assert RAISE not in s.legal_actions()
    assert s.legal_actions() == [FOLD, CALL]


def test_no_fold_when_not_facing_bet():
    s = new_hand((J1, K1, Q1))
    assert FOLD not in s.legal_actions()
    with pytest.raises(ValueError):
        s.apply(FOLD)


def test_infoset_hides_opponent_card_and_unrevealed_board():
    a = new_hand((J1, K1, Q1))
    b = new_hand((J2, Q2, K2))
    assert a.infoset_key(0) == b.infoset_key(0) == "J-:"
    assert a.apply("c").apply("c").infoset_key(0) == "JQ:cc/"


def test_zero_sum_everywhere():
    def walk(s):
        if s.is_terminal():
            r = s.returns()
            assert r[0] + r[1] == 0
            return
        for a in s.legal_actions():
            walk(s.apply(a))
    for d in all_deals()[:20]:
        walk(new_hand(d))


def test_showdown_winner():
    assert showdown_winner((K1, Q1), J1) == 0
    assert showdown_winner((J1, K1), J2) == 0
    assert showdown_winner((Q1, Q2), J1) is None


def test_uniform_exploitability_matches_literature():
    # OpenSpiel reports NashConv 4.7472 for uniform random in Leduc -> exploitability 2.3736
    assert cfr.exploitability({}) == pytest.approx(2.3736, abs=1e-3)


def test_cfr_converges_toward_nash():
    solver = cfr.CFRPlusSolver()
    solver.iterate(60)
    strat = solver.average_strategy()
    assert cfr.exploitability(strat) < 0.05
    # the known game value of Leduc for the first player is about -0.0856
    assert cfr.expected_value(strat, strat) == pytest.approx(-0.0856, abs=0.01)


def test_best_response_beats_always_call():
    always_call = {}
    for d in all_deals():
        def walk(s):
            if s.is_terminal():
                return
            p = s.current_player()
            always_call[s.infoset_key(p)] = {a: (1.0 if a == CALL else 0.0) for a in s.legal_actions()}
            for a in s.legal_actions():
                walk(s.apply(a))
        walk(new_hand(d))
    assert cfr.exploitability(always_call) > 1.0
