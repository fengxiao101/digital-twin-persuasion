"""The cost ledger: every token type is billed at its own rate."""
import pytest

from twins.llm import Ledger

MILLION = 1_000_000


def usage(write_5m: int = 0, write_1h: int = 0) -> dict:
    """The API's usage shape: a total of cache writes, plus its split by lifetime."""
    return {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": write_5m + write_1h,
            "cache_creation": {"ephemeral_5m_input_tokens": write_5m, "ephemeral_1h_input_tokens": write_1h}}


def cost(u: dict) -> float:
    ledger = Ledger()
    ledger.add("claude-haiku-5-5", u)
    return ledger.cost()


# Dollars are written out, not computed from the module's constants, so a wrong
# constant fails here. Haiku input is $0.10 per million tokens.
@pytest.mark.parametrize("u, dollars", [
    ({"input_tokens": MILLION}, 0.10),
    ({"output_tokens": MILLION}, 0.50),
    ({"cache_read_input_tokens": MILLION}, 0.01),   # a tenth of the input price
    (usage(write_5m=MILLION), 0.125),               # 1.25x: kept for 5 minutes
    (usage(write_1h=MILLION), 0.20),                # 2x: kept for an hour
    (usage(write_5m=MILLION, write_1h=MILLION), 0.325),
])
def test_each_token_type_is_billed_at_its_own_rate(u, dollars):
    """Regression: hour-long cache writes were once billed at the 5-minute rate."""
    assert cost(u) == pytest.approx(dollars)


def test_cache_writes_without_a_lifetime_count_as_five_minute_writes():
    assert cost({"cache_creation_input_tokens": MILLION}) == pytest.approx(0.125)
