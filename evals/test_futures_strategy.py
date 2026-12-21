"""Deterministic DeepEval checks with hand-calculated synthetic observations."""

import json
from math import inf

import pytest
from deepeval import assert_test
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from futures_signal_ledger import Config, FuturesStrategy, MarketData, run_backtest


class ExactRule(BaseMetric):
    """Require exact agreement with a hand-calculated answer, without a model."""

    def __init__(self):
        self.threshold = 1.0
        self.async_mode = False
        self.strict_mode = True
        self.include_reason = True
        self.verbose_mode = False

    @property
    def __name__(self):
        return "Exact Strategy Rule"

    def measure(self, test_case, *args, **kwargs):
        actual, expected = test_case.actual_output, test_case.expected_output
        self.score = float(actual == expected)
        self.reason = "Matched the expected result." if self.score else (
            f"Expected {expected}, got {actual}"
        )
        self.success = self.score == self.threshold
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case, *args, **kwargs)


def grade(rule, actual, expected):
    # Strict JSON rejects unexpected NaN/infinity. Only explicitly expected
    # infinity (the zero-denominator ratio) is turned into a label by its test.
    def encode(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    assert_test(
        LLMTestCase(input=rule, actual_output=encode(actual), expected_output=encode(expected)),
        [ExactRule()],
    )


def obs(second, symbol="MES", price=1000.0, buys=1.0, sells=1.0, bid=60.0, ask=30.0):
    stamp = f"2026-01-05T14:{second // 60:02d}:{second % 60:02d}Z"
    return MarketData(stamp, symbol, price, buys, sells, bid, ask)


def buy_signal(second, symbol="MES", price=1000.0):
    return obs(second, symbol, price, buys=3.0, sells=1.0, bid=80.0, ask=20.0)


def seed(strategy, symbol="MES", second=0):
    events = [
        strategy.step(obs(second, symbol)),
        strategy.step(obs(second + 1, symbol, bid=80.0, ask=50.0)),
    ]
    return events


def test_execution_ratio():
    s = FuturesStrategy()
    zero_denominator = s.ratio(7, 0)
    grade("execution ratio, positive/zero and zero/zero", [
        s.ratio(9, 3), s.ratio(0, 3), "+Infinity" if zero_denominator == inf else zero_denominator,
        s.ratio(0, 0),
    ], [3.0, 0.0, "+Infinity", 0.0])


def test_book_share():
    s = FuturesStrategy()
    grade("book share uses total depth and handles an empty book",
          [s.book_share(80, 20), s.book_share(20, 80), s.book_share(0, 0)],
          [0.8, 0.2, 0.0])


def test_depletion():
    # For [30, 50], the mean is 40 and population standard deviation is 10.
    s = FuturesStrategy()
    grade("depletion z-score and insufficient/constant baselines", [
        s.depletion(20, [30, 50]), s.depletion(50, [30, 50]),
        s.depletion(20, []), s.depletion(20, [30]), s.depletion(20, [30, 30]),
    ], [2.0, -1.0, None, None, None])


def test_directional_metrics_and_warmup():
    s = FuturesStrategy(Config(baseline_window=2))
    warmup = seed(s)
    opened = s.step(buy_signal(2))
    grade("warm-up uses preceding observations; buy and sell metrics use opposite sides", {
        "warmup": warmup,
        "direction": opened["direction"],
        "before_update_buy": opened["metrics"],
    }, {"warmup": [None, None], "direction": "BUY",
        "before_update_buy": {"execution": 3.0, "book": 0.8, "depletion": 2.0}})


def test_sell_directional_metrics():
    # Reverse the book and execution flow in a fresh session. Prior bids [60, 80]
    # have mean 70 and standard deviation 10: a bid of 20 is 5 SD below mean.
    s = FuturesStrategy(Config(baseline_window=2))
    seed(s)
    opened = s.step(obs(2, buys=1.0, sells=3.0, bid=20.0, ask=80.0))
    grade("sell uses ask share and prior bid depth", [opened["direction"], opened["metrics"]],
          ["SELL", {"execution": 3.0, "book": 0.8, "depletion": 5.0}])


def test_qualifies_thresholds_are_inclusive_and_all_required():
    s = FuturesStrategy()
    outcomes = [s.qualifies({"execution": e, "book": b, "depletion": d}) for e, b, d in [
        (3.0, 0.8, 1.0), (2.999, 0.8, 1.0), (3.0, 0.799, 1.0),
        (3.0, 0.8, 0.999), (3.0, 0.8, None),
    ]]
    grade("all three thresholds are inclusive and depletion must exist", outcomes,
          [True, False, False, False, False])


@pytest.mark.parametrize("symbol,direction,stop,target,exit_price,pnl", [
    ("MES", "BUY", 990.0, 1020.0, 1001.0, 10.0),
    ("MES", "SELL", 1010.0, 980.0, 999.0, 10.0),
    ("MNQ", "BUY", 990.0, 1020.0, 1001.0, 4.0),
    ("MNQ", "SELL", 1010.0, 980.0, 999.0, 4.0),
    ("MYM", "BUY", 960.0, 1080.0, 1004.0, 4.0),
    ("MYM", "SELL", 1040.0, 920.0, 996.0, 4.0),
])
def test_tick_barriers_and_two_contract_pnl(symbol, direction, stop, target, exit_price, pnl):
    # Each exit is four favorable ticks with quantity two. Dollars per tick:
    # MES $1.25; MNQ $0.50; MYM $0.50. MYM moves in full-point ticks.
    s = FuturesStrategy(Config(quantity=2))
    t = s.open_trade(obs(0, symbol), direction, {"execution": inf})
    on_open = [t.entry_price, t.stop_loss, t.take_profit, t.outcome, t.pnl,
               s.realized_pnl, t.quantity, t.metrics, len(s.positions)]
    s.close_trade(t, obs(1, symbol, exit_price), "FIXTURE_EXIT")
    grade(f"{symbol} {direction} computes fixed tick barriers and two-contract P&L", [
        on_open, [t.exit_price, t.exit_time, t.pnl, s.realized_pnl, len(s.positions), len(s.ledger)],
    ], [[1000.0, stop, target, "OPEN", 0.0, 0.0, 2, {"execution": "Infinity"}, 1],
        [exit_price, "2026-01-05T14:00:01Z", pnl, pnl, 0, 1]])


@pytest.mark.parametrize("direction,near,exit_price,outcome,pnl", [
    ("BUY", 990.25, 990.0, "STOP_LOSS", -50.0),
    ("BUY", 1019.75, 1020.0, "TAKE_PROFIT", 100.0),
    ("SELL", 1009.75, 1010.0, "STOP_LOSS", -50.0),
    ("SELL", 980.25, 980.0, "TAKE_PROFIT", 100.0),
])
def test_first_touched_stop_or_target(direction, near, exit_price, outcome, pnl):
    s = FuturesStrategy(Config(baseline_window=2))
    seed(s)
    signal = buy_signal(2) if direction == "BUY" else obs(
        2, buys=1.0, sells=3.0, bid=20.0, ask=80.0)
    first = s.step(signal)
    before_touch = s.step(obs(3, price=near))
    closed = s.step(obs(4, price=exit_price))
    after_close = s.step(obs(5))
    grade(f"{direction} remains open one tick short and closes once at {outcome}", [
        first["direction"], first["outcome"], before_touch, closed["outcome"],
        closed["exit_price"], closed["pnl"], after_close, len(s.positions), len(s.ledger),
    ], [direction, "OPEN", None, outcome, exit_price, pnl, None, 0, 1])


def test_profit_target_stops_new_positions_but_manages_open_positions():
    s = FuturesStrategy(Config(baseline_window=2))
    seed(s, "MYM")
    prior = s.step(buy_signal(2, "MYM"))
    for i in range(15):
        second = 3 + 4 * i
        seed(s, "MES", second)
        s.step(buy_signal(second + 2))
        s.step(obs(second + 3, price=1020.0))
    at_target = s.report()
    seed(s, "MNQ", 63)
    suppressed = s.step(buy_signal(65, "MNQ"))
    mym_close = s.step(obs(66, "MYM", price=1080.0))
    end = s.report()
    grade("15 x $100 hits $1,500; blocks a qualifying new entry, but closes pre-existing MYM", [
        prior["outcome"], at_target["realized_pnl"], at_target["remaining_profit"],
        at_target["target_achieved"], at_target["open_trades"], at_target["closed_trades"],
        suppressed, mym_close["outcome"], mym_close["pnl"], end["realized_pnl"],
        end["open_trades"], end["closed_trades"],
    ], ["OPEN", 1500.0, 0, True, 1, 15, None, "TAKE_PROFIT", 40.0, 1540.0, 0, 16])


def rejection(s, data):
    try:
        s.step(data)
    except ValueError as exc:
        return str(exc)
    return "not rejected"


@pytest.mark.parametrize("changes,message", [
    ({"symbol": "BAD"}, "Unsupported contract"),
    ({"price": 0.0}, "Invalid price"),
    ({"price": -1.0}, "Invalid market data"),
    ({"buys": -1.0}, "Invalid market data"),
    ({"sells": float("inf")}, "Invalid market data"),
    ({"bid": float("nan")}, "Invalid market data"),
    ({"ask": -1.0}, "Invalid market data"),
], ids=["symbol", "zero-price", "negative-price", "negative-buys", "infinite-sells",
        "nan-bid", "negative-ask"])
def test_invalid_numeric_data_does_not_mutate_state(changes, message):
    s = FuturesStrategy()
    result = rejection(s, obs(0, **changes))
    grade("reject invalid observation without changing history or ledger", [
        result, s.last_timestamp, list(s.history["MES"]["bid"]), s.ledger,
    ], [message, {}, [], []])


def test_chronology_rejects_duplicate_and_backward_data_per_symbol():
    s = FuturesStrategy()
    s.step(obs(5))
    duplicate = rejection(s, obs(5, bid=99.0))
    backward = rejection(s, obs(4, bid=99.0))
    other_symbol = s.step(obs(4, "MNQ"))
    grade("same-symbol duplicate/earlier updates are rejected before history is changed", [
        duplicate, backward, s.last_timestamp, list(s.history["MES"]["bid"]), other_symbol,
    ], ["Out-of-order or duplicate data", "Out-of-order or duplicate data",
        {"MES": "2026-01-05T14:00:05Z", "MNQ": "2026-01-05T14:00:04Z"}, [60.0], None])


def test_empty_backtest_reports_no_trades_or_returns():
    grade("an empty replay produces no ledger entries or invented returns", run_backtest([]), {
        "profit_target": 1500.0, "realized_pnl": 0.0, "target_achieved": False,
        "remaining_profit": 1500.0, "closed_trades": 0, "open_trades": 0,
        "wins": 0, "losses": 0, "win_rate": 0.0, "gross_profit": 0,
        "gross_loss": 0, "profit_factor": None, "max_realized_drawdown": 0.0, "ledger": [],
    })
