from dataclasses import dataclass, asdict
from statistics import mean, pstdev
from collections import deque
from math import inf, isfinite
import json


PROFIT_TARGET = 1500.0

CONTRACTS = {
    "MES": {"tick": 0.25, "tick_value": 1.25},
    "MNQ": {"tick": 0.25, "tick_value": 0.50},
    "MYM": {"tick": 1.00, "tick_value": 0.50},
}


@dataclass
class Config:
    profit_target: float = 1500.0
    execution_threshold: float = 3.0
    book_threshold: float = 0.80
    depletion_threshold: float = 1.0
    baseline_window: int = 30
    stop_ticks: int = 40
    target_ticks: int = 80
    quantity: int = 1


@dataclass
class MarketData:
    timestamp: str
    symbol: str
    price: float
    aggressive_buys: float
    aggressive_sells: float
    bid_depth: float
    ask_depth: float


@dataclass
class Trade:
    symbol: str
    direction: str
    entry_time: str
    entry_price: float
    stop_loss: float
    take_profit: float
    quantity: int
    metrics: dict
    exit_time: str = ""
    exit_price: float = 0.0
    pnl: float = 0.0
    outcome: str = "OPEN"


class FuturesStrategy:

    def __init__(self, config=None):
        self.config = config or Config()
        self.realized_pnl = 0.0
        self.positions = {}
        self.ledger = []
        self.last_timestamp = {}

        self.history = {
            symbol: {
                "bid": deque(
                    maxlen=self.config.baseline_window
                ),
                "ask": deque(
                    maxlen=self.config.baseline_window
                )
            }
            for symbol in CONTRACTS
        }

    @staticmethod
    def ratio(a, b):
        if b == 0:
            return inf if a > 0 else 0.0
        return a / b

    @staticmethod
    def book_share(a, b):
        return a / (a + b) if a + b > 0 else 0.0

    @staticmethod
    def depletion(current, history):
        if len(history) < 2:
            return None

        sigma = pstdev(history)

        if sigma == 0:
            return None

        return (mean(history) - current) / sigma

    def calculate_metrics(self, data):

        h = self.history[data.symbol]

        return {
            "BUY": {
                "execution": self.ratio(
                    data.aggressive_buys,
                    data.aggressive_sells
                ),
                "book": self.book_share(
                    data.bid_depth,
                    data.ask_depth
                ),
                "depletion": self.depletion(
                    data.ask_depth, h["ask"]
                )
            },
            "SELL": {
                "execution": self.ratio(
                    data.aggressive_sells,
                    data.aggressive_buys
                ),
                "book": self.book_share(
                    data.ask_depth,
                    data.bid_depth
                ),
                "depletion": self.depletion(
                    data.bid_depth, h["bid"]
                )
            }
        }

    def qualifies(self, metrics):

        c = self.config

        return (
            metrics["execution"]
            >= c.execution_threshold
            and metrics["book"]
            >= c.book_threshold
            and metrics["depletion"] is not None
            and metrics["depletion"]
            >= c.depletion_threshold
        )

    def open_trade(self, data, direction, metrics):

        c = self.config
        tick = CONTRACTS[data.symbol]["tick"]
        sign = 1 if direction == "BUY" else -1

        trade = Trade(
            symbol=data.symbol,
            direction=direction,
            entry_time=data.timestamp,
            entry_price=data.price,
            stop_loss=(
                data.price - sign * c.stop_ticks * tick
            ),
            take_profit=(
                data.price + sign * c.target_ticks * tick
            ),
            quantity=c.quantity,
            metrics={
                k: v if v is None or isfinite(v)
                else "Infinity"
                for k, v in metrics.items()
            }
        )

        self.positions[data.symbol] = trade
        self.ledger.append(trade)

        return trade

    def close_trade(self, trade, data, outcome):

        contract = CONTRACTS[trade.symbol]
        sign = 1 if trade.direction == "BUY" else -1

        ticks = (
            (data.price - trade.entry_price)
            / contract["tick"]
        ) * sign

        trade.exit_price = data.price
        trade.exit_time = data.timestamp
        trade.pnl = round(
            ticks
            * contract["tick_value"]
            * trade.quantity,
            2
        )
        trade.outcome = outcome

        self.realized_pnl += trade.pnl
        del self.positions[trade.symbol]

        return trade

    def check_exit(self, data):

        trade = self.positions.get(data.symbol)

        if trade is None:
            return None

        if trade.direction == "BUY":
            stop = data.price <= trade.stop_loss
            target = data.price >= trade.take_profit
        else:
            stop = data.price >= trade.stop_loss
            target = data.price <= trade.take_profit

        if stop:
            return self.close_trade(
                trade, data, "STOP_LOSS"
            )

        if target:
            return self.close_trade(
                trade, data, "TAKE_PROFIT"
            )

        return None

    def step(self, data):

        if data.symbol not in CONTRACTS:
            raise ValueError("Unsupported contract")

        values = [
            data.price,
            data.aggressive_buys,
            data.aggressive_sells,
            data.bid_depth,
            data.ask_depth
        ]

        if any(not isfinite(v) or v < 0 for v in values):
            raise ValueError("Invalid market data")

        if data.price <= 0:
            raise ValueError("Invalid price")

        previous = self.last_timestamp.get(data.symbol)

        if previous and data.timestamp <= previous:
            raise ValueError("Out-of-order or duplicate data")

        self.last_timestamp[data.symbol] = data.timestamp

        history = self.history[data.symbol]

        # Calculate using only preceding observations.
        metrics = self.calculate_metrics(data)

        ready = (
            len(history["bid"])
            >= self.config.baseline_window
        )

        history["bid"].append(data.bid_depth)
        history["ask"].append(data.ask_depth)

        # Existing positions remain managed.
        closed = self.check_exit(data)

        if closed:
            return asdict(closed)

        # Stop opening new positions at the profit target.
        if self.realized_pnl >= self.config.profit_target:
            return None

        if not ready or data.symbol in self.positions:
            return None

        for direction in ("BUY", "SELL"):

            if self.qualifies(metrics[direction]):

                trade = self.open_trade(
                    data,
                    direction,
                    metrics[direction]
                )

                return asdict(trade)

        return None

    def report(self):

        closed = [
            t for t in self.ledger
            if t.outcome != "OPEN"
        ]

        wins = [t for t in closed if t.pnl > 0]
        losses = [t for t in closed if t.pnl < 0]

        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))

        equity = 0.0
        peak = 0.0
        drawdown = 0.0

        for t in sorted(closed, key=lambda x: x.exit_time):
            equity += t.pnl
            peak = max(peak, equity)
            drawdown = max(drawdown, peak - equity)

        return {
            "profit_target": self.config.profit_target,
            "realized_pnl": self.realized_pnl,
            "target_achieved": (
                self.realized_pnl
                >= self.config.profit_target
            ),
            "remaining_profit": max(
                0,
                self.config.profit_target
                - self.realized_pnl
            ),
            "closed_trades": len(closed),
            "open_trades": len(self.positions),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": (
                len(wins) / len(closed)
                if closed else 0.0
            ),
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": (
                gross_profit / gross_loss
                if gross_loss else None
            ),
            "max_realized_drawdown": drawdown,
            "ledger": [
                asdict(t) for t in self.ledger
            ]
        }


def run_backtest(dataset, config=None):

    strategy = FuturesStrategy(config)

    for observation in dataset:
        strategy.step(MarketData(**observation))

    return strategy.report()


if __name__ == "__main__":

    with open("market_data.json") as file:
        dataset = json.load(file)

    result = run_backtest(dataset)

    with open("trade_results.json", "w") as file:
        json.dump(result, file, indent=2, allow_nan=False)

    print(json.dumps(result, indent=2, allow_nan=False))