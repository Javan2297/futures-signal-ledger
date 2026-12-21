# Futures Signal Ledger: paper engine source handoff

Both source versions are reproduced below for review and a future rewrite. This is a reference, not a merged runnable engine. Neither source was modified or connected to a broker or feed for this handoff.

- Start with v6 for the adaptive long and short signal logic. The broker code in that historical source is included verbatim for context only. Do not carry live routing into a paper-only rewrite.
- The earlier strategy is the reference for simulated position tracking, stop-loss and take-profit exits, and P&L reporting. Its threshold-based entry rules are separate from v6 scoring.
- Carry forward the verified [duplicate-entry fix in the standalone v6 paper replay](./adaptive_futures_v6_paper.py). It normalizes timestamps and keeps one eligible observation per symbol, contract, and UTC timestamp before scoring. It produces entries only, not fills or P&L.

## 1. User-supplied Adaptive Futures Trading Engine v6

```python
"""
ADAPTIVE FUTURES TRADING ENGINE v6
==================================

Purpose:
    QuantData -> Signal Analysis -> Broker Execution
    -> Position Management -> Performance Learning

Markets:
    MES, MNQ, MYM

Daily profit objective:
    $1,500

Operating philosophy:
    - Explore directional opportunities continuously.
    - Treat reference thresholds as observations, not gates.
    - Learn from actual trade outcomes.
    - Support real broker order submission.
    - Avoid duplicate submissions.
    - Use confirmed broker data for realized P&L.

Requirements:
    pip install requests

Input:
    quantdata.csv

Required columns:
    timestamp,symbol,contract,price

Optional columns:
    buy_volume,sell_volume,bid_depth,ask_depth,
    cvd,vwap,poc,gex

Environment:
    BROKER_BASE_URL
    BROKER_ACCESS_TOKEN
    BROKER_ACCOUNT
    BROKER_ORDER_PATH
    BROKER_ORDERS_PATH
    BROKER_POSITIONS_PATH
    BROKER_PNL_PATH
    BROKER_BRACKET_TEMPLATE

The endpoint paths and bracket template must match
the broker's documented API.

No broker API schema is fabricated.
"""

import os
import csv
import json
import time
import math
import hashlib
import statistics
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict, deque

import requests


CONFIG = {
    "markets": ["MES", "MNQ", "MYM"],
    "daily_target": 1500.0,
    "quantity": 1,
    "stop_points": 10.0,
    "target_points": 20.0,
    "poll_seconds": 5,
    "lookback": 30,
    "weights": {
        "execution": 1.0,
        "book": 1.0,
        "depletion": 1.0,
        "cvd": 1.0,
        "inventory": 1.0,
        "gex": 0.0,
    },
}


def num(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def clip(value, low=-1.0, high=1.0):
    return max(low, min(high, value))


def utc(value):
    dt = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )
    if dt.tzinfo is None:
        raise ValueError("Timestamp must include timezone.")
    return dt.astimezone(timezone.utc)


def identifier(*parts):
    return hashlib.sha256(
        "|".join(map(str, parts)).encode()
    ).hexdigest()[:24]


class SignalEngine:

    def __init__(self):
        self.history = defaultdict(
            lambda: deque(maxlen=CONFIG["lookback"])
        )
        self.weights = CONFIG["weights"].copy()

    def analyze(self, row):
        symbol = row["symbol"].upper()
        history = list(self.history[symbol])

        price = num(row.get("price"))
        buy = num(row.get("buy_volume"))
        sell = num(row.get("sell_volume"))
        bid = num(row.get("bid_depth"))
        ask = num(row.get("ask_depth"))
        cvd = num(row.get("cvd"))
        vwap = num(row.get("vwap"))
        poc = num(row.get("poc"))
        gex = num(row.get("gex"))

        if price is None or price <= 0:
            return None

        features = {}

        # 1. Aggressive execution
        if buy is not None and sell is not None:
            total = buy + sell
            if total > 0:
                features["execution"] = clip(
                    (buy - sell) / total
                )

        # 2. Order-book imbalance
        if bid is not None and ask is not None:
            total = bid + ask
            if total > 0:
                features["book"] = clip(
                    (bid - ask) / total
                )

        # 3. Liquidity depletion
        bids = [
            num(x.get("bid_depth")) for x in history
        ]
        asks = [
            num(x.get("ask_depth")) for x in history
        ]

        bids = [x for x in bids if x is not None]
        asks = [x for x in asks if x is not None]

        if (
            bid is not None
            and ask is not None
            and len(bids) >= 3
            and len(asks) >= 3
        ):
            bid_sd = statistics.pstdev(bids)
            ask_sd = statistics.pstdev(asks)

            if bid_sd > 0 and ask_sd > 0:
                bid_z = (
                    bid - statistics.mean(bids)
                ) / bid_sd

                ask_z = (
                    ask - statistics.mean(asks)
                ) / ask_sd

                features["depletion"] = clip(
                    (bid_z - ask_z) / 3
                )

        # 4. CVD
        previous_cvd = next(
            (
                num(x.get("cvd"))
                for x in reversed(history)
                if num(x.get("cvd")) is not None
            ),
            None,
        )

        if cvd is not None and previous_cvd is not None:
            change = cvd - previous_cvd
            features["cvd"] = clip(
                change / max(
                    abs(change),
                    abs(previous_cvd),
                    1.0,
                )
            )

        # 5. VWAP / POC
        levels = [
            level for level in (vwap, poc)
            if level is not None and level > 0
        ]

        if levels:
            features["inventory"] = clip(
                statistics.mean(
                    (price - level) / level
                    for level in levels
                ) * 100
            )

        # 6. GEX
        # Stored as a market-regime measurement.
        # Zero directional weight until calibrated.
        if gex is not None:
            features["gex"] = clip(
                gex / (abs(gex) + 1)
            )

        self.history[symbol].append(row.copy())

        if not features:
            return None

        denominator = sum(
            abs(self.weights.get(k, 0))
            for k in features
        )

        if denominator == 0:
            return None

        score = sum(
            self.weights[k] * v
            for k, v in features.items()
        ) / denominator

        direction = "BUY" if score >= 0 else "SELL"

        return {
            "timestamp": row["timestamp"],
            "symbol": symbol,
            "contract": row["contract"],
            "price": price,
            "direction": direction,
            "score": score,
            "features": features,
        }

    def learn(self, features, direction, pnl):
        sign = 1 if direction == "BUY" else -1
        reward = clip(pnl / 1500.0)
        rate = 0.05

        for name, value in features.items():
            if name in self.weights:
                self.weights[name] += (
                    rate * reward * sign * value
                )

        magnitude = sum(
            abs(x) for x in self.weights.values()
        )

        if magnitude:
            self.weights = {
                k: v / magnitude
                for k, v in self.weights.items()
            }


class BrokerAPI:

    def __init__(self):
        self.base = os.environ["BROKER_BASE_URL"].rstrip("/")
        self.token = os.environ["BROKER_ACCESS_TOKEN"]
        self.account = os.environ["BROKER_ACCOUNT"]

        self.paths = {
            "submit": os.environ["BROKER_ORDER_PATH"],
            "orders": os.environ["BROKER_ORDERS_PATH"],
            "positions": os.environ["BROKER_POSITIONS_PATH"],
            "pnl": os.environ["BROKER_PNL_PATH"],
        }

        self.template = json.loads(
            Path(
                os.environ["BROKER_BRACKET_TEMPLATE"]
            ).read_text()
        )

        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        })

    def request(self, method, endpoint, **kwargs):
        response = self.session.request(
            method,
            self.base + endpoint,
            timeout=15,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()

    def positions(self):
        return self.request(
            "GET",
            self.paths["positions"],
            params={"account": self.account},
        )

    def orders(self):
        return self.request(
            "GET",
            self.paths["orders"],
            params={"account": self.account},
        )

    def realized_pnl(self):
        return self.request(
            "GET",
            self.paths["pnl"],
            params={"account": self.account},
        )

    def submit_bracket(self, signal):
        sign = 1 if signal["direction"] == "BUY" else -1

        stop = (
            signal["price"]
            - sign * CONFIG["stop_points"]
        )
        target = (
            signal["price"]
            + sign * CONFIG["target_points"]
        )

        order_id = identifier(
            self.account,
            signal["contract"],
            signal["timestamp"],
            signal["direction"],
        )

        values = {
            "account": self.account,
            "contract": signal["contract"],
            "action": signal["direction"],
            "quantity": CONFIG["quantity"],
            "stop_price": stop,
            "target_price": target,
            "client_id": order_id,
        }

        def replace(obj):
            if isinstance(obj, dict):
                return {
                    k: replace(v)
                    for k, v in obj.items()
                }

            if isinstance(obj, list):
                return [replace(v) for v in obj]

            if isinstance(obj, str):
                if obj.startswith("${") and obj.endswith("}"):
                    key = obj[2:-1]
                    if key not in values:
                        raise ValueError(
                            f"Unknown template field: {key}"
                        )
                    return values[key]

            return obj

        payload = replace(self.template)

        response = self.request(
            "POST",
            self.paths["submit"],
            json=payload,
        )

        return {
            "client_id": order_id,
            "response": response,
            "signal": signal,
            "stop": stop,
            "target": target,
            "status": "SUBMITTED_UNCONFIRMED",
        }


class ExecutionEngine:

    def __init__(self):
        self.signals = SignalEngine()
        self.broker = BrokerAPI()

        self.ledger_path = Path("execution_ledger.jsonl")
        self.processed_path = Path("processed_signals.json")

        self.processed = set()

        if self.processed_path.exists():
            self.processed = set(
                json.loads(self.processed_path.read_text())
            )

    def log(self, event):
        with self.ledger_path.open("a") as f:
            f.write(
                json.dumps(event, default=str) + "\n"
            )

    def persist_processed(self):
        self.processed_path.write_text(
            json.dumps(sorted(self.processed))
        )

    def execute(self, row):
        symbol = row.get("symbol", "").upper()

        if symbol not in CONFIG["markets"]:
            return

        if not row.get("contract"):
            return

        signal = self.signals.analyze(row)

        if signal is None:
            return

        signal_id = identifier(
            signal["contract"],
            signal["timestamp"],
            signal["direction"],
        )

        if signal_id in self.processed:
            return

        # Register intent before submission so a restarted
        # process does not blindly resubmit the same order.
        self.processed.add(signal_id)
        self.persist_processed()

        self.log({
            "event": "ORDER_INTENT",
            "signal_id": signal_id,
            "signal": signal,
        })

        try:
            result = self.broker.submit_bracket(signal)

            self.log({
                "event": "ORDER_SUBMISSION",
                "signal_id": signal_id,
                "result": result,
            })

            print(
                "BROKER ORDER SUBMITTED:",
                signal["contract"],
                signal["direction"],
                result["client_id"],
            )

        except Exception as error:
            # A timeout may mean the broker accepted the
            # request but its response was lost.
            # Preserve intent for broker reconciliation.
            self.log({
                "event": "ORDER_STATUS_UNKNOWN",
                "signal_id": signal_id,
                "error": str(error),
            })
            print("RECONCILIATION REQUIRED:", error)

    def reconcile(self):
        snapshot = {
            "event": "BROKER_RECONCILIATION",
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "positions": self.broker.positions(),
            "orders": self.broker.orders(),
            "pnl": self.broker.realized_pnl(),
        }

        self.log(snapshot)
        return snapshot

    def run(self, filename="quantdata.csv"):
        print("LIVE EXECUTION ENGINE STARTED")

        while True:
            try:
                with open(filename, newline="") as f:
                    observations = list(
                        csv.DictReader(f)
                    )

                observations.sort(
                    key=lambda row: utc(row["timestamp"])
                )

                for row in observations:
                    self.execute(row)

                # Retrieve actual broker account state.
                self.reconcile()

            except FileNotFoundError:
                print("Waiting for QuantData observations.")

            except Exception as error:
                self.log({
                    "event": "ENGINE_ERROR",
                    "error": str(error),
                })
                print("ENGINE ERROR:", error)

            time.sleep(CONFIG["poll_seconds"])


if __name__ == "__main__":
    ExecutionEngine().run()
```

## 2. Earlier Futures Signal Ledger strategy with stop and target exits

```python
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
```
