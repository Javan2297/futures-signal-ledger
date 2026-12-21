"""Adaptive Futures Trading Engine v6: paper replay with duplicate protection.

Run: python adaptive_futures_v6_paper.py quantdata.csv
Prints a complete JSON snapshot of simulated entry signals to stdout. It does
not simulate fills or P&L, use credentials, or connect to a feed or broker.

One market event is one normalized symbol, contract, and UTC timestamp, with
at most one paper entry regardless of direction. For duplicate keys, the first
eligible CSV row wins. Distinct events sharing that full timestamp are not
representable here; use a feed with a stable event ID before replaying such data.
Equivalent UTC offsets are normalized. Fractions finer than microseconds are
rejected rather than silently rounded into the same event.
Signal scores, features, weights, neutral treatment, quantity and brackets
are kept from v6. This paper tool does not activate the archived v6 reference.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict, deque
from datetime import datetime, timezone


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


REQUIRED_COLUMNS = {"timestamp", "symbol", "contract", "price"}


def paper_entries(rows):
    """Replay rows once in UTC order; return simulated entries, not fills."""
    ordered = []
    for line, row in enumerate(rows, start=2):
        raw_timestamp = row.get("timestamp")
        if isinstance(raw_timestamp, str) and re.search(r"[.,]\d{7}", raw_timestamp):
            raise ValueError(f"CSV row {line}: timestamp precision exceeds microseconds")
        try:
            instant = utc(raw_timestamp)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"CSV row {line}: timestamp must include a valid timezone") from exc
        ordered.append((instant, row))
    ordered.sort(key=lambda item: item[0])  # Python's stable sort preserves CSV tie order.

    seen = set()
    signals = SignalEngine()
    entries = []
    for instant, original in ordered:
        symbol = (original.get("symbol") or "").strip().upper()
        contract = (original.get("contract") or "").strip().upper()
        if symbol not in CONFIG["markets"] or not contract:
            continue
        price = num(original.get("price"))
        if price is None or price <= 0:
            continue

        timestamp = instant.isoformat()
        event_key = (symbol, contract, timestamp)
        if event_key in seen:
            continue
        # Dedupe observations before they touch the signal engine's history.
        # The first eligible row wins, even if it emits no signal.
        seen.add(event_key)
        canonical_row = dict(original, symbol=symbol, contract=contract, timestamp=timestamp)
        signal = signals.analyze(canonical_row)
        if signal is None:
            continue

        sign = 1 if signal["direction"] == "BUY" else -1
        entries.append({
            "event": "PAPER_ENTRY",
            "event_id": identifier(*event_key),
            **signal,
            "quantity": CONFIG["quantity"],
            "stop": signal["price"] - sign * CONFIG["stop_points"],
            "target": signal["price"] + sign * CONFIG["target_points"],
        })
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_path", nargs="?", default="quantdata.csv", help="local observations CSV (default: quantdata.csv)")
    args = parser.parse_args()
    try:
        with open(args.csv_path, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = REQUIRED_COLUMNS.difference(reader.fieldnames or ())
            if missing:
                raise ValueError("missing CSV columns: " + ", ".join(sorted(missing)))
            entries = paper_entries(reader)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    # A replay is a full snapshot, not an append-only order stream. Each run
    # starts fresh and prints the same snapshot for the same ordered input.
    print(json.dumps({"mode": "PAPER_REPLAY", "entries": entries}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
