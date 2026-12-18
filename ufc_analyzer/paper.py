"""Paper-only trading ledger: append-only JSON lines, fsynced. No network, no credentials, no order paths."""

import json
import math
import os
import re
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from threading import Lock

SIDES = ("a", "b")


def fee(qty, price):
    """Kalshi taker fee for one fill: 7% of price x (1 - price) per contract, total rounded up to the cent."""
    p = Decimal(str(price))
    if not 0 < p < 1 or qty < 1:
        raise ValueError("invalid contract price or size")
    return float((Decimal("0.07") * qty * p * (1 - p)).quantize(Decimal("0.01"), rounding=ROUND_CEILING))


def reason_text(side_name, model_p, price, edge, source):
    where = {"likely": "most-likely list", "value": "best-value list"}.get(source, "manual")
    return f"Model {100 * model_p:.1f}% vs ask {round(100 * price)}¢ · net {100 * edge:+.1f} pts after fees · {where}"


class Ledger:
    def __init__(self, root, session):
        self.path = Path(root) / (re.sub(r"[^A-Za-z0-9_.-]", "_", session) + ".jsonl")
        self.session = session
        self.lock = Lock()
        self.trades = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    self.trades.append(json.loads(line))
                except ValueError:
                    pass  # shortcut: a line torn by a crash is skipped, not repaired

    def _append(self, row):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.trades.append(row)
        return row

    def positions(self):
        held = {}
        for t in self.trades:
            h = held.setdefault(t["side"], {"qty": 0, "cost": 0.0})
            if t["action"] == "buy":
                h["qty"] += t["qty"]
                h["cost"] += t["qty"] * t["price"]
            else:
                h["cost"] -= h["cost"] / h["qty"] * t["qty"]
                h["qty"] -= t["qty"]
        return {s: {"qty": h["qty"], "avg": h["cost"] / h["qty"]} for s, h in held.items() if h["qty"] > 0}

    def trade(self, action, side, qty, price, reason, clock, now):
        if action not in ("buy", "sell") or side not in SIDES:
            raise ValueError("Unknown trade")
        if type(qty) is not int or not 0 < qty <= 1000:
            raise ValueError("Quantity must be 1 to 1000")
        if not isinstance(price, float) or not math.isfinite(price) or not 0 < price < 1:
            raise ValueError("No usable price")
        with self.lock:
            if action == "sell" and qty > self.positions().get(side, {"qty": 0})["qty"]:
                raise ValueError("Not enough contracts to sell")
            return self._append(
                {
                    "ts": now,
                    "clock": clock,
                    "action": action,
                    "side": side,
                    "qty": qty,
                    "price": price,
                    "fee": fee(qty, price),
                    "reason": reason,
                }
            )

    def summary(self, bids):
        """Positions marked at the bid. P&L = closed trades + open mark - every fee paid."""
        held, realized, fees, rows = {}, 0.0, 0.0, []
        for t in self.trades:
            fees += t["fee"]
            h = held.setdefault(t["side"], [0, 0.0])
            if t["action"] == "buy":
                h[0] += t["qty"]
                h[1] += t["qty"] * t["price"]
            else:
                basis = h[1] / h[0] * t["qty"]
                realized += t["qty"] * t["price"] - basis
                h[0] -= t["qty"]
                h[1] -= basis
        for side, (qty, cost) in held.items():
            if qty:
                bid = bids.get(side)
                rows.append(
                    {
                        "side": side,
                        "qty": qty,
                        "avg": cost / qty,
                        "bid": bid,
                        "open": qty * bid - cost if bid is not None else 0.0,
                    }
                )
        unrealized = sum(r["open"] for r in rows)
        return {
            "session": self.session,
            "positions": rows,
            "fees": round(fees, 2),
            "realized": round(realized, 4),
            "open": round(unrealized, 4),
            "pnl": round(realized + unrealized - fees, 4),
            "trades": self.trades[::-1][:50],
        }
