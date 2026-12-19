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


def move_delay(rows, t, now, threshold):
    """Seconds from t to the first stored quote, up to now, whose mid differs from the mid at t by threshold or more.

    Returns (delay, None) on a hit, (None, reason) otherwise. Only quotes at or before now are read."""
    mids = [
        (r["ts"], (r["bid"] + r["ask"]) / 2)
        for r in rows
        if r.get("bid") is not None and r.get("ask") is not None and r["ts"] <= now
    ]
    base = next((m for ts, m in reversed(mids) if ts <= t), None)
    if base is None:
        return None, "no price at the mark"
    hit = next((ts for ts, m in mids if ts > t and abs(m - base) >= threshold), None)
    return (None, "waiting for a price move") if hit is None else (round(hit - t, 1), None)


def median(values):
    v = sorted(values)
    n = len(v)
    return None if not v else v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _valid(r):
    num = (int, float)
    return (
        isinstance(r, dict)
        and r.get("action") in ("buy", "sell", "settle")
        and r.get("side") in SIDES
        and type(r.get("qty")) is int
        and r["qty"] > 0
        and all(isinstance(r.get(k), num) and math.isfinite(r[k]) for k in ("price", "fee", "ts"))
    )


class Ledger:
    def __init__(self, root, session):
        self.path = Path(root) / (re.sub(r"[^A-Za-z0-9_.-]", "_", session) + ".jsonl")
        self.session = session
        self.lock = Lock()
        self.trades = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # shortcut: a line torn by a crash is skipped, not repaired
                if _valid(row):
                    self.trades.append(row)

    def fork(self):
        """A fresh ledger beside this one for a rewound timeline. This file is left as it is."""
        base = re.sub(r"-r\d+$", "", self.session)
        n = 2
        while Ledger(self.path.parent, f"{base}-r{n}").path.exists():
            n += 1
        return Ledger(self.path.parent, f"{base}-r{n}")

    def settle(self, winner, clock, now, reason, payouts=None):
        """Close every open position at 100c (the winning side) or 0c. With no winner, pay each side the
        dollars Kalshi settled at (payouts, e.g. 0.50 for a tie), defaulting to 50c. No fee."""
        rows = []
        with self.lock:
            for side, h in self.positions().items():
                price = (payouts or {}).get(side, 0.5) if winner is None else 1.0 if side == winner else 0.0
                rows.append(
                    self._append(
                        {
                            "ts": now,
                            "clock": clock,
                            "action": "settle",
                            "side": side,
                            "qty": h["qty"],
                            "price": price,
                            "fee": 0.0,
                            "reason": {"list": None, "price": price, "text": reason},
                        }
                    )
                )
        return rows

    def _append(self, row):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as f:
            if f.seek(0, os.SEEK_END) and (f.seek(-1, os.SEEK_END), f.read(1))[1] != b"\n":
                f.write(b"\n")  # a torn last line must not swallow this row
            f.write((json.dumps(row, allow_nan=False) + "\n").encode())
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
            if any(t["action"] == "settle" for t in self.trades):
                raise ValueError("Session is settled")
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
            "settled": any(t["action"] == "settle" for t in self.trades),
            "trades": self.trades[::-1][:50],
        }
