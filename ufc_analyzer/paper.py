"""Paper-only trading ledger: append-only JSON lines, fsynced. No network, no credentials, no order paths."""

import json
import math
import os
import re
from contextlib import contextmanager
from decimal import ROUND_CEILING, Decimal
from fcntl import LOCK_EX, LOCK_SH, flock
from pathlib import Path

SIDES = ("a", "b")


def fee(qty, price):
    """Kalshi taker fee for one fill: 7% of price x (1 - price) per contract, total rounded up to the cent."""
    p = Decimal(str(price))
    if not 0 < p < 1 or qty < 1:
        raise ValueError("invalid contract price or size")
    return float((Decimal("0.07") * qty * p * (1 - p)).quantize(Decimal("0.01"), rounding=ROUND_CEILING))


def reason_text(model_p, price, edge, source):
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
    hit = next((ts for ts, m in mids if ts > t and round(abs(m - base), 6) >= threshold), None)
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
        and ("ticker" not in r or isinstance(r["ticker"], str) and bool(r["ticker"]))
        and all(isinstance(r.get(k), num) and math.isfinite(r[k]) for k in ("price", "fee", "ts"))
    )


class Ledger:
    def __init__(self, root, session, *, matchup=None):
        self.path = Path(root) / (re.sub(r"[^A-Za-z0-9_.-]", "_", session) + ".jsonl")
        self.session = session
        self.matchup = list(matchup) if matchup is not None else None
        self.trades = []
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            return
        with stream:
            flock(stream, LOCK_SH)
            self._reload(stream)

    def _reload(self, stream):
        stream.seek(0)
        rows, quantities = [], {}
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # shortcut: a line torn by a crash is skipped, not repaired
            if not _valid(row):
                continue
            key = row["side"], row.get("ticker")
            qty = quantities.get(key, 0)
            if row["action"] == "buy":
                quantities[key] = qty + row["qty"]
            elif row["qty"] <= qty:
                quantities[key] = qty - row["qty"]
            else:
                continue
            rows.append(row)
        if self.matchup is not None and any(r.get("matchup") != self.matchup for r in rows if "matchup" in r):
            raise ValueError("Session has a different fight or side mapping")
        self.trades = rows

    @contextmanager
    def _mutation(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as stream:
            flock(stream, LOCK_EX)
            self._reload(stream)
            yield

    def fork(self):
        """Reserve a fresh ledger beside this one for a rewound timeline."""
        base = re.sub(r"-r\d+$", "", self.session)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        n = 2
        while True:
            ledger = Ledger(self.path.parent, f"{base}-r{n}")
            try:
                ledger.path.touch(exist_ok=False)
            except FileExistsError:
                n += 1
            else:
                ledger.matchup = self.matchup
                return ledger

    def settle(self, clock, now, *, payouts):
        """Close positions with a known payout for the contract bought."""
        rows = []
        with self._mutation():
            held, _ = self._holdings()
            for (side, ticker), (qty, _) in held.items():
                price = payouts.get(ticker)
                if not qty or ticker is None or price is None or not 0 <= price <= 1:
                    continue
                why = f"Official result: Kalshi paid {round(price * 100)}¢ for {ticker}"
                rows.append(
                    self._append(
                        {
                            "ts": now,
                            "clock": clock,
                            "action": "settle",
                            "side": side,
                            "ticker": ticker,
                            "qty": qty,
                            "price": price,
                            "fee": 0.0,
                            "reason": {"list": None, "price": price, "text": why},
                        }
                    )
                )
        return rows

    def _append(self, row):
        if self.matchup is not None:
            row["matchup"] = self.matchup
        with self.path.open("a+b") as f:
            if f.seek(0, os.SEEK_END) and (f.seek(-1, os.SEEK_END), f.read(1))[1] != b"\n":
                f.write(b"\n")  # a torn last line must not swallow this row
            f.write((json.dumps(row, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
        self.trades.append(row)
        return row

    def positions(self):
        held, _ = self._holdings()
        sides = {}
        for (side, _), (qty, cost) in held.items():
            if qty:
                h = sides.setdefault(side, {"qty": 0, "cost": 0.0})
                h["qty"] += qty
                h["cost"] += cost
        return {side: {"qty": h["qty"], "avg": h["cost"] / h["qty"]} for side, h in sides.items()}

    def trade(self, action, side, qty, price, reason, clock, now, *, ticker, sell_all=False):
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("No contract ticker")
        if action not in ("buy", "sell") or side not in SIDES:
            raise ValueError("Unknown trade")
        if type(qty) is not int or qty < 1 or (qty > 1000 and not (action == "sell" and sell_all)):
            raise ValueError("Quantity must be 1 to 1000")
        if not isinstance(price, float) or not math.isfinite(price) or not 0 < price < 1:
            raise ValueError("No usable price")
        with self._mutation():
            if self.matchup is not None and any("matchup" not in t for t in self.trades):
                raise ValueError("Legacy session has no verified side mapping")
            if any(t["action"] == "settle" for t in self.trades):
                raise ValueError("Session is settled")
            if action == "sell":
                held, _ = self._holdings()
                available = held.get((side, ticker), (0, 0.0))[0]
                if sell_all and qty != available:
                    raise ValueError("Sell all must match the current position")
                if qty > available:
                    raise ValueError("Not enough contracts to sell")
            return self._append(
                {
                    "ts": now,
                    "clock": clock,
                    "action": action,
                    "side": side,
                    "ticker": ticker,
                    "qty": qty,
                    "price": price,
                    "fee": fee(qty, price),
                    "reason": reason,
                }
            )

    def _holdings(self):
        held, realized = {}, 0.0
        for t in self.trades:
            h = held.setdefault((t["side"], t.get("ticker")), [0, 0.0])
            if t["action"] == "buy":
                h[0] += t["qty"]
                h[1] += t["qty"] * t["price"]
            else:
                basis = h[1] / h[0] * t["qty"]
                realized += t["qty"] * t["price"] - basis
                h[0] -= t["qty"]
                h[1] -= basis
        return held, realized

    def summary(self, bids, *, tickers=None):
        """Positions marked at the bid. P&L = closed trades + open mark - every fee paid."""
        held, realized = self._holdings()
        fees = sum(t["fee"] for t in self.trades)
        rows = []
        for (side, ticker), (qty, cost) in held.items():
            if qty:
                bid = bids.get(side) if tickers is None or ticker == tickers.get(side) else None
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
            "settled": not rows and any(t["action"] == "settle" for t in self.trades),
            "trades": self.trades[::-1][:50],
        }
