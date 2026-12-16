"""Research-only binary replay. A forecast and its hypothetical fill have different clocks."""

from bisect import bisect_right
from collections import defaultdict
from decimal import ROUND_CEILING, Decimal
from math import isfinite

import numpy as np

from .inplay import metrics

DELAYS = (0, 5, 10, 15, 20, 30, 45, 60, 90)


def fee(price):
    price = Decimal(str(price))
    if not 0 < price < 1:
        raise ValueError("invalid contract price")
    return float((price * (1 - price) * Decimal("0.07")).quantize(Decimal("0.01"), rounding=ROUND_CEILING))


class Book:
    """Last observable quote, including invalidations. Conflicting timestamps fail closed."""

    def __init__(self, rows):
        self.quotes = {}
        for quote in rows:
            ts = quote["ts"]
            if not isfinite(ts):
                continue
            if ts in self.quotes and self.quotes[ts] != quote:
                self.quotes[ts] = None
            else:
                self.quotes[ts] = quote
        self.times = sorted(self.quotes)

    def at(self, now, ttl):
        i = bisect_right(self.times, now)
        if not isfinite(now) or not i or now - self.times[i - 1] > ttl:
            return None
        q = self.quotes[self.times[i - 1]]
        if not q or q.get("status") != "active":
            return None
        size, bid, ask = (q.get(k) for k in ("size", "bid", "ask"))
        if any(v is None or not isfinite(v) for v in (size, bid, ask)):
            return None
        if size >= 1 and 0 < bid <= ask < 1:
            return q
        return None


def summary(trades, eligible_days=()):
    pnl = np.array([r["pnl"] for r in trades], dtype=float)
    equity = np.r_[0, pnl.cumsum()]
    stake = sum(r["cost"] for r in trades)
    days = defaultdict(float, dict.fromkeys(sorted(set(eligible_days)), 0.0))
    for row in trades:
        days[row["day"]] += row["pnl"]
    interval = roi_ci = None
    if len(days) > 1:
        costs = dict.fromkeys(days, 0.0)
        for row in trades:
            costs[row["day"]] += row["cost"]
        draws = np.random.default_rng(42).integers(len(days), size=(3000, len(days)))
        nets = np.array(list(days.values()))[draws].sum(axis=1)
        stakes = np.array(list(costs.values()))[draws].sum(axis=1)
        interval = np.quantile(nets, [0.025, 0.975]).tolist()
        use = stakes > 0
        if use.any():
            roi_ci = np.quantile(nets[use] / stakes[use], [0.025, 0.975]).tolist()
    losses = -pnl[pnl < 0].sum()
    return {
        "count": len(trades),
        "net": float(pnl.sum()),
        "roi": float(pnl.sum() / stake) if stake else None,
        "profit_factor": float(pnl[pnl > 0].sum() / losses) if losses else None,
        "drawdown": float((np.maximum.accumulate(equity) - equity).max()),
        "day_pnl": dict(days),
        "net_ci": interval,
        "roi_ci": roi_ci,
    }


def run(signals, books, delay, order=0, ttl=5):
    if not all(isfinite(t) for t in (delay, order, ttl)) or not 0 <= order <= delay or ttl < 0:
        raise ValueError("invalid clock settings")
    indices = {k: Book(v) for k, v in books.items()}
    entered = set()
    first = {}
    sample_day = {}
    trades = []
    days = set()
    refused = 0
    valid = (s for s in signals if isfinite(s["ts"]) and isfinite(s["stop"]))
    for s in sorted(valid, key=lambda item: (item["ts"], item["ticker"])):
        fight, ticker = s["fight"], s["ticker"]
        book = indices.get(ticker)
        if not book or not 0 <= s["p"] <= 1 or s["y"] not in (0, 1):
            continue
        arrival = s["ts"] + delay
        decision = arrival - order
        if decision >= s["stop"]:
            continue
        quote = book.at(decision, ttl)
        if quote is None:
            continue
        mid = (quote["bid"] + quote["ask"]) / 2
        # Freeze the scoring sample before applying any entry/settlement rules.
        first.setdefault((fight, ticker), (s["y"], s["p"], mid))
        sample_day.setdefault((fight, ticker), s["day"])
        days.add(s["day"])
        if fight in entered:
            continue
        limit = round(quote["ask"] + 0.01, 6)
        if limit >= 1:
            continue
        debit = round(limit + fee(limit), 6)
        if s["p"] < round(debit + 0.05, 6):
            continue
        fill = book.at(arrival, ttl)
        if arrival >= s["stop"] or not fill or fill.get("rejected") or fill["ask"] > limit:
            refused += 1
            continue
        entered.add(fight)
        trades.append(
            {
                "fight": fight,
                "day": s["day"],
                "ticker": ticker,
                "ts": arrival,
                "cost": debit,
                "pnl": round(s["y"] - debit, 6),
                "p": s["p"],
                "mid": mid,
                "fee": fee(limit),
                "quote_ts": quote["ts"],
            }
        )
    result = summary(trades, days)
    result.update(
        trades=trades, eligible=len({f for f, _ in first}), signals=len(signals), rejections=refused
    )
    if first:
        y, p, m = np.array(list(first.values())).T
        result.update(model=metrics(y, p), market=metrics(y, m), informed=metrics(y, (p + m) / 2))
        result["relative"] = paired_error(y, p, m, list(sample_day.values()))
    return result


def paired_error(y, p, market, days):
    """Paired model minus market errors. Keep every event day intact."""
    _, idx = np.unique(days, return_inverse=True)
    counts = np.bincount(idx)

    def log(q):
        q = np.clip(q, 1e-12, 1 - 1e-12)
        return -np.where(y, np.log(q), np.log1p(-q))

    out = {"days": len(counts)}
    for name, diff in [
        ("brier", (p - y) ** 2 - (market - y) ** 2),
        ("loss", log(p) - log(market)),
        ("model_brier", (p - y) ** 2),
        ("market_brier", (market - y) ** 2),
        ("model_loss", log(p)),
        ("market_loss", log(market)),
    ]:
        totals = np.bincount(idx, weights=diff)
        out[name] = float(diff.mean())
        if len(counts) > 1:
            draws = np.random.default_rng(42).integers(len(counts), size=(3000, len(counts)))
            boot = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
            out[name + "_ci"] = np.quantile(boot, [0.025, 0.975]).tolist()
    return out
