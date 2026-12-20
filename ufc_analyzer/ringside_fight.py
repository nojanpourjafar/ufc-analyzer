"""Per-fight replay/live state: clock, model probabilities, quotes, paper trades. No HTTP here."""

import json
import math
import time
from threading import Lock
from types import SimpleNamespace

import numpy as np

from ufc_analyzer import inplay, paper
from ufc_analyzer import inplay_risk as risk
from ufc_analyzer.inplay_replay import Book, fee
from ufc_analyzer.inplay_training import timing
from ufc_analyzer.market import name_key
from ufc_analyzer.model import _sigmoid

MOVE = 0.02  # a mid-to-mid price move this big (dollars) counts as the market reacting
METHODS = {"Submission": "sub", "KO/TKO/DQ": "ko"}


def rank(probs, quotes, now, replay=False):
    rows = []
    for side, q in quotes.items():
        if now >= q.get("close", math.inf) or not Book([q]).at(now, 59 if replay else 5):
            continue
        limit = round(q["ask"] + 0.01, 6)
        if limit >= 1:
            continue
        cost = fee(limit)
        rows.append(
            {
                "side": side,
                "p": probs[side],
                "ask": q["ask"],
                "fee": cost,
                "edge": round(probs[side] - limit - cost, 6),
                "age": round(now - q["ts"], 1),
            }
        )
    return sorted(rows, key=lambda r: -r["p"]), sorted(
        [r for r in rows if r["edge"] >= 0.05], key=lambda r: -r["edge"]
    )


def buy_ask(p):
    """Highest ask in cents that still clears the five-point net margin, or None."""
    for cents in range(98, 0, -1):
        limit = (cents + 1) / 100
        if limit < 1 and p - limit - fee(limit) >= 0.05:
            return cents
    return None


def vision(now):
    """Current vision-stage outputs. Placeholders stay marked untrained until real models replace them."""
    try:
        from ufc_analyzer.vision import stages
        from ufc_analyzer.vision.types import Body, Frame, Tracks

        frame = Frame(now, np.zeros((1, 1, 3), np.uint8))
        lost = Body("lost", None, None, 0.0)
        tracks = Tracks(now, (lost, lost), False)
        seen = stages.Perceiver().update(frame, tracks)
        danger = stages.DangerModel().update(tracks, seen)
        state = stages.StateModel().update(frame, seen, danger)
    except Exception as e:  # noqa: BLE001  missing cv2 or a stage mid-edit must never take the page down
        return {"available": False, "error": str(e)}
    return {
        "available": True,
        "position": seen.position,
        "position_confidence": seen.position_confidence,
        "position_trained": seen.position_trained,
        "actions_trained": seen.actions_trained,
        "top": seen.top,
        "actions": seen.actions,
        "submission_attempt": danger.submission_attempt,
        "finish": danger.finish,
        "horizon": danger.horizon,
        "win": state.win,
        "momentum": state.momentum,
        "trained": state.trained,
        "reasons": state.reasons,
    }


def clock(plays: list[tuple[float, str, int]], now: float):
    phase = "Waiting"
    n = 0
    seconds = 0
    last = None
    actions = np.zeros(len(risk.ACTIONS))
    recent = actions.copy()
    for ts, kind, period in plays:
        if ts > now:
            break
        if phase == "Active":
            seconds = min(n * 300, seconds + ts - last)
        last = ts
        if kind == "fight over":
            phase = "Ended"
            break
        if kind == "round start":
            if period != n + 1:
                return 0, 0, "Clock gap", last, None
            n = period
            phase = "Active"
            seconds = (n - 1) * 300
        elif kind == "round end":
            seconds = n * 300
            phase = "Break"
        elif kind == "round pause":
            phase = "Paused"
        elif kind == "round unpause" and n:
            phase = "Active"
        elif kind in risk.ACTIONS and phase == "Active":
            i = risk.ACTIONS.index(kind)
            actions[i] += 1
            recent[i] += math.exp((ts - now) / risk.DECAY)
    if phase == "Active":
        seconds = min(n * 300, seconds + now - last)
        if seconds >= n * 300:
            phase = "Awaiting round end"
    return n, int(seconds), phase, last, np.r_[actions, recent]


class Fight:
    def __init__(
        self, key: str, day: str, names: list[str], total: int, priors: tuple[np.ndarray, np.ndarray]
    ):
        if not day.startswith("2026-") or total not in (3, 5) or len(set(map(name_key, names))) != 2:
            raise ValueError("Need two distinct fighters in a standard 2026 bout")
        self.key, self.day, self.names, self.total, self.priors = key, day, names, total, priors
        self.weights = json.loads(inplay.WEIGHTS.read_text())
        path = inplay.ROOT / "pbp_weights.json"
        self.clock_weights = json.loads(risk.WEIGHTS.read_text())
        self.pbp = json.loads(path.read_text()) if path.exists() else {}
        if any(day[:4] < w["cutoff"] for w in (self.weights, self.clock_weights, self.pbp) if w):
            raise ValueError("Weight cutoff after bout")
        self.rounds = {}
        self.plays = []
        self.quotes = {}
        self.receipts = {}
        self.latency = {}
        self.errors = {}
        self.start = None
        self.lock = Lock()
        self.stats = None
        self.cutoff = day
        self.cached = None
        self.end = None
        self.ledger = None
        self.results = {}  # side -> "yes"/"no"/"scalar" from the winner markets
        self.tickers = {}  # replay side -> contract ticker
        self.payouts = {}  # contract ticker -> dollars paid per contract
        self.methods = {}  # (side, "ko"/"sub") -> Book

    def method_view(self, now):
        """KO and submission quotes per fighter, or the reason there is none."""
        if self.start is None:
            return {"note": "Live mode reads winner markets only, so no method prices.", "a": {}, "b": {}}
        view = {"note": "", "a": {}, "b": {}}
        for side in "ab":
            for kind in ("ko", "sub"):
                book = self.methods.get((side, kind))
                q = book and book.at(now, 59)
                if q:
                    view[side][kind] = {"bid": q["bid"], "ask": q["ask"]}
                else:
                    why = (
                        "no method market for this fight"
                        if book is None
                        else "no prices stored"
                        if not book.times
                        else "no quote yet"
                    )
                    view[side][kind] = {"reason": why}
        if not self.methods:
            view["note"] = "no method market for this fight"
        elif not any(b.times for b in self.methods.values()):
            view["note"] = "Method markets exist for this fight but no prices were stored for them."
        return view

    def outcome(self):
        """Winner side and method from the stored settlements, or None where they are not stored."""
        won = [side for side, r in self.results.items() if r == "yes"]
        if len(won) != 1:
            return None
        winner = won[0]
        results = {
            kind: getattr(self.methods.get((winner, kind)), "result", None) for kind in METHODS.values()
        }
        hits = [kind for kind, result in results.items() if result == "yes"]
        method = hits[0] if len(hits) == 1 else None
        if all(result == "no" for result in results.values()):
            method = "decision"
        return {"winner": winner, "method": method}

    def settle(self):
        """Once the replay reaches the official result, close open paper positions at what Kalshi paid."""
        if self.ledger is None or self.start is None or not self.payouts:
            return
        s = self.state(self.end)
        left = int(max(0, s["n"] * 300 - s["seconds"]))
        clock = f"R{s['n']} {left // 60}:{left % 60:02d}"
        self.ledger.settle(clock, self.end, payouts=self.payouts)

    def market_tickers(self):
        if self.start is not None:
            return self.tickers
        return {side: q.get("ticker") for side, q in self.quotes.items()}

    def rewind(self):
        """Start a new ledger session when the replay jumps back, so timelines never mix."""
        if self.ledger is not None and self.ledger.trades:
            self.ledger = self.ledger.fork()

    def delays(self, marks, o):
        """Per mark, seconds until the winner price moved by MOVE or more, using only quotes up to offset o."""
        rows = [q for q in self.books["a"].quotes.values() if q] if "a" in self.books else []
        now = self.at(o)
        out = [paper.move_delay(rows, self.start + m, now, MOVE) for m in marks]
        got = [d for d, _ in out if d is not None]
        return {
            "threshold": MOVE,
            "rows": [{"delay": d, "reason": r} for d, r in out],
            "median": paper.median(got),
        }

    def at(self, o):
        """Fight time for a replay offset, or now when live."""
        return min(self.end, self.start + o) if self.start is not None else time.time()

    def state(self, now):
        replay = self.start is not None
        n, seconds, phase, last, actions = clock(self.plays, now)
        ages = {k: round(now - v, 1) for k, v in self.receipts.items() if v <= now}
        if last is not None:
            ages["Last play"] = round(now - last, 1)
        rounds = []
        for i in range(1, min(self.total, n + 1)):
            if i not in self.rounds or self.rounds[i][0] > now:
                break
            ts, stats = self.rounds[i]
            rounds.append(stats)
            ages["Round stats"] = round(now - ts, 1)
        pa, pb = self.priors
        # Score both slot orders in the same orientation to avoid sigmoid complement rounding.
        mass = {}
        if rounds:
            x, c = inplay.features(pa, pb, [a - b for a, b in rounds], self.total)
            flipped = next((value for value in x if value), 0) < 0
            p = inplay.score(self.weights, -x if flipped else x, c)
            row = SimpleNamespace(x=x, c=c, n=len(rounds), total=self.total)
            mass = timing(self.weights["timing"], row, p)
        else:
            gap = pa[0] - pb[0]
            flipped = gap < 0
            win = float(_sigmoid(abs(gap) * math.log(10) / 400))
            p = {"a": win, "b": 1 - win}
        if flipped:
            p = {("b" if key[0] == "a" else "a") + key[1:]: value for key, value in p.items()}
        estimates = {}
        if phase == "Active" and n <= self.total:
            for k in ("submission60", "finish60", "submission"):
                events = [actions] if k in self.pbp else None
                w = self.pbp if events is not None else self.clock_weights
                if k in w:
                    x = risk.design(pa, pb, self.total, [seconds], events)
                    estimates[k] = float(_sigmoid(x[0] @ w[k]))
        stats = np.sum(rounds, axis=0).tolist() if rounds else None
        quotes = self.quotes
        reason = ""
        if replay:
            quotes = {side: q for side, b in self.books.items() if (q := b.at(now, 59))}
            if quotes:
                ages["Kalshi"] = round(now - min(q["ts"] for q in quotes.values()), 1)
        else:
            if self.stats is not None:
                stats = self.stats.tolist()
            if self.errors or any(
                not 0 <= now - self.receipts.get(k, -math.inf) <= 5
                for k in ("ESPN", "Stats A", "Stats B", "Kalshi")
            ):
                reason = "Missing or stale feed"
        market = {}
        for side, q in quotes.items():
            if q and q.get("bid") is not None and q.get("ask") is not None:
                mid = (q["bid"] + q["ask"]) / 2
                old = self.books[side].at(now - 60, 59) if replay and side in self.books else None
                market[side] = {
                    "bid": q["bid"],
                    "ask": q["ask"],
                    "mid": mid,
                    "change60": mid - (old["bid"] + old["ask"]) / 2 if old else None,
                }
        if phase != "Active" or not rounds or n - 1 != len(rounds):
            reason = "Need an active round and complete previous rounds"
        if not reason and max(p["a"], p["b"]) < 0.55:
            reason = "Low confidence · neither fighter reaches 55%"
        likely, value = ([], []) if reason else rank(p, quotes, now, replay)
        if not likely and not reason:
            reason = "No fresh, active two-sided market"
        return {
            "fight": self.key,
            "day": self.day,
            "cutoff": self.cutoff,
            "names": self.names,
            "total": self.total,
            "n": n,
            "seconds": seconds,
            "phase": phase,
            "through": len(rounds),
            "stats": stats,
            "p": p,
            "mass": mass,
            "risk": estimates,
            "ages": ages,
            "latency": self.latency.copy(),
            "errors": self.errors.copy(),
            "likely": likely,
            "value": value,
            "reason": reason,
            "replay": replay,
            "events": bool(self.pbp),
            "history": [round(pa[0]), round(pb[0])],
            "market": market,
            "method": self.method_view(now),
            "result": self.results,
            "outcome": self.outcome(),
            "vision": vision(now),
            "offset": now - self.start if replay else None,
            "duration": self.end - self.start if replay and self.end else None,
        }

    def paper(self, now=None):
        if self.ledger is None:
            return None
        state = self.state(self.at(now) if now is not None else time.time())
        return self.ledger.summary(
            {k: v["bid"] for k, v in state["market"].items()}, tickers=self.market_tickers()
        )

    def trade(self, action, side, qty, source, o):
        """Paper fill at the server's own quote. The browser only names the side, size and list."""
        if self.ledger is None:
            raise ValueError("Paper ledger is off")
        now = self.at(o)
        if self.start is not None and now >= self.end:
            raise ValueError("The fight is over")
        s = self.state(now)
        q = s["market"].get(side)
        if not q:
            raise ValueError("No quote to trade against")
        n, sec = s["n"], s["seconds"]
        clock = f"R{n} {int(max(0, n * 300 - sec)) // 60}:{int(max(0, n * 300 - sec)) % 60:02d}"
        name = self.names[side == "b"]
        if action == "buy":
            row = (
                next((r for r in s.get(source, []) if r["side"] == side), None)
                if source in ("likely", "value")
                else None
            )
            if row is None:
                raise ValueError("That pick is not on the " + str(source) + " list right now")
            price = q["ask"]
            edge = row["p"] - price - paper.fee(1, price)
            reason = {
                "list": source,
                "model_p": row["p"],
                "price": price,
                "edge": round(edge, 6),
                "text": paper.reason_text(name, row["p"], price, edge, source),
            }
        else:
            price = q["bid"]
            reason = {"list": None, "model_p": s["p"][side], "price": price, "text": "Manual " + source}
        ticker = self.market_tickers().get(side)
        if not ticker:
            raise ValueError("No contract ticker for this quote")
        ledger = self.ledger
        if ledger.trades and now < ledger.trades[-1]["ts"]:
            ledger = ledger.fork()
        row = ledger.trade(action, side, qty, float(price), reason, clock, now, ticker=ticker)
        self.ledger = ledger
        return row

    def timeline(self, step=15):
        """Replay-only series for the whole-fight plot, from the same causal state used on screen."""
        if self.cached is None:
            points = []
            for o in [*range(0, int(self.end - self.start), step), int(self.end - self.start)]:
                s = self.state(self.start + o)
                m = s["market"].get("a")
                points.append(
                    {
                        "o": o,
                        "s": s["seconds"],
                        "n": s["n"],
                        "p": s["p"]["a"],
                        "mid": m and m["mid"],
                        "buy": buy_ask(s["p"]["a"]) if s["through"] else None,
                    }
                )
            events = []
            for ts, kind, _ in self.plays:
                if self.start <= ts <= self.end and (kind in risk.ACTIONS or kind.startswith("round ")):
                    n, seconds = clock(self.plays, ts)[:2]
                    events.append({"o": round(ts - self.start), "k": kind, "n": n, "s": seconds})
            self.cached = {"points": points, "events": events}
        return self.cached
