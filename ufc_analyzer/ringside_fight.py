"""Per-fight replay/live state: clock, model probabilities, quotes, paper trades. No HTTP here."""

import json
import math
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Any, Literal, TypedDict

import numpy as np

from ufc_analyzer import inplay, paper
from ufc_analyzer import inplay_risk as risk
from ufc_analyzer import inplay_rounds as detail
from ufc_analyzer.inplay_replay import Book, fee
from ufc_analyzer.inplay_training import timing
from ufc_analyzer.market import name_key
from ufc_analyzer.model import _sigmoid

MOVE = 0.02  # a mid-to-mid price move this big (dollars) counts as the market reacting
METHODS = {"Submission": "sub", "KO/TKO/DQ": "ko"}


class _QuoteOptional(TypedDict, total=False):  # optional keys this way still work on Python 3.10
    close: float
    ticker: str | None


class Quote(_QuoteOptional):
    """One stored or live two-sided price; the dict shape the HTTP layer sends unchanged."""

    ts: float
    bid: float
    ask: float
    size: float
    status: str


class _ReasonOptional(TypedDict, total=False):
    edge: float


class Reason(_ReasonOptional):
    list: str | None
    model_p: float
    price: float
    text: str


class Trade(TypedDict):
    """A paper-ledger row as `paper.Ledger.trade` returns it."""

    ts: float
    clock: str
    action: Literal["buy", "sell"]
    side: str
    ticker: str
    qty: int
    price: float
    fee: float
    reason: Reason


Quotes = dict[str, Quote]
Payouts = dict[str, float]  # settlement inputs: contract ticker -> dollars paid per contract


def _executable(q: Quote, now: float, replay: bool) -> bool:
    return now < q.get("close", math.inf) and Book([q]).at(now, 59 if replay else 5) is not None


def rank(
    probs: dict[str, float], quotes: Quotes, now: float, replay: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    for side, q in quotes.items():
        if not _executable(q, now, replay):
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


def buy_ask(p: float) -> int | None:
    """Highest ask in cents that still clears the five-point net margin, or None."""
    for cents in range(98, 0, -1):
        limit = (cents + 1) / 100
        if limit < 1 and round(p - limit - fee(limit), 6) >= 0.05:
            return cents
    return None


@lru_cache(maxsize=1)
def _cached_tracks(index, pose, version, stamps):
    """Rehash only when an input changes, including any fight used to verify identity."""
    from scripts.ufc_windows import load_all

    return load_all(index, pose)


@lru_cache(maxsize=1)
def _identity(path, stamp, *key):
    """Separate from the tracks, so an unreadable answer file never rehashes the footage."""
    from ufc_analyzer.vision import exits, gates

    return gates.g1_identity(exits.read_exits(path, _cached_tracks(*key)))


def _replay_input(fight, seconds):
    from scripts.ufc_windows import audit_hash
    from ufc_analyzer.vision import dataset, pipeline, pose, stages

    index = dataset.INDEX.resolve()
    if not index.exists():
        return None
    entries = json.loads(index.read_text())
    item = next((i for i in entries if i["fight_id"] == fight), None)
    if not item:
        return None
    for start, end in item["live"]:
        if 0 <= seconds < end - start:
            t = start + seconds
            break
        seconds -= end - start
    else:
        raise ValueError("Outside indexed live footage")
    if t < item.get("boxes_at", item["live"][0][0] + 3):
        raise ValueError("Before tracker initialization")
    model, report = stages.position_model(Path("data"))
    paths = [
        index,
        pose.DEFAULT_MODEL,
        *(index.parent / e["path"] for e in entries),
        *Path("data/pose").glob("*.npz"),
    ]
    stamps = tuple((p, p.stat().st_ctime_ns) for p in paths)
    key = index, pose.DEFAULT_MODEL, pipeline.TRACKER_VERSION, stamps
    tracks = _cached_tracks(*key)
    audit = audit_hash(Path("data/labels/audit.json"))
    if audit is None or report.get("audit") != audit:
        raise ValueError("The frozen audit changed since training")
    footage = report.get("footage")
    if report.get("tracker_version") != pipeline.TRACKER_VERSION or not footage:
        raise ValueError("Position model scored on another tracker version")
    if any(tracks.shas.get(f) != sha for f, sha in footage.items()):
        raise ValueError("Footage changed since training")
    answers = Path("data/labels/exits.json").resolve()
    identity = _identity(answers, answers.stat().st_ctime_ns, *key)
    if identity != report["g1_identity"]:
        raise ValueError("G1 identity checks changed since training")
    item["sha256"] = tracks.shas[fight]
    history = tracks[fight]
    if not history:
        raise ValueError("Missing or stale track cache")
    return item, history, t, model, report


def _replay_vision(inputs, names):
    from scripts.ufc_feedback import grid
    from scripts.ufc_windows import clock_of
    from ufc_analyzer.vision import stages
    from ufc_analyzer.vision.danger import active
    from ufc_analyzer.vision.types import Frame

    item, history, t, model, report = inputs
    fight = item["fight_id"]
    data = Path("data")
    at = clock_of(item["live"])
    tracks = next((tr for tr in reversed(history) if tr.t <= t), None)
    if tracks is None:
        raise ValueError("No cached sample yet")
    frame = Frame(t, np.empty((0, 0, 3), np.uint8), *at(t))
    reader = stages.Perceiver(model, history)
    seen = reader.update(frame, tracks)
    position = "apart" if seen.position == "standing" else seen.position
    if position not in report["supported_classes"]:
        raise ValueError(f"G2 unverified for {position}")
    reasons = []
    trained_here = fight in (model.training_fights or ())
    if model.training_fights is None:
        # Older saves have no roster. The matching window export records the fitted proposals.
        path = data / "windows" / f"{fight}.jsonl"
        if path.exists():
            with path.open() as stream:
                trained_here = any(
                    row.get("fight") == fight and row.get("origin") == "proposal" and row.get("has_data")
                    for row in map(json.loads, stream)
                )
        elif fight in report["protocols"]["fight"].get("per_fight", {}):
            reasons.append("possibly seen in training")
    if trained_here:
        reasons.append("seen in training")
    danger = stages.DangerModel().update(tracks, seen)
    try:
        stage, detail = stages.danger_model(data, at)
        if detail.get("position_version") != report["version"]:
            raise ValueError("fitted on another position model")
        # Reconstruct dwell on the training grid, independent of seeks and UI polling frequency.
        for w in grid([item]):
            end = w["t1"]
            if end >= t:
                break
            rc = at(end)
            if rc and rc[0] == frame.round:
                past = reader.update(Frame(end, frame.image, *rc), tracks)
                stage.round = frame.round
                stage.dwell.update(active(*rc), past.position_probs)
        result = stages.DangerModel(stage).update(tracks, seen)
        if not all(
            math.isfinite(x)
            for pair in (result.submission_possible, result.submission_attempt)
            if pair
            for x in pair
        ):
            raise ValueError("Invalid danger probabilities")
        danger = result
        if not danger.submission_attempt:
            reasons.append("No trained attempt head with passing G3")
        roster = detail.get(
            "training_fights", detail.get("g3", {}).get("fight", {}).get("model", {}).get("per_fight", {})
        )
        if fight in roster and "seen in training" not in reasons:
            reasons.append("seen in training")
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError) as e:
        reasons.append(f"Danger untrained: {e}")
    slots = item.get("names")
    if not slots:
        reasons.append("Footage lists no fighter names, so no reading is given to either fighter")
        seen = replace(seen, top=None)
        danger = replace(danger, submission_attempt=None, submission_possible=None)
    elif names:
        keys = list(map(name_key, names))
        order = [keys.index(name_key(n)) for n in slots]
        if sorted(order) != [0, 1]:
            raise ValueError("Footage fighter mismatch")
        if order == [1, 0]:
            seen = replace(seen, top=None if seen.top is None else 1 - seen.top)
            danger = replace(
                danger,
                submission_attempt=danger.submission_attempt and danger.submission_attempt[::-1],
                submission_possible=danger.submission_possible and danger.submission_possible[::-1],
            )
    return seen, danger, reasons


def vision(now: float, fight=None, seconds=None, names=None) -> dict[str, Any]:
    """Only indexed replay footage can replace the untrained video readings."""
    try:
        from ufc_analyzer.vision import stages
        from ufc_analyzer.vision.types import Body, Frame, Tracks

        frame = Frame(now, np.zeros((1, 1, 3), np.uint8))
        lost = Body("lost", None, None, 0.0)
        tracks = Tracks(now, (lost, lost), False)
        seen = stages.Perceiver().update(frame, tracks)
        danger = stages.DangerModel().update(tracks, seen)
        reasons = []
        if fight is not None:
            try:
                inputs = _replay_input(fight, seconds)
                if inputs:
                    seen, danger, reasons = _replay_vision(inputs, names)
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as e:
                reasons.append(f"Video untrained: {e}")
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
        "reasons": (*state.reasons, *reasons),
        **({"submission_possible": danger.submission_possible} if danger.submission_possible else {}),
    }


def clock(
    plays: list[tuple[float, str, int]], now: float
) -> tuple[int, int, str, float | None, np.ndarray | None]:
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
        elif kind == "round end" and period in (0, n):
            seconds = n * 300
            phase = "Break"
        elif kind == "round pause" and period in (0, n):
            phase = "Paused"
        elif kind == "round unpause" and n and period in (0, n):
            phase = "Active"
        elif kind in risk.ACTIONS and phase == "Active" and period in (0, n):  # as in risk.ticks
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
        self,
        key: str,
        day: str,
        names: list[str],
        total: int,
        priors: tuple[np.ndarray, np.ndarray],
        pre: float | None = None,  # pre-fight logit for names[0], computed once per bout
        through: str | None = None,  # last card the pre-fight fit read
    ):
        if not day.startswith("2026-") or total not in (3, 5) or len(set(map(name_key, names))) != 2:
            raise ValueError("Need two distinct fighters in a standard 2026 bout")
        self.key, self.day, self.names, self.total, self.priors = key, day, names, total, priors
        self.weights = inplay.load_weights()
        self.pre, self.through = pre, through
        self.pre_why = ""  # why there is no pre-fight logit
        self.stalled = 0  # round whose totals stopped updating before its bell
        self.revised = False  # the feed lowered totals after a round was stored from them
        self.details: dict[int, np.ndarray] = {}  # round -> (2, extra stats) for the combined model
        path = inplay.ROOT / "pbp_weights.json"
        self.clock_weights = json.loads(risk.WEIGHTS.read_text())
        self.pbp = json.loads(path.read_text()) if path.exists() else {}
        if any(day[:4] < w["cutoff"] for w in (self.weights, self.clock_weights, self.pbp) if w):
            raise ValueError("Weight cutoff after bout")
        self.rounds: dict[int, tuple[float, np.ndarray]] = {}
        self.plays: list[tuple[float, str, int]] = []
        self.quotes: Quotes = {}
        self.receipts: dict[str, float] = {}
        self.latency: dict[str, Any] = {}
        self.errors: dict[str, str] = {}
        self.start: float | None = None
        self.lock = Lock()
        self.stats: np.ndarray | None = None
        self.cutoff = day
        self.cached: dict[str, Any] | None = None
        self.end: float | None = None
        self.ledger: paper.Ledger | None = None
        self.results = {}  # side -> "yes"/"no"/"scalar" from the winner markets
        self.tickers: dict[str, str | None] = {}  # replay side -> contract ticker
        self.payouts: Payouts = {}  # contract ticker -> dollars paid per contract
        self.books: dict[str, Book] = {}  # replay side -> quote book
        self.methods: dict[tuple[str, str], Book] = {}  # (side, "ko"/"sub") -> Book

    def method_view(self, now: float) -> dict[str, Any]:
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

    def outcome(self) -> dict[str, str | None] | None:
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

    def settle(self) -> None:
        """Once the replay reaches the official result, close open paper positions at what Kalshi paid."""
        if self.ledger is None or self.start is None or not self.payouts:
            return
        s = self.state(self.end, include_vision=False)
        left = int(max(0, s["n"] * 300 - s["seconds"]))
        clock = f"R{s['n']} {left // 60}:{left % 60:02d}"
        self.ledger.settle(clock, self.end, payouts=self.payouts)

    def market_tickers(self) -> dict[str, str | None]:
        if self.start is not None:
            return self.tickers
        return {side: q.get("ticker") for side, q in self.quotes.items()}

    def rewind(self) -> None:
        """Start a new ledger session when the replay jumps back, so timelines never mix."""
        if self.ledger is not None and self.ledger.trades:
            self.ledger = self.ledger.fork()

    def delays(self, marks: list[float], o: float) -> dict[str, Any]:
        """Per mark, seconds until the winner price moved by MOVE or more, using only quotes up to offset o."""
        book = self.books.get("a") or Book([])
        now = self.at(o)
        rows = [q for ts in book.times if ts <= now and (q := book.at(ts, 59))]
        out = [
            paper.move_delay(rows, t, now, MOVE)
            if t <= now and book.at(t, 59)
            else (None, "no price at the mark")
            for t in (self.start + m for m in marks)
        ]
        got = [d for d, _ in out if d is not None]
        return {
            "threshold": MOVE,
            "rows": [{"delay": d, "reason": r} for d, r in out],
            "median": paper.median(got),
        }

    def at(self, o: float) -> float:
        """Fight time for a replay offset, or now when live."""
        return min(self.end, self.start + o) if self.start is not None else time.time()

    def _fresh(self, feed: str, now: float) -> bool:
        return feed not in self.errors and 0 <= now - self.receipts.get(feed, -math.inf) <= 5

    def state(self, now: float, *, include_vision: bool = True) -> dict[str, Any]:
        replay = self.start is not None
        n, seconds, phase, last, actions = clock(self.plays, now)
        ages = {k: round(now - v, 1) for k, v in self.receipts.items() if v <= now}
        if last is not None:
            ages["Last play"] = round(now - last, 1)
        rounds, extra = [], []
        for i in range(1, min(self.total, n + 1)):
            if i not in self.rounds or self.rounds[i][0] > now:
                break
            ts, stats = self.rounds[i]
            rounds.append(stats)
            if i in self.details:
                extra.append(np.c_[stats, self.details[i]])
            ages["Round stats"] = round(now - ts, 1)
        pa, pb = self.priors
        mass = {}
        if rounds:
            x, c = inplay.features(pa, pb, [a - b for a, b in rounds], self.total)
            r = detail.layout(np.stack(extra)) if len(extra) == len(rounds) else None
            p, used = detail.winner(self.weights, x, c, r, self.total, self.pre)
            if self.pre is None and self.pre_why:
                used["why"] = self.pre_why
            row = SimpleNamespace(x=x, c=c, n=len(rounds), total=self.total)
            mass = timing(self.weights["timing"], row, p)
        else:
            gap = pa[0] - pb[0]
            flipped = gap < 0
            win = float(_sigmoid(abs(gap) * math.log(10) / 400))
            p = {"a": 1 - win, "b": win} if flipped else {"a": win, "b": 1 - win}
            used = {"winner": "elo", "why": "no completed round"}
        missed = note = ""
        if not replay:  # only the live feed can lose a round for good
            through = f"stops after round {len(rounds)}" if rounds else "is pre-fight Elo"
            if len(rounds) < min(self.total, n) - 1:
                missed = note = f"round {len(rounds) + 1} totals were missed; forecast {through}"
            elif phase == "Break" and len(rounds) < n < self.total:
                how = "stopped updating before the bell" if self.stalled == n else "are not in yet"
                note = f"round {n} totals {how}"
            why = [note, "totals were revised down after a round was stored" if self.revised else ""]
            if any(why):
                kept = used["why"] if used["why"] != "no completed round" else ""
                used["why"] = "; ".join(filter(None, [*why, kept]))
        estimates = {}
        if phase == "Active" and n <= self.total:
            for k in ("submission60", "finish60", "submission"):
                events = [actions] if k in self.pbp else None
                w = self.pbp if events is not None else self.clock_weights
                if k in w:
                    x = risk.design(pa, pb, self.total, [seconds], events)
                    estimates[k] = float(_sigmoid(x[0] @ w[k]))
        stats = np.sum(rounds, axis=0).tolist() if rounds else None
        reason = ""
        if replay:
            quotes = {side: q for side, b in self.books.items() if (q := b.at(now, 59))}
            if quotes:
                ages["Kalshi"] = round(now - min(q["ts"] for q in quotes.values()), 1)
        else:
            quotes = {
                side: q
                for side, q in self.quotes.items()
                if self._fresh("Kalshi", now) and _executable(q, now, False)
            }
            if self.stats is not None and "Stats A" in ages and "Stats B" in ages:
                stats = self.stats.tolist()
            if any(not self._fresh(k, now) for k in ("ESPN", "Stats A", "Stats B", "Kalshi")):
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
            reason = missed or "Need an active round and complete previous rounds"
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
            "model": {**used, "history_through": self.through},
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
            "result": self.results if phase == "Ended" else {},
            "outcome": self.outcome() if phase == "Ended" else None,
            "vision": vision(now, self.key.rsplit("/", 1)[-1], seconds, self.names)
            if include_vision and replay and phase == "Active"
            else vision(now),
            "offset": now - self.start if replay else None,
            "duration": self.end - self.start if replay and self.end else None,
        }

    def paper(self, now: float | None = None) -> dict[str, Any] | None:
        if self.ledger is None:
            return None
        state = self.state(self.at(now) if now is not None else time.time(), include_vision=False)
        return self.ledger.summary(
            {k: v["bid"] for k, v in state["market"].items()}, tickers=self.market_tickers()
        )

    def trade(self, action: str, side: str, qty: int, source: str, o: float) -> Trade:
        """Paper fill at the server's own quote. The browser only names the side, size and list."""
        if self.ledger is None:
            raise ValueError("Paper ledger is off")
        now = self.at(o)
        if self.start is not None and now >= self.end:
            raise ValueError("The fight is over")
        s = self.state(now, include_vision=False)
        q = s["market"].get(side)
        if not q:
            if self.start is None and side in self.quotes:
                raise ValueError("No fresh, active two-sided market")
            raise ValueError("No quote to trade against")
        n, sec = s["n"], s["seconds"]
        clock = f"R{n} {int(max(0, n * 300 - sec)) // 60}:{int(max(0, n * 300 - sec)) % 60:02d}"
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
                "text": paper.reason_text(row["p"], price, edge, source),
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
        row = ledger.trade(
            action, side, qty, float(price), reason, clock, now, ticker=ticker, sell_all=source == "sell all"
        )
        self.ledger = ledger
        return row

    def timeline(self, step: int = 15) -> dict[str, Any]:
        """Replay-only series for the whole-fight plot, from the same causal state used on screen."""
        if self.cached is None:
            points = []
            for o in [*range(0, int(self.end - self.start), step), int(self.end - self.start)]:
                s = self.state(self.start + o, include_vision=False)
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
