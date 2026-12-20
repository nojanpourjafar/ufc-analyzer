"""Loopback-only Ringside screen: --live, --replay, local --review, or --label/--contact window labeling."""

import argparse
import functools
import json
import logging
import math
import re
import sys
import time
import webbrowser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.http_guard import refuse, refused
from ufc_analyzer import inplay, paper
from ufc_analyzer import inplay_data as data
from ufc_analyzer import inplay_history as history
from ufc_analyzer import inplay_risk as risk
from ufc_analyzer.inplay_markets import read_books, winner_pair
from ufc_analyzer.inplay_replay import Book, fee
from ufc_analyzer.inplay_training import timing
from ufc_analyzer.market import name_key
from ufc_analyzer.model import _sigmoid

UI = Path(__file__).resolve().parents[1] / "dashboard"
FIELDS = (
    "knockDowns",
    "sigStrikesLanded",
    "sigStrikesAttempted",
    "takedownsLanded",
    "takedownsAttempted",
    "submissions",
    "timeInControl",
)
DEFAULT = "600057024/401836543"
MOVE = 0.02  # a mid-to-mid price move this big (dollars) counts as the market reacting
METHODS = {"Submission": "sub", "KO/TKO/DQ": "ko"}
REPO = Path(__file__).resolve().parents[1]
LABELS = REPO / "data" / "labels"  # not cwd-relative: a run from elsewhere must hit the same file


class Server(ThreadingHTTPServer):
    request_queue_size = 128  # the default of 5 resets a burst of simultaneous posts


def matching(markets, fight):
    groups = defaultdict(list)
    for m in markets:
        groups[m["event_ticker"]].append(m)
    pairs = [p for group in groups.values() if (p := winner_pair(group, *fight.names, fight.day))]
    return pairs[0] if len(pairs) == 1 else {}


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


def method_books(c, suffix, names):
    """Per-fighter KO/TKO and submission books for one card slot, from whatever the collectors stored."""
    sides = {name_key(n): s for n, s in zip(names, "ab")}
    out = {}
    sql = "select ticker, metadata from markets where ticker like ?"
    for ticker, raw in c.execute(sql, (f"KXUFCMOV-{suffix}-%",)):
        m = json.loads(raw)
        kind = METHODS.get((m.get("custom_strike") or {}).get("Method"))
        side = sides.get(name_key((m.get("yes_sub_title") or "").rsplit(" by ", 1)[0]))
        if kind and side:
            out[side, kind] = book = Book(read_books(c, ticker))
            book.result = m.get("result")  # "yes" once that method won, from the stored settlement
    return out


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


def clock(plays, now):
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
    def __init__(self, key, day, names, total, priors):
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


def replay_fight(key):
    c = data.db()
    row = c.execute("select day,a,b,plays from fights where id=?", (key,)).fetchone()
    if not row or not row[0].startswith("2026-"):
        raise ValueError(
            "Need archived ESPN 2026 fight. Run: python scripts/ufc_inplay.py espn 2026 (then python scripts/ufc_inplay.py train-all)"
        )
    day, a, b, raw = row
    plays = list(data.timeline(json.loads(raw)))
    starts = {n: t for t, k, n in plays if k == "round start"}
    end = next((t for t, k, _ in plays if k == "fight over"), None)
    if 1 not in starts or not end or end <= starts[1]:
        raise ValueError("Missing start or end play")
    matches = [
        (f, total, pa, pb)
        for f, total, _, pa, pb in history.replay_history()
        if abs((f.date.date() - date.fromisoformat(day)).days) <= 1
        and {name_key(f.fighter_a), name_key(f.fighter_b)} == {name_key(a), name_key(b)}
    ]
    if len(matches) != 1:
        raise ValueError("No unique UFCStats match")
    f, total, pa, pb = matches[0]
    fight = Fight(key, str(f.date.date()), [f.fighter_a, f.fighter_b], total, (pa, pb))
    fight.start, fight.end, fight.plays = starts[1], end, plays
    idx = history.round_index()
    for n, t in starts.items():
        if n > 1 and all((f.event, f.bout, name, n - 1) in idx for name in fight.names):
            fight.rounds[n - 1] = (t, np.stack([idx[f.event, f.bout, name, n - 1] for name in fight.names]))
    fight.books = {}
    markets = [
        json.loads(r[0]) for r in c.execute("select metadata from markets where ticker like 'KXUFCFIGHT-%'")
    ]
    pairs = matching(markets, fight)
    for ticker, side in pairs.items():
        fight.books[side] = Book(read_books(c, ticker))
    fight.results = {pairs[m["ticker"]]: m.get("result") for m in markets if m["ticker"] in pairs}
    fight.tickers = {side: ticker for ticker, side in pairs.items()}
    for market in markets:
        ticker, result = market["ticker"], market.get("result")
        if ticker not in pairs:
            continue
        if result in ("yes", "no"):
            fight.payouts[ticker] = float(result == "yes")
        elif result == "scalar":
            try:
                price = float(market.get("settlement_value_dollars"))
            except (ValueError, TypeError):
                continue
            if 0 <= price <= 1:
                fight.payouts[ticker] = price
    if pairs:
        fight.methods = method_books(c, next(iter(pairs)).split("-")[1], fight.names)
    c.close()
    return fight


def save_mark(fight, args, selected_video=None):
    """Append a person's 'saw a moment' / 'saw the finish' mark (or an undo of one) to the local label file."""
    video, t, label = args["video"], args["t"], args["label"]
    if not isinstance(video, str) or not video or Path(video).name != video or video in (".", ".."):
        raise ValueError("Use a video basename")
    if label not in ("moment", "finish", "undo") or type(t) not in (int, float) or not 0 <= t < 86400:
        raise ValueError("Invalid mark")
    o = args.get("o")
    if o is not None and (type(o) not in (int, float) or not -86400 <= o <= 86400):  # NaN fails the range too
        raise ValueError("Invalid offset")
    if selected_video is not None and video != selected_video:
        raise ValueError("Wrong video")
    row = {
        "id": uuid4().hex,
        "fight": fight,
        "video": video,
        "t": t,
        "replay_offset": o,
        "label": label,
        "source": "person",
        "received": time.time(),
    }
    target = args.get("undo")
    if target is not None:
        if not isinstance(target, str) or not target or label != "undo":
            raise ValueError("Invalid mark")
        row["undo"] = target
    from scripts.ufc_feedback import append_event, locked_file

    with locked_file(LABELS / "ringside_marks.jsonl") as stream:
        if (
            target is not None
        ):  # an undo names its mark: refuse one that is unknown, someone else's or already undone
            stream.seek(0)
            live = {}
            for line in stream:
                try:
                    old = json.loads(line)
                    if old["label"] == "undo":
                        live.pop(old.get("undo"), None)
                    else:
                        live[old["id"]] = (old["fight"], old["video"])
                except (ValueError, KeyError, TypeError):
                    continue
            if live.get(target) != (fight, video):
                raise ValueError("That mark is gone or not yours")
        append_event(stream, row)
    return row


def bug_for(video, t):
    """Graphic and audio status for an indexed video file at t seconds (one frame decoded, no sound analysed)."""
    from ufc_analyzer.vision import broadcast
    from ufc_analyzer.vision.dataset import INDEX

    item = (
        next((r for r in json.loads(INDEX.read_text()) if Path(r["path"]).name == video), None)
        if INDEX.exists()
        else None
    )
    if not item or not math.isfinite(t) or t < 0:
        return {"read": False, "why": "no stored file for this video"}
    if t > 6 * 3600:  # no fight video is longer; refuse before seeking the decoder
        return {"read": False, "why": "time outside the video"}
    path = INDEX.parent / item["path"]
    bug = broadcast.read_file_bug(path, t, tuple(item.get("names") or ()))
    out = {"read": bug is not None, "audio": broadcast.audio_present(path), "names": item.get("names")}
    if bug is not None:
        out.update(seen=bug.seen, round=bug.round, clock=bug.clock_left, matched=list(bug.names))
    return out


@functools.lru_cache(maxsize=32)
def _video_hash(path, size, mtime, inode, device, ctime):
    """Content hash of an indexed video, computed once per file version."""
    from ufc_analyzer.vision.dataset import file_hash

    return file_hash(Path(path))


def pose_cache(item, base):
    """(path, key, rows) of the pose cache for an index item; rows is None when absent. Doctor and page share this."""
    from ufc_analyzer.vision import pipeline
    from ufc_analyzer.vision.pose import DEFAULT_MODEL

    live = item.get("live")  # same key as ufc_windows.load_tracks
    sha = item.get("sha256")
    if not sha:  # the raw index has no hashes; dataset.load_index adds them but hashes every video
        source = Path(base) / item["path"]
        stat = source.stat()
        sha = _video_hash(
            str(source), stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_dev, stat.st_ctime_ns
        )
    return pipeline._cache(
        sha, DEFAULT_MODEL, None, item["boxes"], live=live, boxes_at=item.get("boxes_at", live[0][0] + 3)
    )


def pose_for(video):
    """Stored skeletons for an indexed video file name, or None when no cache exists for the current tracker.

    Reads the pipeline's own cache through the same loader the windows use. Never decodes video."""
    from ufc_analyzer.vision import pipeline
    from ufc_analyzer.vision.dataset import INDEX

    item = (
        next((r for r in json.loads(INDEX.read_text()) if Path(r["path"]).name == video), None)
        if INDEX.exists()
        else None
    )
    if not item:
        return None
    try:
        path, _, rows = pose_cache(item, INDEX.parent)
        with np.load(path, allow_pickle=False) as z:
            size = z["size"].tolist() if "size" in z.files else None
    except (ValueError, KeyError, TypeError, IndexError, OSError):
        return None
    if rows is None:
        return None
    tracks = [pipeline._unpack(r) for r in rows]
    return {
        "size": size,
        "fight": item["fight_id"],
        "names": item.get("names"),
        "rows": [
            {
                "t": tr.t,
                "bodies": [
                    np.round(b.joints, 1).tolist() if b.status == "tracked" and b.joints is not None else None
                    for b in tr.bodies
                ],
                "contact": None if tr.contact is None else [round(float(v), 1) for v in tr.contact.box],
            }
            for tr in tracks
        ],
    }


def get(url, timed=False):
    with urlopen(Request(url, headers={"User-Agent": "ufc-analyzer/1.0 (research)"}), timeout=4) as response:
        body = json.load(response)
        if not timed:
            return body
        now = time.time()
        stamp = parsedate_to_datetime(response.headers["Date"]).timestamp()
        age = int(response.headers.get("Age", "0"))
        if age < 0 or stamp > now + 1:
            raise ValueError("Invalid HTTP clock")
        return body, min(now - age, stamp)


def active_bout():
    active = [
        f"{event['id']}/{bout['id']}"
        for event in get(data.SCHEDULE)["events"]
        if event["date"].startswith("2026-")
        for bout in event["competitions"]
        if bout["status"]["type"]["state"] == "in"
    ]
    if len(active) != 1:
        raise ValueError("No unique active 2026 bout. Use --live EVENT/FIGHT or --replay. 2027 is locked.")
    return active[0]


def live_fight(key):
    event = get(data.ESPN + key.split("/")[0])
    day = event["date"][:10]
    if not day.startswith("2026-"):
        raise ValueError("Only 2026 is enabled")
    bout = get(data.ESPN + key)
    ids = [p["id"] for p in bout["competitors"]]
    if len(ids) != 2 or any(not k.isdigit() for k in ids):
        raise ValueError("Need two ESPN competitors")
    names = [get("https://sports.core.api.espn.com/v2/sports/mma/athletes/" + k)["displayName"] for k in ids]
    total = {"3 Rnd (5-5-5)": 3, "5 Rnd (5-5-5-5-5)": 5}[bout["description"]]
    names, ids = map(list, zip(*sorted(zip(names, ids))))
    # ESPN UTC dates may fall a day after the corresponding UFCStats card.
    cutoff = str(date.fromisoformat(day) - timedelta(days=1))
    fight = Fight(key, day, names, total, history.priors(cutoff, *names))
    fight.cutoff = cutoff
    fight.ids = ids
    return fight


def stats(body, athlete):
    if f"/competitors/{athlete}/statistics" not in body["$ref"]:
        raise ValueError("Wrong competitor")
    values = {s["name"]: s["value"] for g in body["splits"]["categories"] for s in g["stats"]}
    row = np.array([values[k] for k in FIELDS], float)
    if not np.isfinite(row).all() or (row < 0).any() or row[1] > row[2] or row[3] > row[4]:
        raise ValueError("Invalid counts")
    return row


def quotes(body, fight, ts):
    markets = body["markets"]
    pairs = matching(markets, fight)
    return {
        pairs[m["ticker"]]: {
            "ts": ts,
            "ticker": m["ticker"],
            "status": m["status"],
            "close": data.stamp(m["close_time"]),
            "ask": float(m["yes_ask_dollars"]),
            "bid": float(m["yes_bid_dollars"]),
            "size": float(m["yes_ask_size_fp"]),
        }
        for m in markets
        if m["ticker"] in pairs
        and m["status"] == "active"
        and data.stamp(m["open_time"]) <= ts < data.stamp(m["close_time"])
    }


def poll(fight):
    base = data.ESPN + fight.key
    urls = {
        "ESPN": base + "/plays?limit=1000",
        "Kalshi": data.API + "/markets?status=open&series_ticker=KXUFCFIGHT&limit=1000",
    }
    for side, k in zip("AB", fight.ids):
        urls["Stats " + side] = base + "/competitors/" + k + "/statistics"

    def fetch(k):
        start = time.monotonic()
        body, ts = get(urls[k], timed=True)
        if k == "ESPN":
            value = list(data.timeline(body["items"]))
        elif k == "Kalshi":
            value = quotes(body, fight, ts)
        else:
            value = stats(body, fight.ids[k == "Stats B"])
        return ts, value, round((time.monotonic() - start) * 1000)

    totals = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            pending = {k: pool.submit(fetch, k) for k in urls}
            wait(pending.values())
            with fight.lock:
                for k, request in pending.items():
                    try:
                        ts, value, ms = request.result()
                    except (
                        OSError,
                        ValueError,
                        TypeError,
                        IndexError,
                        KeyError,
                        HTTPException,
                        OverflowError,
                        AttributeError,
                    ) as e:
                        fight.errors[k] = type(e).__name__
                        continue
                    if k == "ESPN":
                        fight.plays = value
                    elif k == "Kalshi":
                        fight.quotes = value
                    else:
                        totals[k] = value
                    fight.receipts[k] = ts
                    fight.latency[k] = ms
                    fight.errors.pop(k, None)
                if len(totals) == 2:
                    fight.stats = np.stack([totals["Stats A"], totals["Stats B"]])
                    n, _, phase, last, _ = clock(fight.plays, time.time())
                    if (
                        phase == "Break"
                        and 0 < n < fight.total
                        and not any(k in fight.errors for k in ("ESPN", *totals))
                    ):
                        received = [fight.receipts[k] for k in totals]
                        if min(received) >= last and all(i in fight.rounds for i in range(1, n)):
                            delta = fight.stats - sum(fight.rounds[i][1] for i in range(1, n))
                            if (delta >= 0).all():
                                fight.rounds[n] = (max(received), delta)
            time.sleep(2)


def indexed_fight(key, repeat):
    import cv2

    from scripts import ufc_feedback as feedback
    from ufc_analyzer.vision.dataset import INDEX, load_index

    item = next((r for r in load_index(INDEX) if r["fight_id"] == key), None)
    if not item:
        raise ValueError("Unknown indexed fight")
    path = INDEX.parent / item["path"]
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not (0 < fps < math.inf and 0 < count < math.inf):
            raise ValueError("Unreadable fight video")
    finally:
        cap.release()
    duration = count / fps
    if not item["start_offset"] < duration < math.inf:
        raise ValueError("Fight starts outside the video")
    feedback.backup_marks()
    state = {
        "video": path.name,
        "sha256": item["sha256"],
        "fight": key,
        "names": item.get("names", item["athlete_ids"]),
        "fps": fps,
        "duration": duration,
        "start": item["start_offset"],
        "repeat": repeat,
        "keys": {**feedback.INDEX_KEYS, **feedback.ATTEMPTS, **feedback.POSITIONS},
    }
    return SimpleNamespace(
        key=key, names=state["names"], path=path, sha256=item["sha256"], duration=duration, player=state
    )


def contact_scores(entries):
    """Window id -> cached contact share (pose caches only, no decoding); {} if no fight has a cache."""
    from scripts import ufc_feedback as feedback
    from scripts.ufc_windows import load_tracks
    from ufc_analyzer.vision.contact_features import window_features

    scores = {}
    for e in entries:
        tracks = load_tracks(e)
        if tracks:
            scores |= {w["id"]: float(window_features(tracks, w["t1"])[0][0]) for w in feedback.grid([e])}
    return scores


def contact_session():
    from scripts import ufc_feedback as feedback
    from ufc_analyzer.vision.dataset import INDEX, load_index

    if not INDEX.exists():
        raise SystemExit(
            f"{INDEX} is missing: it indexes your own footage, which the repo does not ship "
            '(add it with python -m scripts.ufc_fightvision add; see INPLAY.md "Fight vision")'
        )
    entries = load_index(INDEX)
    for e in entries:
        e["live"] = e.get("live") or []
    feedback.backup_marks()
    return SimpleNamespace(
        contact=True,
        key="contact",
        names=[],
        plan=feedback.contact_plan(entries, contact_scores(entries)),
        fights={
            e["fight_id"]: {"path": INDEX.parent / e["path"], "names": e.get("names", e["athlete_ids"])}
            for e in entries
        },
    )


FAILURES = (OSError, ValueError, TypeError, IndexError, KeyError, ImportError, RuntimeError, AttributeError)
LOG = logging.getLogger("ringside")


class Handler(BaseHTTPRequestHandler):
    timeout = 30  # a client that stalls mid-request is dropped, not held forever

    def log_message(self, *args):
        pass

    def guarded(self, work, post):
        if refused(self.headers, self.server.host.rsplit(":", 1)[1], post):
            return refuse(self)
        try:
            work()
        except FAILURES as e:
            # The reason goes to the log only; the client gets a fixed message.
            LOG.warning("%s %s: %r", self.command, self.path, e)
            status = 408 if isinstance(e, TimeoutError) else 500 if isinstance(e, OSError) else 400
            try:
                # Our own ValueError messages are written for the page ("Paper ledger is off"); anything else stays generic.
                plain = type(e) is ValueError and str(e)
                self.send(
                    {"error": plain or ("Request failed" if status == 400 else "Server error")}, status=status
                )
            except OSError:
                pass

    def do_GET(self):
        self.guarded(self.get, False)

    def do_POST(self):
        self.guarded(self.post, True)

    def send(self, body, mime="application/json", status=200):
        raw = (json.dumps(body, allow_nan=False) if mime == "application/json" else body).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def video(self, path):
        # Only serve the selected file, including single ranges for browser seeking.
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            start, end = 0, size - 1
            requested = self.headers.get("Range")
            if requested:
                match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", requested)
                if match and any(match.groups()):
                    left, right = match.groups()
                    if left:
                        start = int(left)
                        if right:
                            end = min(end, int(right))
                    else:
                        start = max(0, size - int(right))
                else:
                    start = size
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if requested else 200)
            if requested:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            stream.seek(start)
            try:
                while stream.tell() <= end:
                    block = stream.read(min(256 * 1024, end - stream.tell() + 1))
                    if not block:
                        break
                    self.wfile.write(block)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def get(self):
        url = urlsplit(self.path)
        fight = self.server.fight
        if url.path == "/favicon.ico":
            self.send_response(204)  # no icon file; an empty answer keeps the console clean
            return self.end_headers()
        if hasattr(fight, "contact"):
            if url.path == "/state":
                return self.send({"names": {k: v["names"] for k, v in fight.fights.items()}})
            if url.path == "/video" and url.query in fight.fights:
                return self.video(fight.fights[url.query]["path"])
            if url.path == "/":
                return self.send((UI / "contact.html").read_text(), "text/html")
            return self.send_error(404)
        if hasattr(fight, "player"):
            if url.path == "/state":
                return self.send(fight.player)
            if url.path == "/video":
                return self.video(fight.path)
            if url.path == "/":
                return self.send((UI / "label.html").read_text(), "text/html")
            return self.send_error(404)
        if url.path == "/state" and getattr(fight, "review", False):
            self.send({"review": True, "fight": fight.key, "names": fight.names})
        elif url.path == "/state":
            self.send_state(fight, url.query)
        elif url.path == "/bug":
            query = dict(p.split("=", 1) for p in url.query.split("&") if "=" in p)
            try:
                self.send(bug_for(unquote(query.get("name", "")), float(query.get("t", "nan"))))
            except ValueError:
                self.send_error(400)
        elif url.path == "/pose":
            self.send(
                pose_for(unquote(url.query))
                or {"rows": [], "missing": "pose not built for this tracker version"}
            )
        elif url.path == "/timeline" and fight.start is not None:
            with fight.lock:
                self.send(fight.timeline())
        elif url.path in ("/", "/ringside.css", "/ringside.js"):
            file = UI / ("ringside.html" if url.path == "/" else url.path[1:])
            self.send(
                file.read_text(),
                {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}[file.suffix],
            )
        else:
            self.send_error(404)

    def send_state(self, fight, query, *, settle=False):
        now = time.time()
        if fight.start is not None:
            if not re.fullmatch(r"[0-9]{1,5}", query):
                return self.send_error(400)
            now = fight.at(int(query))
        with fight.lock:
            if settle and fight.start is not None and now >= fight.end:
                fight.settle()
            state = fight.state(now)
            state["paper"] = fight.ledger and fight.ledger.summary(
                {k: v["bid"] for k, v in state["market"].items()}, tickers=fight.market_tickers()
            )
        self.send(state)

    def post(self):
        # Browser-only loopback requests. Never forward footage or accept file paths.
        url = urlsplit(self.path)
        selected = self.server.fight
        if url.path == "/state" and getattr(selected, "start", None) is not None:
            return self.send_state(selected, url.query, settle=True)
        from scripts import ufc_feedback as feedback

        size = int(self.headers["Content-Length"])
        if not 0 < size <= 512000:
            raise ValueError("Invalid request size")
        raw = self.rfile.read(size)
        fight = selected.key
        indexed = hasattr(selected, "player")
        if self.path.startswith("/paper/"):
            args = json.loads(raw)
            if getattr(selected, "ledger", None) is None:
                raise ValueError("Paper ledger is off")
            with selected.lock:
                if self.path == "/paper/rewind":
                    selected.rewind()
                elif self.path == "/paper/buy":
                    selected.trade(
                        "buy", args["side"], args.get("qty", 10), args.get("list"), args.get("o", 0)
                    )
                elif self.path in ("/paper/sell", "/paper/sellall"):
                    sides = (
                        [args["side"]] if self.path == "/paper/sell" else list(selected.ledger.positions())
                    )
                    if not sides:
                        raise ValueError("No open paper positions")
                    for side in sides:
                        have = selected.ledger.positions().get(side, {}).get("qty", 0)
                        selected.trade(
                            "sell",
                            side,
                            have if self.path == "/paper/sellall" else args["qty"],
                            "sell all" if self.path == "/paper/sellall" else "sell",
                            args.get("o", 0),
                        )
                else:
                    return self.send_error(404)
                return self.send(selected.paper(args.get("o", 0)))
        if self.path == "/delay" and getattr(selected, "start", None) is not None:
            args = json.loads(raw)
            marks, o = args["marks"], args["o"]
            if not (
                isinstance(marks, list) and len(marks) <= 200 and all(type(m) in (int, float) for m in marks)
            ):
                raise ValueError("Invalid marks")
            if type(o) not in (int, float):
                raise ValueError("Invalid offset")
            with selected.lock:
                return self.send(selected.delays(marks, o))
        if self.path == "/ringside/mark" and getattr(selected, "start", None) is not None:
            return self.send(
                save_mark(
                    selected.key, json.loads(raw), getattr(getattr(selected, "path", None), "name", None)
                )
            )
        if hasattr(selected, "contact"):
            from scripts import ufc_feedback as feedback

            args = json.loads(raw)
            if self.path == "/next":
                self.send(feedback.contact_next(selected.plan))
            elif self.path == "/save":
                feedback.contact_save(
                    selected.plan,
                    args["key"],
                    args["position"],
                    args["control"],
                    submission=args.get("submission", False),
                    false_alarm=args.get("false_alarm", False),
                    attacker=args.get("attacker"),
                    sub_type=args.get("sub_type"),
                    request_id=args.get("request_id"),
                )
                self.send(feedback.contact_next(selected.plan))
            elif self.path == "/undo":
                feedback.contact_undo(args.get("request_id"))
                self.send(feedback.contact_next(selected.plan))
            else:
                self.send_error(404)
        elif self.path == "/frame" and not indexed:
            import cv2

            t = float(self.headers["Time"])
            source = self.headers["Source"]
            if not math.isfinite(t) or t < 0 or not source:
                raise ValueError("Invalid source or clock")
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Invalid JPEG")
            with self.server.video_lock:
                if source != self.server.source or t <= self.server.previous:
                    self.server.signal = feedback.Signal()
                    self.server.source = source
                self.server.previous = t
                try:
                    self.send(self.server.signal(frame, t))
                except cv2.error:
                    self.send({"error": "Check local video model"})
        elif self.path in ("/mark", "/queue"):
            args = json.loads(raw)
            video = args["video"]
            if not video or Path(video).name != video or video in (".", ".."):
                raise ValueError("Use a video basename")
            extra = (
                {}
                if indexed or self.path != "/mark"
                else {"target": args.get("id"), "expect": args.get("expect")}
            )
            if indexed:
                if video != selected.path.name:
                    raise ValueError("Wrong video")
                extra["sha256"] = selected.sha256
                repeat = selected.player["repeat"]
                if self.path == "/queue":
                    extra["repeat"] = repeat
                else:
                    if type(args["t"]) not in (int, float) or not 0 <= args["t"] < selected.duration:
                        raise ValueError("Outside video")
                    target = args.get("repeat")
                    valid_target = target is None
                    if repeat:
                        valid_target = (
                            target is True if args["key"] == "u" else isinstance(target, str) and bool(target)
                        )
                    if not valid_target:
                        raise ValueError("Wrong review mode")
                    extra.update(
                        fighter=args.get("fighter"), repeat=target, request_id=args.get("request_id")
                    )
            if self.path == "/mark":
                self.send(feedback.mark(fight, video, args["t"], args["key"], **extra))
            else:
                self.send(feedback.queue(fight, video, **extra))
        else:
            self.send_error(404)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--live", nargs="?", const="auto", metavar="EVENT/FIGHT")
    mode.add_argument("--label", help="Open an indexed fight for local labeling")
    mode.add_argument("--contact", action="store_true", help="Label 3 s windows (position and control)")
    p.add_argument("--repeat", action="store_true", help="Blind repeat with --label")
    mode.add_argument("--review", help="Local footage only, use manifest fight ID")
    mode.add_argument("--replay", default=DEFAULT)
    p.add_argument("--open", action="store_true")
    p.add_argument("--paper-dir", default=str(REPO / "data" / "paper"), help="Where the paper ledger is kept")
    p.add_argument("--session", help="Paper ledger name (default: fight and date)")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if args.repeat and not args.label:
        p.error("--repeat requires --label")
    key = args.label or args.review or args.live or args.replay
    if args.contact:
        key = "contact"
    try:
        if args.live == "auto":
            key = active_bout()
        if not (args.review or args.label or args.contact) and not re.fullmatch(r"[0-9]+/[0-9]+", key):
            p.error("Use numeric EVENT/FIGHT")
        if re.fullmatch(r"[0-9]+/[0-9]+", key):
            key = key.replace("/", "/competitions/")
        if args.contact:
            fight = contact_session()
        elif args.label:
            fight = indexed_fight(args.label, args.repeat)
        elif args.review:
            c = data.db()
            row = c.execute("select a,b from fights where id=?", (key,)).fetchone()
            c.close()
            fight = SimpleNamespace(
                review=True, key=key, names=sorted(row) if row else ["Fighter A", "Fighter B"]
            )
        else:
            fight = (live_fight if args.live else replay_fight)(key)
            fight.ledger = paper.Ledger(
                args.paper_dir,
                args.session or key.replace("/competitions/", "-") + "-" + date.today().isoformat(),
                matchup=[key, *fight.names],
            )
    except (ValueError, KeyError, OSError) as e:
        p.error(str(e))
    with Server(("127.0.0.1", args.port), Handler) as server:
        server.host = "127.0.0.1:" + str(server.server_port)
        server.fight = fight
        server.source = None
        server.video_lock = Lock()
        if args.live:
            Thread(target=poll, args=(fight,), daemon=True).start()
        url = "http://" + server.host
        print(url, *fight.names, flush=True)
        if args.open or args.label:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
