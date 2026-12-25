"""Record one card's public ESPN and Kalshi responses with the time each one arrived.

Unsigned GET requests only. A recording is one append-only SQLite file per event. A repeated
identical response keeps its own receipt row but not a second copy of the body.

Requests leave in batches at least GAP seconds apart and average at most RATE a second. The bout
in progress is asked every batch; the rest take turns. A 429 pauses its host and a server error
its URL, for longer each time and never less than Retry-After.
"""

import csv
import hashlib
import json
import shutil
import sqlite3
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from itertools import pairwise
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .espn import WITHDRAWN
from .inplay import ROOT
from .inplay_data import API, ESPN, SCHEDULE, stamp, timeline
from .inplay_markets import FIELDS, contract_day, name_words, winner_pair

FOLDER = ROOT / "recordings"
FLOOR = 13 * 1024**3  # the floor inplay_data.py keeps
GAP = 2  # least seconds between batches
RATE = 2  # most requests a second, averaged
IDLE = 15  # seconds between batches with no bout in progress or just finished
BOARD = 15  # seconds between scoreboard requests
SETTLE = 120  # a finished bout stays hot this long, for late corrections
HOLE = 30  # a longer silence during a fight counts as a gap
EARLY = 15 * 60  # start polling this long before the first bout
LINGER = 10 * 60  # keep polling after the last bout ends, for late corrections
LIMIT = 12 * 3600  # give up this long after the start (or a late restart)
DISCOVER = f"{API}/markets?series_ticker=KXUFCFIGHT&status=open&limit=1000"
ERRORS = (OSError, ValueError, HTTPException)
SHAPE = (ValueError, TypeError, KeyError, IndexError, AttributeError)  # a feed changed its layout


def fetch(url):
    request = Request(url, headers={"User-Agent": "ufc-analyzer/1.0 (research)"})
    with urlopen(request, timeout=8) as response:
        return response.read()


def connect(path):
    c = sqlite3.connect(path, timeout=15)
    c.execute(
        "create table if not exists responses"
        "(id integer primary key, received real, url text, error text, hash text, body blob)"
    )
    return c


def observations(path):
    """Every successful response as (received, url, raw bytes), in the order stored."""
    with closing(connect(path)) as c:
        last = {}
        for received, url, body in c.execute(
            "select received,url,body from responses where error is null order by id"
        ):
            if body is not None:
                last[url] = zlib.decompress(body)
            yield received, url, last[url]


def scoreboard_url(when):
    day = datetime.fromtimestamp(when, timezone.utc).date()
    return f"{SCHEDULE}?dates={day - timedelta(1):%Y%m%d}-{day + timedelta(1):%Y%m%d}"


def next_card(get=fetch, now=None):
    """The card in progress, else the earliest one that has not finished."""
    now = time.time() if now is None else now
    day = datetime.fromtimestamp(now, timezone.utc).date()
    url = f"{SCHEDULE}?dates={day - timedelta(1):%Y%m%d}-{day + timedelta(120):%Y%m%d}&limit=100"
    open_events = [
        e
        for e in json.loads(get(url))["events"]
        if e["status"]["type"]["state"] != "post"
        and e["status"]["type"]["name"] not in WITHDRAWN
        and stamp(e["date"]) > now - LIMIT
    ]
    if not open_events:
        raise ValueError("no upcoming UFC card on the public schedule")
    event = min(open_events, key=lambda e: stamp(e["date"]))
    return {"id": str(event["id"]), "name": event["name"], "start": stamp(event["date"])}


def read_bouts(event, known):
    """Merge one scoreboard event into the known bouts. A bout that vanishes is kept."""
    for bout in known.values():
        bout["listed"] = False
    for order, comp in enumerate(event["competitions"]):
        people = comp.get("competitors") or []
        names = [(p.get("athlete") or {}).get("displayName") for p in people]
        status = comp["status"]["type"]
        known[str(comp["id"])] = {
            "ids": [str(p["id"]) for p in people],
            "names": [n for n in names if n],
            "state": "off" if status.get("name") in WITHDRAWN else status["state"],
            "date": stamp(comp.get("date") or event["date"]),
            "order": order,
            "listed": True,
        }


def feed_urls(event_id, cid, bout):
    """The play feed and both stat feeds of one bout."""
    base = f"{ESPN}{event_id}/competitions/{cid}"
    return [base + "/plays?limit=1000"] + [f"{base}/competitors/{a}/statistics" for a in bout["ids"]]


def matching(events, names):
    """Keys of the Kalshi events that look most like these two fighters, mapped or not.

    events maps a key to its YES labels. Used to choose books and to report, never to map.
    """
    words = {w for n in names for w in name_words(n)}
    score = {
        key: sum(bool(words & set(name_words(label))) for label in labels) for key, labels in events.items()
    }
    best = max(score.values(), default=0)
    return [key for key, value in score.items() if best and value == best]


def book_urls(bout, tickers):
    events = {}
    for ticker, label in tickers.items():
        events.setdefault(ticker.rsplit("-", 1)[0], []).append(label)
    wanted = set(matching(events, bout["names"]))
    return [f"{API}/markets/{t}/orderbook" for t in tickers if t.rsplit("-", 1)[0] in wanted]


def retry_after(error, now):
    wait = (error.headers or {}).get("Retry-After", "")
    try:
        return int(wait) if wait.isdigit() else max(0, parsedate_to_datetime(wait).timestamp() - now)
    except (TypeError, ValueError):
        return 0


class Recorder:
    def __init__(self, card, path, get=fetch, clock=time.time, sleep=time.sleep, log=print):
        self.card, self.path, self.get = card, Path(path), get
        self.clock, self.sleep, self.log = clock, sleep, log
        self.bouts, self.tickers, self.ended, self.hashes = {}, {}, {}, {}
        self.start = card["start"]
        self.event_state = "pre"
        self.turn = 0
        self.discovered = self.boarded = -float("inf")
        self.asked, self.strikes, self.quiet = {}, {}, {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = connect(self.path)
        for url, digest in self.db.execute("select url,hash from responses where error is null order by id"):
            self.hashes[url] = digest
        # A restart must still ask for the books of markets that have closed since.
        for _, url, body in observations(self.path):
            if url.startswith(API + "/markets?"):
                self.add_markets(body)

    def one(self, url):
        try:
            body = self.get(url)
            received = self.clock()
            json.loads(body)
        except HTTPError as e:
            self.asked[url] = retry_after(e, self.clock())
            return url, self.clock(), str(e.code), None
        except ERRORS as e:
            return url, self.clock(), type(e).__name__, None
        return url, received, None, body

    def save(self, results):
        with self.db:
            for url, received, error, body in sorted(results, key=lambda r: r[1]):
                digest = packed = None
                if body is not None:
                    digest = hashlib.sha256(body).hexdigest()
                    if self.hashes.get(url) != digest:
                        packed = zlib.compress(body)
                        self.hashes[url] = digest
                self.db.execute(
                    "insert into responses(received,url,error,hash,body) values(?,?,?,?,?)",
                    (received, url, error, digest, packed),
                )
        return {url: body for url, _, error, body in results if error is None}

    def add_markets(self, body):
        days = {datetime.fromtimestamp(self.start - h * 3600, timezone.utc).date() for h in (0, 12, 24)}
        try:
            for m in json.loads(body)["markets"]:
                day = contract_day(m["event_ticker"])
                if day and min(abs((day - d).days) for d in days) <= 1:
                    self.tickers[m["ticker"]] = m.get("yes_sub_title") or ""
        except SHAPE as e:
            self.log(f"unreadable market list: {type(e).__name__}")

    def add_scoreboard(self, body):
        try:
            event = next(e for e in json.loads(body)["events"] if str(e["id"]) == self.card["id"])
            fresh = {k: dict(v) for k, v in self.bouts.items()}
            read_bouts(event, fresh)
            start, state = stamp(event["date"]), event["status"]["type"]
            if state.get("name") in WITHDRAWN:
                state = "off"
            else:
                state = state["state"]
        except StopIteration:
            return
        except SHAPE as e:
            self.log(f"unreadable scoreboard: {type(e).__name__}")
            return
        for key, bout in fresh.items():
            # Only a finish seen happening gets fast polling, so a restart does not burst.
            if bout["state"] == "post" and self.bouts.get(key, bout)["state"] != "post":
                self.ended[key] = self.clock()
        self.bouts, self.start, self.event_state = fresh, start, state

    def over(self):
        if self.event_state in ("post", "off"):
            return True
        listed = [b for b in self.bouts.values() if b["listed"]]
        return bool(listed) and all(b["state"] in ("post", "off") for b in listed)

    def hot(self):
        """Bouts that need every batch: in progress, else just finished."""
        now = self.clock()
        live = [k for k, b in self.bouts.items() if b["state"] == "in"]
        return live or [
            k for k, t in self.ended.items() if now - t < SETTLE and self.bouts[k]["state"] == "post"
        ]

    def plan(self, everything=False, spare=True):
        """The hot bouts and the next one, then one other URL in turn if there is room."""
        hot = self.hot()
        waiting = sorted(
            (k for k, b in self.bouts.items() if b["state"] == "pre" and b["listed"]),
            key=lambda k: (self.bouts[k]["date"], self.bouts[k]["order"]),
        )
        # The next bout is only worth asking while nothing is being fought.
        if not any(b["state"] == "in" for b in self.bouts.values()):
            hot = hot + waiting[:1]
        fast, slow = [], []
        for key, bout in self.bouts.items():
            feeds = feed_urls(self.card["id"], key, bout)
            if key in hot:
                fast += feeds + book_urls(bout, self.tickers)
            elif bout["state"] == "post":
                slow += feeds
        slow += [f"{API}/markets/{t}/orderbook" for t in self.tickers]
        slow = [u for u in dict.fromkeys(slow) if u not in fast]
        if everything:
            return fast + slow
        if slow and spare:
            fast.append(slow[self.turn % len(slow)])
            self.turn += 1
        return fast

    def allowed(self, url):
        now = self.clock()
        return now >= self.quiet.get(url, 0) and now >= self.quiet.get(urlsplit(url).netloc, 0)

    def back_off(self, results):
        """Pause a host after a 429 and a URL after a server error; a success clears the count."""
        hit, fine = {}, set()
        for url, _, error, _ in results:
            host = urlsplit(url).netloc
            if error == "429":
                hit[host] = 30, max(hit.get(host, (0, 0))[1], self.asked.get(url, 0)), 300
            elif error and error.startswith("5"):
                hit[url] = 5, self.asked.get(url, 0), 60
            elif error is None:
                fine |= {url, host}
        for key in fine - hit.keys():
            self.strikes.pop(key, None)
        for key, (base, asked, cap) in hit.items():
            self.strikes[key] = n = self.strikes.get(key, 0) + 1
            wait = max(min(base * 2 ** min(n - 1, 10), cap), asked)
            self.quiet[key] = self.clock() + wait
            if "/" not in key:
                self.log(f"rate limited by {key}, pausing {wait:.0f} s")

    def send(self, pool, batch):
        """Request one batch and store it. Returns the bodies that arrived and the request count."""
        results = []
        batch = [u for u in batch if self.allowed(u)]
        books = [u for u in batch if u.endswith("/orderbook")]
        if books:
            # Market status goes first: a book only counts if a status preceded it.
            status = f"{API}/markets?tickers={','.join(sorted(self.tickers))}"
            if self.allowed(status):
                results.append(self.one(status))
            if not results or results[0][2] is not None:
                batch = [u for u in batch if u not in books]
        results += pool.map(self.one, batch)
        found = self.save(results)
        self.back_off(results)
        return found, len(results)

    def cycle(self, pool):
        """One batch. Returns the seconds that must pass before the next one starts."""
        now = self.clock()
        sent = 0
        if now - self.discovered >= 300 and self.allowed(DISCOVER):
            found, sent = self.send(pool, [DISCOVER])
            # A failed listing is tried again in 30 s.
            self.discovered = now if DISCOVER in found else now - 270
            if DISCOVER in found:
                self.add_markets(found[DISCOVER])
        due = now - self.boarded >= BOARD
        # A batch carrying the scoreboard or the market list takes no extra turn, so books stay under 5 s.
        batch = self.plan(spare=not (due or sent))
        board = scoreboard_url(self.start)
        if due:
            self.boarded = now
            batch.insert(0, board)
        found, count = self.send(pool, batch)
        if board in found:
            self.add_scoreboard(found[board])
        return max(GAP if self.hot() else IDLE, (sent + count) / RATE)

    def pace(self, began, interval):
        self.sleep(max(0, interval - (self.clock() - began)))

    def sweep(self, pool):
        """Ask for everything once, four requests at a time."""
        batch = self.plan(everything=True)
        for i in range(0, len(batch), 3):
            began = self.clock()
            _, count = self.send(pool, batch[i : i + 3])
            self.pace(began, max(GAP, count / RATE))

    def run(self, linger=LINGER):
        finished = said = None
        with ThreadPoolExecutor(max_workers=4) as pool:
            while self.clock() < self.start - EARLY:
                board = scoreboard_url(self.start)
                found, _ = self.send(pool, [board])
                if board in found:
                    self.add_scoreboard(found[board])
                self.sleep(max(GAP, min(900, self.start - EARLY - self.clock())))
            deadline = max(self.start, self.clock()) + LIMIT
            while self.clock() < deadline:
                if shutil.disk_usage(self.path.parent).free < FLOOR:
                    raise OSError("Recording stopped to preserve 12 GiB plus SQLite write space")
                began = self.clock()
                interval = self.cycle(pool)
                status = (
                    ", ".join(" vs ".join(b["names"]) for b in self.bouts.values() if b["state"] == "in"),
                    sum(b["state"] == "post" for b in self.bouts.values()),
                    len(self.bouts),
                    len(self.tickers),
                )
                if status != said:
                    said = status
                    self.log(
                        "{:%H:%M:%S} live: {} | {}/{} bouts done | {} markets".format(
                            datetime.fromtimestamp(self.clock()), status[0] or "none", *status[1:]
                        )
                    )
                if not self.over():
                    finished = None
                elif finished is None:
                    finished = self.clock()
                elif self.clock() - finished >= linger:
                    break
                self.pace(began, interval)
            self.sleep(GAP)
            self.sweep(pool)

    def close(self):
        self.db.close()


def load(path):
    """Group a recording by feed: bodies with receipt times, scoreboard bouts and markets."""
    feeds, bouts, markets, event = {}, {}, {}, None
    for received, url, body in observations(path):
        feeds.setdefault(url, []).append((received, body))
    for url, rows in feeds.items():
        if "/events/" in url:
            event = url.split("/events/")[1].split("/")[0]
    for url, rows in feeds.items():
        if url.startswith(SCHEDULE):
            for _, body in rows:
                for e in json.loads(body)["events"]:
                    if str(e["id"]) == event:
                        read_bouts(e, bouts)
        elif url.startswith(API + "/markets?"):
            for _, body in rows:
                markets.update((m["ticker"], m) for m in json.loads(body)["markets"])
    return feeds, event, bouts, markets


def round_clock(plays):
    starts, ends, n, over = {}, {}, 0, None
    for ts, kind, period in plays:
        if kind == "round start":
            n = period
            starts[n] = ts
        elif kind == "round end" and n:
            ends[n] = ts
        elif kind == "fight over":
            over = ts
    return starts, ends, over


def counts(body):
    groups = json.loads(body)["splits"]["categories"]
    return {s["name"]: s.get("value") for g in groups for s in g["stats"]}


def available(starts, ends, feeds):
    """Round number to the time both fighters' stats for that round had arrived.

    A round counts only if both feeds were seen during the break after it, and at least one
    had changed since the round began. The time is when the last pre-next-round value was
    first received during that break.
    """
    out = {}
    for n in range(1, 5):
        if n not in starts or n not in ends or n + 1 not in starts:
            continue
        arrived, changed = [], False
        for rows in feeds:
            before = [v for t, v in rows if t <= starts[n]]
            window = [(t, v) for t, v in rows if ends[n] <= t < starts[n + 1]]
            if not window or (n > 1 and not before):
                break
            final = window[-1][1]
            changed |= final != before[-1] if before else any(final.values())
            arrived.append(next(t for t, v in window if v == final))
        if len(arrived) == 2 and changed:
            out[n] = max(arrived)
    return out


def analyse(path):
    """Per bout: clock, round receipt times and the mapped winner tickers."""
    feeds, event, bouts, markets = load(path)
    grouped = {}
    for m in markets.values():
        grouped.setdefault(m["event_ticker"], []).append(m)
    out = []
    for cid, bout in sorted(bouts.items(), key=lambda kv: kv[1]["order"]):
        base = f"{ESPN}{event}/competitions/{cid}"
        plays = feeds.get(base + "/plays?limit=1000", [])
        starts, ends, over = round_clock(timeline(json.loads(plays[-1][1])["items"]) if plays else [])
        stat_urls = [f"{base}/competitors/{a}/statistics" for a in bout["ids"]]
        stats = [[(t, counts(body)) for t, body in feeds.get(u, [])] for u in stat_urls]
        pairs, near_labels = [], {}
        if len(bout["names"]) == 2:
            a, b = sorted(bout["names"])
            for group in grouped.values():
                day = contract_day(group[0]["event_ticker"])
                near = (
                    day and abs((day - datetime.fromtimestamp(bout["date"], timezone.utc).date()).days) <= 1
                )
                if not near:
                    continue
                near_labels[group[0]["event_ticker"]] = [m.get("yes_sub_title") or "" for m in group]
                if sides := winner_pair(group, a, b, day.isoformat()):
                    pairs.append((day, a, b, group[0]["event_ticker"], sides))
        out.append(
            {
                "id": f"{event}/competitions/{cid}",
                "bout": bout,
                "starts": starts,
                "ends": ends,
                "over": over,
                "available": available(starts, ends, stats) if len(stats) == 2 else {},
                "market": pairs[0] if len(pairs) == 1 else None,
                "unmapped": []
                if len(pairs) == 1
                else [" vs ".join(near_labels[k]) for k in matching(near_labels, bout["names"])],
                "feeds": {
                    "plays": [base + "/plays?limit=1000"],
                    "stats": stat_urls,
                    "books": [f"{API}/markets/{t}/orderbook" for t in pairs[0][4]] if len(pairs) == 1 else [],
                },
                "receipts": {u: [t for t, _ in rows] for u, rows in feeds.items()},
            }
        )
    return out


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="milliseconds")


def export(path):
    """Write the replay inputs beside a recording. Both files are rebuilt from it.

    X.receipts.csv has the contracts.csv columns with available_1..4 filled in.
    X.books.sqlite has the `snapshots` table depth_history reads.
    """
    path = Path(path)
    receipts, books = path.with_suffix(".receipts.csv"), path.with_suffix(".books.sqlite")
    with receipts.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS + ["espn_id"])
        writer.writeheader()
        for bout in analyse(path):
            if not bout["market"]:
                continue
            day, a, b, event_ticker, sides = bout["market"]
            times = {f"available_{n}": utc(t) for n, t in bout["available"].items()}
            for ticker, target in sides.items():
                writer.writerow(
                    dict(
                        times,
                        date=day.isoformat(),
                        a=a,
                        b=b,
                        event_ticker=event_ticker,
                        ticker=ticker,
                        target=target,
                        espn_id=bout["id"],
                    )
                )
    books.unlink(missing_ok=True)
    with closing(sqlite3.connect(books)) as c, c:
        c.execute("create table snapshots(received real,url text,payload blob)")
        for received, url, body in observations(path):
            if url.startswith(API + "/markets?"):
                # Only the two fields depth_history reads, or a card's export runs to hundreds of MB.
                rows = [
                    (
                        received,
                        f"{API}/markets/{m['ticker']}",
                        json.dumps({"market": {"ticker": m["ticker"], "status": m["status"]}}),
                    )
                    for m in json.loads(body)["markets"]
                ]
            elif url.endswith("/orderbook"):
                rows = [(received, url, body)]
            else:
                continue
            c.executemany("insert into snapshots values(?,?,?)", rows)
    return receipts, books


def longest_gap(times, start, stop):
    marks = [start] + [t for t in times if start <= t <= stop] + [stop]
    return max(b - a for a, b in pairwise(marks))


def summary(path):
    """Plain text: what was covered and what is missing."""
    bouts = analyse(path)
    with closing(connect(path)) as c:
        total, failed = c.execute("select count(*),count(error) from responses").fetchone()
        errors = Counter(dict(c.execute("select error,count(*) from responses group by error")))
        errors.pop(None, None)
        span = c.execute("select min(received),max(received) from responses").fetchone()
    lines = [f"{path}: {Path(path).stat().st_size / 1e6:.1f} MB, {total} requests, {failed} failed"]
    if errors:
        lines.append("failures: " + ", ".join(f"{k} x{v}" for k, v in errors.most_common()))
    if span[0]:
        rate = total / max(span[1] - span[0], 1)
        lines.append(f"recorded from {utc(span[0])} to {utc(span[1])}, {rate:.2f} requests/s on average")
    gapped = []
    for b in bouts:
        name = " vs ".join(b["bout"]["names"]) or b["id"]
        if b["bout"]["state"] == "off" or (not b["bout"]["listed"] and not b["starts"]):
            lines.append(f"  {name}: cancelled or removed")
            continue
        problems = []
        if not b["market"]:
            listed = "; ".join(b["unmapped"])
            problems.append(
                f"winner market not mapped (Kalshi lists {listed}; names not safely matched)"
                if listed
                else "no winner market recorded"
            )
        if not b["starts"]:
            gapped.append(name)
            lines.append(f"  {name}: GAP {', '.join(['no fight clock recorded', *problems])}")
            continue
        start = b["starts"].get(1, min(b["starts"].values()))
        stop = b["over"] or max([*b["starts"].values(), *b["ends"].values()])
        if not b["over"]:
            problems.append("finish not recorded")
        worst = {
            kind: max((longest_gap(b["receipts"].get(u, []), start, stop) for u in group), default=None)
            for kind, group in b["feeds"].items()
        }
        problems += [f"{kind} silent {v:.0f}s" for kind, v in worst.items() if v is not None and v > HOLE]
        breaks = [n for n in b["ends"] if n + 1 in b["starts"]]
        lags = [f"r{n} +{t - b['ends'][n]:.0f}s" for n, t in b["available"].items()]
        problems += [f"no stats for the round {n} break" for n in breaks if n not in b["available"]]
        longest = ", ".join(f"{kind} {v:.0f}s" for kind, v in worst.items() if v is not None)
        lines.append(
            f"  {name}: longest wait in fight {longest or 'none'}; "
            f"stats after round end: {', '.join(lags) or 'none'}"
            + (f"; GAP {', '.join(problems)}" if problems else "")
        )
        if problems:
            gapped.append(name)
    lines.append("BOUTS WITH GAPS: " + ("; ".join(gapped) if gapped else "none"))
    return "\n".join(lines)
