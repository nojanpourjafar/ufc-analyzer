"""Record one card's public ESPN and Kalshi responses with the time each one arrived.

Unsigned GET requests only. A recording is one append-only SQLite file per event. A repeated
identical response keeps its own receipt row but not a second copy of the body.

Requests leave in batches at least GAP seconds apart and average at most RATE a second. The bout
in progress is asked every batch; the rest take turns. A 429 pauses its host and a server error
its URL, for longer each time and never less than Retry-After, up to PATIENCE.
"""

import csv
import hashlib
import json
import shutil
import sqlite3
import subprocess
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
FLOOR = 1024**3  # a whole card is about 10 MB, so only a nearly full disk is a reason to pause
GAP = 2  # least seconds between batches
RATE = 2  # most requests a second, averaged
IDLE = 15  # seconds between batches with no bout in progress or just finished
BOARD = 15  # seconds between scoreboard requests
SETTLE = 120  # a finished bout stays hot this long, for late corrections
HOLE = 30  # a longer silence during a fight counts as a gap
PATIENCE = 15 * 60  # longest pause a Retry-After can ask for; more would cost the night
REPLY = 20  # most seconds one reply may take; the socket timeout only limits each read
EARLY = 15 * 60  # start polling this long before the first bout
LINGER = 10 * 60  # keep polling after the last bout ends, for late corrections
LIMIT = 12 * 3600  # give up this long after the start (or a late restart)
DISCOVER = f"{API}/markets?series_ticker=KXUFCFIGHT&status=open&limit=1000"
ERRORS = (OSError, ValueError, HTTPException)
SHAPE = (ValueError, TypeError, KeyError, IndexError, AttributeError)  # a feed changed its layout
# What one batch can raise and the night must outlive: network, odd replies, the database.
FAULTS = (*ERRORS, *SHAPE, sqlite3.Error, zlib.error, ArithmeticError, RuntimeError)


def fetch(url):
    request = Request(url, headers={"User-Agent": "ufc-analyzer/1.0 (research)"})
    until = time.monotonic() + REPLY
    parts = []
    with urlopen(request, timeout=8) as response:
        while part := response.read1(65536):
            parts.append(part)
            if time.monotonic() > until:
                raise TimeoutError(f"reply still arriving after {REPLY} s")
    return b"".join(parts)


def source(url):
    return "Kalshi" if url.startswith(API) else "ESPN"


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


def power_source():
    try:
        return subprocess.run(
            ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def check(
    folder,
    get=fetch,
    clock=time.time,
    sleep=time.sleep,
    free=shutil.disk_usage,
    power=power_source,
):
    """Is this Mac ready to record the next card? Returns (what was seen, what to fix).

    At most five GETs. The only file written is a probe in folder, removed again.
    """
    seen, problems = [], []
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / f".check-{int(clock())}.sqlite"
        with closing(connect(probe)) as c, c:
            c.execute("insert into responses(url) values('probe')")
        probe.unlink()
    except (OSError, sqlite3.Error) as e:
        problems.append(f"cannot write in {folder} ({type(e).__name__}): check the folder's permissions")
    where = folder if folder.is_dir() else Path.cwd()
    space, need = free(where).free / 1024**3, FLOOR / 1024**3 + 1
    seen.append(f"disk: {space:.1f} GiB free")
    if space < need:
        problems.append(f"free up disk space: {space:.1f} GiB free, {need:.0f} GiB needed")
    if "AC Power" not in power():
        problems.append("connect the charger")

    def ask(what, url, read):
        try:
            return read(get(url))
        except (*ERRORS, *SHAPE, StopIteration) as e:
            problems.append(f"cannot read {what} ({type(e).__name__}: {e}): check the internet connection")
        finally:
            sleep(GAP)

    try:
        card = next_card(get, clock())
    except (*ERRORS, *SHAPE) as e:
        problems.append(f"cannot find the card on ESPN ({type(e).__name__}: {e}): check the internet")
        return seen, problems
    sleep(GAP)
    when = datetime.fromtimestamp(card["start"]).astimezone()
    away = (card["start"] - clock()) / 3600
    seen.append(
        f"card: {card['name']} (event {card['id']}), first bout {when:%a %d %b %Y %H:%M %Z}, "
        + (f"in {away:.0f} h" if away > 0 else "started")
    )

    def bouts_of(body):
        known = {}
        read_bouts(next(e for e in json.loads(body)["events"] if str(e["id"]) == card["id"]), known)
        return known

    bouts = ask("the ESPN scoreboard", scoreboard_url(card["start"]), bouts_of)
    if bouts is not None:
        seen.append(f"ESPN scoreboard: {len(bouts)} bouts listed")
        if not bouts:
            problems.append("ESPN lists no bouts for this card yet: run the check again later")
    if ask("ESPN fight data", ESPN + card["id"], json.loads) is not None:
        seen.append("ESPN fight data: reached")
    tickers = ask("Kalshi markets", DISCOVER, lambda body: card_markets(body, card["start"]))
    if tickers is not None:
        seen.append(f"Kalshi: {len(tickers)} winner markets open for this card's date")
        if tickers:
            book = f"{API}/markets/{min(tickers)}/orderbook"
            if ask("a Kalshi order book", book, json.loads) is not None:
                seen.append("Kalshi order book: reached")
        elif away < 24:
            problems.append("Kalshi lists no open markets for this card: open kalshi.com and confirm")
    return seen, problems


def read_bouts(event, known):
    """Merge one scoreboard event into the known bouts. A bout that vanishes is kept."""
    for bout in known.values():
        bout["listed"] = False
    for order, comp in enumerate(event["competitions"]):
        try:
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
        except SHAPE:
            # One odd entry must not blind the whole scoreboard; what was known about it stays.
            if isinstance(comp, dict) and str(comp.get("id")) in known:
                known[str(comp["id"])]["listed"] = True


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


def card_markets(body, start):
    """Ticker to YES label for the Kalshi markets dated on or beside the card's day."""
    days = {datetime.fromtimestamp(start - h * 3600, timezone.utc).date() for h in (0, 12, 24)}
    out = {}
    for m in json.loads(body)["markets"]:
        day = contract_day(m["event_ticker"])
        if day and min(abs((day - d).days) for d in days) <= 1:
            out[m["ticker"]] = m.get("yes_sub_title") or ""
    return out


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
        # A restart must still ask for the books of markets that have closed since, and must know
        # the bouts even if the scoreboard is failing at that moment.
        for _, url, body in observations(self.path):
            if url.startswith(API + "/markets?"):
                self.add_markets(body)
            elif url.startswith(SCHEDULE):
                self.add_scoreboard(body)
        self.ended.clear()
        self.heard = self.clock()
        self.down, self.warned = {}, {}  # source: when its failures began, when that was last said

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
        new = {}  # remembered only once the rows are committed
        with self.db:
            for url, received, error, body in sorted(results, key=lambda r: r[1]):
                digest = packed = None
                if body is not None:
                    digest = hashlib.sha256(body).hexdigest()
                    if new.get(url, self.hashes.get(url)) != digest:
                        packed = zlib.compress(body)
                        new[url] = digest
                self.db.execute(
                    "insert into responses(received,url,error,hash,body) values(?,?,?,?,?)",
                    (received, url, error, digest, packed),
                )
        self.hashes.update(new)
        return {url: body for url, _, error, body in results if error is None}

    def add_markets(self, body):
        try:
            self.tickers.update(card_markets(body, self.start))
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
        lost = self.clock() - self.down.get("ESPN", self.clock()) > HOLE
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
        if lost or not self.bouts:  # which bout is on is unknown, so keep every book
            return fast + [u for u in slow if u.endswith("/orderbook")]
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
            wait = max(min(base * 2 ** min(n - 1, 10), cap), min(asked, PATIENCE))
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
        if found:
            self.heard = self.clock()
        answered = {source(u) for u in found}
        for name in {source(url) for url, *_ in results} - answered:
            self.down.setdefault(name, self.clock())
        for name in answered & self.down.keys():
            if self.clock() - self.down.pop(name) > HOLE:
                self.log(f"{name} is answering again")
        self.back_off(results)
        return found, len(results)

    def cycle(self, pool):
        """One batch. Returns the seconds that must pass before the next one starts."""
        now = self.clock()
        sent = 0
        # Outside the range includes a clock set backwards.
        if not 0 <= now - self.discovered < 300 and self.allowed(DISCOVER):
            found, sent = self.send(pool, [DISCOVER])
            # A failed listing is tried again in 30 s.
            self.discovered = now if DISCOVER in found else now - 270
            if DISCOVER in found:
                self.add_markets(found[DISCOVER])
        due = not 0 <= now - self.boarded < BOARD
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
        self.sleep(min(interval, max(0, interval - (self.clock() - began))))

    def sweep(self, pool):
        """Ask for everything once, four requests at a time."""
        batch = self.plan(everything=True)
        for i in range(0, len(batch), 3):
            began = self.clock()
            try:
                _, count = self.send(pool, batch[i : i + 3])
            except FAULTS as e:  # the night is already recorded; finish what can be finished
                count = 0
                self.problem(e)
            self.pace(began, max(GAP, count / RATE))

    def problem(self, error):
        self.log(f"PROBLEM, carrying on: {type(error).__name__}: {error}")

    def wait_for_card(self, pool):
        """Ask for the schedule every 15 minutes until polling starts.

        Sleeps are short because a sleeping Mac stretches the one in progress.
        """
        asked = -float("inf")
        while self.clock() < self.start - EARLY and not any(
            b["state"] in ("in", "post") for b in self.bouts.values()
        ):  # the listed start can be late
            if self.clock() - asked >= 900:
                asked = self.clock()
                try:
                    board = scoreboard_url(self.start)
                    found, _ = self.send(pool, [board])
                    if board in found:
                        self.add_scoreboard(found[board])
                except FAULTS as e:
                    self.problem(e)
            self.sleep(max(GAP, min(60, self.start - EARLY - self.clock())))

    def announce(self, before):
        """Say so when a source stops answering, and when anything arrives after a silence."""
        if self.heard - before > HOLE:
            self.log(f"receiving again after {self.heard - before:.0f} s with nothing")
        now = self.clock()
        for name, since in self.down.items():
            if now - since > HOLE and now - self.warned.get(name, 0) >= 60:
                self.warned[name] = now
                self.log(
                    f"WARNING: nothing received from {name} for {now - since:.0f} s. Check the Wi-Fi; "
                    "leave this running."
                )

    def run(self, linger=LINGER):
        finished = said = None
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.wait_for_card(pool)
            deadline = max(self.start, self.clock()) + LIMIT
            self.heard = self.clock()
            while self.clock() < deadline:
                began, before = self.clock(), self.heard
                try:
                    if shutil.disk_usage(self.path.parent).free < FLOOR:
                        self.log(
                            f"PAUSED: less than {FLOOR / 1024**3:.0f} GiB of disk is free. "
                            "Delete something large; recording resumes by itself."
                        )
                        self.sleep(30)
                        continue
                    interval = self.cycle(pool)
                except FAULTS as e:  # one bad batch must not end the night
                    self.problem(e)
                    self.sleep(10)
                    continue
                self.announce(before)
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


def listed_markets(body):
    """Ticker to market for one market list, empty if the reply has another shape."""
    try:
        return {m["ticker"]: m for m in json.loads(body)["markets"] if "status" in m}
    except SHAPE:
        return {}


def last_timeline(rows):
    """The play timeline of the latest reply that can be read."""
    for _, body in reversed(rows):
        try:
            return list(timeline(json.loads(body)["items"]))
        except SHAPE:
            continue
    return []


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
                try:
                    for e in json.loads(body)["events"]:
                        if str(e["id"]) == event:
                            read_bouts(e, bouts)
                except SHAPE:
                    continue
        elif url.startswith(API + "/markets?"):
            for _, body in rows:
                markets.update(listed_markets(body))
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
    """Stat name to value, empty if the reply has another shape."""
    try:
        groups = json.loads(body)["splits"]["categories"]
        return {s["name"]: s.get("value") for g in groups for s in g["stats"]}
    except SHAPE:
        return {}


def stat_rows(rows):
    return [(t, found) for t, body in rows if (found := counts(body))]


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
        starts, ends, over = round_clock(last_timeline(plays))
        stat_urls = [f"{base}/competitors/{a}/statistics" for a in bout["ids"]]
        stats = [stat_rows(feeds.get(u, [])) for u in stat_urls]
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
                    for m in listed_markets(body).values()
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
    if not bouts:
        return "\n".join([*lines, "NO BOUT DATA RECORDED: ESPN's schedule never arrived"])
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
