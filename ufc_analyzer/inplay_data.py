"""Public, unsigned GET clients. Archives preserve raw responses and local receipt times."""

import json
import shutil
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .data import EVENTS_URL, RESULTS_URL, STATS_URL
from .inplay import ROOT
from .market import name_key

REVISION = "32a944381ee622963a979cc40fa6a9c12d401f4e"
API = "https://external-api.kalshi.com/trade-api/v2"
SERIES = ("KXUFCFIGHT", "KXUFCMOV", "KXUFCMOF", "KXUFCVICROUND", "KXUFCDISTANCE", "KXUFCROUNDS")
SCHEDULE = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"
ESPN = "https://sports.core.api.espn.com/v2/sports/mma/leagues/ufc/events/"
LOCKED = (
    "2027 and later are reserved: scoring them stays locked until the project owner approves "
    "one frozen model and test. Recording a card with scripts/ufc_record.py is allowed."
)


def db():
    ROOT.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(ROOT / "archive.sqlite", timeout=15)
    c.executescript("""
    create table if not exists responses(url text primary key, received real, payload blob);
    create table if not exists snapshots(received real,url text,payload blob);
    create table if not exists markets(ticker text primary key,archive integer,metadata text);
    create table if not exists fights(id text primary key,day text,a text,b text,plays text);
    create table if not exists bars(ticker text,ts integer,bid real,ask real,volume real,primary key(ticker,ts));
    create table if not exists prints(id text primary key,ticker text,ts real,metadata text);
    """)
    return c


def empty_plays(url, payload, received=None):
    """A plays page cached before a card finished (empty, or still running when fetched) is fetched again."""
    if "/plays" not in url:
        return False
    try:
        items = json.loads(payload).get("items")
        if not items or received is None:
            return not items
        plays = [r for r in items if isinstance(r, dict)]
        last = max((stamp(r["wallclock"]) for r in plays if r.get("wallclock") is not None), default=0)
        over = any("fight over" in json.dumps(r).lower() for r in items)
        # shortcut: a feed with no end play stays cached once fetched 6 h after its last play
        return not over and received - last < 6 * 3600
    except (ValueError, AttributeError, TypeError):
        return True


def get(c, url, refresh=False, **params):
    if params:
        url += "?" + urlencode(params)
    if not refresh:
        cached = c.execute("select payload, received from responses where url=?", (url,)).fetchone()
        if cached and not empty_plays(url, *cached):
            return cached[0]
    for attempt in range(6):
        if shutil.disk_usage(ROOT).free < 13 * 1024**3:
            raise OSError("Download stopped to preserve 12 GiB plus SQLite write space")
        time.sleep(0.16)
        try:
            with urlopen(
                Request(url, headers={"User-Agent": "ufc-analyzer/1.0 (research)"}), timeout=60
            ) as response:
                data = response.read()
            received = time.time()
            with c:
                c.execute("replace into responses values(?,?,?)", (url, received, data))
                if refresh:
                    c.execute("insert into snapshots values(?,?,?)", (received, url, data))
            return data
        except (URLError, TimeoutError) as error:
            if attempt == 5:
                raise
            backoff = 2**attempt
            if isinstance(error, HTTPError):
                if error.code not in (408, 429, 500, 502, 503, 504):
                    raise
                wait = error.headers.get("Retry-After", "0")
                try:
                    seconds = (
                        int(wait) if wait.isdigit() else parsedate_to_datetime(wait).timestamp() - time.time()
                    )
                except (TypeError, ValueError):
                    seconds = 0
                backoff = min(max(backoff, seconds), 120)
            time.sleep(backoff)


def fetch():
    with closing(db()) as c:
        for url in (RESULTS_URL, EVENTS_URL, STATS_URL):
            url = url.replace("/main/", f"/{REVISION}/")
            file = ROOT / url.rsplit("/", 1)[1]
            raw = get(c, url, True)
            if not raw.startswith(b"EVENT,"):
                raise ValueError("unexpected CSV schema")
            temp = file.with_suffix(".part")
            temp.write_bytes(raw)
            temp.replace(file)


def stamp(value):
    if isinstance(value, (float, int)):
        return value
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("UTC offset missing")
    return parsed.timestamp()


def timeline(items):
    ordered = sorted(
        (r for r in items if r.get("wallclock") is not None), key=lambda r: stamp(r["wallclock"])
    )
    ids = set()
    for r in ordered:
        ts = stamp(r["wallclock"])
        label = ((r.get("type") or {}).get("text") or r.get("text", "")).lower().strip()
        period = int((r.get("period") or {}).get("number") or 0)
        key = r.get("id") or (ts, label, period)
        if key not in ids:
            ids.add(key)
            yield ts, label, period


def match(c, day, a, b):
    pair = {name_key(a), name_key(b)}
    rows = c.execute("select id,a,b,plays from fights where abs(julianday(day)-julianday(?))<=1", (day,))
    hits = [(key, data) for key, x, y, data in rows if pair == {name_key(x), name_key(y)}]
    if len(pair) != 2 or "" in pair or len(hits) != 1:
        raise ValueError(f"no unique match for {day} {a} {b}")
    return hits[0][0], json.loads(hits[0][1])


def espn(year, refresh=False):
    if year >= 2027:
        raise ValueError(LOCKED)
    with closing(db()) as c:
        result = json.loads(get(c, SCHEDULE, refresh, dates=f"{year}0101-{year}1231", limit=200))
        if len(result["events"]) >= 200:
            raise ValueError("schedule may be truncated")
        for event in result["events"]:
            for fight in event["competitions"]:
                names = [(x.get("athlete") or {}).get("displayName") for x in fight["competitors"]]
                if len(names) != 2 or not all(names):
                    continue
                key = f"{event['id']}/competitions/{fight['id']}"
                plays = []
                page = 1
                while True:
                    try:
                        body = json.loads(get(c, ESPN + key + "/plays", refresh, page=page, limit=1000))
                    except HTTPError as e:
                        if e.code != 404:
                            raise
                        break
                    plays.extend(body["items"])
                    if page >= body.get("pageCount", 1):
                        break
                    page += 1
                with c:
                    c.execute(
                        "replace into fights values(?,?,?,?,?)",
                        (key, event["date"][:10], *names, json.dumps(plays)),
                    )
        print(c.execute("select count(*),sum(plays!='[]') from fights").fetchone())


def pages(c, path, refresh=False, **params):
    seen = set()
    while True:
        result = json.loads(get(c, API + path, refresh, limit=1000, **params))
        yield result
        cursor = result.get("cursor")
        if not cursor:
            return
        if cursor in seen:
            raise ValueError("repeated pagination cursor")
        seen.add(cursor)
        params["cursor"] = cursor


def catalog(refresh=False):
    with closing(db()) as c:
        get(c, API + "/historical/cutoff", True)
        for series in SERIES:
            for history, path in [(1, "/historical/markets"), (0, "/markets")]:
                for page in pages(c, path, refresh, series_ticker=series):
                    with c:
                        for m in page["markets"]:
                            if m["ticker"].startswith(series + "-"):
                                c.execute(
                                    "replace into markets values(?,?,?)",
                                    (m["ticker"], history, json.dumps(m)),
                                )
        print(c.execute("select count(*) from markets").fetchone()[0], "contracts")


def candle(row):
    def value(key):
        side = row.get(key) or {}
        if side.get("close_dollars") is not None:
            return float(side["close_dollars"])
        if side.get("close") is not None:
            raw = side["close"]
            # Historical fixed-point dollar strings coexist with legacy integer cents.
            if (
                isinstance(raw, float)
                and raw <= 1
                and not raw.is_integer()
                or isinstance(raw, str)
                and "." in raw
            ):
                return float(raw)
            return int(float(raw)) / 100

    return (
        int(row["end_period_ts"]),
        value("yes_bid"),
        value("yes_ask"),
        float(row.get("volume_fp", row.get("volume")) or 0),
    )


def collect(c, ticker, start, stop, prints=False):
    (old,) = c.execute("select archive from markets where ticker=?", (ticker,)).fetchone()
    prefix = "/historical" if old else "/series/" + ticker.split("-")[0]
    url = API + prefix + "/markets/" + quote(ticker, safe="") + "/candlesticks"
    bars = json.loads(get(c, url, start_ts=int(start) - 120, end_ts=int(stop) + 60, period_interval=1))
    with c:
        c.executemany(
            "replace into bars values(?,?,?,?,?)", [(ticker, *candle(row)) for row in bars["candlesticks"]]
        )
    if prints:
        for path in ("/historical/trades", "/markets/trades"):
            for page in pages(c, path, ticker=ticker, min_ts=int(start), max_ts=int(stop)):
                with c:
                    for t in page["trades"]:
                        if t["ticker"] == ticker:
                            c.execute(
                                "replace into prints values(?,?,?,?)",
                                (t["trade_id"], ticker, stamp(t["created_time"]), json.dumps(t)),
                            )


def snapshot(ticker, ids=None):
    with closing(db()) as c:
        if ticker.split("-")[0] not in SERIES:
            raise ValueError("expected UFC ticker")
        url = API + "/markets/" + quote(ticker, safe="")
        urls = [url, url + "/orderbook"]
        if ids:
            event, bout, athlete = ids.split(",")
            if not all(x.isdigit() for x in (event, bout, athlete)):
                raise ValueError("numeric ESPN IDs required")
            base = ESPN + event + "/competitions/" + bout
            urls.extend([base + "/plays?limit=1000", base + "/competitors/" + athlete + "/statistics"])
        for resource in urls:
            start = time.monotonic()
            payload = json.loads(get(c, resource, True))
            if resource == url:
                m = payload["market"]
                view = {
                    k: m.get(k)
                    for k in ("ticker", "status", "yes_bid_dollars", "yes_ask_dollars", "updated_time")
                }
                view.update(received=time.time(), request_ms=round((time.monotonic() - start) * 1000))
                tmp = ROOT / "snapshot.tmp"
                tmp.write_text(json.dumps(view))
                tmp.replace(ROOT / "snapshot.json")
            print("recorded", resource)


def depth_history(c, ticker, max_gap=5):
    """Pair book receipts with preceding market states. No interpolation or lookahead."""
    url = API + "/markets/" + quote(ticker, safe="")
    snapshots = c.execute(
        "select received,url,payload from snapshots where url in (?,?) order by received,rowid",
        (url, url + "/orderbook"),
    )
    status = "unknown"
    state_ts = None
    rows = []
    for ts, source, body in snapshots:
        raw = json.loads(body)
        invalid = {"ts": ts, "status": "unavailable"}
        if source == url:
            state_ts = ts
            market = raw["market"]
            status = market["status"] if market["ticker"] == ticker else "unknown"
            if status != "active":
                rows.append(invalid)
            continue
        book = raw.get("orderbook_fp") or {}
        yes = book.get("yes_dollars") or []
        no = book.get("no_dollars") or []
        if not yes or not no or status != "active" or state_ts is None or ts - state_ts > max_gap:
            rows.append(invalid)
            continue
        bid = (
            max(float(p) for p, size in yes if float(size) > 0) if any(float(s) > 0 for _, s in yes) else None
        )
        no_price, qty = max(((float(p), float(q)) for p, q in no if float(q) > 0), default=(0, 0))
        rows.append({"ts": ts, "status": status, "size": qty, "bid": bid, "ask": round(1 - no_price, 6)})
    return rows
