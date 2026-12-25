"""Bind reviewed YES contracts to ESPN competition IDs and historical predictions."""

import csv
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError

from .inplay import ROOT
from .inplay_data import LOCKED, SERIES, collect, db, depth_history, match, stamp, timeline
from .inplay_replay import DELAYS, run, summary
from .inplay_training import save
from .market import name_key

FIELDS = [
    "date",
    "a",
    "b",
    "event_ticker",
    "ticker",
    "target",
    "available_1",
    "available_2",
    "available_3",
    "available_4",
]
TARGETS = {
    "KXUFCFIGHT": {"a", "b"},
    "KXUFCMOV": {s + "_" + m for s in ("a", "b") for m in ("sub", "ko", "decision")},
    "KXUFCMOF": {"sub", "ko", "decision"},
    "KXUFCDISTANCE": {"distance"},
    "KXUFCVICROUND": {f"{s}_round_{n}" for s in ("a", "b") for n in range(1, 6)},
    "KXUFCROUNDS": {f"round_{n}" for n in range(1, 6)},
}


def contract_day(event):
    token = re.search(r"-(\d{2}[A-Z]{3}\d{2})", event)
    return datetime.strptime(token[1], "%y%b%d").date() if token else None


SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def name_words(name):
    return [w for w in map(name_key, name.split()) if w and w not in SUFFIXES]


def variant(x, y):
    """One person written two ways: added middle names or suffix, or a shortened first name.

    The surname must agree. Transliterations, nicknames and reversed name order never match.
    """
    short, full = sorted((name_words(x), name_words(y)), key=len)
    if len(short) < 2 or short[-1] != full[-1]:
        return False
    first, longer = sorted((short[0], full[0]), key=len)
    if first != longer and not (len(first) >= 3 and longer.startswith(first)):
        return False
    middle = iter(full[1:-1])
    return all(word in middle for word in short[1:-1])


def sides_of(labels, a, b):
    """The corner of each YES label, or None unless exactly one reading is safe.

    Both names exact, else one exact (it fixes the bout) and the other a variant.
    """
    readings = []
    for order in (("a", "b"), ("b", "a")):
        names = [a if side == "a" else b for side in order]
        exact = [name_key(label) == name_key(name) for label, name in zip(labels, names)]
        if all(exact):
            return order
        if any(exact) and all(e or variant(x, n) for e, x, n in zip(exact, labels, names)):
            readings.append(order)
    return readings[0] if len(readings) == 1 else None


def winner_pair(markets, a, b, day):
    """Verify both YES clauses without consulting prices or settlement."""
    if len(markets) != 2 or len({name_key(a), name_key(b)}) != 2:
        return {}
    event = markets[0].get("event_ticker", "")
    scheduled = contract_day(event)
    if not event.startswith("KXUFCFIGHT-") or scheduled != date.fromisoformat(day):
        return {}
    when = scheduled.strftime("%b %d, %Y").replace(" 0", " ")
    labels = [" ".join((m.get("yes_sub_title") or "").split()) for m in markets]
    sides = sides_of(labels, a, b)
    if not sides or not name_key(a) or not name_key(b):
        return {}
    pair = {}
    for m, label, side in zip(markets, labels, sides):
        ticker = m.get("ticker", "")
        if m.get("event_ticker") != event or not ticker.startswith(event + "-"):
            return {}
        rule = " ".join((m.get("rules_primary") or "").split())
        opponents = [labels, [s.split()[-1] for s in labels]]
        if not any(
            rule == f"If {label} wins the {x} vs {y} professional MMA fight originally scheduled for "
            f"{when}, then the market resolves to Yes."
            for x, y in opponents + [p[::-1] for p in opponents]
        ):
            return {}
        pair[ticker] = side
    return pair if len(pair) == 2 else {}


def winners():
    """Produce a conservative winner-only mapping and preserve all exclusions."""
    with closing(db()) as c:
        events = defaultdict(list)
        for (raw,) in c.execute("select metadata from markets where ticker like 'KXUFCFIGHT-26%'"):
            m = json.loads(raw)
            events[m["event_ticker"]].append(m)
        forecasts = {}
        for r in json.loads((ROOT / "rounds.json").read_text()):
            forecasts[r["date"], frozenset(map(name_key, (r["a"], r["b"])))] = r["a"], r["b"]
        card = defaultdict(list)
        for (day, _), pair in forecasts.items():
            card[day].append(pair)
        approved = defaultdict(list)
        excluded = {}
        found = []
        for event, markets in sorted(events.items()):
            labels = [m.get("yes_sub_title") or "" for m in markets]
            names = frozenset(map(name_key, labels))
            day = contract_day(event).isoformat()
            if (day, names) in forecasts:
                found.append((False, event, markets, day, forecasts[day, names]))
                continue
            near = [p for p in card[day] if len(labels) == 2 and sides_of(labels, *p)]
            if len(near) == 1:
                found.append((True, event, markets, day, near[0]))
            else:
                excluded[event] = f"unmapped: {' vs '.join(labels)} matches no one forecast fight on date"
        # Exact names first, so a name variant can never displace an exact mapping.
        for loose, event, markets, day, (a, b) in sorted(found, key=lambda f: f[:2]):
            sides = winner_pair(markets, a, b, day)
            if not sides:
                excluded[event] = "unverified wording or duplicate side"
                continue
            try:
                key, _ = match(c, day, a, b)
                rows = [
                    {
                        "date": day,
                        "a": a,
                        "b": b,
                        "event_ticker": event,
                        "ticker": t,
                        "target": s,
                        "espn_id": key,
                    }
                    for t, s in sides.items()
                ]
                for row in rows:
                    binding(c, row)
            except ValueError as error:
                excluded[event] = str(error)
                continue
            if loose and key in approved:
                excluded[event] = "unmapped: another event already maps this fight"
                continue
            approved[key].extend(rows)
        count = 0
        tmp = ROOT / "winners.tmp"
        with tmp.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS + ["espn_id"])
            writer.writeheader()
            for rows in approved.values():
                if len(rows) != 2:
                    for row in rows:
                        excluded[row["event_ticker"]] = "multiple events"
                    continue
                writer.writerows(rows)
                count += 1
        tmp.replace(ROOT / "winners.csv")
        save(ROOT / "exclusions.json", excluded)
        print(count, "mapped fights of", len(forecasts), "forecast fights")


def candidates():
    """Conservative shortlist only. Never infer YES direction from result."""
    with closing(db()) as c:
        fights = c.execute("select id,day,a,b from fights").fetchall()
        with (ROOT / "candidates.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS + ["title", "yes_label", "espn_id"])
            writer.writeheader()
            for ticker, metadata in c.execute("select ticker,metadata from markets order by ticker"):
                market = json.loads(metadata)
                event = market["event_ticker"]
                day = contract_day(event)
                if not day:
                    continue
                title = market.get("title", "")
                subtitle = market.get("yes_sub_title", "")
                text = name_key(f"{title} {subtitle} {market.get('rules_primary', '')}")
                for key, scheduled, a, b in fights:
                    if abs((day - date.fromisoformat(scheduled)).days) > 1:
                        continue
                    if not all(name_key(person.split()[-1]) in text for person in [a, b]):
                        continue
                    first, second = sorted([a, b])
                    writer.writerow(
                        {
                            "date": scheduled,
                            "a": first,
                            "b": second,
                            "event_ticker": event,
                            "ticker": ticker,
                            "title": title,
                            "yes_label": subtitle,
                            "espn_id": key,
                        }
                    )


def probability(row, target):
    p = row["prob"]
    if target in p:
        return p[target]
    if target == "distance":
        target = "decision"
    if target in ("sub", "ko", "decision"):
        return p["a_" + target] + p["b_" + target]
    n = target.split("_")[-1]
    if n not in row["finish_mass"]:
        return None
    mass = row["finish_mass"][n]
    if target.startswith("round_"):
        return mass
    side = target[0]
    return mass * (p[side + "_ko"] + p[side + "_sub"]) / (1 - p["a_decision"] - p["b_decision"])


def fight_clock(items, key):
    plays = list(timeline(items))
    starts = {n: t for t, k, n in plays if k == "round start"}
    end = next((t for t, k, _ in plays if k == "fight over"), None)
    if not end or 1 not in starts or end <= starts[1]:
        raise ValueError("missing fight clock " + key)
    return starts, end


def binding(c, r):
    ticker = r["ticker"]
    series = ticker.split("-")[0]
    if series not in SERIES or r["target"] not in TARGETS[series]:
        raise ValueError("wrong target " + ticker)
    hit = c.execute("select metadata from markets where ticker=?", (ticker,)).fetchone()
    if not hit:
        raise ValueError("unknown contract " + ticker)
    m = json.loads(hit[0])
    if m["ticker"] != ticker or m["event_ticker"] != r["event_ticker"]:
        raise ValueError("event mismatch " + ticker)
    if series == "KXUFCFIGHT":
        rows = c.execute("select metadata from markets where ticker glob ?", (r["event_ticker"] + "-*",))
        pair = winner_pair([json.loads(row[0]) for row in rows], r["a"], r["b"], r["date"])
        if pair.get(ticker) != r["target"]:
            raise ValueError("unverified YES side or wording " + ticker)
    key, items = match(c, r["date"], r["a"], r["b"])
    if r.get("espn_id") and key != r["espn_id"]:
        raise ValueError("ESPN identifier mismatch")
    starts, end = fight_clock(items, key)
    day = contract_day(r["event_ticker"]) or datetime.fromtimestamp(starts[1], timezone.utc).date()
    if abs((date.fromisoformat(r["date"]) - day).days) > 1:
        raise ValueError("wrong contract date " + ticker)
    return series, m, key, starts, end


def read_books(c, ticker):
    rows = c.execute("select ts,bid,ask,volume from bars where ticker=? order by ts", (ticker,))
    return [{"ts": ts, "bid": b, "ask": a, "size": vol, "status": "active"} for ts, b, a, vol in rows]


def methods(since=None, limit=None):
    fights = markets = added = skipped = 0
    seen = set()
    ticker = None
    try:
        with closing(db()) as c:
            events = defaultdict(lambda: defaultdict(list))
            for (raw,) in c.execute("select metadata from markets where ticker like 'KXUFCFIGHT-%'"):
                m = json.loads(raw)
                event = m["event_ticker"]
                events[contract_day(event)][event].append(m)
            rows = c.execute(
                "select id,day,a,b,plays from fights where day>=? and plays!='[]' order by day desc,id",
                (since.isoformat() if since else "",),
            )
            for key, day, a, b, raw in rows:
                if fights == limit:
                    break
                day = date.fromisoformat(day)
                pairs = []
                for offset in (0, -1, 1):
                    scheduled = day + timedelta(days=offset)
                    for group in events.get(scheduled, {}).values():
                        if pair := winner_pair(group, a, b, scheduled.isoformat()):
                            pairs.append(pair)
                if len(pairs) != 1:
                    continue
                try:
                    starts, end = fight_clock(json.loads(raw), key)
                except ValueError:
                    continue
                suffix = next(iter(pairs[0])).split("-")[1]
                tickers = c.execute(
                    "select ticker from markets where ticker like ? order by ticker",
                    (f"KXUFCMOV-{suffix}-%",),
                ).fetchall()
                if not tickers:
                    continue
                fights += 1
                for (ticker,) in tickers:
                    if ticker in seen:
                        continue
                    seen.add(ticker)
                    markets += 1
                    count = "select count(*) from bars where ticker=?"
                    if c.execute(count, (ticker,)).fetchone()[0]:
                        skipped += 1
                        continue
                    collect(c, ticker, starts[1], end)
                    added += c.execute(count, (ticker,)).fetchone()[0]
    except HTTPError as error:
        print(f"Stopped at {ticker} with HTTP {error.code}")
        status = 1
    else:
        status = 0
    print(f"{fights} fights, {markets} markets, {added} bars added, {skipped} skipped")
    return status


def replay(download=False, prints=False, order=0, strict=False, depth=False, books=None):
    """books: an exported X.books.sqlite to read depth from instead of the archive."""
    if books and not (depth and Path(books).is_file()):
        raise ValueError(f"a recorded books file needs depth and must exist: {books}")
    recorded = Path(books).resolve().as_uri() + "?mode=ro" if books else None
    with closing(db()) as c, closing(sqlite3.connect(recorded or ":memory:", uri=True)) as source:
        groups = defaultdict(list)
        by_fight = defaultdict(list)
        quotes = {}
        if (ROOT / "rounds.json").exists():
            for r in json.loads((ROOT / "rounds.json").read_text()):
                by_fight[r["date"], r["a"], r["b"]].append(r)
        pbp = defaultdict(list)
        if (ROOT / "risk.json").exists():
            for r in json.loads((ROOT / "risk.json").read_text()):
                pbp[r["fight"]].append(r)
        audit = []
        with (ROOT / "contracts.csv").open() as file:
            for r in csv.DictReader(file):
                ticker, target = r["ticker"], r["target"]
                if r["date"] >= "2027":
                    raise ValueError(LOCKED)
                if ticker in quotes:
                    raise ValueError("repeated mapping " + ticker)
                series, m, key, starts, end = binding(c, r)
                if download:
                    collect(c, ticker, starts[1], end, prints)
                if depth:
                    quotes[ticker] = depth_history(source if books else c, ticker)
                else:
                    quotes[ticker] = read_books(c, ticker)
                audit.append(
                    {"ticker": ticker, "fight": key, "quotes": len(quotes[ticker]), "predictions": 0}
                )
                if m.get("result") not in ("yes", "no"):
                    audit[-1]["excluded"] = "unsettled or void"
                    continue
                base = {
                    "ticker": ticker,
                    "day": r["date"],
                    "fight": key,
                    "stop": end,
                    "y": int(m["result"] == "yes"),
                }
                if series == "KXUFCMOF" and target == "sub" and not strict:
                    for point in pbp[key]:
                        if starts[1] <= point["ts"] < end:
                            groups["PBP_submission"].append(dict(base, p=point["p"], ts=point["ts"]))
                            audit[-1]["predictions"] += 1
                group = series
                if series in ("KXUFCMOV", "KXUFCMOF"):
                    group += "_" + target.split("_")[-1]
                for row in by_fight[r["date"], r["a"], r["b"]]:
                    n = row["n"]
                    known = r.get("available_" + str(n))
                    if n + 1 not in starts or (strict and not known):
                        continue
                    ts = starts[n + 1]
                    if known:
                        ts = max(ts, stamp(known))
                    p = probability(row, target)
                    if p is None or ts >= end:
                        continue
                    groups[group].append(dict(base, p=p, ts=ts))
                    audit[-1]["predictions"] += 1
        suffix = ("_depth" if depth else "") + ("_strict" if strict else "")
        coverage = ROOT / f"coverage{suffix}.json"
        save(coverage, audit)
        output = ROOT / f"scenarios{suffix}.json"
        if not groups or not any(quotes.values()):
            reason = f"missing signals or quote data, inspect {coverage}"
            save(output, {"warning": reason, "no_trade": summary([])})
            raise ValueError(reason)
        result = {
            "warning": (
                "Recorded top-of-book scenarios. Fills remain hypothetical. "
                if depth
                else "Minute-close scenarios only. Volume proxies depth. No intraminute suspension or execution evidence. "
            )
            + (
                "Receipt times required."
                if strict
                else "Next round start and event clocks proxy publication."
            ),
            "no_trade": summary([]),
        }
        for group, signals in groups.items():
            result[group] = {
                d: run(signals, quotes, d, order=min(order, d), ttl=5 if depth else 59) for d in DELAYS
            }
        save(output, result)
        return result
