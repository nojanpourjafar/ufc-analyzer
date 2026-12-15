"""Bind reviewed YES contracts to ESPN competition IDs and historical predictions."""

import csv
import json
import re
from collections import defaultdict
from datetime import date, datetime, timezone

from .inplay import ROOT
from .inplay_data import SERIES, collect, db, depth_history, match, stamp, timeline
from .inplay_replay import DELAYS, run, summary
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


def candidates():
    """Conservative shortlist only. Never infer YES direction from result."""
    c = db()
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
            text = name_key(f"{title} {subtitle}")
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
    key, items = match(c, r["date"], r["a"], r["b"])
    if r.get("espn_id") and key != r["espn_id"]:
        raise ValueError("ESPN identifier mismatch")
    plays = list(timeline(items))
    starts = {n: t for t, k, n in plays if k == "round start"}
    end = next((t for t, k, _ in plays if k == "fight over"), None)
    if not end or 1 not in starts or end <= starts[1]:
        raise ValueError("missing fight clock " + key)
    day = contract_day(r["event_ticker"]) or datetime.fromtimestamp(starts[1], timezone.utc).date()
    if abs((date.fromisoformat(r["date"]) - day).days) > 1:
        raise ValueError("wrong contract date " + ticker)
    return series, m, key, starts, end


def read_books(c, ticker):
    rows = c.execute("select ts,bid,ask,volume from bars where ticker=? order by ts", (ticker,))
    return [{"ts": ts, "bid": b, "ask": a, "size": vol, "status": "active"} for ts, b, a, vol in rows]


def replay(download=False, prints=False, order=0, strict=False, depth=False):
    c = db()
    groups = defaultdict(list)
    by_fight = defaultdict(list)
    books = {}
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
            if ticker in books:
                raise ValueError("repeated mapping " + ticker)
            series, m, key, starts, end = binding(c, r)
            if download:
                collect(c, ticker, starts[1], end, prints)
            books[ticker] = depth_history(c, ticker) if depth else read_books(c, ticker)
            audit.append({"ticker": ticker, "fight": key, "quotes": len(books[ticker]), "predictions": 0})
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
    (ROOT / "coverage.json").write_text(json.dumps(audit, indent=2))
    if not groups or not any(books.values()):
        raise ValueError("missing signals or quote data, inspect coverage.json")
    result = {
        "warning": (
            "Recorded top-of-book scenarios. Fills remain hypothetical. "
            if depth
            else "Minute-close scenarios only. Volume proxies depth. No intraminute suspension or execution evidence. "
        )
        + ("Receipt times required." if strict else "Next round start and event clocks proxy publication."),
        "no_trade": summary([]),
    }
    for group, signals in groups.items():
        result[group] = {
            d: run(signals, books, d, order=min(order, d), ttl=5 if depth else 59) for d in DELAYS
        }
    (ROOT / "scenarios.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    return result
