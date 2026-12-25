"""A rehearsal of a whole card night, and the morning-after analysis checked against its truth.

A loopback server stands in for ESPN and Kalshi and the real recorder asks it over HTTP on a fake
clock. It knows who did what, which the real feeds never say.
"""

import importlib.util
import json
import random
import shutil
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit
from urllib.request import ProxyHandler, build_opener

import pytest

from ufc_analyzer import inplay_record as record

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ufc_record_check.py"
spec = importlib.util.spec_from_file_location("ufc_record_check", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

START = datetime(2027, 1, 16, 22, tzinfo=timezone.utc).timestamp()  # 17:00 Eastern
EVENT = "600062421"
STAT_DELAY, PLAY_DELAY = 12, 6  # seconds from an action to the feed showing it
FIELD = check.KINDS
CANCELLED, REPLACED, BOTH_AT_ONCE = 2, 9, 11
# Seconds after START.
ERROR_500, TIMEOUTS, LIMITED, GARBAGE = (1000, 1090), (2400, 2440), (4000, 4060), (5000, 5030)
OUTAGE, RESTART, NAP, FULL_DISK, LOCKED_FILE = (6000, 7200), 9500, 12000, (14500, 14700), 16000
CANCEL_NEWS, REPLACEMENT_NEWS = 3000, 9000


def iso(offset):
    return datetime.fromtimestamp(START + offset, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def within(window, t):
    return window[0] <= t < window[1]


class Night:
    """Thirteen three-round bouts in listed (fight) order, with some of what goes wrong."""

    def __init__(self, faults=True):
        self.now, self.faults, self.sent = START - 3600, faults, []
        self.stop_at = RESTART if faults else None
        self.nap_at = NAP if faults else None
        dice = random.Random(16)
        self.bouts = []
        slots = list(range(13))
        slots[5], slots[6] = 6, 5  # fought in the other order
        for i in range(13):
            begin = 900 + 1500 * slots[i]  # the first bout starts 15 minutes late
            rounds = [(begin + 360 * n, begin + 360 * n + 300) for n in range(3)]
            fighters = [
                (f"{i + 1}1", f"Al{'a' * i} Ray{'e' * i}"),
                (f"{i + 1}2", f"Bo{'o' * i} Kim{'i' * i}"),
            ]
            events = []
            for a, _ in rounds:
                for k, at in enumerate(range(a + 30, a + 270, 45)):
                    kind = dice.choice(list(FIELD))
                    events.append((at + dice.randrange(10), kind, dice.randrange(2)))
                    if kind == "takedown":
                        events.append((events[-1][0], "takedown attempt", events[-1][2]))
                    if i == BOTH_AT_ONCE and k == 0:
                        events += [(a + 250, "knockdown", 0), (a + 251, "knockdown", 1)]
            self.bouts.append(
                {
                    "cid": str(401000 + i),
                    "segment": 7200 * min(i // 4, 2),
                    "rounds": [] if i == CANCELLED and faults else rounds,
                    "over": rounds[-1][1],
                    "fighters": fighters,
                    "events": sorted(events),
                }
            )
        self.last = max(b["over"] for b in self.bouts)

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        t = self.now - START
        if self.nap_at is not None and t >= self.nap_at:
            self.nap_at = None
            self.now += 600  # the Mac slept
        if self.stop_at is not None and t >= self.stop_at:
            self.stop_at = None
            raise KeyboardInterrupt

    def fighters(self, i, t):
        fighters = list(self.bouts[i]["fighters"])
        if self.faults and i == REPLACED and t >= REPLACEMENT_NEWS:
            fighters[1] = ("999", "Cal Stand")
        return fighters

    def scoreboard(self, t):
        comps = []
        for i, b in enumerate(self.bouts):
            if not b["rounds"]:
                state = ("STATUS_CANCELED", "post") if t >= CANCEL_NEWS else ("STATUS_SCHEDULED", "pre")
            elif t >= b["over"]:
                state = "STATUS_FINAL", "post"
            elif t >= b["rounds"][0][0] - 90:
                state = "STATUS_IN_PROGRESS", "in"
            else:
                state = "STATUS_SCHEDULED", "pre"
            comps.append(
                {
                    "id": b["cid"],
                    "date": iso(b["segment"]),
                    "status": {"type": {"name": state[0], "state": state[1]}},
                    "competitors": [{"id": a, "athlete": {"displayName": n}} for a, n in self.fighters(i, t)],
                }
            )
        state = "pre" if t < 800 else "post" if t >= self.last else "in"
        event = {"id": EVENT, "name": "Rehearsal card", "date": iso(0), "competitions": comps}
        event["status"] = {"type": {"name": "STATUS_" + state.upper(), "state": state}}
        return {"events": [event]}

    def plays(self, b, t):
        rows = []
        for n, (a, z) in enumerate(b["rounds"], 1):
            rows += [(a, "Round Start", n), (z, "Round End", n)]
        for at, kind, _ in b["events"] if b["rounds"] else []:
            rows.append((at, kind.title(), sum(at >= a for a, _ in b["rounds"])))
        if b["rounds"]:
            rows.append((b["over"], "Fight Over", 3))
        return {
            "pageCount": 1,
            "items": [
                {
                    "id": f"{b['cid']}-{at}-{kind}",
                    "wallclock": iso(at),
                    "type": {"text": kind},
                    "period": {"number": n},
                }
                for at, kind, n in sorted(rows)
                if at + PLAY_DELAY <= t
            ],
        }

    def statistics(self, i, athlete, t):
        b = self.bouts[i]
        corner = [a for a, _ in self.fighters(i, t)].index(athlete)
        seen = [kind for at, kind, who in b["events"] if who == corner and at + STAT_DELAY <= t]
        active = [min(t, z) - a for a, z in b["rounds"] if t > a]
        stats = [{"name": field, "value": float(seen.count(kind))} for kind, field in FIELD.items()]
        stats.append({"name": "sigStrikesLanded", "value": float(sum(active) // 10)})
        clock = max(min(t, z) for a, z in b["rounds"] if t >= a)
        stats.append({"name": "wallclock", "value": START + clock // 5 * 5})
        return {"splits": {"categories": [{"stats": stats}]}}

    def markets(self, t, url):
        rows = []
        for i, b in enumerate(self.bouts):
            versions = [(self.bouts[i]["fighters"], "")]
            if self.faults and i == REPLACED and t >= REPLACEMENT_NEWS:
                versions.append((self.fighters(i, t), "X"))
            for fighters, suffix in versions:
                (_, x), (_, y) = fighters
                event = f"KXUFCFIGHT-27JAN16{b['cid']}{suffix}"
                closed = (b["rounds"] and t >= b["over"]) or suffix != versions[-1][1]
                closed |= not b["rounds"] and t >= CANCEL_NEWS
                for name in (x, y):
                    rows.append(
                        {
                            "ticker": f"{event}-{name[:2].upper()}",
                            "event_ticker": event,
                            "yes_sub_title": name,
                            "rules_primary": f"If {name} wins the {x} vs {y} professional MMA fight originally "
                            "scheduled for Jan 16, 2027, then the market resolves to Yes.",
                            "status": "finalized" if closed else "active",
                        }
                    )
        query = parse_qs(urlsplit(url).query)
        if "status" in query:
            rows = [m for m in rows if m["status"] == "active"]
        if "tickers" in query:
            rows = [m for m in rows if m["ticker"] in query["tickers"][0].split(",")]
        return {"markets": rows, "cursor": ""}

    def answer(self, url):
        """(status, headers, body), or None to hang up without a reply."""
        t = self.now - START
        self.sent.append((self.now, url))
        if self.faults:
            if within(OUTAGE, t):
                return None
            if within(ERROR_500, t) and "/plays" in url:
                return 500, {}, b"error"
            if within(TIMEOUTS, t) and "/statistics" in url:
                time.sleep(0.4)
            if within(LIMITED, t) and "kalshi" in url:
                return 429, {"Retry-After": "30"}, b"slow down"
            if within(GARBAGE, t) and "scoreboard" in url:
                return 200, {}, b"<html>sign in to the hotel Wi-Fi</html>"
        if "scoreboard" in url:
            body = self.scoreboard(t)
        elif "/competitions/" in url:
            cid = url.split("/competitions/")[1].split("/")[0]
            i = int(cid) - 401000
            b = self.bouts[i]
            if "/plays" in url:
                body = self.plays(b, t)
            else:
                athlete = url.split("/competitors/")[1].split("/")[0]
                gone = athlete not in [a for a, _ in self.fighters(i, t)]
                if gone or not b["rounds"] or t < b["rounds"][0][0]:
                    return 404, {}, b"no statistics"
                body = self.statistics(i, athlete, t)
        elif url.endswith("/orderbook"):
            body = {"orderbook_fp": {"yes_dollars": [["0.40", "5"]], "no_dollars": [["0.55", "4"]]}}
        elif "/markets" in url:
            body = self.markets(t, url)
        else:
            body = {"id": EVENT}
        return 200, {}, json.dumps(body).encode()


def serve(night, patch):
    """Point the recorder's own fetch at a loopback server, with a timeout short enough to rehearse."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            reply = night.answer(parse_qs(urlsplit(self.path).query)["u"][0])
            if reply is None:
                self.close_connection = True
                return
            code, headers, body = reply
            try:
                self.send_response(code)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # the recorder gave up waiting

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    opener = build_opener(ProxyHandler({}))
    local = f"http://127.0.0.1:{server.server_port}/?u="
    patch.setattr(
        record,
        "urlopen",
        lambda request, timeout: opener.open(local + quote(request.full_url, safe=""), timeout=0.2),
    )
    return server


def rehearse(night, path):
    """Run the recorder through the night as the start command would, restart included."""
    log = []
    with pytest.MonkeyPatch.context() as patch:
        usage = shutil._ntuple_diskusage
        patch.setattr(
            record.shutil,
            "disk_usage",
            lambda _: usage(
                1, 0, 0 if night.faults and within(FULL_DISK, night.now - START) else 2 * record.FLOOR
            ),
        )
        server = serve(night, patch)
        try:
            card = record.next_card(now=night.now)

            def start():
                recorder = record.Recorder(card, path, clock=night.clock, sleep=night.sleep, log=log.append)
                real, locked = recorder.save, []

                def save(results):
                    if night.faults and not locked and night.now - START >= LOCKED_FILE:
                        locked.append(True)
                        raise sqlite3.OperationalError("database is locked")
                    return real(results)

                recorder.save = save
                return recorder

            recorder = start()
            try:
                recorder.run()
            except KeyboardInterrupt:
                recorder.close()
                night.now += 60  # the founder runs the command again
                recorder = start()
                recorder.run()
            recorder.close()
        finally:
            server.shutdown()
            server.server_close()
    return log


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    world, path = Night(), tmp_path_factory.mktemp("rehearsal") / f"card-{EVENT}.sqlite"
    log = rehearse(world, path)
    return world, path, log


def test_the_recorder_gets_through_the_whole_night(night):
    world, path, log = night
    assert world.stop_at is None and world.nap_at is None  # both happened
    assert world.last + record.LINGER <= world.now - START < world.last + record.LINGER + 120
    times = sorted({t - START for t, _, _ in record.observations(path)})
    # The only silences are the ones forced on it: outage, sleep, full disk (and the 60 s restart).
    silent = [(a, b) for a, b in pairwise(times) if b - a > 90 and a > 900]
    assert [round(a, -3) for a, b in silent] == [6000, 12000, 14000], silent
    assert any("database is locked" in line for line in log)
    assert any("PAUSED" in line for line in log) and any("receiving again" in line for line in log)
    span = world.now - START + record.EARLY
    assert len([1 for t, _ in world.sent if t >= START - record.EARLY]) / span <= record.RATE
    text = record.summary(path)
    assert f"{world.bouts[CANCELLED]['fighters'][0][1]} vs" in text and "cancelled or removed" in text
    bouts = {b["id"].split("/")[-1]: b for b in record.analyse(path)}
    swapped = [bouts[world.bouts[i]["cid"]] for i in (5, 6)]
    assert swapped[1]["over"] < swapped[0]["over"]
    replaced = bouts[world.bouts[REPLACED]["cid"]]
    assert "Cal Stand" in replaced["bout"]["names"] and len(replaced["feeds"]["books"]) == 2
    assert (
        min(len(replaced["receipts"][u]) for u in replaced["feeds"]["stats"] + replaced["feeds"]["books"])
        > 100
    )


def test_the_analysis_agrees_with_what_really_happened(night):
    world, path, _ = night
    found = {b["name"]: b for b in check.analyse(path)}
    assert len(found) == 12
    assigned = wrong = total = 0
    for i, truth in enumerate(world.bouts):
        names = [n for _, n in world.fighters(i, world.last)]
        got = found.get(" vs ".join(names))
        if not got:
            continue
        for kind, rows in got["kinds"].items():
            real = {}
            for at, k, who in truth["events"]:
                if k == kind:
                    real.setdefault(START + at, set()).add(names[who])
            assert len(rows) == sum(k == kind for _, k, _ in truth["events"])
            for at, who, _ in rows:
                total += 1
                assigned += bool(who)
                wrong += bool(who) and real[at] != {who}
    assert wrong == 0 and assigned / total > 0.6, (wrong, assigned, total)
    last = found[" vs ".join(n for _, n in world.bouts[12]["fighters"])]
    rows = [r for group in last["kinds"].values() for r in group]
    assert all(who for _, who, _ in rows)  # an untroubled bout is fully assigned
    lags = [seen - at for at, _, seen in rows]
    assert STAT_DELAY <= min(lags) and max(lags) <= STAT_DELAY + 6
    assert last["rounds_changed"] == 3 and last["wall_moves"] > 50
    both = found[" vs ".join(n for _, n in world.bouts[BOTH_AT_ONCE]["fighters"])]
    assert sum(who is None for _, who, _ in both["kinds"]["knockdown"]) >= 6
    text = check.report(path)
    for line in (
        "1. Do fighter statistics change during rounds? YES",
        "`wallclock` statistic move during rounds? YES",
        "Stretches with nothing received at all: ",
        "BOUTS WITH GAPS",
    ):
        assert line in text, text


def test_statistics_that_only_move_at_the_break_are_reported_as_such(tmp_path):
    path = tmp_path / "card.sqlite"
    base = f"{record.ESPN}{EVENT}/competitions/1"
    night = Night(faults=False)
    bout = dict(night.bouts[0], events=[(930, "knockdown", 0), (960, "knockdown", 1)])
    board = night.scoreboard(0)
    board["events"][0]["competitions"] = board["events"][0]["competitions"][:1]
    board["events"][0]["competitions"][0]["id"] = "1"
    rows = [
        (record.scoreboard_url(START), 800, board),
        (base + "/plays?limit=1000", 2000, night.plays(bout, 3000)),
    ]
    for athlete in ("11", "12"):
        for at, count in ((901, 0), (1100, 0), (1210, 1)):
            stats = [{"name": "knockDowns", "value": count}]
            body = {"splits": {"categories": [{"stats": stats}]}}
            rows.append((f"{base}/competitors/{athlete}/statistics", at, body))
    c = record.connect(path)
    with c:
        for url, at, body in rows:
            c.execute(
                "insert into responses(received,url,hash,body) values(?,?,'x',?)",
                (START + at, url, record.zlib.compress(json.dumps(body).encode())),
            )
    c.close()
    (got,) = check.analyse(path)
    assert got["in_round"] == 0 and got["at_break"] == 2
    assert [who for _, who, _ in got["kinds"]["knockdown"]] == [None, None]
    assert "during rounds? NO" in check.report(path)


def test_assignment_rules():
    one = [(112, "A", 1)]
    assert check.assign([100], one) == [(100, "A", 112)]
    assert check.assign([100, 103], [(112, "A", 1), (112.5, "B", 1)]) == [(100, None, 112), (103, None, 112)]
    # Two waiting and only one rise: it cannot be told whose it was.
    assert check.assign([100, 103], one) == [(100, None, 112), (103, None, None)]
    assert check.assign([100], [(900, "A", 1)]) == [(100, None, None)]
    assert check.assign([], one) == []


def test_help_and_a_missing_file(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ufc_record_check.py", "nowhere.sqlite"])
    with pytest.raises(SystemExit):
        check.main()
    assert "no recording at nowhere.sqlite" in capsys.readouterr().err
