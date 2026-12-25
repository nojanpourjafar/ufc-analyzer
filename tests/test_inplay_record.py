"""A whole card on a fake clock, with responses shaped like the live ESPN and Kalshi feeds."""

import csv
import importlib.util
import json
import shutil
import signal
import sqlite3
import subprocess
import sys
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from ufc_analyzer import inplay_data as data
from ufc_analyzer import inplay_markets as markets
from ufc_analyzer import inplay_record as record

START = datetime(2026, 5, 2, 22, tzinfo=timezone.utc).timestamp()
EVENT = "600000001"
# (competition, fighters, round starts and ends in seconds after START, fight over)
BOUTS = [
    ("1", ("Al Ray", "Bo Kim"), [(60, 360), (420, 720)], 720),
    ("2", ("Cy Dee", "Ed Fox"), [(900, 1200), (1260, 1560)], 1560),
    ("3", ("Gus Hall", "Ian Jay"), [], None),  # cancelled before the card
]
PUBLISH = 20  # seconds after a round ends before its stats appear


def iso(offset):
    return datetime.fromtimestamp(START + offset, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class World:
    def __init__(self, bouts=BOUTS):
        self.now = START - 3600
        self.requests = 0
        self.stop_at = None
        self.bouts = bouts
        self.last = max(over for *_, over in bouts if over)
        self.sent = []  # (time, url) of every request

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        if self.stop_at is not None and self.now - START >= self.stop_at:
            self.stop_at = None
            raise KeyboardInterrupt

    def state(self, rounds, over, t):
        if not rounds:
            return {"name": "STATUS_CANCELED", "state": "post"}
        state = "pre" if t < rounds[0][0] - 30 else "post" if t >= over else "in"
        return {"name": "STATUS_" + state.upper(), "state": state}

    def get(self, url):
        self.requests += 1
        self.sent.append((self.now, url))
        t = self.now - START
        if self.bouts is BOUTS and 450 <= t < 480:
            raise URLError("network down")
        if "scoreboard" in url:
            comps = [
                {
                    "id": cid,
                    "date": iso(0),
                    "status": {"type": self.state(rounds, over, t)},
                    "competitors": [
                        {"id": f"{cid}{i}", "athlete": {"displayName": name}} for i, name in enumerate(names)
                    ],
                }
                for cid, names, rounds, over in self.bouts
            ]
            state = "pre" if t < 0 else "post" if t >= self.last else "in"
            event = {"id": EVENT, "name": "Test card", "date": iso(0), "competitions": comps}
            event["status"] = {"type": {"name": "STATUS_" + state.upper(), "state": state}}
            return json.dumps({"events": [event]}).encode()
        if "/competitions/" in url:
            cid = url.split("/competitions/")[1].split("/")[0]
            _, _, rounds, over = self.bouts[int(cid) - 1]
            if "/plays" in url:
                plays = [(over, "Fight Over", len(rounds))] if rounds else []
                for n, (begin, end) in enumerate(rounds, 1):
                    plays += [(begin, "Round Start", n), (end, "Round End", n)]
                items = [
                    {
                        "id": f"{cid}-{n}-{k}",
                        "wallclock": iso(ts),
                        "type": {"text": k},
                        "period": {"number": n},
                    }
                    for ts, k, n in plays
                    if ts <= t
                ]
                return json.dumps({"items": items, "pageCount": 1}).encode()
            if not rounds or t < rounds[0][0]:
                raise HTTPError(url, 404, "no statistics yet", {}, None)
            done = sum(t >= end + PUBLISH for _, end in rounds)
            stats = [{"name": "sigStrikesLanded", "value": 10.0 * done}]
            return json.dumps({"$ref": url, "splits": {"categories": [{"stats": stats}]}}).encode()
        if url.endswith("/orderbook"):
            book = {"yes_dollars": [["0.4000", "50"]], "no_dollars": [["0.5500", "40"]]}
            return json.dumps({"orderbook_fp": book}).encode()
        rows = []
        for cid, (a, b), rounds, over in [x for x in self.bouts if x[2]]:
            event = f"KXUFCFIGHT-26MAY02{cid}"
            for name in (a, b):
                rule = (
                    f"If {name} wins the {a} vs {b} professional MMA fight originally scheduled for "
                    "May 2, 2026, then the market resolves to Yes."
                )
                rows.append(
                    {
                        "ticker": f"{event}-{name[:2].upper()}",
                        "event_ticker": event,
                        "yes_sub_title": name,
                        "rules_primary": rule,
                        "status": "finalized" if t >= over else "active",
                    }
                )
        if "status=open" in url:
            rows = [m for m in rows if m["status"] == "active"]
        return json.dumps({"markets": rows, "cursor": ""}).encode()


INFO = {"id": EVENT, "name": "Test card", "start": START}


def recording(world, path):
    return record.Recorder(INFO, path, world.get, world.clock, world.sleep, log=lambda _: None)


@pytest.fixture
def roomy(monkeypatch):
    monkeypatch.setattr(
        record.shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(1, 0, 2 * record.FLOOR)
    )


@pytest.fixture
def card(tmp_path, roomy):
    world = World()
    path = tmp_path / "card.sqlite"

    def recorder():
        return recording(world, path)

    world.stop_at = 600  # killed during the second round, restarted 40 s later
    first = recorder()
    with pytest.raises(KeyboardInterrupt):
        first.run(60)
    first.close()
    world.now += 40
    second = recorder()
    second.run(60)
    second.close()
    return world, path


def test_card_is_recorded_through_outage_restart_and_cancellation(card, monkeypatch):
    world, path = card
    assert 1620 <= world.now - START < 1700  # stopped itself after the last bout plus linger
    with closing(sqlite3.connect(path)) as c:
        rows, bodies = c.execute("select count(*),count(body) from responses").fetchone()
        twice = c.execute("select 1 from responses group by url,received having count(*)>1").fetchall()
        assert c.execute("select count(*) from responses where error='URLError'").fetchone()[0]
    assert rows == world.requests and bodies < rows / 10 and not twice
    first, second, cancelled = record.analyse(path)
    for bout, end in ((first, 360), (second, 1200)):
        assert PUBLISH <= bout["available"][1] - (START + end) < PUBLISH + 10
        assert len(bout["market"][4]) == 2
    assert cancelled["bout"]["state"] == "off"
    text = record.summary(path)
    assert "Gus Hall vs Ian Jay: cancelled or removed" in text
    assert "r1 +2" in text
    # The outage and restart fall inside the first fight and must show as a gap.
    assert any("Al Ray" in line and "plays 4" in line for line in text.splitlines()), text
    # Books are kept up to the finish, including after the restart.
    books = Counter(url for _, url, _ in record.observations(path) if url.endswith("/orderbook"))
    assert len(books) == 4 and min(books.values()) > 50
    assert text.splitlines()[-1].startswith("BOUTS WITH GAPS: Al Ray vs Bo Kim")
    monkeypatch.setattr(record, "winner_pair", lambda *_: {})
    assert "Kalshi lists Cy Dee vs Ed Fox; names not safely matched" in record.summary(path)


def test_recording_feeds_strict_depth_replay(card, tmp_path, monkeypatch):
    _, path = card
    receipts, books = record.export(path)
    rows = list(csv.DictReader(receipts.read_text().splitlines()))
    assert len(rows) == 4 and all(r["available_1"] and not r["available_2"] for r in rows)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(markets, "ROOT", tmp_path)
    shutil.copy(receipts, tmp_path / "contracts.csv")
    forecasts = [
        {"date": r["date"], "a": r["a"], "b": r["b"], "n": 1, "prob": {"a": 0.9, "b": 0.9}} for r in rows[::2]
    ]
    (tmp_path / "rounds.json").write_text(json.dumps([dict(f, finish_mass={}) for f in forecasts]))
    feeds, _, _, listed = record.load(path)
    with closing(data.db()) as c, closing(sqlite3.connect(books)) as recorded, c:
        c.executemany("insert into snapshots values(?,?,?)", recorded.execute("select * from snapshots"))
        for m in listed.values():
            m = dict(m, result="yes" if m["ticker"].endswith(("AL", "CY")) else "no")
            c.execute("insert into markets values(?,0,?)", (m["ticker"], json.dumps(m)))
        for bout in record.analyse(path)[:2]:
            plays = json.loads(feeds[bout["feeds"]["plays"][0]][-1][1])["items"]
            values = (bout["id"], "2026-05-02", *bout["bout"]["names"], json.dumps(plays))
            c.execute("insert into fights values(?,?,?,?,?)", values)
    result = markets.replay(strict=True, depth=True, order=2)
    # The same replay straight from the recorded books, with none copied into the archive.
    with closing(data.db()) as c, c:
        c.execute("delete from snapshots")
    with pytest.raises(ValueError, match="missing signals or quote data"):
        markets.replay(strict=True, depth=True, order=2)
    assert markets.replay(strict=True, depth=True, order=2, books=books) == result
    with pytest.raises(ValueError, match="needs depth"):
        markets.replay(books=books)
    with pytest.raises(ValueError, match="must exist"):
        markets.replay(depth=True, books=tmp_path / "nothing.sqlite")
    (tmp_path / "contracts.csv").write_text(receipts.read_text().replace("2026-05-02", "2027-01-16"))
    with pytest.raises(ValueError, match="project owner approves"):
        markets.replay(strict=True, depth=True, order=2, books=books)
    at_once = result["KXUFCFIGHT"][0]
    assert at_once["signals"] == 4 and at_once["eligible"] == 2 and at_once["count"] == 2
    # Each entry is at the next round start, later than the recorded stats receipt.
    assert [t["ts"] for t in at_once["trades"]] == [START + 420, START + 1260]
    assert all(t["ts"] - t["quote_ts"] <= 5 for t in at_once["trades"])


def test_next_card_skips_finished_and_cancelled():
    def event(key, offset, name, state):
        return {
            "id": key,
            "name": key,
            "date": iso(offset),
            "status": {"type": {"name": name, "state": state}},
        }

    events = [
        event("done", -3600, "STATUS_FINAL", "post"),
        event("off", 60, "STATUS_CANCELED", "pre"),
        event("later", 7200, "STATUS_SCHEDULED", "pre"),
        event("live", -600, "STATUS_IN_PROGRESS", "in"),
    ]
    card = record.next_card(lambda _: json.dumps({"events": events}), START)
    assert card["id"] == "live"


def full_card():
    """Thirteen three-round bouts, one every 25 minutes."""
    bouts = []
    for i in range(13):
        first = 60 + 1500 * i
        rounds = [(first + 360 * n, first + 360 * n + 300) for n in range(3)]
        bouts.append(
            (str(i + 1), (f"Al{'a' * i} Ray{'e' * i}", f"Bo{'o' * i} Kim{'i' * i}"), rounds, rounds[-1][1])
        )
    return bouts


def test_a_full_card_stays_inside_the_request_ceiling(tmp_path, roomy):
    world = World(full_card())
    path = tmp_path / "card.sqlite"
    recorder = recording(world, path)
    recorder.run()
    recorder.close()
    batches = sorted({t for t, _ in world.sent})
    assert min(b - a for a, b in pairwise(batches)) >= record.GAP
    span = batches[-1] - batches[0]
    live = [t for t, _ in world.sent if START + 60 <= t < START + 960]
    print(
        f"{len(world.sent)} requests in {span / 3600:.2f} h: {len(world.sent) / span:.2f}/s, "
        f"first bout {len(live) / 900:.2f}/s"
    )
    assert len(world.sent) / span <= record.RATE and len(live) / 900 <= record.RATE
    # No ten-minute stretch runs hot either (one batch of leeway for the window edge).
    for start in range(int(batches[0]), int(batches[-1]) - 600, 60):
        assert sum(start <= t < start + 600 for t, _ in world.sent) <= 600 * record.RATE + 10
    out = record.analyse(path)
    assert len(out) == 13
    for bout in out:
        assert set(bout["available"]) == {1, 2}
        for url in bout["feeds"]["books"]:
            times = bout["receipts"][url]
            # Fresh enough for the replay's 5 s quote age at every round start.
            for begin in bout["starts"].values():
                assert any(0 <= begin - t <= 5 for t in times) or begin == bout["starts"][1]
            assert record.longest_gap(times, bout["starts"][1], bout["over"]) <= 5
    assert "BOUTS WITH GAPS: none" in record.summary(path)


def test_rate_limits_and_server_errors_back_off(tmp_path, roomy):
    world = World()
    codes = {"kalshi": (429, {"Retry-After": "90"}), "plays": (503, {})}

    def get(url):
        body = world.get(url)
        for part, (code, headers) in codes.items():
            if part in url:
                raise HTTPError(url, code, "no", headers, None)
        return body

    recorder = record.Recorder(
        INFO, tmp_path / "card.sqlite", get, world.clock, world.sleep, log=lambda _: None
    )
    world.now = START + 100
    with ThreadPoolExecutor(2) as pool:
        for _ in range(150):
            recorder.pace(world.now, recorder.cycle(pool))
    recorder.close()
    kalshi = [t for t, url in world.sent if "kalshi" in url]
    assert len(kalshi) > 1 and min(b - a for a, b in pairwise(kalshi)) >= 90
    plays = [t for t, url in world.sent if "competitions/1/plays" in url]
    waits = [b - a for a, b in pairwise(plays)]
    assert waits[0] >= 5 and waits[1] >= 10 and waits[-1] >= 60 and max(waits) < 90
    # The stat feeds keep being asked while the play feed is paused.
    stats = [t for t, url in world.sent if "competitions/1/competitors" in url]
    assert max(b - a for a, b in pairwise(sorted(set(stats)))) <= record.IDLE
    codes.clear()
    with ThreadPoolExecutor(2) as pool:
        again = record.Recorder(
            INFO, tmp_path / "card.sqlite", get, world.clock, world.sleep, log=lambda _: None
        )
        again.send(pool, [record.DISCOVER])
    again.close()


KILLED = """
import os, signal, sys
from ufc_analyzer import inplay_record as record
r = record.Recorder({"id": "1", "start": 0}, sys.argv[1])
r.save([("u", 1.0, None, b"kept")])
r.db.execute("pragma cache_size=1")
r.db.execute("begin")
for i in range(2000):
    r.db.execute("insert into responses(received,url,body) values(2,'u',?)", (os.urandom(2000),))
os.kill(os.getpid(), signal.SIGKILL)
"""


def test_a_killed_recorder_leaves_a_readable_file_and_resumes(tmp_path):
    path = tmp_path / "card.sqlite"
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-c", KILLED, str(path)], check=False, cwd=root)
    assert done.returncode == -signal.SIGKILL and path.with_name("card.sqlite-journal").exists()
    assert [body for _, _, body in record.observations(path)] == [b"kept"]
    resumed = record.Recorder({"id": "1", "start": 0}, path)
    resumed.save([("u", 3.0, None, b"kept")])
    assert resumed.db.execute("select count(*),count(body) from responses").fetchone() == (2, 1)
    resumed.close()


def test_a_failed_write_does_not_lose_the_next_copy(tmp_path):
    recorder = record.Recorder(INFO, tmp_path / "card.sqlite", log=lambda _: None)
    real = recorder.db

    class Full:
        def __enter__(self):
            return real.__enter__()

        def __exit__(self, *error):
            return real.__exit__(*error)

        def execute(self, *a):
            raise sqlite3.OperationalError("database or disk is full")

    recorder.db = Full()
    with pytest.raises(sqlite3.OperationalError):
        recorder.save([("u", 1.0, None, b"new")])
    recorder.db = real
    recorder.save([("u", 2.0, None, b"new")])
    recorder.close()
    assert [body for _, _, body in record.observations(tmp_path / "card.sqlite")] == [b"new"]


def received_times(path):
    return [t - START for t, _, _ in record.observations(path)]


def test_a_full_disk_pauses_and_then_resumes(tmp_path, monkeypatch):
    world, path, said = World(), tmp_path / "card.sqlite", []

    def usage(_):
        free = 0 if 600 <= world.now - START < 900 else 2 * record.FLOOR
        return shutil._ntuple_diskusage(1, 0, free)

    monkeypatch.setattr(record.shutil, "disk_usage", usage)
    recorder = record.Recorder(INFO, path, world.get, world.clock, world.sleep, log=said.append)
    recorder.run(60)
    recorder.close()
    times = received_times(path)
    assert not [t for t in times if 620 < t < 890] and max(times) > 1560
    assert any("disk" in line for line in said)


def test_a_database_error_does_not_stop_the_night(tmp_path, roomy):
    world, path, said = World(), tmp_path / "card.sqlite", []
    recorder = record.Recorder(INFO, path, world.get, world.clock, world.sleep, log=said.append)
    real, failed = recorder.save, []

    def save(results):
        if not failed and world.now > START + 600:
            failed.append(True)
            raise sqlite3.OperationalError("database is locked")
        return real(results)

    recorder.save = save
    recorder.run(60)
    recorder.close()
    assert failed and max(received_times(path)) > 1560
    assert any("database is locked" in line for line in said)


def test_a_silence_is_announced_when_it_ends(tmp_path, roomy):
    world, said = World(), []
    recorder = record.Recorder(
        INFO, tmp_path / "card.sqlite", world.get, world.clock, world.sleep, log=said.append
    )
    world.bouts = list(BOUTS)  # a copy drops the built-in outage
    real = world.get

    def get(url):
        if 700 <= world.now - START < 900:
            raise URLError("network down")
        return real(url)

    recorder.get = get
    recorder.run(60)
    recorder.close()
    assert all(any(f"nothing received from {s}" in line for line in said) for s in ("ESPN", "Kalshi")), said
    assert any("receiving again" in line for line in said), said


def test_the_wait_for_the_card_survives_a_sleeping_mac(tmp_path, roomy):
    """A sleeping Mac stretches one sleep call, so none may be long."""
    world, slept = World(), []

    def sleep(seconds):
        slept.append((world.now, seconds))
        world.sleep(seconds)

    recorder = record.Recorder(
        INFO, tmp_path / "card.sqlite", world.get, world.clock, sleep, log=lambda _: None
    )
    recorder.run(60)
    recorder.close()
    assert max(s for t, s in slept) <= 60
    early = [t for t, _ in world.sent if t < START - record.EARLY]
    assert len(early) <= 3  # still only one schedule request every 15 minutes


def test_one_unreadable_bout_does_not_blind_the_scoreboard(tmp_path, roomy):
    world = World()
    recorder = recording(world, tmp_path / "card.sqlite")
    world.now = START + 100
    board = json.loads(world.get("scoreboard"))
    del board["events"][0]["competitions"][2]["status"]
    recorder.add_scoreboard(json.dumps(board).encode())
    recorder.close()
    assert recorder.bouts["1"]["state"] == "in" and "2" in recorder.bouts


def test_a_restart_during_a_scoreboard_failure_keeps_following_the_fight(tmp_path, roomy):
    world, path = World(), tmp_path / "card.sqlite"
    world.stop_at = 100
    first = recording(world, path)
    with pytest.raises(KeyboardInterrupt):
        first.run(60)
    first.close()
    second = recording(world, path)
    real = world.get

    def get(url):
        if "scoreboard" in url:
            raise HTTPError(url, 500, "down", {}, None)
        return real(url)

    second.get = get
    world.sent.clear()
    with ThreadPoolExecutor(2) as pool:
        second.cycle(pool)
    second.close()
    assert any("competitions/1/competitors" in url for _, url in world.sent)


def test_summary_survives_a_reply_in_an_unexpected_shape(card):
    _, path = card
    with closing(sqlite3.connect(path)) as c, c:
        urls = [u for (u,) in c.execute("select distinct url from responses where error is null")]
        for url in urls:
            body = zlib.compress(b'{"code": 1}')
            c.execute(
                "insert into responses(received,url,hash,body) values(?,?,'x',?)", (START + 1700, url, body)
            )
    assert "BOUTS WITH GAPS" in record.summary(path)
    assert record.export(path)


def script():
    spec = importlib.util.spec_from_file_location(
        "ufc_record", Path(__file__).resolve().parents[1] / "scripts/ufc_record.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_unreadable_schedule_at_startup_is_retried(monkeypatch):
    module, replies = script(), [ValueError("<html>"), KeyError("events"), INFO]

    def next_card():
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(module.record, "next_card", next_card)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    assert module.first_card(retry=True) == INFO


def ready(tmp_path, world=None, free=20, power="Now drawing from 'AC Power'", **kw):
    world = world or World()
    world.now = START - 3600
    return record.check(
        tmp_path,
        get=kw.get("get", world.get),
        clock=world.clock,
        sleep=world.sleep,
        free=lambda _: shutil._ntuple_diskusage(1, 0, free * 1024**3),
        power=lambda: power,
    )


def test_check_says_ready_or_what_to_fix(tmp_path):
    lines, problems = ready(tmp_path)
    assert not problems, problems
    assert any("Test card" in line for line in lines) and not list(tmp_path.iterdir())
    _, problems = ready(tmp_path, free=1, power="Now drawing from 'Battery Power'")
    assert any("disk" in p for p in problems) and any("charger" in p for p in problems)
    world = World()

    def no_kalshi(url):
        if "kalshi" in url:
            raise URLError("refused")
        return world.get(url)

    _, problems = ready(tmp_path, world, get=no_kalshi)
    assert any("Kalshi" in p for p in problems)
    (tmp_path / "plain").write_text("")
    _, problems = ready(tmp_path / "plain")
    assert any("write" in p for p in problems)


@pytest.mark.parametrize("dead, alive", [("espn", "Kalshi"), ("kalshi", "ESPN")])
def test_one_dead_source_is_named_and_the_other_is_kept(tmp_path, roomy, dead, alive):
    world, said = World(list(BOUTS)), []
    real = world.get

    def get(url):
        body = real(url)
        if dead in url and world.now - START >= 200:
            raise URLError("down")
        return body

    path = tmp_path / "card.sqlite"
    recorder = record.Recorder(INFO, path, get, world.clock, world.sleep, log=said.append)
    world.stop_at = 1600
    with pytest.raises(KeyboardInterrupt):
        recorder.run(60)
    recorder.close()
    warnings = [line for line in said if "WARNING" in line]
    assert warnings and not any(alive in line for line in warnings), said
    if dead == "espn":  # the second bout starts unseen, and its books must still be there
        books = {}
        for t, url, _ in record.observations(path):
            if url.endswith("/orderbook") and t - START > 300:
                books.setdefault(url, []).append(t)
        assert len(books) == 4
        assert all(max(b - a for a, b in pairwise(times)) <= 30 for times in books.values())


def test_a_card_whose_schedule_never_arrives_keeps_books_and_says_so(tmp_path, roomy):
    world = World(list(BOUTS))
    real = world.get

    def get(url):
        body = real(url)
        if "espn" in url:
            raise URLError("down")
        return body

    path = tmp_path / "card.sqlite"
    recorder = record.Recorder(INFO, path, get, world.clock, world.sleep, log=lambda _: None)
    world.now, world.stop_at = START, 600
    with pytest.raises(KeyboardInterrupt):
        recorder.run(60)
    recorder.close()
    books = Counter(url for _, url, _ in record.observations(path) if url.endswith("/orderbook"))
    assert len(books) == 4 and min(books.values()) > 20
    text = record.summary(path)
    assert "NO BOUT DATA RECORDED" in text and "GAPS: none" not in text


def test_a_long_retry_after_does_not_cost_the_night(tmp_path, roomy):
    world = World()
    recorder = recording(world, tmp_path / "card.sqlite")
    recorder.asked["https://x.test/a"] = 86400
    recorder.back_off([("https://x.test/a", world.now, "429", None)])
    assert recorder.quiet["x.test"] - world.now == record.PATIENCE
    recorder.close()


def test_a_clock_set_back_does_not_stop_polling(tmp_path, roomy):
    world = World(list(BOUTS))
    recorder = recording(world, tmp_path / "card.sqlite")
    world.now = START + 100
    with ThreadPoolExecutor(2) as pool:
        recorder.cycle(pool)
        began = world.now
        world.now -= 3600
        recorder.pace(began, 2)
        assert world.now == began - 3600 + 2
        asked = len(world.sent)
        recorder.cycle(pool)
    recorder.close()
    assert any("scoreboard" in url for _, url in world.sent[asked:])


def test_bouts_that_start_before_the_listed_time_are_followed(tmp_path, roomy):
    world = World(list(BOUTS))
    late = {**INFO, "start": START + 3600}
    real = world.get
    listed = f'"date": "{iso(0)}"'.encode()
    path = tmp_path / "card.sqlite"
    recorder = record.Recorder(
        late,
        path,
        lambda url: real(url).replace(listed, f'"date": "{iso(3600)}"'.encode()),
        world.clock,
        world.sleep,
        log=lambda _: None,
    )
    world.stop_at = 1400
    with pytest.raises(KeyboardInterrupt):
        recorder.run(60)
    recorder.close()
    assert any("/plays" in url for _, url, _ in record.observations(path))


def test_a_trickling_reply_is_given_up(monkeypatch):
    class Drip:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read1(self, _):
            clock[0] += 5
            return b"x"

    clock = [0.0]
    monkeypatch.setattr(record, "urlopen", lambda *_, **__: Drip())
    monkeypatch.setattr(record.time, "monotonic", lambda: clock[0])
    with pytest.raises(TimeoutError):
        record.fetch("https://x.test")
    assert clock[0] <= record.REPLY + 5
