"""Replay, live polling and paper-trade requests against a small synthetic full fight."""

import http.client
import json
import sqlite3
import time
from datetime import datetime
from http.server import ThreadingHTTPServer
from threading import Lock, Thread
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import ufc_ringside as screen
from ufc_analyzer import paper

A, B = "Alpha Able", "Beta Brown"
EVENT = "KXUFCFIGHT-26MAR07ALPBET"
TA, TB = EVENT + "-ALP", EVENT + "-BET"
MOV = "KXUFCMOV-26MAR07ALPBET-"
START = 1000.0
# (wallclock, play, period): three rounds, the third one still running at the finish
PLAYS = [
    (1000, "Round Start", 1),
    (1300, "Round End", 1),
    (1360, "Round Start", 2),
    (1660, "Round End", 2),
    (1720, "Round Start", 3),
    (1800, "Fight Over", 3),
]
END = 1800.0


def rule(label, other):
    return (
        f"If {label} wins the {label} vs {other} professional MMA fight "
        "originally scheduled for Mar 7, 2026, then the market resolves to Yes."
    )


def winner_market(ticker, label, other, result, value=None):
    return {
        "ticker": ticker,
        "event_ticker": EVENT,
        "yes_sub_title": label,
        "rules_primary": rule(label, other),
        "result": result,
        "settlement_value_dollars": value,
    }


def archive(tmp_path, monkeypatch, results=("yes", "no"), values=(None, None), methods=None):
    """Point the module at a tmp archive holding one fight, its winner and method markets and quotes."""
    path = tmp_path / "archive.sqlite"
    tmp_path.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.executescript("""
    create table markets(ticker text primary key,archive integer,metadata text);
    create table fights(id text primary key,day text,a text,b text,plays text);
    create table bars(ticker text,ts integer,bid real,ask real,volume real,primary key(ticker,ts));
    """)
    plays = [{"wallclock": w, "type": {"text": t}, "period": {"number": n}} for w, t, n in PLAYS]
    c.execute("insert into fights values(?,?,?,?,?)", ("fx", "2026-03-07", A, B, json.dumps(plays)))
    rows = [
        winner_market(TA, A, B, results[0], values[0]),
        winner_market(TB, B, A, results[1], values[1]),
    ]
    for kind, label, result in methods or []:
        who = A if label == "a" else B
        method = "KO/TKO/DQ" if kind == "ko" else "Submission"
        rows.append(
            {
                "ticker": MOV + kind.upper() + label.upper(),
                "yes_sub_title": f"{who} by {method}",
                "custom_strike": {"Method": method},
                "result": result,
            }
        )
    for m in rows:
        c.execute("insert into markets values(?,?,?)", (m["ticker"], 0, json.dumps(m)))
    for ts in range(1010, 1801, 10):
        late = ts >= 1750  # the winner price steps up with 50 s to go
        c.execute(
            "insert into bars values(?,?,?,?,?)", (TA, ts, 0.51 if late else 0.43, 0.53 if late else 0.45, 5)
        )
        c.execute(
            "insert into bars values(?,?,?,?,?)", (TB, ts, 0.47 if late else 0.55, 0.49 if late else 0.57, 5)
        )
    c.execute("insert into bars values(?,?,?,?,?)", (MOV + "KOA", 1500, 0.20, 0.25, 1))
    c.commit()
    c.close()
    monkeypatch.setattr(screen.data, "db", lambda: sqlite3.connect(path))
    prior = np.array([1500, 0.5, 0.1, 0.1, 0.2, 0.2])
    f = SimpleNamespace(
        date=datetime(2026, 3, 7), fighter_a=A, fighter_b=B, event="Test", bout="Alpha vs Beta"
    )
    monkeypatch.setattr(screen.history, "replay_history", lambda: iter([(f, 3, None, prior, prior)]))
    # fighter A wins both completed rounds on every count
    won = np.array([1, 40, 60, 2, 3, 0, 200.0])
    lost = np.array([0, 10, 30, 0, 1, 0, 20.0])
    idx = {("Test", "Alpha vs Beta", n_, r): v for r in (1, 2) for n_, v in ((A, won), (B, lost))}
    monkeypatch.setattr(screen.history, "round_index", lambda: idx)
    fight = screen.replay_fight("fx")
    fight.ledger = paper.Ledger(tmp_path / "paper", "sess", matchup=["fx", A, B])
    return fight


@pytest.fixture
def serve():
    servers = []

    def start(fight):
        server = ThreadingHTTPServer(("127.0.0.1", 0), screen.Handler)
        server.host = "127.0.0.1:" + str(server.server_port)
        server.fight = fight
        server.source = None
        server.video_lock = Lock()
        servers.append(server)
        Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return server

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def call(server, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    headers = (
        {"Origin": "http://" + server.host, "Content-Type": "application/json"} if method == "POST" else {}
    )
    conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
    r = conn.getresponse()
    data = r.read()
    conn.close()
    try:
        return r.status, json.loads(data)
    except ValueError:  # send_error answers in HTML
        return r.status, None


def post(server, path, **args):
    return call(server, "POST", path, args)


def buy(server, side, o, qty=10, source="likely"):
    return post(server, "/paper/buy", side=side, qty=qty, list=source, o=o)


# ---- replay clock and round boundaries ----------------------------------------------------------


def test_replay_loads_archive_and_clock_follows_round_boundaries(tmp_path, monkeypatch, serve):
    f = archive(tmp_path, monkeypatch)
    assert (f.start, f.end, f.names, f.total) == (1000, 1800, [A, B], 3)
    assert f.tickers == {"a": TA, "b": TB} and f.payouts == {TA: 1.0, TB: 0.0}
    assert sorted(f.rounds) == [1, 2] and f.rounds[1][0] == 1360
    s = serve(f)
    expect = {  # offset -> (round, seconds into the fight, phase)
        0: (1, 0, "Active"),
        100: (1, 100, "Active"),
        299: (1, 299, "Active"),
        300: (1, 300, "Break"),
        330: (1, 300, "Break"),
        360: (2, 300, "Active"),
        400: (2, 340, "Active"),
        700: (2, 600, "Break"),
        720: (3, 600, "Active"),
        740: (3, 620, "Active"),
        800: (3, 680, "Ended"),
    }
    for o, (n, sec, phase) in expect.items():
        status, st = call(s, "GET", f"/state?{o}")
        got = (st["n"], st["seconds"], st["phase"])
        assert status == 200 and got == (n, sec, phase), (o, got)
    # round-2 stats only appear once round 1's stats are published at round 2's start
    assert call(s, "GET", "/state?100")[1]["through"] == 0
    assert call(s, "GET", "/state?360")[1]["through"] == 1
    late = call(s, "GET", "/state?740")[1]
    assert (
        late["through"] == 2
        and late["stats"][0][1] == 80
        and late["stats"][1][1] == 20
        and late["p"]["a"] > 0.55
        and late["offset"] == 740
    )
    assert late["duration"] == 800 and late["replay"] is True
    assert call(s, "GET", "/state?x")[0] == 400 and call(s, "GET", "/state?123456")[0] == 400


def test_clock_pause_gap_and_unpause():
    plays = [
        (0, "round start", 1),
        (100, "round pause", 1),
        (160, "round unpause", 1),
        (300, "round start", 3),
    ]
    assert screen.clock(plays, 120)[:3] == (1, 100, "Paused")
    assert screen.clock(plays, 200)[:3] == (1, 140, "Active")  # the 60 s pause is not fight time
    assert screen.clock(plays, 300)[:3] == (0, 0, "Clock gap")
    assert screen.clock([(0, "round start", 1)], 999)[:3] == (1, 300, "Awaiting round end")


def test_timeline_and_delay_use_stored_quotes_only(tmp_path, monkeypatch, serve):
    f = archive(tmp_path, monkeypatch)
    s = serve(f)
    status, line = call(s, "GET", "/timeline")
    assert status == 200 and line["points"][0]["o"] == 0 and line["points"][-1]["o"] == 800
    assert line["points"][-1]["mid"] == pytest.approx(0.52) and line["points"][0]["mid"] is None
    assert [e["k"] for e in line["events"]][:2] == ["round start", "round end"]
    # winner mid is 0.44 until 1750; the 8c move shows up 10 s after a mark at 1740
    status, out = post(s, "/delay", marks=[740, 5, 790], o=799)
    assert status == 200 and out["rows"][0] == {"delay": 10.0, "reason": None}
    assert out["rows"][1]["reason"] == "no price at the mark" and out["median"] == 10.0
    assert post(s, "/delay", marks="x", o=1)[0] == 400
    assert post(s, "/delay", marks=[1], o="x")[1] == {"error": "Invalid offset"}


def test_outcome_text_for_winner_and_method(tmp_path, monkeypatch):
    m = [("ko", "a", "yes"), ("sub", "a", "no"), ("ko", "b", "no"), ("sub", "b", "no")]
    f = archive(tmp_path, monkeypatch, methods=m)
    assert f.outcome() == {"winner": "a", "method": "ko"}
    ko = f.method_view(1520)
    assert ko["a"]["ko"] == {"bid": 0.20, "ask": 0.25} and ko["note"] == ""
    assert ko["a"]["sub"] == {"reason": "no prices stored"} and ko["b"]["ko"]["reason"] == "no prices stored"
    assert f.method_view(1100)["a"]["ko"] == {"reason": "no quote yet"}
    # every method settled "no" means it went to the judges
    m = [(k, s, "no") for k, s, _ in m]
    assert archive(tmp_path / "x", monkeypatch, methods=m).outcome() == {"winner": "a", "method": "decision"}
    # a winner's method market still unsettled leaves the method unknown
    m[1] = ("sub", "a", "")
    assert archive(tmp_path / "y", monkeypatch, methods=m).outcome() == {"winner": "a", "method": None}
    assert archive(tmp_path / "z", monkeypatch).outcome() == {"winner": "a", "method": None}
    assert archive(tmp_path / "w", monkeypatch, results=("no", "yes")).outcome()["winner"] == "b"
    only = archive(tmp_path / "u", monkeypatch, methods=[("sub", "b", "no")])
    assert only.method_view(1500)["note"].startswith("Method markets exist")
    assert "no method market" in archive(tmp_path / "v", monkeypatch).method_view(1500)["note"]


def test_replay_refuses_unusable_archives(tmp_path, monkeypatch):
    archive(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="archived ESPN 2026"):
        screen.replay_fight("missing")
    c = sqlite3.connect(tmp_path / "archive.sqlite")
    c.execute("update fights set plays='[]'")
    c.commit()
    c.close()
    with pytest.raises(ValueError, match="Missing start or end"):
        screen.replay_fight("fx")
    monkeypatch.setattr(screen.history, "replay_history", lambda: iter([]))
    c = sqlite3.connect(tmp_path / "archive.sqlite")
    c.execute(
        "update fights set plays=?",
        (
            json.dumps(
                [
                    {"wallclock": 1, "type": {"text": "Round Start"}, "period": {"number": 1}},
                    {"wallclock": 2, "type": {"text": "Fight Over"}},
                ]
            ),
        ),
    )
    c.commit()
    c.close()
    with pytest.raises(ValueError, match="No unique UFCStats"):
        screen.replay_fight("fx")


# ---- paper trades --------------------------------------------------------------------------------


def test_buy_sell_pnl_in_cents(tmp_path, monkeypatch, serve):
    f = archive(tmp_path, monkeypatch)
    s = serve(f)
    status, p = buy(s, "a", 740)
    assert status == 200 and p["positions"] == [
        {"side": "a", "qty": 10, "avg": 0.45, "bid": 0.43, "open": pytest.approx(-0.2)}
    ]
    row = p["trades"][0]
    assert (row["price"], row["fee"], row["qty"], row["ticker"], row["clock"]) == (
        0.45,
        0.18,
        10,
        TA,
        "R3 4:40",
    )
    assert row["reason"]["list"] == "likely" and row["reason"]["price"] == 0.45
    assert p["fees"] == 0.18 and p["pnl"] == pytest.approx(-0.2 - 0.18)
    # sell 4 at the new 51c bid: realised 4 x (0.51 - 0.45); each fill pays a cent-rounded fee
    status, p = post(s, "/paper/sell", side="a", qty=4, o=760)
    assert status == 200 and p["realized"] == pytest.approx(0.24) and p["positions"][0]["qty"] == 6
    assert p["fees"] == pytest.approx(0.18 + 0.07)  # ceil(0.07 * 4 * .51 * .49 = 0.07) cents
    # sell everything left; nothing open afterwards and P&L = 10 x 6c - fees
    status, p = post(s, "/paper/sellall", o=760)
    assert status == 200 and p["positions"] == [] and p["realized"] == pytest.approx(0.60)
    assert p["fees"] == pytest.approx(0.18 + 0.07 + 0.11) and p["pnl"] == pytest.approx(0.60 - 0.36)
    assert [t["action"] for t in p["trades"]] == ["sell", "sell", "buy"]
    assert call(s, "GET", "/state?760")[1]["paper"]["pnl"] == p["pnl"]


def test_sell_all_closes_accumulated_position(tmp_path, monkeypatch):
    from io import BytesIO

    f = archive(tmp_path, monkeypatch)
    for qty in (1000, 10):
        f.trade("buy", "a", qty, "likely", 740)
    with pytest.raises(ValueError, match="1 to 1000"):
        f.trade("sell", "a", 1010, "sell", 760)
    with pytest.raises(ValueError, match="Sell all must match the current position"):
        f.trade("sell", "a", 1001, "sell all", 760)
    handler = screen.Handler.__new__(screen.Handler)
    handler.server = SimpleNamespace(fight=f)
    handler.path = "/paper/sellall"
    body = b'{"o":760}'
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = BytesIO(body)
    replies = []
    handler.send = replies.append
    handler.post()
    assert replies[0]["positions"] == []
    assert replies[0]["realized"] == pytest.approx(60.60)
    assert paper.Ledger(tmp_path / "paper", "sess").positions() == {}


def test_refusals_leave_ledger_untouched(tmp_path, monkeypatch, serve):
    f = archive(tmp_path, monkeypatch)
    s = serve(f)
    err = lambda r: (r[0], r[1]["error"])
    assert err(post(s, "/paper/buy", side="a", qty=1, list="likely", o=800)) == (400, "The fight is over")
    assert err(buy(s, "a", 5)) == (400, "No quote to trade against")  # before the first stored price
    assert err(buy(s, "a", 330)) == (400, "That pick is not on the likely list right now")  # break
    assert err(buy(s, "a", 740, source="hunch")) == (400, "That pick is not on the hunch list right now")
    assert err(buy(s, "a", 740, qty=0)) == (400, "Quantity must be 1 to 1000")
    assert err(post(s, "/paper/sell", side="a", qty=1, o=740)) == (400, "Not enough contracts to sell")
    assert err(post(s, "/paper/sellall", o=740)) == (400, "No open paper positions")
    assert err(post(s, "/paper/buy", qty=1, o=740)) == (400, "Request failed")  # no side named
    assert post(s, "/paper/nope", o=0)[0] == 404
    f.tickers = {}
    assert err(buy(s, "a", 740)) == (400, "No contract ticker for this quote")
    assert f.ledger.trades == [] and f.ledger.path.read_text() == ""


def test_rewind_forks_the_ledger_and_keeps_the_old_session(tmp_path, monkeypatch, serve):
    f = archive(tmp_path, monkeypatch)
    s = serve(f)
    assert post(s, "/paper/rewind")[1]["session"] == "sess"  # nothing traded: same session
    buy(s, "a", 740)
    first = f.ledger.path
    status, p = post(s, "/paper/rewind", o=0)
    assert status == 200 and p["session"] == "sess-r2" and p["trades"] == [] and p["positions"] == []
    assert len(first.read_text().splitlines()) == 1  # the original keeps its one buy
    # trading at an earlier replay time than the last fill also starts a fresh session
    buy(s, "a", 740)
    status, p = buy(s, "b", 700, source="likely")
    assert status == 400  # round break: not on the list
    status, p = buy(s, "a", 725)
    assert status == 200 and p["session"] == "sess-r3" and len(p["trades"]) == 1


def test_settlement_pays_the_stored_value(tmp_path, monkeypatch, serve):
    f = archive(tmp_path, monkeypatch)
    s = serve(f)
    buy(s, "a", 740)
    buy(s, "b", 740)
    status, st = post(s, "/state?800")
    paper_ = st["paper"]
    assert status == 200 and paper_["settled"] and paper_["positions"] == []
    # A held 10 at 45c and was paid $1.00; B held 10 at 57c and was paid $0.00
    assert paper_["realized"] == pytest.approx(5.5 - 5.7)
    assert paper_["fees"] == pytest.approx(0.18 + 0.18) and paper_["pnl"] == pytest.approx(-0.2 - 0.36)
    sold = [t for t in paper_["trades"] if t["action"] == "settle"]
    assert {(t["side"], t["price"], t["qty"], t["fee"]) for t in sold} == {
        ("a", 1.0, 10, 0.0),
        ("b", 0.0, 10, 0.0),
    }
    assert sold[0]["clock"] == "R3 0:00" or sold[0]["clock"].startswith("R3")
    assert "Kalshi paid 100¢" in next(t["reason"]["text"] for t in sold if t["side"] == "a")
    # settling twice adds nothing; a later-than-settlement fill at an earlier replay time starts a new session
    assert len(post(s, "/state?800")[1]["paper"]["trades"]) == len(paper_["trades"])
    assert buy(s, "a", 740)[1]["session"] == "sess-r2"
    with pytest.raises(ValueError, match="Session is settled"):
        paper.Ledger(tmp_path / "paper", "sess").trade("buy", "a", 1, 0.5, {}, "R1", 1, ticker=TA)


def test_scalar_tie_settles_at_fifty_cents(tmp_path, monkeypatch, serve):
    f = archive(tmp_path, monkeypatch, results=("scalar", "scalar"), values=("0.50", "0.5"))
    assert f.payouts == {TA: 0.5, TB: 0.5} and f.outcome() is None
    s = serve(f)
    buy(s, "a", 740)
    st = post(s, "/state?800")[1]["paper"]
    assert st["settled"] and st["realized"] == pytest.approx(10 * 0.5 - 10 * 0.45)
    assert st["pnl"] == pytest.approx(0.5 - 0.18)


def test_both_no_pays_nothing_and_bad_scalar_is_ignored(tmp_path, monkeypatch, serve):
    f = archive(tmp_path, monkeypatch, results=("no", "no"))
    assert f.payouts == {TA: 0.0, TB: 0.0} and f.outcome() is None
    s = serve(f)
    buy(s, "b", 740)
    st = post(s, "/state?800")[1]["paper"]
    assert st["realized"] == pytest.approx(-5.7) and st["pnl"] == pytest.approx(-5.7 - 0.18)
    for bad in (None, "x", "1.5"):  # no usable settlement value: nothing is paid, position stays open
        g = archive(tmp_path / str(bad), monkeypatch, results=("scalar", "scalar"), values=(bad, bad))
        assert g.payouts == {}
        g.settle()
        assert g.ledger.trades == []


# ---- live polling ----------------------------------------------------------------------------------


class Stop(Exception):
    pass


def live_feeds(monkeypatch, fight, fail):
    now = time.time()
    close = datetime.fromtimestamp(now + 3600).astimezone().isoformat()
    opened = datetime.fromtimestamp(now - 3600).astimezone().isoformat()

    def market(ticker, label, other, bid, ask):
        return {
            **winner_market(ticker, label, other, ""),
            "status": "active",
            "open_time": opened,
            "close_time": close,
            "yes_bid_dollars": bid,
            "yes_ask_dollars": ask,
            "yes_ask_size_fp": "7",
        }

    def stat(k, vals):
        names = (
            "knockDowns",
            "sigStrikesLanded",
            "sigStrikesAttempted",
            "takedownsLanded",
            "takedownsAttempted",
            "submissions",
            "timeInControl",
        )
        return {
            "$ref": f".../competitors/{k}/statistics/0",
            "splits": {"categories": [{"stats": [{"name": n, "value": v} for n, v in zip(names, vals)]}]},
        }

    plays = [
        {"wallclock": now - 400, "type": {"text": "Round Start"}, "period": {"number": 1}},
        {"wallclock": now - 100, "type": {"text": "Round End"}, "period": {"number": 1}},
    ]
    bodies = {
        "/plays": {"items": plays},
        "/markets": {"markets": [market(TA, A, B, "0.40", "0.45"), market(TB, B, A, "0.52", "0.57")]},
        "/1/statistics": stat("1", [1, 40, 60, 2, 3, 0, 200]),
        "/2/statistics": stat("2", [0, 10, 30, 0, 1, 0, 20]),
    }

    def get(url, timed=False):
        key = next(k for k in bodies if k in url)
        if key in fail:
            raise fail[key]
        body = bodies[key]
        return (body, time.time()) if timed else body

    monkeypatch.setattr(screen, "get", get)


def live_fight():
    prior = np.array([1500, 0.5, 0.1, 0.1, 0.2, 0.2])
    f = screen.Fight("E/competitions/F", "2026-03-07", [A, B], 3, (prior, prior))
    f.ids = ["1", "2"]
    return f


def run_polls(monkeypatch, fight, rounds, fail_after=None):
    """Run poll() for a number of cycles; fail_after = (cycle, {feed: exception}) swaps in broken feeds."""
    calls = []

    def sleep(_):
        calls.append(1)
        if fail_after and len(calls) == fail_after[0]:
            live_feeds(monkeypatch, fight, fail_after[1])
        if len(calls) >= rounds:
            raise Stop("poll limit reached")

    monkeypatch.setattr(screen.time, "sleep", sleep)
    with pytest.raises(Stop, match="^poll limit reached$"):
        screen.poll(fight)


def test_live_poll_collects_quotes_stats_and_the_round_delta(monkeypatch):
    f = live_fight()
    live_feeds(monkeypatch, f, {})
    run_polls(monkeypatch, f, 1)
    assert f.errors == {} and set(f.receipts) == {"ESPN", "Kalshi", "Stats A", "Stats B"}
    assert [(q["ticker"], q["bid"], q["ask"], q["size"]) for q in map(f.quotes.get, "ab")] == [
        (TA, 0.40, 0.45, 7.0),
        (TB, 0.52, 0.57, 7.0),
    ]
    assert f.stats.tolist() == [[1, 40, 60, 2, 3, 0, 200], [0, 10, 30, 0, 1, 0, 20]]
    # the break after round 1 stores this round's stats (here, the totals so far)
    assert f.rounds[1][1].tolist() == f.stats.tolist()
    assert f.market_tickers() == {"a": TA, "b": TB}
    st = f.state(time.time())
    assert (
        st["phase"] == "Break"
        and st["stats"] == f.stats.tolist()
        and st["market"]["a"]["mid"] == pytest.approx(0.425)
    )


def test_live_poll_with_failed_and_garbled_feeds_shows_stale_state(monkeypatch, serve):
    f = live_fight()
    live_feeds(monkeypatch, f, {})
    # cycle 2: Kalshi unreachable, the Stats B body is internally inconsistent, ESPN is cut off
    broken = {"/markets": OSError("down"), "/2/statistics": ValueError("bad"), "/plays": KeyError("items")}
    run_polls(monkeypatch, f, 2, fail_after=(1, broken))
    assert f.errors == {"Kalshi": "OSError", "Stats B": "ValueError", "ESPN": "KeyError"}
    assert f.quotes["a"]["ask"] == 0.45  # last good data kept, not wiped
    st = f.state(time.time() + 30)  # nothing newer than the first cycle: every feed is stale
    assert st["reason"] and st["likely"] == [] and st["errors"] == f.errors
    srv = serve(f)
    status, body = call(srv, "GET", "/state")
    assert status == 200 and body["errors"] == f.errors and body["reason"] and body["paper"] is None
    # a recovered feed clears its error
    live_feeds(monkeypatch, f, {})
    run_polls(monkeypatch, f, 1)
    assert f.errors == {}


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"ts": 355.99}, "No fresh, active two-sided market"),
        ({"close": 361}, "No fresh, active two-sided market"),
        ({"status": "suspended"}, "No fresh, active two-sided market"),
        ({"size": 0}, "No fresh, active two-sided market"),
        ({"bid": 0.46}, "No fresh, active two-sided market"),
        ({"ticker": TB}, "Sell all must match the current position"),
    ],
)
def test_live_sell_requires_current_executable_quote(tmp_path, monkeypatch, change, error):
    monkeypatch.setattr(time, "time", lambda: 361)
    f = live_fight()
    live_feeds(monkeypatch, f, {})
    run_polls(monkeypatch, f, 1)
    f.ledger = paper.Ledger(tmp_path, "live")
    f.ledger.trade("buy", "a", 10, 0.45, {}, "R1", 360, ticker=TA)
    quote = f.quotes["a"]
    f.quotes["a"] = {**quote, **change}
    with pytest.raises(ValueError, match=error):
        f.trade("sell", "a", 10, "sell all", 0)
    assert len(f.ledger.trades) == 1
    f.quotes["a"] = quote
    assert f.trade("sell", "a", 10, "sell all", 0)["price"] == 0.40


def test_failed_live_poll_blocks_sale_at_retained_bid(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 361)
    f = live_fight()
    f.ledger = paper.Ledger(tmp_path, "live")
    f.ledger.trade("buy", "a", 10, 0.45, {}, "R1", 360, ticker=TA)
    live_feeds(monkeypatch, f, {})
    run_polls(monkeypatch, f, 2, fail_after=(1, {"/markets": OSError("down")}))
    assert f.quotes["a"]["bid"] == 0.40
    with pytest.raises(ValueError, match="No fresh, active two-sided market"):
        f.trade("sell", "a", 10, "sell", 0)
    assert len(f.ledger.trades) == 1


def test_live_trades_use_the_polled_quote(tmp_path, monkeypatch, serve):
    f = live_fight()
    live_feeds(monkeypatch, f, {})
    run_polls(monkeypatch, f, 1)
    f.ledger = paper.Ledger(tmp_path, "live", matchup=["k", A, B])
    s = serve(f)
    # the poll's synthetic play list is between rounds, so no list holds a pick yet
    assert buy(s, "a", 0)[1] == {"error": "That pick is not on the likely list right now"}
    f.plays = [(time.time() - 60, "round start", 2)]  # force a clock gap: still no pick
    assert buy(s, "a", 0)[0] == 400
    assert post(s, "/paper/rewind")[0] == 200


def test_get_rejects_a_clock_in_the_future(monkeypatch):
    from email.utils import formatdate
    from io import BytesIO

    stub = BytesIO(b"{}")
    stub.headers = {"Date": formatdate(5000, usegmt=True)}
    monkeypatch.setattr(screen, "urlopen", lambda *_a, **_kw: stub)
    monkeypatch.setattr(screen.time, "time", lambda: 1000)
    with pytest.raises(ValueError, match="Invalid HTTP clock"):
        screen.get("https://example.invalid", timed=True)


# ---- command line --------------------------------------------------------------------------------


def test_main_builds_the_ledger_and_serves_until_interrupted(tmp_path, monkeypatch, capsys):
    f = archive(tmp_path, monkeypatch)
    f.ledger = None
    seen = {}
    monkeypatch.setattr(screen, "replay_fight", lambda key: seen.setdefault("key", key) and f)

    class Server:
        server_port = 1234

        def __init__(self, addr, handler):
            seen["addr"] = addr

        __enter__ = lambda self: self
        __exit__ = lambda self, *a: False

        def serve_forever(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(screen, "Server", Server)
    monkeypatch.setattr(
        screen.sys,
        "argv",
        ["ringside", "--replay", "600/401", "--paper-dir", str(tmp_path / "led"), "--session", "s1"],
    )
    screen.main()
    assert seen["key"] == "600/competitions/401" and seen["addr"] == ("127.0.0.1", 8765)
    assert f.ledger.session == "s1" and f.ledger.matchup == ["600/competitions/401", A, B]
    assert capsys.readouterr().out.startswith("http://127.0.0.1:1234 " + A)


@pytest.mark.parametrize(
    ("argv", "error"),
    [(["--repeat"], "--repeat requires --label"), (["--replay", "not-a-key"], "Use numeric EVENT/FIGHT")],
)
def test_main_rejects_bad_arguments(monkeypatch, capsys, argv, error):
    monkeypatch.setattr(screen.sys, "argv", ["ringside", *argv])
    with pytest.raises(SystemExit, match="^2$") as e:
        screen.main()
    assert e.value.code == 2
    assert f"error: {error}" in capsys.readouterr().err
