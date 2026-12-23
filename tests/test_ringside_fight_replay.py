"""Drive one recorded fight timeline through the per-fight state and compare with the frozen outputs."""

import json
from pathlib import Path

import numpy as np

from ufc_analyzer import inplay, paper
from ufc_analyzer.inplay_replay import Book
from ufc_analyzer.ringside_fight import Fight

GOLDEN = Path(__file__).parent / "fixtures" / "ringside_fight_replay.json"
A, B = "Alpha Able", "Beta Brown"
PRIOR = np.array([1500, 0.5, 0.1, 0.1, 0.2, 0.2])
# (wallclock, play, period): a pause in round 1, three rounds, the third one running at the finish
PLAYS = [
    (1000, "round start", 1),
    (1100, "round pause", 1),
    (1130, "round unpause", 1),
    (1300, "round end", 1),
    (1360, "round start", 2),
    (1660, "round end", 2),
    (1720, "round start", 3),
    (1800, "fight over", 3),
]
OFFSETS = [0, 50, 100, 120, 150, 299, 300, 330, 360, 361, 400, 700, 720, 740, 799, 800, 5000]


def build(tmp_path):
    f = Fight("fx", "2026-03-07", [A, B], 3, (PRIOR, PRIOR))
    f.start, f.end, f.plays = 1000.0, 1800.0, list(PLAYS)
    won = np.array([1, 40, 60, 2, 3, 0, 200.0])
    lost = np.array([0, 10, 30, 0, 1, 0, 20.0])
    f.rounds = {n: (t, np.stack([won, lost])) for n, t in ((1, 1360), (2, 1720))}
    quote = lambda ts, bid, ask: {"ts": ts, "status": "active", "size": 5, "bid": bid, "ask": ask}
    f.books = {
        "a": Book(
            [quote(t, 0.43 + (t >= 1750) * 0.08, 0.45 + (t >= 1750) * 0.08) for t in range(1010, 1801, 10)]
        ),
        "b": Book(
            [quote(t, 0.55 - (t >= 1750) * 0.08, 0.57 - (t >= 1750) * 0.08) for t in range(1010, 1801, 10)]
        ),
    }
    f.tickers = {"a": "TA", "b": "TB"}
    f.payouts = {"TA": 1.0, "TB": 0.0}
    f.results = {"a": "yes", "b": "no"}
    f.methods = {("a", "ko"): Book([quote(1500, 0.2, 0.25)])}
    f.methods[("a", "ko")].result = "yes"
    f.methods[("a", "sub")] = Book([])
    f.methods[("a", "sub")].result = "no"
    f.ledger = paper.Ledger(tmp_path / "paper", "sess", matchup=["fx", A, B])
    return f


def snapshot(tmp_path):
    f = build(tmp_path)
    out = {"states": {str(o): f.state(f.start + o) for o in OFFSETS}}
    out["timeline"] = f.timeline()
    out["delays"] = f.delays([100, 400, 750], 790)
    out["outcome"] = f.outcome()
    out["trades"] = [f.trade("buy", "b", 3, "likely", 740), f.trade("sell", "b", 1, "manual", 760)]
    out["paper"] = f.paper(780)
    f.settle()
    out["settled"] = f.paper(799)
    f.rewind()
    out["rewound"] = f.paper(799)
    return json.loads(json.dumps(out, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def rounded(x):
    """Compare floats to 12 significant digits: libm differs between macOS and Linux in the last bits."""
    if isinstance(x, float):
        return float(f"{x:.12g}")
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return x


def test_recorded_timeline_matches_frozen_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(inplay, "ROOT", tmp_path)  # local data/pbp_weights.json must not change the result
    got = snapshot(tmp_path)
    want = json.loads(GOLDEN.read_text())
    assert rounded(json.loads(json.dumps(got, sort_keys=True))) == rounded(want)


def test_replay_result_visible_only_at_fight_end(tmp_path):
    f = build(tmp_path)
    for now in (f.start, f.end, f.end - 1):
        state = f.state(now)
        assert (state["result"], state["outcome"]) == (
            ({"a": "yes", "b": "no"}, {"winner": "a", "method": "ko"}) if now == f.end else ({}, None)
        )


def test_live_paper_marks_only_use_current_executable_bids(tmp_path, monkeypatch):
    f = build(tmp_path)
    f.start = None
    monkeypatch.setattr("time.time", lambda: 1400)
    f.receipts["Kalshi"] = 1400
    f.ledger.trade("buy", "a", 2, 0.45, {}, "R2", 1390, ticker="TA")
    quote = dict(f.books["a"].at(1400, 59), ticker="TA")
    f.quotes = {"a": quote}
    assert f.paper()["positions"][0]["bid"] == 0.43
    for change in ({"ts": 1401}, {"ts": 1394}, {"bid": 0.60}, {"close": 1400}):
        f.quotes["a"] = {**quote, **change}
        assert f.paper()["positions"][0]["bid"] is None, change


def test_delay_ignores_crossed_moves_and_requires_a_fresh_mark(tmp_path):
    f = build(tmp_path)
    quote = f.books["a"].at(1010, 59)
    f.books["a"] = Book(
        [
            quote,
            dict(quote, ts=1070, bid=0.75),
            dict(quote, ts=1130, bid=0.55, ask=0.57),
            dict(quote, ts=1250, bid=0.65, ask=0.67),
        ]
    )
    rows = f.delays([10, 70, 190], 250)["rows"]
    assert rows[0] == {"delay": 120, "reason": None}
    assert rows[1:] == [{"delay": None, "reason": "no price at the mark"}] * 2


def test_live_totals_wait_for_both_stat_receipts(tmp_path):
    f = build(tmp_path)
    f.start = None
    f.stats = f.rounds[1][1]
    f.receipts = {"Stats A": 1200, "Stats B": 1201}
    assert f.state(1200)["stats"] is None
    assert f.state(1201)["stats"] == f.stats.tolist()
