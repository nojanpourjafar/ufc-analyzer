"""Offline in-play invariants. All fight, feed and book fixtures are synthetic."""

import io
import json
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import inplay as model
from ufc_analyzer import inplay_data as feed
from ufc_analyzer import inplay_history as history
from ufc_analyzer import inplay_markets as markets
from ufc_analyzer import inplay_replay as replay
from ufc_analyzer import inplay_risk as risk
from ufc_analyzer import inplay_training as training
from ufc_analyzer.data import to_fight_stats, to_fights
from ufc_analyzer.inplay_calibration import pav


def raw_cards(path):
    events, results, stats = [], [], []
    for year in range(2023, 2028):
        event = f"Card {year}"
        events.append([event, f"March 01, {year}"])
        for i, method in enumerate(["Submission", "KO/TKO", "Decision - Unanimous"]):
            a, b = "Alpha", f"Bravo {i}{'x' * i}"  # distinct once digits are dropped
            bout = f"{b} vs. {a}"
            results.append(
                [event, bout, "W/L" if i == 0 else "L/W", "Open", method, 3, "5:00", "3 Rnd (5-5-5)"]
            )
            for n in [1, 2, 3]:
                for fighter in [a, b]:
                    sig = "5 of 10" if fighter == a else "3 of 8"
                    stats.append(
                        [
                            event,
                            bout,
                            f"Round {n}",
                            fighter,
                            0,
                            sig,
                            "1 of 2",
                            i,
                            "1:12",
                            *[sig, sig, "0 of 0", "0 of 0", sig, "0 of 0", "0 of 0", 0],
                        ]
                    )
    for key, rows, cols in [
        ("event_details", events, "EVENT,DATE"),
        ("fight_results", results, "EVENT,BOUT,OUTCOME,WEIGHTCLASS,METHOD,ROUND,TIME,TIME FORMAT"),
        (
            "fight_stats",
            stats,
            "EVENT,BOUT,ROUND,FIGHTER,KD,SIG.STR.,TD,SUB.ATT,CTRL,TOTAL STR.,HEAD,BODY,LEG,DISTANCE,CLINCH,GROUND,REV.",
        ),
    ]:
        pd.DataFrame(rows, columns=cols.split(",")).to_csv(path / f"ufc_{key}.csv", index=False)
    prefight_tables(path)


def prefight_tables(path):
    """The pre-fight model's own tables, plus two 1998 results so its first yearly fit has a past."""
    raw, events, stats = (pd.read_csv(path / name) for name in history.FILES)
    fights = to_fights(raw, events)[0]
    early = fights.head(2).assign(
        date=pd.to_datetime(["1998-01-01", "1998-02-01"]), event="Early", result=[0.0, 1.0]
    )
    pd.concat([early, fights]).to_csv(path / "fights.csv", index=False)
    to_fight_stats(stats).to_csv(path / "fight_stats.csv", index=False)
    (path / "fighters.csv").write_text("name,height_in,reach_in,stance,dob\n")
    (path / "odds.csv").write_text("date,red,blue,red_odds,blue_odds,winner\n")


@pytest.fixture
def cards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tmp_path = tmp_path / "data"
    tmp_path.mkdir()
    monkeypatch.setattr(history, "ROOT", tmp_path)
    raw_cards(tmp_path)
    return tmp_path


def test_same_day_frozen_priors_and_no_final_round_info(cards):
    _, _, _, a, b = next(r for r in history.history() if r[0].date.year == 2026)
    np.testing.assert_equal(history.priors("2026-03-01", "Bravo 0", "Alpha"), (b, a))
    with pytest.raises(ValueError, match="reserved"):
        history.priors("2027-01-01", "Alpha", "Bravo")
    d = history.dataset()
    assert len(d) == 24
    assert not d.date.str.startswith("2027").any()
    assert d.n.tolist() == [1, 2] * 12
    assert all(x[0] == 0 for x in d.x[:6])
    assert d.x.iloc[6][0] != 0
    assert d.a.iloc[0] == "Alpha" and d.y.iloc[0] == 0
    path = cards / "ufc_fight_stats.csv"
    raw = pd.read_csv(path)
    raw.loc[(raw.ROUND == "Round 3") & (raw.FIGHTER == "Alpha"), "KD"] = 9
    raw.to_csv(path, index=False)
    altered = history.dataset()
    for name in ("x", "c"):
        np.testing.assert_array_equal(np.stack(d[name]), np.stack(altered[name]))


@pytest.mark.parametrize("issue", ["missing", "duplicate", "invalid"])
def test_stop_at_first_bad_round(cards, issue):
    path = cards / "ufc_fight_stats.csv"
    raw = pd.read_csv(path)
    if issue == "missing":
        raw = raw.iloc[1:]
    elif issue == "duplicate":
        raw = pd.concat([raw, raw.iloc[:1]])
    else:
        raw.loc[0, "CTRL"] = "--"
    raw.to_csv(path, index=False)
    d = history.dataset()
    assert len(d) == 22
    assert not ((d.event == "Card 2023") & (d.b == "Bravo 0")).any()


def test_holdout_outcome_mutation_does_not_change_fitted_weights_or_other_same_day_scores(cards, monkeypatch):
    monkeypatch.setattr(training, "ROOT", cards)
    monkeypatch.setattr(training, "WEIGHTS", cards / "weights.json")

    path = cards / "ufc_fight_results.csv"
    raw = pd.read_csv(path)
    raw.loc[(raw.EVENT != "Card 2026") & (raw.METHOD == "KO/TKO"), "ROUND"] = 2
    raw.to_csv(path, index=False)
    training.experiment()
    folds = json.loads((cards.parent / "inplay_report.json").read_text())["walk_forward"]
    assert list(folds) == ["2024", "2025"]
    assert folds["2024"]["train_rows"] < folds["2025"]["train_rows"]
    weights = json.loads(training.WEIGHTS.read_text())
    assert weights["cutoff"] == "2026"
    first = json.loads((cards / "rounds.json").read_text())
    assert len(first) == 6 and all(r["date"].startswith("2026") for r in first)
    for row in first:
        assert "finish" not in row
        assert set(row["finish_mass"]) == {str(i) for i in range(row["n"] + 1, row["total"] + 1)}
        assert all(0 <= mass <= 1 for mass in row["finish_mass"].values())
        decisions = row["prob"]["a_decision"] + row["prob"]["b_decision"]
        assert sum(row["finish_mass"].values()) + decisions == pytest.approx(1)
    path = cards / "ufc_fight_results.csv"
    raw = pd.read_csv(path)
    raw.loc[raw.EVENT == "Card 2026", "OUTCOME"] = "L/W"
    raw.loc[raw.EVENT == "Card 2026", "METHOD"] = "Submission"
    raw.to_csv(path, index=False)
    training.experiment()
    second = json.loads((cards / "rounds.json").read_text())
    assert first[0]["y"] != second[0]["y"]
    assert [r["prob"] for r in first] == [r["prob"] for r in second]
    assert [r["finish_mass"] for r in first] == [r["finish_mass"] for r in second]
    assert weights == json.loads(training.WEIGHTS.read_text())


def test_committed_model_swaps_winner_and_all_methods():
    w = json.loads(model.WEIGHTS.read_text())
    a = np.array([1450, 0.4, 0.25, 0.2, 0.2, 0.1])
    b = np.array([1550, 0.55, 0.3, 0.12, 0.15, 0.19])
    rounds = np.array([[1, 5, -1, 2, 3, 0, 12], [0, -4, -3, 0, -1, 1, -20]])
    p = model.score(w, *model.features(a, b, rounds, 5))
    reverse = model.score(w, *model.features(b, a, -rounds, 5))
    assert p["a"] + p["b"] == pytest.approx(1)
    for side, other in [("a", "b"), ("b", "a")]:
        assert sum(p[side + "_" + method] for method in model.METHODS) == pytest.approx(p[side])
        for method in model.METHODS:
            key = side + "_" + method
            assert 0 <= p[key] <= 1
            assert p[key] == pytest.approx(reverse[other + "_" + method])


@pytest.mark.parametrize(
    ("rounds", "error"),
    [
        ([], "invalid scheduled fight, prior or round dimensions"),
        ([[1, 2]], "invalid scheduled fight, prior or round dimensions"),
        (np.zeros((3, 7)), "invalid scheduled fight, prior or round dimensions"),
        (np.full((1, 7), np.nan), "nonfinite input"),
    ],
)
def test_reject_incomplete_or_postfight_input(rounds, error):
    with pytest.raises(ValueError, match=error):
        model.features(np.zeros(6), np.zeros(6), rounds, 3)


def test_calibration_ties_and_monotonicity():
    levels, rates = pav(np.array([0.1, 0.2, 0.2, 0.3, 0.4]), np.array([0, 1, 1, 0, 1]))
    np.testing.assert_allclose(levels, [0.1, 0.3, 0.4])
    np.testing.assert_allclose(rates, [0, 2 / 3, 1])


@pytest.mark.parametrize(
    "row",
    [
        {"yes_bid": {"close": 38}, "yes_ask": {"close": 42}, "volume": 10},
        {"yes_bid": {"close": "0.3800"}, "yes_ask": {"close": "0.4200"}, "volume": 10},
        {
            "yes_bid": {"close_dollars": "0.3800"},
            "yes_ask": {"close_dollars": "0.4200"},
            "volume_fp": "10.00",
        },
    ],
)
def test_normalize_candle(row):
    assert feed.candle(dict(row, end_period_ts=60)) == (60, 0.38, 0.42, 10)
    assert feed.candle({"end_period_ts": 60}) == (60, None, None, 0)


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(feed, "ROOT", tmp_path)
    conn = feed.db()
    yield conn
    conn.close()


def test_match_unordered_names_one_day_and_ambiguity(database):
    sql = "insert into fights values(?,?,?,?,?)"
    database.execute(sql, ("x", "2026-05-01", "José Aldo", "B B", "[]"))
    assert feed.match(database, "2026-05-02", "BB", "Jose Aldo") == ("x", [])
    with pytest.raises(ValueError, match="no unique match for 2026-05-03 BB Jose Aldo"):
        feed.match(database, "2026-05-03", "BB", "Jose Aldo")
    database.execute(sql, ("y", "2026-05-02", "B B", "Jose Aldo", "[]"))
    with pytest.raises(ValueError, match="no unique match for 2026-05-02 BB Jose Aldo"):
        feed.match(database, "2026-05-02", "BB", "Jose Aldo")


def test_retry_after_cache_and_refresh(database, monkeypatch):
    sleeps = []
    calls = []

    def response(req, timeout):
        calls.append(req.full_url)
        assert req.get_method() == "GET"
        if len(calls) == 1:
            raise HTTPError(req.full_url, 429, "limited", {"Retry-After": "7"}, None)
        return io.BytesIO(str(len(calls)).encode())

    monkeypatch.setattr(feed, "urlopen", response)
    monkeypatch.setattr(feed.time, "sleep", sleeps.append)
    url = "https://example.invalid/fixture"
    assert feed.get(database, url) == b"2"
    assert feed.get(database, url) == b"2"
    assert feed.get(database, url, True) == b"3"
    assert 7 in sleeps
    assert len(calls) == 3
    assert database.execute("select payload from snapshots").fetchall() == [(b"3",)]


def play(t, kind, n=1):
    return {"wallclock": t, "period": {"number": n}, "type": {"text": kind}, "id": str(t)}


def test_timeline_epoch_timezone_dedup_and_restart():

    assert feed.stamp("1970-01-01T01:00:00+01:00") == 0
    with pytest.raises(ValueError, match="UTC offset missing"):
        feed.stamp("2026-02-01T23:00:00")
    plays = [
        play(100, "Round Start"),
        play(110, "Submission Attempt"),
        play(110, "Submission Attempt"),
        play(120, "Round Pause"),
        play(125, "Knockdown"),
        play(140, "Round Unpause"),
        play(155, "Round End"),
        play(215, "Round Start", 2),
        play(226, "Fight Over", 2),
    ]
    rows = list(risk.ticks(list(reversed(plays))))
    assert [(ts, t) for ts, t, x in rows] == [(100, 0), (115, 15), (150, 30), (215, 300)]
    assert not rows[0][2].any()
    assert rows[1][2][0] == 1
    assert rows[2][2][3] == 0
    assert rows[2][2][5] == pytest.approx(np.exp(-40 / 45))


SIGNAL = {"ts": 100, "ticker": "F", "day": "2026-03-01", "fight": "f1", "p": 0.48, "y": 1, "stop": 200}
QUOTE = {"ts": 100, "bid": 0.38, "ask": 0.40, "size": 1, "status": "active"}


def test_net_threshold_one_entry_per_fight_and_settlement_independence():
    assert replay.fee(0.01) == 0.01
    assert replay.fee(0.50) == 0.02
    assert replay.fee(0.99) == 0.01
    signals = [SIGNAL, dict(SIGNAL, ts=101, ticker="G")]
    win = replay.run(signals, {"F": [QUOTE], "G": [QUOTE]}, 0)
    assert win["count"] == win["eligible"] == 1
    assert win["trades"][0]["cost"] == 0.43
    assert win["net"] == 0.57
    loss = replay.run([dict(SIGNAL, y=0)], {"F": [QUOTE]}, 0)
    assert loss["net"] == -0.43
    assert loss["roi"] == -1
    assert replay.run([dict(SIGNAL, p=0.479)], {"F": [QUOTE]}, 0)["count"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"ts": 101},
        {"ts": 94},
        {"status": "suspended"},
        {"rejected": True},
        {"size": 0},
        {"size": np.nan},
        {"bid": 0.42},
        {"ask": None},
        {"bid": None},
    ],
)
def test_ineligible_quotes_do_not_fill(change):
    assert replay.run([SIGNAL], {"F": [dict(QUOTE, **change)]}, 0)["count"] == 0


def test_bad_forecast_cannot_trade():
    for p in (np.nan, np.inf, 1.1):
        assert replay.run([dict(SIGNAL, p=p)], {"F": [QUOTE]}, 0)["count"] == 0


def test_no_fill_when_suspended_even_if_input_is_unsorted():
    quotes = [dict(QUOTE, status="suspended"), dict(QUOTE, ts=99)]
    assert replay.run([SIGNAL], {"F": quotes}, 0)["count"] == 0


def test_delay_order_latency_and_cutoff():
    assert replay.DELAYS == (0, 5, 10, 15, 20, 30, 45, 60, 90)
    with pytest.raises(ValueError, match="invalid clock settings"):
        replay.run([SIGNAL], {"F": [QUOTE]}, 1, order=2)
    # No offer at decision. A future quote before order arrival cannot create one.
    assert replay.run([SIGNAL], {"F": [dict(QUOTE, ts=104)]}, 5, order=2)["count"] == 0
    for change in ({"ask": 0.45}, {"status": "suspended"}, {"rejected": True}):
        book = [QUOTE, dict(QUOTE, ts=105, **change)]
        assert replay.run([SIGNAL], {"F": book}, 5, order=2)["count"] == 0
    assert replay.run([dict(SIGNAL, stop=105)], {"F": [QUOTE]}, 5)["count"] == 0
    assert replay.run([SIGNAL], {"F": [QUOTE]}, 5, order=2)["trades"][0]["ts"] == 105


def test_day_block_bootstrap_and_drawdown():
    trades = [
        {"day": "D1", "cost": 0.5, "pnl": 0.5},
        {"day": "D1", "cost": 0.5, "pnl": -0.5},
        {"day": "D2", "cost": 0.5, "pnl": -0.5},
    ]
    report = replay.summary(trades)
    assert report["day_pnl"] == {"D1": 0, "D2": -0.5}
    assert report["net_ci"] == [-1, 0]
    assert report["roi_ci"] == [-1, 0]
    assert report["profit_factor"] == 0.5
    assert report["drawdown"] == 1
    assert replay.summary([])["roi"] is None


def test_reject_duplicate_results(cards):
    path = cards / "ufc_fight_results.csv"
    raw = pd.read_csv(path)
    pd.concat([raw, raw.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="ambiguous"):
        history.dataset()


def test_reliability_bins_include_endpoint():
    summary = model.metrics([0, 1, 1, 0], [0, 0.5, 0.75, 1.0])
    assert summary["n"] == 4
    assert summary["brier"] == pytest.approx(0.328125)
    assert summary["reliability"] == [[1, 0, 0], [1, 0.5, 1], [1, 0.75, 1], [1, 1, 0]]
    for invalid in [[0.1, np.nan], [1.2, 0.1], [0.3], []]:
        with pytest.raises(ValueError, match="invalid probability sample"):
            model.metrics([0, 1], invalid)


def test_symmetric_features_and_odd_margin():
    a, b = np.arange(6), np.ones(6)
    d = np.array([[1, -2, 5, 2, 3, 4, 0], [-1, 2, -4, 2, 1, -1, 5]])
    x, c = model.features(a, b, d, 3)
    flipped, even = model.features(b, a, -d, 3)
    np.testing.assert_allclose(x, -flipped)
    np.testing.assert_allclose(c, even)
    np.testing.assert_array_equal(x[6:13], d[-1])
    np.testing.assert_array_equal(x[13:20], d.sum(axis=0))
    with pytest.raises(ValueError, match="invalid scheduled fight, prior or round dimensions"):
        model.features(a, b, d, 4)
    with pytest.raises(ValueError, match="nonfinite input"):
        model.features(np.full(6, np.nan), b, d, 3)


def test_catalog_pagination_respects_series_and_current_metadata(database, monkeypatch):
    calls = []

    def response(req, timeout):
        assert req.get_method() == "GET"
        parts = urlsplit(req.full_url)
        if parts.path.endswith("/cutoff"):
            return io.BytesIO(b"{}")
        params = parse_qs(parts.query)
        assert params["series_ticker"] == ["KXUFCFIGHT"]
        archive = "/historical/" in parts.path
        page = params.get("cursor", [""])[0]
        calls.append((archive, page))
        ticker = "KXUFCFIGHT-" + ("FIRST" if not page else "SECOND")
        body = {
            "markets": [
                {
                    "ticker": ticker,
                    "event_ticker": "KXUFCFIGHT-X",
                    "title": "archived" if archive else "current",
                },
                {"ticker": "OTHER-UNRELATED"},
            ],
            "cursor": "next" if not page else "",
        }
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(feed, "SERIES", ("KXUFCFIGHT",))
    monkeypatch.setattr(feed, "urlopen", response)
    monkeypatch.setattr(feed.time, "sleep", lambda t: None)
    feed.catalog()
    assert calls == [(True, ""), (True, "next"), (False, ""), (False, "next")]
    rows = database.execute("select ticker,archive,metadata from markets order by ticker").fetchall()
    assert [k for k, _, __ in rows] == ["KXUFCFIGHT-FIRST", "KXUFCFIGHT-SECOND"]
    assert all(not flag and json.loads(data)["title"] == "current" for _, flag, data in rows)


def test_metric_sample_is_independent_of_execution():
    signals = [SIGNAL, dict(SIGNAL, ticker="G", p=0.52, y=0, ts=101)]
    traded = replay.run(signals, {"F": [QUOTE], "G": [QUOTE]}, 0)
    rejected = replay.run(signals, {"F": [dict(QUOTE, rejected=True)], "G": [dict(QUOTE, rejected=True)]}, 0)
    assert traded["count"] == 1 and rejected["count"] == 0
    for key in ("model", "market", "informed"):
        assert traded[key] == rejected[key]
        assert traded[key]["n"] == 2


def test_espn_paginated_wallclock_not_card_time(database, monkeypatch):
    calls = []

    def response(req, timeout):
        url = urlsplit(req.full_url)
        assert req.get_method() == "GET"
        calls.append(url.path)
        if url.path.endswith("/scoreboard"):
            competitors = [{"athlete": {"displayName": name}} for name in ["Alpha", "Bravo"]]
            body = {
                "events": [
                    {
                        "id": "42",
                        "date": "2026-05-10T18:00:00Z",
                        "competitions": [{"id": "7", "competitors": competitors}],
                    }
                ]
            }
        else:
            assert url.path.endswith("/events/42/competitions/7/plays")
            page = parse_qs(url.query)["page"][0]
            start = play("2026-05-11T00:00:00Z", "Round Start")
            end = play("2026-05-11T00:00:40Z", "Fight Over")
            body = {"pageCount": 2, "items": [start] if page == "1" else [start, end]}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(feed, "urlopen", response)
    monkeypatch.setattr(feed.time, "sleep", lambda t: None)
    feed.espn(2026)
    key, events = feed.match(database, "2026-05-10", "Bravo", "Alpha")
    assert key == "42/competitions/7"
    assert len(calls) == 3
    rows = list(feed.timeline(events))
    assert len(rows) == 2
    assert rows[0][0] == feed.stamp("2026-05-11T00:00:00Z")
    assert rows[1][0] - rows[0][0] == 40


@pytest.mark.parametrize("archive", [True, False])
def test_collect_cached_bars_and_deduplicate_trade_prints(database, monkeypatch, archive):
    ticker = "KXUFCFIGHT-TEST"
    database.execute("insert into markets values(?,?,?)", (ticker, int(archive), "{}"))
    calls = []

    def response(req, timeout):
        assert req.get_method() == "GET"
        path = urlsplit(req.full_url).path
        calls.append(path)
        if path.endswith("/candlesticks"):
            prefix = "/historical" if archive else "/series/KXUFCFIGHT"
            assert path.endswith(f"{prefix}/markets/{ticker}/candlesticks")
            body = {
                "candlesticks": [
                    {"end_period_ts": 240, "yes_bid": {"close": 40}, "yes_ask": {"close": 45}, "volume": 8}
                ]
            }
        else:
            assert path.endswith("/trades")
            body = {
                "trades": [
                    {"ticker": ticker, "trade_id": "u", "created_time": "1970-01-01T00:04:00Z"},
                    {"ticker": "OTHER"},
                ]
            }
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(feed, "urlopen", response)
    monkeypatch.setattr(feed.time, "sleep", lambda t: None)
    for _ in range(2):
        feed.collect(database, ticker, 200, 300, prints=True)
    assert len(calls) == 3
    assert database.execute("select * from bars").fetchall() == [(ticker, 240, 0.4, 0.45, 8)]
    assert database.execute("select id,ticker,ts from prints").fetchall() == [("u", ticker, 240.0)]


def test_pagination_loop_stops_on_repeated_cursor(database, monkeypatch):
    monkeypatch.setattr(feed, "urlopen", lambda req, timeout: io.BytesIO(b'{"cursor":"same"}'))
    monkeypatch.setattr(feed.time, "sleep", lambda t: None)
    with pytest.raises(ValueError, match="cursor"):
        list(feed.pages(database, "/markets"))


def test_snapshot_is_read_only_and_records_receipts(database, monkeypatch, tmp_path):
    calls = []
    ticker = "KXUFCFIGHT-TEST"

    def response(req, timeout):
        assert req.get_method() == "GET" and req.data is None
        calls.append(req.full_url)
        if req.full_url.endswith(ticker):
            body = {
                "market": {
                    "ticker": ticker,
                    "status": "active",
                    "yes_bid_dollars": ".31",
                    "yes_ask_dollars": ".35",
                    "result": "unavailable",
                }
            }
        else:
            body = {}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(feed, "urlopen", response)
    monkeypatch.setattr(feed.time, "sleep", lambda t: None)
    with pytest.raises(ValueError, match="expected UFC ticker"):
        feed.snapshot("INVALID-SERIES")
    with pytest.raises(ValueError, match="numeric ESPN IDs required"):
        feed.snapshot(ticker, "1,2,athlete")
    assert calls == []
    feed.snapshot(ticker, "1,2,3")
    assert len(calls) == 4
    assert calls[0].endswith("/markets/" + ticker)
    assert calls[1].endswith("/orderbook")
    assert calls[2].endswith("/plays?limit=1000")
    assert calls[3].endswith("/competitors/3/statistics")
    view = json.loads((tmp_path / "snapshot.json").read_text())
    assert "result" not in view and "received" in view and view["ticker"] == ticker
    assert database.execute("select count(*) from snapshots").fetchone() == (4,)


@pytest.mark.parametrize("bad", [{"ts": np.nan}, {"stop": np.nan}, {"stop": np.inf}])
def test_missing_or_nonfinite_clock_cannot_trade(bad):
    forecasts = [dict(SIGNAL, **bad)]
    quotes = [QUOTE, dict(QUOTE, ts=210)]
    assert replay.run(forecasts, {"F": quotes}, 0)["count"] == 0


@pytest.mark.parametrize("delay,order,ttl", [(np.nan, 0, 5), (np.inf, 0, 5), (0, 0, np.nan), (0, 0, np.inf)])
def test_nonfinite_clock_settings(delay, order, ttl):
    with pytest.raises(ValueError, match="invalid clock settings"):
        replay.run([SIGNAL], {"F": [QUOTE]}, delay, order, ttl)


def test_conflicting_quotes_at_same_instant_invalidate_book():
    quotes = [QUOTE, dict(QUOTE, status="paused"), QUOTE]
    assert replay.run([SIGNAL], {"F": quotes}, 0)["count"] == 0
    assert replay.run([SIGNAL], {"F": [QUOTE, QUOTE]}, 0)["count"] == 1


def test_risk_tick_uses_observed_prefix_only():
    prefix = [play(100, "Round Start"), play(115, "Submission Attempt"), play(120, "Reversal")]
    left = list(risk.ticks(prefix + [play(130, "Fight Over")]))
    right = list(risk.ticks(prefix + [play(134, "Knockdown"), play(180, "Fight Over")]))
    assert [(t, s) for t, s, x in left] == [(100, 0), (115, 15)]
    assert left[1][2][0] == 1 and left[1][2][4] == 0
    for i, (_, _, x) in enumerate(left):
        np.testing.assert_array_equal(x, right[i][2])
    assert right[2][2][4] == 1


def test_risk_design_invariant_to_names_and_checks_clock():
    a, b = np.arange(6), np.ones(6)
    x = risk.design(a, b, 3, [0, 315])
    assert x.shape == (2, 9)
    np.testing.assert_array_equal(x, risk.design(b, a, 3, [0, 315]))
    np.testing.assert_array_equal(x[:, :4], [[1, 900, 0, 0], [1, 585, 15, 1]])
    with pytest.raises(ValueError, match="invalid fight clock"):
        risk.design(a, b, 3, [900])
    with pytest.raises(ValueError, match="invalid event vectors"):
        risk.design(a, b, 3, [0], np.zeros((2, 10)))


def test_risk_clock_labels_and_minimum_distinct_fights(cards, monkeypatch):
    monkeypatch.setattr(risk, "WEIGHTS", cards / "small_weights.json")
    ids, x, y, excluded = risk._sample(None)
    assert not excluded
    assert len(ids) == len(x) == len(y) == 12 * 60
    assert all(day < "2027" for day, key, ts in ids)
    assert y[:60].sum(axis=0).tolist() == [60, 2, 4, 20, 4]
    assert y[60:120].sum(axis=0).tolist() == [0, 2, 4, 20, 0]
    assert not y[120:180].any()
    with pytest.raises(ValueError, match="distinct"):
        risk.risk()
    assert not risk.WEIGHTS.exists()


def test_market_target_mass_conservation():
    row = {
        "prob": {
            "a": 0.6,
            "b": 0.4,
            "a_sub": 0.25,
            "a_ko": 0.15,
            "a_decision": 0.2,
            "b_sub": 0.1,
            "b_ko": 0.1,
            "b_decision": 0.2,
        },
        "finish_mass": {"2": 0.4, "3": 0.2},
    }
    assert markets.probability(row, "sub") == pytest.approx(0.35)
    assert markets.probability(row, "distance") == pytest.approx(0.4)
    assert markets.probability(row, "round_1") is None
    assert markets.probability(row, "round_2") == pytest.approx(0.4)
    for rnd in ("2", "3"):
        assert sum(markets.probability(row, side + "_round_" + rnd) for side in "ab") == pytest.approx(
            row["finish_mass"][rnd]
        )


def test_market_binding_and_strict_receipt_gate(database, monkeypatch, tmp_path):
    monkeypatch.setattr(markets, "ROOT", tmp_path)
    event = "KXUFCFIGHT-26MAR01TEST"
    ticker = event + "-A"
    rule = "If Alpha  wins the Alpha vs Bravo professional MMA fight originally scheduled for Mar 1, 2026, then the market resolves to Yes."
    meta = {
        "ticker": ticker,
        "event_ticker": event,
        "result": "yes",
        "yes_sub_title": "Alpha",
        "rules_primary": rule,
    }
    other = dict(
        meta, ticker=event + "-B", yes_sub_title="Bravo", rules_primary=rule.replace("Alpha", "Bravo", 1)
    )
    assert not markets.winner_pair([meta, dict(other, rules_primary=rule)], "Alpha", "Bravo", "2026-03-01")
    database.execute("insert into markets values(?,?,?)", (other["ticker"], 1, json.dumps(other)))
    key = "1/competitions/2"
    day = int(feed.stamp("2026-03-02T00:00:00Z"))
    items = [
        play(day + 60, "Round Start"),
        play(day + 360, "Round End"),
        play(day + 420, "Round Start", 2),
        play(day + 530, "Fight Over", 2),
    ]
    with database:
        database.execute("insert into markets values(?,?,?)", (ticker, 1, json.dumps(meta)))
        database.execute(
            "insert into fights values(?,?,?,?,?)", (key, "2026-03-02", "Bravo", "Alpha", json.dumps(items))
        )
        database.executemany(
            "insert into bars values(?,?,?,?,?)",
            [(ticker, day + 420, 0.58, 0.6, 1), (ticker, day + 480, 0.38, 0.4, 1)],
        )
    contract = {
        "ticker": ticker,
        "event_ticker": event,
        "a": "Alpha",
        "b": "Bravo",
        "date": "2026-03-01",
        "target": "a",
        "espn_id": key,
    }
    for change, error in (
        ({"event_ticker": "wrong"}, f"event mismatch {ticker}"),
        ({"espn_id": "wrong"}, "ESPN identifier mismatch"),
        ({"ticker": "KXUFCFIGHT-UNKNOWN"}, "unknown contract KXUFCFIGHT-UNKNOWN"),
        ({"target": "a_sub"}, f"wrong target {ticker}"),
        ({"target": "b"}, f"unverified YES side or wording {ticker}"),
    ):
        with pytest.raises(ValueError, match=error):
            markets.binding(database, dict(contract, **change))
    (tmp_path / "rounds.json").write_text(json.dumps([dict(contract, n=1, prob={"a": 0.6, "b": 0.4})]))
    pd.DataFrame([contract]).to_csv(tmp_path / "contracts.csv", index=False)
    with pytest.raises(ValueError, match="missing"):
        markets.replay(strict=True)
    assert "missing" in json.loads((tmp_path / "scenarios_strict.json").read_text())["warning"]
    scenario = markets.replay()
    assert scenario["KXUFCFIGHT"][0]["count"] == 0
    assert scenario["KXUFCFIGHT"][60]["count"] == 1
    contract["available_1"] = "2026-03-02T00:08:03Z"
    pd.DataFrame([contract]).to_csv(tmp_path / "contracts.csv", index=False)
    strict = markets.replay(strict=True)
    assert strict["KXUFCFIGHT"][0]["trades"][0]["ts"] == day + 483
    assert strict["KXUFCFIGHT"][60]["count"] == 0
    assert strict["no_trade"]["net"] == 0
    pd.DataFrame([contract, contract]).to_csv(tmp_path / "contracts.csv", index=False)
    with pytest.raises(ValueError, match="repeated"):
        markets.replay(strict=True)


def test_short_winner_title_uses_rules(database, tmp_path, monkeypatch):
    monkeypatch.setattr(markets, "ROOT", tmp_path)
    database.execute("insert into fights values(?,?,?,?,?)", ("f", "2026-10-10", "A North", "B South", "[]"))
    event = "KXUFCFIGHT-26OCT10NORSOU"
    row = {
        "event_ticker": event,
        "title": "A North wins",
        "yes_sub_title": "A North",
        "rules_primary": "If A North wins the North vs South professional MMA fight",
    }
    database.execute("insert into markets values(?,?,?)", (event + "-NOR", 1, json.dumps(row)))
    database.commit()
    markets.candidates()
    assert pd.read_csv(tmp_path / "candidates.csv").espn_id.tolist() == ["f"]


def test_download_reserve_and_holdout(database, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(feed.shutil, "disk_usage", lambda path: SimpleNamespace(free=12 * 1024**3))
    with pytest.raises(OSError, match="12 GiB"):
        feed.get(database, "https://example.invalid")
    with pytest.raises(ValueError, match="reserved"):
        feed.espn(2027)
