"""Boundary and orientation checks for the in-play model, risk fit, archive reads and replay.

Each test pins one rule that a one-character slip (flipped sign, off-by-one, swapped side) would break.
"""

import csv
import json
import sqlite3
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ufc_analyzer import inplay
from ufc_analyzer import inplay_data as data
from ufc_analyzer import inplay_history as hist
from ufc_analyzer import inplay_markets as markets
from ufc_analyzer import inplay_replay as replay
from ufc_analyzer import inplay_risk as risk
from ufc_analyzer.model import _sigmoid


def _play(ts, text, period=0, **extra):
    return {"wallclock": ts, "type": {"text": text}, "period": {"number": period}, **extra}


# --- inplay.py -------------------------------------------------------------------------------


def test_training_orients_features_to_the_winner_for_both_outcomes():
    rows = [(u, v, y) for u in (-1, 1) for v in (-1, 1) for y in (0, 1)] * 5
    import pandas as pd

    frame = pd.DataFrame(
        {
            "x": [np.array([float(u), float(v)]) for u, v, _ in rows],
            "c": [np.array([1.0]) for _ in rows],
            "y": [float(y) for _, _, y in rows],
            # submission when the winner's first feature is positive, else KO when the winner's second is
            "m": [0 if u * (2 * y - 1) > 0 else (1 if v * (2 * y - 1) > 0 else 2) for u, v, y in rows],
        }
    )
    w = inplay.train(frame, l2=0.1)
    oriented = np.column_stack((np.stack(frame.x) * (2 * frame.y.to_numpy()[:, None] - 1), np.stack(frame.c)))
    sub = _sigmoid(oriented @ np.array(w["sub"]))
    assert (sub[frame.m == 0] > 0.8).all() and (sub[frame.m != 0] < 0.2).all()
    other = (frame.m != 0).to_numpy()
    ko = _sigmoid(oriented[other] @ np.array(w["ko"]))
    assert (ko[frame.m[other] == 1] > 0.8).all() and (ko[frame.m[other] == 2] < 0.2).all()


def test_training_is_unchanged_when_the_corners_are_relabelled():
    import pandas as pd

    rng = np.random.default_rng(3)
    x = rng.normal(size=(80, 3))
    y = (x[:, 0] + rng.normal(size=80) > 0).astype(float)
    m = rng.integers(0, 3, size=80)
    c = np.ones((80, 1))

    def frame(sign):
        flipped = y if sign > 0 else 1 - y
        return pd.DataFrame({"x": list(sign * x), "c": list(c), "y": flipped, "m": m})

    same, swapped = inplay.train(frame(1)), inplay.train(frame(-1))
    assert np.allclose(swapped["win"], same["win"])
    assert np.allclose(swapped["sub"], same["sub"]) and np.allclose(swapped["ko"], same["ko"])


def test_probability_one_shares_the_top_reliability_bin():
    out = inplay.metrics([1, 1], [0.95, 1.0])
    assert out["reliability"] == [[2, pytest.approx(0.975), 1.0]]


def test_metrics_accepts_certainty_and_rejects_values_above_it():
    assert inplay.metrics([1, 0], [1.0, 0.0])["n"] == 2
    with pytest.raises(ValueError, match="invalid probability sample"):
        inplay.metrics([1], [1.01])


def test_features_reject_exactly_scheduled_length_of_rounds():
    a = b = np.zeros(6)
    with pytest.raises(ValueError, match="invalid scheduled fight, prior or round dimensions"):
        inplay.features(a, b, np.zeros((3, 7)), 3)
    assert inplay.features(a, b, np.zeros((2, 7)), 3)[0].shape == (22,)


def test_features_orient_priors_and_last_round_to_fighter_a():
    a = np.array([1.0, 0, 0, 0, 0, 0])
    b = np.array([0.0, 0, 0, 0, 0, 0])
    rounds = np.zeros((2, 7))
    rounds[0, 1] = 10  # first round only: sig_landed lead
    rounds[1, 1] = 3  # last round
    x, c = inplay.features(a, b, rounds, 3)
    swapped, c_swapped = inplay.features(b, a, -rounds, 3)
    assert x[0] == 1.0 and swapped[0] == -1.0
    assert x[6 + 1] == 3.0  # last round row, not the first (10)
    assert x[6 + 7 + 1] == 13.0  # running total
    assert np.allclose(swapped, -x)  # corner swap flips every signed feature
    assert np.allclose(c_swapped, c)  # the context vector carries no side


def test_features_margin_per_remaining_round_divides_by_rounds_left():
    a = b = np.zeros(6)
    rounds = np.zeros((1, 7))
    rounds[0, 0] = 1  # one knockdown
    x, _ = inplay.features(a, b, rounds, 3)
    margin = np.tanh(2.0)
    assert x[-2] == pytest.approx(margin) and x[-1] == pytest.approx(margin / 2)


def test_features_knockdown_weight_in_margin_is_two():
    a = b = np.zeros(6)
    rounds = np.zeros((1, 7))
    rounds[0, 0] = 0.25
    assert inplay.features(a, b, rounds, 5)[0][-2] == pytest.approx(np.tanh(0.5))


def test_context_totals_ignore_which_corner_led():
    a = b = np.zeros(6)
    rounds = np.zeros((2, 7))
    rounds[:, 0] = [1, -3]
    c = inplay.features(a, b, rounds, 3)[1]
    assert c[-7] == 2.0  # |sum of knockdown difference| = |1 - 3|


def test_score_gives_corner_b_the_opposite_signed_features():
    w = {"win": [0.0], "sub": [1.0, 0.0], "ko": [0.0, 0.0]}
    out = inplay.score(w, np.array([2.0]), np.array([0.0]))
    assert out["a_sub"] > out["a"] * 0.8 and out["b_sub"] < out["b"] * 0.2
    assert out["a"] == out["b"] == 0.5


def test_score_ko_share_applies_to_the_non_submission_remainder():
    w = {"win": [0.0], "sub": [0.0, 0.0], "ko": [0.0, 0.0]}
    out = inplay.score(w, np.array([0.0]), np.array([0.0]))
    assert out["a_sub"] == pytest.approx(0.25)
    assert out["a_ko"] == pytest.approx(0.125) and out["a_decision"] == pytest.approx(0.125)
    w["sub"] = [0.0, -50.0]
    out = inplay.score(w, np.array([0.0]), np.array([1.0]))
    assert out["a_sub"] < 1e-9 and out["a_ko"] == pytest.approx(0.25)


# --- inplay_risk.ticks ---------------------------------------------------------------------


def _active(items):
    return [round(a, 6) for _, a, _ in risk.ticks(items)]


def test_ticks_stop_at_a_sixth_round_start():
    items = []
    for n in range(1, 7):
        start = (n - 1) * 310
        items += [_play(start, "Round Start", n), _play(start + 300, "Round End", n)]
    items += [_play(2200, "Round Start", 6), _play(2600, "Round End", 6), _play(2700, "Fight Over")]
    assert max(_active(items)) < 1500


def test_unpause_from_the_wrong_round_does_not_restart_the_clock():
    items = [
        _play(0, "Round Start", 1),
        _play(20, "Round Pause", 1),
        _play(30, "Round Unpause", 2),
        _play(100, "Fight Over"),
    ]
    assert _active(items) == [0, 15]


def test_unpause_of_the_current_round_resumes_ticks():
    items = [
        _play(0, "Round Start", 1),
        _play(20, "Round Pause", 1),
        _play(30, "Round Unpause", 1),
        _play(80, "Fight Over"),
    ]
    rows = list(risk.ticks(items))
    assert [r[1] for r in rows] == [0, 15, 30, 45, 60]
    assert [r[0] for r in rows] == [0, 15, 40, 55, 70]  # the pause is not counted as fight time


def test_play_exactly_at_a_tick_is_seen_by_that_tick():
    items = [_play(0, "Round Start", 1), _play(30, "Takedown", 1), _play(60, "Fight Over")]
    rows = list(risk.ticks(items))
    i = risk.ACTIONS.index("takedown")
    assert [r[1] for r in rows] == [0, 15, 30, 45]
    assert [r[2][i] for r in rows] == [0, 0, 1, 1]
    assert [r[2][len(risk.ACTIONS) + i] for r in rows][2:] == pytest.approx([1.0, np.exp(-15 / 45)])


def test_ticks_between_a_stop_and_restart_decay_old_events():
    items = [
        _play(0, "Round Start", 1),
        _play(1, "Knockdown", 1),
        _play(2, "Round End", 1),
        _play(92, "Round Start", 2),
        _play(120, "Round End", 2),
    ]
    rows = list(risk.ticks(items))
    second = [r for r in rows if r[1] >= 300]
    k = len(risk.ACTIONS) + risk.ACTIONS.index("knockdown")
    assert second[0][2][k] == pytest.approx(np.exp(-91 / 45))
    assert second[0][2][risk.ACTIONS.index("knockdown")] == 1


def test_ticks_emit_the_decayed_count_as_of_the_tick_not_the_next_play():
    items = [_play(0, "Round Start", 1), _play(1, "Knockdown", 1), _play(40, "Round End", 1)]
    rows = list(risk.ticks(items))
    k = len(risk.ACTIONS) + risk.ACTIONS.index("knockdown")
    assert [round(r[0], 6) for r in rows] == [0, 15, 30]
    assert rows[1][2][k] == pytest.approx(np.exp(-14 / 45))
    assert rows[2][2][k] == pytest.approx(np.exp(-29 / 45))


def test_second_round_ticks_continue_on_active_seconds_not_wall_seconds():
    items = [
        _play(0, "Round Start", 1),
        _play(300, "Round End", 1),
        _play(900, "Round Start", 2),
        _play(960, "Round End", 2),
    ]
    rows = list(risk.ticks(items))
    assert [r[1] for r in rows if r[1] >= 300] == [300, 315, 330, 345]
    assert [r[0] for r in rows if r[1] >= 300] == [900, 915, 930, 945]


def test_ticks_reject_a_nonfinite_timestamp():
    with pytest.raises(ValueError, match="invalid play timestamp"):
        list(risk.ticks([_play(float("nan"), "Round Start", 1)]))


# --- inplay_risk.design -------------------------------------------------------------------


def test_design_swapping_corners_changes_nothing():
    a = np.array([1500.0, 0.6, 0.1, 0.2, 0.3, 0.4])
    b = np.array([1400.0, 0.5, 0.2, 0.1, 0.4, 0.3])
    assert np.allclose(risk.design(a, b, 3, [0.0]), risk.design(b, a, 3, [0.0]))
    row = risk.design(a, b, 3, [0.0])[0]
    assert row[4] == 100.0 and np.allclose(row[5:], [0.3, 0.3, 0.7, 0.7])


def test_design_clock_columns_for_the_second_round():
    row = risk.design(np.zeros(6), np.zeros(6), 3, [330.0])[0]
    assert list(row[:4]) == [1.0, 900 - 330, 30.0, 1.0]


def test_design_clock_must_be_inside_the_scheduled_fight():
    z = np.zeros(6)
    assert risk.design(z, z, 3, [899.0]).shape[0] == 1
    for bad in ([900.0], [-1.0]):
        with pytest.raises(ValueError, match="invalid fight clock"):
            risk.design(z, z, 3, bad)
    with pytest.raises(ValueError, match="invalid fight clock"):
        risk.design(z, z, 3, [float("nan")])


def test_design_rejects_nonfinite_priors_and_events():
    z = np.zeros(6)
    bad = z.copy()
    bad[1] = np.nan
    with pytest.raises(ValueError, match="invalid fighter priors"):
        risk.design(bad, z, 3, [0.0])
    with pytest.raises(ValueError, match="nonfinite feature"):
        risk.design(z, z, 3, [0.0], events=[[np.nan] * 10])
    with pytest.raises(ValueError, match="invalid event vectors"):
        risk.design(z, z, 3, [0.0], events=[[0.0] * 9])


# --- inplay_risk._sample / risk ----------------------------------------------------------------


def _fight(day, name="A", minutes=4.75, rnd=1):
    return SimpleNamespace(
        date=datetime.fromisoformat(day), minutes=minutes, fighter_a=name, fighter_b="Z", round=rnd
    )


def _history(monkeypatch, fights, method=0, total=3):
    z = np.zeros(6)
    monkeypatch.setattr(risk, "history", lambda: iter([(f, total, method, z, z) for f in fights]))


FIGHT_PLAYS = [_play(1000, "Round Start", 1), _play(1400, "Fight Over")]


def test_clock_only_rows_cover_the_rounded_duration(monkeypatch):
    _history(monkeypatch, [_fight("2020-01-01", minutes=5.0125)])  # 300.75 s rounds to 301
    ids, _, y, _ = risk._sample(None)
    assert len(ids) == len(range(0, 301, 15))
    assert y[-1, 1] and y[-1, 0]  # one second from the end of a submission


def test_label_windows_are_inclusive_at_thirty_and_sixty_seconds(monkeypatch):
    _history(monkeypatch, [_fight("2020-01-01", minutes=5.0)])
    _, _, y, _ = risk._sample(None)
    secs = np.arange(0, 300, 15)
    assert list(y[:, 1]) == list(300 - secs <= 30)
    assert list(y[:, 2]) == list(300 - secs <= 60)
    assert list(y[:, 4]) == list(300 - secs <= 60)
    assert y[:, 1].sum() == 2 and y[:, 2].sum() == 4


def test_decision_fights_never_count_as_finishes_or_submissions(monkeypatch):
    _history(monkeypatch, [_fight("2020-01-01", minutes=5.0)], method=2)
    assert not risk._sample(None)[2].any()


def test_knockout_is_a_finish_but_not_a_submission(monkeypatch):
    _history(monkeypatch, [_fight("2020-01-01", minutes=5.0)], method=1)
    y = risk._sample(None)[2]
    assert y[:, 1].any() and not y[:, 0].any() and not y[:, 4].any()


def test_finish_round_label_marks_only_the_round_of_the_finish(monkeypatch):
    _history(monkeypatch, [_fight("2020-01-01", minutes=7.0, rnd=2)], method=1)
    _, _, y, _ = risk._sample(None)
    secs = np.arange(0, 420, 15)
    assert list(y[:, 3]) == list(secs // 300 + 1 == 2)


def test_duration_must_fit_inside_the_scheduled_rounds(monkeypatch):
    _history(monkeypatch, [_fight("2020-01-01", minutes=15.0), _fight("2020-01-02", name="B", minutes=15.01)])
    ids, _, _, excluded = risk._sample(None)
    assert {key for _, key, _ in ids} == {"2020-01-01/A/Z"} and excluded == {"bad_duration": 1}


def test_pbp_sample_starts_in_2025_and_ends_before_2027(monkeypatch):
    fights = [
        _fight("2024-12-31T00:00", name="A1"),
        _fight("2025-01-01T00:00", name="A2"),
        _fight("2026-12-31T00:00", name="A3"),
        _fight("2027-01-01T00:00", name="A4"),
    ]
    _history(monkeypatch, fights)
    monkeypatch.setattr(risk, "match", lambda c, day, a, b: (f"{day}/{a}", FIGHT_PLAYS))
    ids, *_ = risk._sample(object())
    assert sorted({day for day, _, _ in ids}) == ["2025-01-01", "2026-12-31"]


def test_clock_only_sample_reaches_back_before_2025(monkeypatch):
    _history(monkeypatch, [_fight("2001-01-01"), _fight("2000-12-31", name="B")])
    ids, *_ = risk._sample(None)
    assert {day for day, _, _ in ids} == {"2001-01-01"}


def test_pbp_rows_stop_before_the_observed_end_of_the_fight(monkeypatch):
    _history(monkeypatch, [_fight("2025-03-01", minutes=4.75)])  # stops at 285 s
    monkeypatch.setattr(risk, "match", lambda c, day, a, b: ("k", FIGHT_PLAYS))
    _, x, _, _ = risk._sample(object())
    assert len(x) == 19 and x[-1][2] == 270  # last tick at 270 s: round_seconds column


def test_pbp_exclusions_are_counted_by_reason(monkeypatch):
    _history(monkeypatch, [_fight("2025-03-01", name=n) for n in ("m", "e", "z")])

    def match(c, day, a, b):
        if a == "m":
            raise ValueError("ambiguous")
        return a, FIGHT_PLAYS if a == "z" else [_play(1000, "Round Start", 1)]

    monkeypatch.setattr(risk, "match", match)
    _, _, _, excluded = risk._sample(object())
    assert excluded == {"unmatched_or_ambiguous": 1, "missing_end": 1}


def _fit(monkeypatch, positives, negatives, holdout=(1, 1, 1), pbp=False):
    ids, flags = [], []
    for i in range(positives + negatives):
        ids += [("2025-01-01", f"f{i}", 0.0), ("2025-01-01", f"f{i}", 1.0)]
        flags += [float(i < positives)] * 2
    ids += [("2026-02-01", f"g{i}", float(i + 1)) for i in range(3)]
    flags += list(holdout)
    y = np.tile(np.array(flags)[:, None], (1, 5))
    saved = {}
    monkeypatch.setattr(risk, "_sample", lambda c: (ids, np.ones((len(ids), 3)), y, {}))
    monkeypatch.setattr(risk, "save", lambda path, obj: saved.__setitem__(Path(path).name, obj))
    monkeypatch.setattr(risk, "beta", lambda xs, ys, l2: np.zeros(3))
    monkeypatch.setattr(risk, "db", lambda: sqlite3.connect(":memory:"))
    return risk.risk(pbp=pbp), saved


def test_thirty_positive_and_thirty_negative_fights_are_enough(monkeypatch):
    report, _ = _fit(monkeypatch, 30, 30)
    assert report["submission"]["positive_fights"] == 30


@pytest.mark.parametrize(("pos", "neg"), [(29, 31), (31, 29), (35, 25), (25, 35)])
def test_fewer_than_thirty_distinct_fights_on_either_side_refuses_to_fit(monkeypatch, pos, neg):
    with pytest.raises(ValueError, match="Insufficient"):
        _fit(monkeypatch, pos, neg)


def test_constant_baseline_uses_the_training_rate_not_the_holdout(monkeypatch):
    report, _ = _fit(monkeypatch, 30, 30)
    got = report["finish30"]
    assert got["train_rate"] == 0.5 and got["constant_brier"] == pytest.approx(0.25)
    assert got["holdout"]["n"] == 3


def test_report_counts_training_and_holdout_separately(monkeypatch):
    report, saved = _fit(monkeypatch, 30, 30)
    assert (report["train_fights"], report["train_rows"]) == (60, 120)
    assert (report["holdout_fights"], report["holdout_rows"]) == (3, 3)
    assert "clock_report.json" in saved and "risk.json" not in saved


def test_pbp_saves_forecasts_for_holdout_rows_only(monkeypatch):
    _, saved = _fit(monkeypatch, 30, 30, pbp=True)
    forecasts = saved["risk.json"]
    assert [f["ts"] for f in forecasts] == [1.0, 2.0, 3.0]
    assert {f["day"] for f in forecasts} == {"2026-02-01"} and {f["p"] for f in forecasts} == {0.5}
    assert saved["pbp_weights.json"]["decay_seconds"] == risk.DECAY


def test_a_holdout_row_dated_before_the_cutoff_is_refused(monkeypatch):
    ids = [("2025-01-01", "a", 0.0), ("2026-01-01", "b", 0.0), ("2025-06-01", "c", 0.0)]
    monkeypatch.setattr(risk, "_sample", lambda c: (ids, np.ones((3, 3)), np.zeros((3, 5)), {}))
    monkeypatch.setattr(risk, "save", lambda *a: None)
    with pytest.raises(ValueError, match="Nonchronological"):
        risk.risk()


def test_risk_needs_rows_on_both_sides_of_the_cutoff(monkeypatch):
    ids = [("2025-01-01", "a", 0.0)]
    monkeypatch.setattr(risk, "_sample", lambda c: (ids, np.ones((1, 3)), np.zeros((1, 5)), {}))
    with pytest.raises(ValueError, match="Need training"):
        risk.risk()


# --- inplay_replay -----------------------------------------------------------------------------


def test_contract_price_of_one_has_no_fee_schedule():
    for price in (0, 1, 1.5):
        with pytest.raises(ValueError, match="invalid contract price or size"):
            replay.fee(price)


def test_fee_rounds_up_to_the_next_cent():
    assert replay.fee(0.5) == 0.02  # 0.0175 -> 0.02
    assert replay.fee(0.43) == 0.02  # 0.0171
    assert replay.fee(0.01) == 0.01  # 0.000693 -> 0.01


def _q(ts=100.0, bid=0.4, ask=0.42, size=5, **kw):
    return {"ts": ts, "bid": bid, "ask": ask, "size": size, "status": "active", **kw}


def test_book_accepts_a_locked_market_but_not_a_zero_bid_or_a_dollar_ask():
    assert replay.Book([_q(bid=0.5, ask=0.5)]).at(100, 5)
    assert replay.Book([_q(bid=0.0, ask=0.5)]).at(100, 5) is None
    assert replay.Book([_q(bid=0.5, ask=1.0)]).at(100, 5) is None
    assert replay.Book([_q(bid=0.6, ask=0.5)]).at(100, 5) is None


def test_book_needs_at_least_one_contract_of_size():
    assert replay.Book([_q(size=1)]).at(100, 5)
    assert replay.Book([_q(size=0.99)]).at(100, 5) is None


def test_book_ignores_nonfinite_timestamps_and_queries():
    book = replay.Book([_q(ts=float("nan")), _q(ts=100.0)])
    assert book.times == [100.0] and book.at(101, 5)["ts"] == 100.0
    assert book.at(float("nan"), 5) is None and book.at(float("inf"), 5) is None


def test_book_quote_is_valid_through_the_ttl_and_dead_one_second_later():
    book = replay.Book([_q()])
    assert book.at(105, 5) and book.at(105.5, 5) is None and book.at(99, 5) is None


def test_book_conflicting_quotes_at_one_time_fail_closed_but_duplicates_do_not():
    assert replay.Book([_q(), _q()]).at(100, 5)
    assert replay.Book([_q(), _q(ask=0.43)]).at(100, 5) is None


def test_book_invalidation_hides_older_valid_quotes():
    book = replay.Book([_q(ts=100.0), {"ts": 103.0, "status": "unavailable"}])
    assert book.at(104, 5) is None


def _signal(**kw):
    return {"ts": 100, "stop": 120, "ticker": "T", "fight": "f", "p": 0.9, "y": 1, "day": "d", **kw}


def _books(*quotes, ticker="T"):
    return {ticker: list(quotes)}


def test_fill_at_the_limit_price_is_accepted_and_one_cent_above_is_refused():
    ok = replay.run([_signal()], _books(_q(100), _q(110, ask=0.43, bid=0.41)), 10, order=10, ttl=59)
    assert (ok["count"], ok["rejections"]) == (1, 0)
    assert ok["trades"][0]["cost"] == pytest.approx(0.45) and ok["trades"][0]["pnl"] == pytest.approx(0.55)
    bad = replay.run([_signal()], _books(_q(100), _q(110, ask=0.44, bid=0.42)), 10, order=10, ttl=59)
    assert (bad["count"], bad["rejections"]) == (0, 1)


def test_fill_exactly_at_the_stop_is_refused():
    out = replay.run([_signal(stop=110)], _books(_q(100), _q(110, ask=0.43, bid=0.41)), 10, order=10, ttl=59)
    assert (out["count"], out["rejections"]) == (0, 1)


def test_ask_of_ninety_nine_cents_leaves_no_room_for_a_limit_order():
    out = replay.run([_signal()], _books(_q(bid=0.97, ask=0.99)), 0, ttl=59)
    assert out["count"] == 0 and out["rejections"] == 0


def test_edge_must_cover_cost_plus_five_cents():
    # ask .42 -> limit .43, fee .02, debit .45: p .50 is exactly enough, .49 is not
    assert replay.run([_signal(p=0.5)], _books(_q()), 0, ttl=59)["count"] == 1
    assert replay.run([_signal(p=0.49)], _books(_q()), 0, ttl=59)["count"] == 0


def test_simultaneous_signals_are_processed_in_ticker_order():
    book = {"A": [_q()], "B": [_q()]}
    out = replay.run([_signal(ticker="B"), _signal(ticker="A")], book, 0, ttl=59)
    assert [t["ticker"] for t in out["trades"]] == ["A"]


def test_one_entry_per_fight_but_other_fights_still_trade():
    book = {"A": [_q()], "B": [_q()]}
    signals = [
        _signal(ticker="A", ts=100),
        _signal(ticker="B", ts=101),
        _signal(ticker="A", fight="g", ts=102),
    ]
    out = replay.run(signals, book, 0, ttl=59)
    assert [(t["fight"], t["ticker"]) for t in out["trades"]] == [("f", "A"), ("g", "A")]


def test_scoring_sample_is_the_first_forecast_with_a_quote_not_the_latest():
    book = _books(_q(100), _q(120))
    out = replay.run([_signal(p=0.9), _signal(p=0.2, ts=120, stop=200)], book, 0, ttl=59)
    assert out["model"]["brier"] == pytest.approx(0.01)
    assert out["eligible"] == 1 and out["signals"] == 2


def test_market_baseline_is_the_midpoint_of_the_quote():
    out = replay.run([_signal()], _books(_q()), 0, ttl=59)
    assert out["market"]["brier"] == pytest.approx((1 - 0.41) ** 2)
    assert out["informed"]["brier"] == pytest.approx((1 - 0.655) ** 2)


def test_order_delay_cannot_exceed_the_forecast_delay():
    with pytest.raises(ValueError, match="invalid clock settings"):
        replay.run([_signal()], _books(_q()), 5, order=6)
    assert replay.run([_signal()], _books(_q()), 5, order=5, ttl=59)["count"] == 1


def test_nonfinite_clock_settings_are_refused():
    for kw in ({"order": float("nan")}, {"ttl": float("nan")}):
        with pytest.raises(ValueError, match="invalid clock settings"):
            replay.run([_signal()], _books(_q()), 0, **kw)
    with pytest.raises(ValueError, match="invalid clock settings"):
        replay.run([_signal()], _books(_q()), float("inf"))


def test_signal_with_a_probability_or_outcome_out_of_range_is_skipped():
    for bad in (_signal(p=1.01), _signal(p=-0.01), _signal(y=2), _signal(ts=float("nan"))):
        assert replay.run([bad], _books(_q()), 0, ttl=59)["eligible"] == 0


def test_paired_error_is_model_minus_market():
    y = np.array([1.0, 0.0])
    out = replay.paired_error(y, np.array([0.9, 0.1]), np.array([0.5, 0.5]), ["d1", "d2"])
    assert out["brier"] == pytest.approx(0.01 - 0.25)
    assert out["model_brier"] == pytest.approx(0.01) and out["market_brier"] == pytest.approx(0.25)
    assert out["loss"] < 0 < out["market_loss"] and out["days"] == 2
    assert out["brier_ci"][0] <= out["brier"] <= out["brier_ci"][1]


def test_paired_error_has_no_interval_for_a_single_day():
    out = replay.paired_error(np.array([1.0]), np.array([0.9]), np.array([0.5]), ["d"])
    assert "brier_ci" not in out


def test_summary_interval_is_the_central_95_percent_over_days():
    trades = [{"pnl": float(i), "cost": 1.0, "day": f"d{i}"} for i in range(1, 11)]
    out = replay.summary(trades)
    low, high = out["net_ci"]
    assert 36 < low < 38.6 and 71.5 < high < 74.5  # 55 +- 1.96 * 9.08
    assert out["roi"] == pytest.approx(5.5) and out["net"] == 55.0


def test_summary_counts_days_without_trades_in_the_bootstrap():
    one = replay.summary([{"pnl": 1.0, "cost": 1.0, "day": "a"}])
    assert one["net_ci"] is None
    two = replay.summary([{"pnl": 1.0, "cost": 1.0, "day": "a"}], eligible_days=["a", "b"])
    assert two["net_ci"] == [0.0, 2.0] and two["day_pnl"] == {"a": 1.0, "b": 0.0}


def test_summary_drawdown_is_peak_to_trough_including_the_opening_loss():
    out = replay.summary([{"pnl": p, "cost": 1.0, "day": "d"} for p in (-2.0, 1.0, 3.0, -1.0, -1.5)])
    assert out["drawdown"] == 2.5
    assert replay.summary([{"pnl": -2.0, "cost": 1.0, "day": "d"}])["drawdown"] == 2.0


def test_summary_profit_factor_and_empty_case():
    out = replay.summary([{"pnl": p, "cost": 1.0, "day": "d"} for p in (3.0, -1.0, -2.0)])
    assert out["profit_factor"] == 1.0
    empty = replay.summary([])
    assert (empty["count"], empty["roi"], empty["profit_factor"], empty["drawdown"]) == (0, None, None, 0.0)


# --- inplay_data -----------------------------------------------------------------------------


def test_unfinished_feed_is_refetched_until_six_hours_after_its_last_play():
    body = json.dumps({"items": [{"wallclock": 0, "text": "Round Start"}]}).encode()
    url = "https://x.invalid/plays"
    assert data.empty_plays(url, body, 6 * 3600 - 1) is True
    assert data.empty_plays(url, body, 6 * 3600) is False
    finished = json.dumps({"items": [{"wallclock": 0, "text": "Fight Over"}]}).encode()
    assert data.empty_plays(url, finished, 1) is False
    assert data.empty_plays("https://x.invalid/other", b"not json", 1) is False
    assert data.empty_plays(url, b"not json", 1) is True


def test_timeline_orders_by_time_across_numeric_and_iso_stamps():
    items = [
        _play(20, "b"),
        _play("1970-01-01T00:00:10Z", "a"),
        _play(30, "c"),
        {"type": {"text": "no clock"}},
    ]
    assert [label for _, label, _ in data.timeline(items)] == ["a", "b", "c"]


def test_timeline_drops_repeated_ids_but_keeps_other_periods():
    items = [
        _play(10, "Takedown", 1, id="x"),
        _play(11, "Takedown", 1, id="x"),
        _play(20, "Takedown", 1),
        _play(20, "Takedown", 1),
        _play(20, "Takedown", 2),
    ]
    got = [(ts, period) for ts, _, period in data.timeline(items)]
    assert got == [(10, 1), (20, 1), (20, 2)]


def test_timeline_label_is_lowercase_and_prefers_the_typed_text():
    plays = [
        {"wallclock": 1, "type": {"text": " Round START "}, "text": "ignored"},
        {"wallclock": 2, "text": "Fight OVER"},
    ]
    assert [label for _, label, _ in data.timeline(plays)] == ["round start", "fight over"]


def test_stamp_requires_a_utc_offset():
    assert data.stamp("1970-01-01T00:01:00Z") == 60.0
    assert data.stamp("1970-01-01T01:00:00+01:00") == 0.0
    with pytest.raises(ValueError, match="UTC offset missing"):
        data.stamp("1970-01-01T00:01:00")


@pytest.fixture
def archive(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    with closing(data.db()) as connection:
        yield connection


def test_match_accepts_the_neighbouring_day_but_not_two_days_off(archive):
    archive.execute("insert into fights values('k','2026-02-03','Alpha Aaa','Bravo Bbb','[]')")
    assert data.match(archive, "2026-02-04", "Bravo Bbb", "Alpha Aaa")[0] == "k"
    assert data.match(archive, "2026-02-02", "Alpha Aaa", "Bravo Bbb")[0] == "k"
    with pytest.raises(ValueError, match="no unique match"):
        data.match(archive, "2026-02-05", "Alpha Aaa", "Bravo Bbb")


def test_match_refuses_ambiguous_and_same_name_pairs(archive):
    archive.execute("insert into fights values('k1','2026-02-03','Alpha Aaa','Bravo Bbb','[]')")
    archive.execute("insert into fights values('k2','2026-02-04','Bravo Bbb','Alpha Aaa','[]')")
    with pytest.raises(ValueError, match="no unique match for 2026-02-03 Alpha Aaa Bravo Bbb"):
        data.match(archive, "2026-02-03", "Alpha Aaa", "Bravo Bbb")
    with pytest.raises(ValueError, match="no unique match for 2026-02-03 Alpha Aaa alpha aaa"):
        data.match(archive, "2026-02-03", "Alpha Aaa", "alpha aaa")


def test_candle_reads_cents_and_dollar_strings():
    base = {"end_period_ts": 5}
    assert data.candle({**base, "yes_bid": {"close": 42}, "yes_ask": {"close": "0.4250"}}) == (
        5,
        0.42,
        0.425,
        0,
    )
    assert data.candle({**base, "yes_bid": {"close": 0.5}, "yes_ask": {"close": 1}})[1:3] == (0.5, 0.01)


def test_collect_asks_for_two_minutes_before_and_one_after_the_fight(archive, monkeypatch):
    calls = []

    def get(c, url, refresh=False, **params):
        calls.append((url, params))
        return b'{"candlesticks": []}'

    monkeypatch.setattr(data, "get", get)
    archive.execute("insert into markets values('KXUFCMOV-26FEB03X-A',1,'{}')")
    archive.execute("insert into markets values('KXUFCMOV-26FEB03X-B',0,'{}')")
    data.collect(archive, "KXUFCMOV-26FEB03X-A", 1000.9, 2000.9)
    data.collect(archive, "KXUFCMOV-26FEB03X-B", 1000, 2000)
    old, live = calls
    assert old[0].endswith("/historical/markets/KXUFCMOV-26FEB03X-A/candlesticks")
    assert live[0].endswith("/series/KXUFCMOV/markets/KXUFCMOV-26FEB03X-B/candlesticks")
    assert old[1] == {"start_ts": 880, "end_ts": 2060, "period_interval": 1}


def test_collect_stores_bars_and_overwrites_a_repeat(archive, monkeypatch):
    body = {
        "candlesticks": [
            {"end_period_ts": 60, "yes_bid": {"close": 40}, "yes_ask": {"close": 42}, "volume": 3}
        ]
    }
    monkeypatch.setattr(data, "get", lambda *a, **k: json.dumps(body).encode())
    archive.execute("insert into markets values('KXUFCMOV-26FEB03X-A',1,'{}')")
    data.collect(archive, "KXUFCMOV-26FEB03X-A", 0, 100)
    data.collect(archive, "KXUFCMOV-26FEB03X-A", 0, 100)
    assert archive.execute("select * from bars").fetchall() == [("KXUFCMOV-26FEB03X-A", 60, 0.4, 0.42, 3.0)]


def test_pages_refuses_a_cursor_it_has_already_followed(archive, monkeypatch):
    calls = []

    def get(c, url, refresh=False, **params):
        calls.append(params)
        if len(calls) > 5:
            raise RuntimeError("kept paging")
        return json.dumps({"markets": [], "cursor": "same"}).encode()

    monkeypatch.setattr(data, "get", get)
    with pytest.raises(ValueError, match="repeated pagination cursor"):
        list(data.pages(archive, "/markets"))
    assert len(calls) == 2 and calls[1]["cursor"] == "same"


def test_espn_schedule_of_exactly_200_events_is_treated_as_truncated(archive, monkeypatch):
    def schedule(count):
        events = [{"id": str(i), "date": "2026-02-03T00:00Z", "competitions": []} for i in range(count)]
        return lambda c, url, refresh=False, **params: json.dumps({"events": events}).encode()

    monkeypatch.setattr(data, "get", schedule(200))
    with pytest.raises(ValueError, match="truncated"):
        data.espn(2026)
    monkeypatch.setattr(data, "get", schedule(199))
    data.espn(2026)


def test_espn_stores_event_day_and_every_page_of_plays(archive, monkeypatch):
    event = {
        "id": "9",
        "date": "2026-02-03T01:00Z",
        "competitions": [
            {
                "id": "7",
                "competitors": [{"athlete": {"displayName": "Alpha"}}, {"athlete": {"displayName": "Bravo"}}],
            }
        ],
    }
    pages = {1: {"items": [{"id": 1}], "pageCount": 2}, 2: {"items": [{"id": 2}], "pageCount": 2}}

    def get(c, url, refresh=False, **params):
        if "/plays" in url:
            return json.dumps(pages[params["page"]]).encode()
        return json.dumps({"events": [event]}).encode()

    monkeypatch.setattr(data, "get", get)
    data.espn(2026)
    row = archive.execute("select id,day,a,b,plays from fights").fetchone()
    assert row[:4] == ("9/competitions/7", "2026-02-03", "Alpha", "Bravo")
    assert json.loads(row[4]) == [{"id": 1}, {"id": 2}]
    with pytest.raises(ValueError, match="2027"):
        data.espn(2027)


def _snap(connection, ts, url, payload):
    connection.execute("insert into snapshots values(?,?,?)", (ts, url, json.dumps(payload)))


def test_depth_pairs_a_book_with_its_market_state_only_within_five_seconds(archive):
    t = "KXUFCMOV-26FEB03X-A"
    url = data.API + "/markets/" + t
    book = {"orderbook_fp": {"yes_dollars": [["0.60", "0"], ["0.40", "3"]], "no_dollars": [["0.55", "2"]]}}
    _snap(archive, 100, url, {"market": {"ticker": t, "status": "active"}})
    _snap(archive, 105, url + "/orderbook", book)
    _snap(archive, 105.5, url + "/orderbook", book)
    rows = data.depth_history(archive, t)
    assert rows[0] == {"ts": 105, "status": "active", "size": 2.0, "bid": 0.4, "ask": 0.45}
    assert rows[1] == {"ts": 105.5, "status": "unavailable"}


def test_depth_marks_closed_markets_and_one_sided_books_unavailable(archive):
    t = "KXUFCMOV-26FEB03X-A"
    url = data.API + "/markets/" + t
    book = {"orderbook_fp": {"yes_dollars": [["0.40", "3"]], "no_dollars": [["0.55", "2"]]}}
    _snap(archive, 100, url + "/orderbook", book)  # no market state yet
    _snap(archive, 101, url, {"market": {"ticker": t, "status": "closed"}})
    _snap(archive, 102, url + "/orderbook", book)
    _snap(archive, 103, url, {"market": {"ticker": t, "status": "active"}})
    _snap(
        archive, 104, url + "/orderbook", {"orderbook_fp": {"yes_dollars": [], "no_dollars": [["0.5", "1"]]}}
    )
    assert [r["status"] for r in data.depth_history(archive, t)] == ["unavailable"] * 4


def test_depth_ignores_empty_zero_size_levels_for_bid(archive):
    t = "KXUFCMOV-26FEB03X-A"
    url = data.API + "/markets/" + t
    _snap(archive, 100, url, {"market": {"ticker": t, "status": "active"}})
    _snap(
        archive,
        101,
        url + "/orderbook",
        {"orderbook_fp": {"yes_dollars": [["0.6", "0"]], "no_dollars": [["0.5", "1"]]}},
    )
    row = data.depth_history(archive, t)[0]
    assert row["bid"] is None and row["ask"] == 0.5


# --- inplay_history -----------------------------------------------------------------------------


def _store(tmp_path, monkeypatch, bouts):
    """bouts: (event, date, bout, outcome, method, round, time, format)."""
    results = tmp_path / "ufc_fight_results.csv"
    with results.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["EVENT", "BOUT", "OUTCOME", "WEIGHTCLASS", "METHOD", "ROUND", "TIME", "TIME FORMAT"])
        for event, _, bout, outcome, method, rnd, clock, fmt in bouts:
            w.writerow([event, bout, outcome, "Lightweight", method, rnd, clock, fmt])
    with (tmp_path / "ufc_event_details.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["EVENT", "DATE"])
        for event in dict.fromkeys(b[0] for b in bouts):
            day = next(b[1] for b in bouts if b[0] == event)
            w.writerow([event, datetime.fromisoformat(day).strftime("%B %d, %Y")])
    monkeypatch.setattr(hist, "ROOT", tmp_path)


THREE = "3 Rnd (5-5-5)"
BOUTS = [
    ("E1", "2020-01-01", "Alpha vs. Bravo", "W/L", "Submission", 1, "2:00", THREE),
    ("E2", "2020-02-01", "Bravo vs. Cedric", "W/L", "KO/TKO", 2, "3:00", THREE),
]


def test_priors_smooth_wins_and_finish_counts_by_fighter(tmp_path, monkeypatch):
    _store(tmp_path, monkeypatch, BOUTS)
    bravo, cedric = hist.priors("2020-03-01", "Bravo", "Cedric")
    # counts are [fights, wins, sub wins, sub losses, ko wins, ko losses]
    assert bravo[1:] == pytest.approx([3 / 6, 1 / 8, 2 / 8, 2 / 8, 1 / 8])
    assert cedric[1:] == pytest.approx([2 / 5, 1 / 7, 1 / 7, 1 / 7, 2 / 7])
    assert bravo[0] > cedric[0] and bravo[0] != 1500


def test_priors_exclude_fights_on_or_after_the_cutoff_day(tmp_path, monkeypatch):
    _store(tmp_path, monkeypatch, BOUTS)
    on_day = hist.priors("2020-02-01", "Bravo", "Cedric")
    assert on_day[0][1] == pytest.approx(2 / 5)  # only the January loss counts
    assert on_day[1][1] == pytest.approx(2 / 4)  # Cedric has not fought yet
    with pytest.raises(ValueError, match="2027"):
        hist.priors("2027-01-01", "Bravo", "Cedric")
    with pytest.raises(ValueError, match="distinct"):
        hist.priors("2020-03-01", "Bravo", "bravo")


def test_history_yields_only_decisive_finished_bouts_within_the_schedule(tmp_path, monkeypatch):
    extra = [
        ("E3", "2020-03-01", "Alpha vs. Dan", "D/D", "Decision - Majority", 3, "5:00", THREE),
        ("E3", "2020-03-01", "Eve vs. Fay", "W/L", "Submission", 4, "1:00", THREE),
        ("E3", "2020-03-01", "Gus vs. Hal", "NC/NC", "Overturned", 1, "1:00", THREE),
        ("E3", "2020-03-01", "Ian vs. Jon", "W/L", "Decision - Unanimous", 3, "5:00", THREE),
        ("E3", "2020-03-01", "Kim vs. Lee", "W/L", "Other", 1, "1:00", THREE),
    ]
    _store(tmp_path, monkeypatch, BOUTS + extra)
    got = [(f.fighter_a, m) for f, _, m, _, _ in hist.history()]
    assert got == [("Alpha", 0), ("Bravo", 1), ("Ian", 2)]


def test_replay_history_adds_draws_and_no_contests_without_rating_them(tmp_path, monkeypatch):
    extra = [
        ("E3", "2020-03-01", "Alpha vs. Dan", "D/D", "Decision - Majority", 3, "5:00", THREE),
        ("E3", "2020-03-01", "Gus vs. Hal", "NC/NC", "Overturned", 1, "1:00", THREE),
    ]
    _store(tmp_path, monkeypatch, BOUTS + extra)
    rows = {f.fighter_a: f for f, *_ in hist.replay_history()}
    assert {"Alpha", "Bravo", "Gus"} <= set(rows)
    assert np.isnan(rows["Gus"].result)
    assert rows["Alpha"].result == 0.5  # the later Alpha row is the draw: a half result, not a win or loss
    later = [("E4", "2020-04-01", "Gus vs. Hal", "W/L", "Submission", 1, "1:00", THREE)]
    _store(tmp_path, monkeypatch, BOUTS + extra + later)
    last = next((f, a, b) for f, _, _, a, b in hist.replay_history() if f.event == "E4")
    assert last[1][1] == pytest.approx(2 / 4) and last[2][1] == pytest.approx(2 / 4)  # NC left no record


def test_same_day_bouts_do_not_see_each_other(tmp_path, monkeypatch):
    twice = [
        ("E1", "2020-01-01", "Alpha vs. Bravo", "W/L", "Submission", 1, "2:00", THREE),
        ("E1b", "2020-01-01", "Alpha vs. Cedric", "W/L", "Submission", 1, "2:00", THREE),
    ]
    _store(tmp_path, monkeypatch, twice)
    seen = [a[1] for _, _, _, a, _ in hist.history()]
    assert seen == [pytest.approx(0.5), pytest.approx(0.5)]


# --- inplay_markets -------------------------------------------------------------------------------

DAY = "2026-02-03"
EVENT = "KXUFCFIGHT-26FEB03ALPBRA"


def _fight_market(label, other, ticker, event=EVENT, when="Feb 3, 2026"):
    return {
        "event_ticker": event,
        "ticker": ticker,
        "yes_sub_title": label,
        "rules_primary": f"If {label} wins the {label} vs {other} professional MMA fight originally scheduled for {when}, then the market resolves to Yes.",
    }


def _pair(event=EVENT, when="Feb 3, 2026"):
    return [
        _fight_market("Alpha Aaa", "Bravo Bbb", event + "-ALP", event, when),
        _fight_market("Bravo Bbb", "Alpha Aaa", event + "-BRA", event, when),
    ]


def test_winner_pair_maps_each_yes_ticker_to_its_corner():
    assert markets.winner_pair(_pair(), "Alpha Aaa", "Bravo Bbb", DAY) == {
        EVENT + "-ALP": "a",
        EVENT + "-BRA": "b",
    }
    assert markets.winner_pair(_pair(), "Bravo Bbb", "Alpha Aaa", DAY) == {
        EVENT + "-ALP": "b",
        EVENT + "-BRA": "a",
    }


def test_winner_pair_rejects_extra_markets_wrong_day_and_edited_rules():
    extra = _pair() + [_fight_market("Cedric Ccc", "Alpha Aaa", EVENT + "-CED")]
    assert markets.winner_pair(extra, "Alpha Aaa", "Bravo Bbb", DAY) == {}
    assert markets.winner_pair(_pair(), "Alpha Aaa", "Bravo Bbb", "2026-02-04") == {}
    wrong = _pair()
    wrong[0]["rules_primary"] = wrong[0]["rules_primary"].replace("wins", "loses")
    assert markets.winner_pair(wrong, "Alpha Aaa", "Bravo Bbb", DAY) == {}
    assert markets.winner_pair(_pair(), "Alpha Aaa", "Alpha Aaa", DAY) == {}


def test_fight_clock_needs_the_end_strictly_after_round_one_starts():
    start = [_play(100, "Round Start", 1), _play(100, "Fight Over")]
    with pytest.raises(ValueError, match="missing fight clock"):
        markets.fight_clock(start, "k")
    starts, end = markets.fight_clock([_play(100, "Round Start", 1), _play(101, "Fight Over")], "k")
    assert starts == {1: 100} and end == 101


def test_probability_of_a_named_round_winner_is_that_sides_finish_share():
    row = {
        "prob": {"a_sub": 0.1, "b_sub": 0.1, "a_ko": 0.3, "b_ko": 0.1, "a_decision": 0.2, "b_decision": 0.2},
        "finish_mass": {"2": 0.4},
    }
    assert markets.probability(row, "round_2") == 0.4
    assert markets.probability(row, "a_round_2") == pytest.approx(0.4 * 0.4 / 0.6)
    assert markets.probability(row, "b_round_2") == pytest.approx(0.4 * 0.2 / 0.6)
    assert markets.probability(row, "distance") == pytest.approx(0.4)
    assert markets.probability(row, "sub") == pytest.approx(0.2)
    assert markets.probability(row, "round_3") is None


@pytest.fixture
def market_archive(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(markets, "ROOT", tmp_path)
    with closing(data.db()) as connection:
        connection.isolation_level = None  # autocommit: replay opens its own handle on the same file
        monkeypatch.setattr(markets, "db", data.db)
        plays = [_play(50, "Round Start", 1), _play(410, "Round Start", 2), _play(600, "Fight Over")]
        connection.execute(
            "insert into fights values('espn-1',?,?,?,?)", (DAY, "Alpha", "Bravo", json.dumps(plays))
        )
        yield connection


def _write_replay(tmp_path, connection, ticker, target, rounds=(), risk_points=(), bars=(), available=None):
    meta = {"ticker": ticker, "event_ticker": ticker.rsplit("-", 1)[0], "result": "yes"}
    connection.execute("insert into markets values(?,?,?)", (ticker, 1, json.dumps(meta)))
    for ts in bars:
        connection.execute("insert into bars values(?,?,?,?,?)", (ticker, ts, 0.40, 0.42, 5))
    row = {
        "date": DAY,
        "a": "Alpha",
        "b": "Bravo",
        "event_ticker": meta["event_ticker"],
        "ticker": ticker,
        "target": target,
        "espn_id": "espn-1",
        "available_1": available or "",
    }
    with (tmp_path / "contracts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    (tmp_path / "rounds.json").write_text(
        json.dumps(
            [{"date": DAY, "a": "Alpha", "b": "Bravo", "n": n, "prob": {"a_sub": 0.9}} for n in rounds]
        )
    )
    (tmp_path / "risk.json").write_text(
        json.dumps([{"fight": "espn-1", "ts": ts, "p": 0.9} for ts in risk_points])
    )


SUB = "KXUFCMOV-26FEB03TEST-A"
MOF = "KXUFCMOF-26FEB03TEST-A"


def _predictions(tmp_path, **kw):
    try:
        markets.replay(**kw)
    except ValueError:
        pass
    name = "coverage_strict.json" if kw.get("strict") else "coverage.json"
    return json.loads((tmp_path / name).read_text())[0]["predictions"]


def test_a_forecast_for_the_last_round_has_no_next_round_to_act_in(market_archive, tmp_path):
    _write_replay(tmp_path, market_archive, SUB, "a_sub", rounds=(1, 2), bars=(60, 410))
    assert _predictions(tmp_path) == 1


def test_forecast_made_known_at_the_end_of_the_fight_is_dropped(market_archive, tmp_path):
    _write_replay(
        tmp_path, market_archive, SUB, "a_sub", rounds=(1,), bars=(410,), available="1970-01-01T00:10:00Z"
    )
    assert _predictions(tmp_path) == 0
    _write_replay(
        tmp_path,
        market_archive,
        SUB + "2",
        "a_sub",
        rounds=(1,),
        bars=(410,),
        available="1970-01-01T00:09:59Z",
    )
    assert _predictions(tmp_path) == 1


def test_play_by_play_points_count_from_the_start_up_to_but_not_including_the_end(market_archive, tmp_path):
    _write_replay(tmp_path, market_archive, MOF, "sub", risk_points=(49, 50, 300, 600, 601), bars=(50,))
    assert _predictions(tmp_path) == 2


def test_play_by_play_points_are_ignored_in_strict_mode(market_archive, tmp_path):
    _write_replay(tmp_path, market_archive, MOF, "sub", risk_points=(300,), bars=(50,))
    assert _predictions(tmp_path, strict=True) == 0


def test_play_by_play_replay_accepts_a_minute_old_quote_but_orders_are_capped_by_delay(
    market_archive, tmp_path
):
    _write_replay(tmp_path, market_archive, MOF, "sub", risk_points=(80,), bars=(50,))
    out = markets.replay(order=10)["PBP_submission"]
    assert out[0]["count"] == 1  # quote is 30 s old: inside the 59 s replay allowance
    assert set(out) == set(replay.DELAYS)


def test_forecast_is_published_at_the_next_round_start(market_archive, tmp_path):
    _write_replay(tmp_path, market_archive, SUB, "a_sub", rounds=(1,), bars=(60, 410))
    trades = markets.replay()["KXUFCMOV_sub"][0]["trades"]
    assert [t["ts"] for t in trades] == [410] and trades[0]["quote_ts"] == 410


def test_settled_no_contract_is_scored_as_a_loss(market_archive, tmp_path):
    _write_replay(tmp_path, market_archive, MOF, "sub", risk_points=(80,), bars=(50,))
    market_archive.execute(
        "update markets set metadata=? where ticker=?",
        (json.dumps({"ticker": MOF, "event_ticker": MOF.rsplit("-", 1)[0], "result": "no"}), MOF),
    )
    trade = markets.replay()["PBP_submission"][0]["trades"][0]
    assert trade["pnl"] == pytest.approx(-trade["cost"])


def test_unsettled_contract_is_excluded_not_scored(market_archive, tmp_path):
    _write_replay(tmp_path, market_archive, MOF, "sub", risk_points=(80,), bars=(50,))
    market_archive.execute(
        "update markets set metadata=? where ticker=?",
        (json.dumps({"ticker": MOF, "event_ticker": MOF.rsplit("-", 1)[0], "result": ""}), MOF),
    )
    with pytest.raises(ValueError, match="missing signals"):
        markets.replay()
    assert json.loads((tmp_path / "coverage.json").read_text())[0]["excluded"] == "unsettled or void"


def _event_market(connection, event, ticker, title="Alpha Aaa vs Bravo Bbb"):
    meta = {
        "ticker": ticker,
        "event_ticker": event,
        "title": title,
        "yes_sub_title": "Alpha Aaa",
        "rules_primary": "",
    }
    connection.execute("insert into markets values(?,?,?)", (ticker, 1, json.dumps(meta)))


def test_candidates_list_corners_alphabetically_and_only_within_a_day(market_archive, tmp_path):
    market_archive.execute("update fights set a='Bravo Bbb', b='Alpha Aaa'")
    _event_market(market_archive, "KXUFCMOV-26FEB02X", "KXUFCMOV-26FEB02X-A")
    _event_market(market_archive, "KXUFCMOV-26FEB01X", "KXUFCMOV-26FEB01X-A")
    _event_market(market_archive, "KXUFCMOV-26FEB05X", "KXUFCMOV-26FEB05X-A")
    markets.candidates()
    with (tmp_path / "candidates.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["ticker"], r["a"], r["b"]) for r in rows] == [
        ("KXUFCMOV-26FEB02X-A", "Alpha Aaa", "Bravo Bbb")
    ]


def _methods_archive(connection, events, more_fights=()):
    for event in events:
        for i, (label, other) in enumerate((("Alpha Aaa", "Bravo Bbb"), ("Bravo Bbb", "Alpha Aaa"))):
            m = _fight_market(label, other, f"{event}-{i}", event, "Feb 3, 2026")
            connection.execute("insert into markets values(?,?,?)", (m["ticker"], 1, json.dumps(m)))
    suffix = events[0].split("-")[1]
    connection.execute("insert into markets values(?,?,?)", (f"KXUFCMOV-{suffix}-A", 1, "{}"))
    for key, day in more_fights:
        plays = [_play(50, "Round Start", 1), _play(600, "Fight Over")]
        connection.execute(
            "insert into fights values(?,?,?,?,?)", (key, day, "Alpha Aaa", "Bravo Bbb", json.dumps(plays))
        )


def test_methods_collects_once_per_unambiguous_fight(market_archive, monkeypatch):
    market_archive.execute("delete from fights")
    _methods_archive(market_archive, ["KXUFCFIGHT-26FEB03ALPBRA"], [("e1", DAY)])
    seen = []
    monkeypatch.setattr(markets, "collect", lambda c, t, s, e: seen.append((t, s, e)))
    assert markets.methods() == 0
    assert seen == [("KXUFCMOV-26FEB03ALPBRA-A", 50, 600)]


def test_methods_skips_a_fight_two_event_contracts_could_claim(market_archive, monkeypatch):
    market_archive.execute("delete from fights")
    _methods_archive(market_archive, ["KXUFCFIGHT-26FEB03ALPBRA", "KXUFCFIGHT-26FEB04ALPBRA"], [("e1", DAY)])
    for m in [
        _fight_market(a, b, f"KXUFCFIGHT-26FEB04ALPBRA-{i}", "KXUFCFIGHT-26FEB04ALPBRA", "Feb 4, 2026")
        for i, (a, b) in enumerate((("Alpha Aaa", "Bravo Bbb"), ("Bravo Bbb", "Alpha Aaa")))
    ]:
        market_archive.execute("replace into markets values(?,?,?)", (m["ticker"], 1, json.dumps(m)))
    seen = []
    monkeypatch.setattr(markets, "collect", lambda c, t, s, e: seen.append(t))
    markets.methods()
    assert seen == []


def test_methods_since_date_is_inclusive(market_archive, monkeypatch):
    market_archive.execute("delete from fights")
    _methods_archive(market_archive, ["KXUFCFIGHT-26FEB03ALPBRA"], [("old", "2026-02-02"), ("new", DAY)])
    seen = []
    monkeypatch.setattr(markets, "collect", lambda c, t, s, e: seen.append(t))
    markets.methods(since=date(2026, 2, 3))
    assert len(seen) == 1
    seen.clear()
    markets.methods(since=date(2026, 2, 4))
    assert seen == []


def test_ticks_end_at_fight_over_even_if_the_feed_keeps_going():
    items = [
        _play(0, "Round Start", 1),
        _play(20, "Fight Over"),
        _play(100, "Round Start", 2),
        _play(150, "Round End", 2),
    ]
    assert _active(items) == [0, 15]


def test_duplicate_bout_identity_in_the_history_is_refused(monkeypatch):
    _history(monkeypatch, [_fight("2020-01-01"), _fight("2020-01-01")])
    with pytest.raises(ValueError, match="duplicate fight"):
        risk._sample(None)


def test_zero_minute_fight_is_excluded_as_a_bad_duration(monkeypatch):
    _history(monkeypatch, [_fight("2020-01-01", minutes=0.0), _fight("2020-01-02", name="B")])
    ids, _, _, excluded = risk._sample(None)
    assert excluded == {"bad_duration": 1} and {key for _, key, _ in ids} == {"2020-01-02/B/Z"}


def test_book_rejects_an_infinite_size_and_refuses_a_negative_ttl():
    assert replay.Book([_q(size=float("inf"))]).at(100, 5) is None
    with pytest.raises(ValueError, match="invalid clock settings"):
        replay.run([_signal()], _books(_q()), 0, ttl=-1)


def test_trade_fee_is_charged_on_the_limit_price_not_the_quoted_ask():
    # ask .17 -> limit .18: fee .02 at the limit (.01 at the ask)
    out = replay.run([_signal()], _books(_q(bid=0.15, ask=0.17)), 0, ttl=59)
    trade = out["trades"][0]
    assert trade["fee"] == 0.02 and trade["cost"] == pytest.approx(0.20)


def test_depth_ignores_a_market_state_for_a_different_ticker(archive):
    t = "KXUFCMOV-26FEB03X-A"
    url = data.API + "/markets/" + t
    book = {"orderbook_fp": {"yes_dollars": [["0.40", "3"]], "no_dollars": [["0.55", "2"]]}}
    _snap(archive, 100, url, {"market": {"ticker": "KXUFCMOV-26FEB03X-B", "status": "active"}})
    _snap(archive, 101, url + "/orderbook", book)
    assert [r["status"] for r in data.depth_history(archive, t)] == ["unavailable", "unavailable"]


@pytest.mark.parametrize("stale", ["Round Pause", "Round End"])
def test_previous_round_cannot_stop_current_clock(stale):
    from ufc_analyzer.ringside_fight import clock

    items = [
        _play(0, "Round Start", 1),
        _play(300, "Round End", 1),
        _play(360, "Round Start", 2),
        _play(365, stale, 1),
        _play(390, "Fight Over", 2),
    ]
    state = clock(list(data.timeline(items)), 380)
    assert (state[:3], _active(items)[-2:]) == ((2, 320, "Active"), [300, 315])
