import importlib.util
from pathlib import Path

import pandas as pd

from ufc_analyzer.live import LEGACY_COLUMNS, LOG_COLUMNS

spec = importlib.util.spec_from_file_location(
    "live_eval", Path(__file__).parents[1] / "scripts" / "ufc_live_eval.py"
)
live_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live_eval)

NOW = pd.Timestamp("2027-06-01", tz="UTC")
SHA = "a" * 64


def build(tmp_path, bouts, versioned=True):
    """bouts: (event, day, a, b, winner_is_a|None for draw, p_1, p_elo_1, p_market_1)."""
    rows, fights = [], []
    for i, (event, day, a, b, a_won, p, elo, mkt) in enumerate(bouts):
        row = [str(i), event, f"{day} 22:00:00+00:00", "Welterweight", 0, a, b, p, elo, mkt,
               "", "", True, True, "", "", f"{day}T01:00:00Z"]  # fmt: skip
        if versioned:
            row += ["v1", "2026-01-01", SHA, f"{day}T01:00:00Z"]
        rows.append(row)
        fights.append(
            {
                "fighter_a": a,
                "fighter_b": b,
                "date": pd.Timestamp(day),
                "result": 0.5 if a_won is None else float(a_won),
            }
        )
    log = tmp_path / "picks.csv"
    cols = LOG_COLUMNS if versioned else LEGACY_COLUMNS
    pd.DataFrame(rows, columns=cols).to_csv(log, index=False)
    return log, pd.DataFrame(fights)


BOUTS = [
    ("E1", "2026-03-07", "Aaa One", "Bbb Two", True, 0.7, 0.6, 0.65),
    ("E1", "2026-03-07", "Ccc Three", "Ddd Four", False, 0.6, 0.4, float("nan")),
    ("E2", "2026-03-14", "Eee Five", "Fff Six", None, 0.8, 0.8, 0.8),  # draw
    ("E2", "2026-03-14", "Ggg Seven", "Hhh Eight", True, 0.4, 0.5, 0.45),
]


def test_draws_excluded_and_missing_line_only_leaves_market(tmp_path):
    log, fights = build(tmp_path, BOUTS)
    r = live_eval.evaluate(log, fights, NOW)
    assert r["n"] == 3 and r["events"] == 2
    assert (r["start"], r["end"]) == ("2026-03-07", "2026-03-14")
    assert r["vs_elo"]["n"] == 3
    assert r["vs_market_at_prediction"]["n"] == 2  # the pick without a line is only dropped here
    assert r["vs_later_market"]["n"] == 0
    # hand check: 0.7 on a win is right, 0.6 on a loss and 0.4 on a win are wrong
    assert abs(r["model"]["accuracy"] - 1 / 3) < 1e-9
    assert abs(r["model"]["brier"] - (0.09 + 0.36 + 0.36) / 3) < 1e-9
    assert "too few" in r["note"]


def test_legacy_rows_without_version_fields_count(tmp_path):
    log, fights = build(tmp_path, BOUTS, versioned=False)
    assert live_eval.evaluate(log, fights, NOW)["n"] == 3


# enough graded events for an interval
SPREAD = [
    (f"E{c}", f"2026-03-{7 + i:02d}", f"{c * 3} One", f"{c * 3} Two", i % 2 == 0, 0.6, 0.5, 0.55)
    for i, c in enumerate("abcdefghij")
]


def test_ci_is_deterministic(tmp_path):
    log, fights = build(tmp_path, SPREAD)
    a = live_eval.evaluate(log, fights, NOW)
    b = live_eval.evaluate(log, fights, NOW)
    assert a == b
    assert (
        a["vs_elo"]["paired_vs_model"]["log_loss"]["ci95"]
        == b["vs_elo"]["paired_vs_model"]["log_loss"]["ci95"]
    )


def test_never_writes_predictions(tmp_path):
    log, fights = build(tmp_path, BOUTS)
    live_eval.evaluate(log, fights, NOW)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["picks.csv"]


def test_later_line_is_kept_apart_from_the_line_at_prediction(tmp_path):
    log, fights = build(tmp_path, BOUTS)
    later = pd.DataFrame([["1", "Ccc Three", "Ddd Four", -150, 130, 0.58, "2026-03-06T12:00:00Z"]],
                         columns=["fight_id", "fighter_1", "fighter_2", "later_ml_1", "later_ml_2",
                                  "later_p_market_1", "later_logged_at"])  # fmt: skip
    later.to_csv(tmp_path / "picks.lines.csv", index=False)
    r = live_eval.evaluate(log, fights, NOW)
    assert r["vs_later_market"]["n"] == 1
    assert r["vs_market_at_prediction"]["n"] == 2


def test_too_few_events_give_no_interval():
    import pandas as pd

    from ufc_analyzer.evaluate import MIN_EVENTS, score_live

    picks = pd.DataFrame(
        {"p_model": [0.6, 0.4, 0.7], "result": [1, 0, 0], "event": ["E"] * 3, "date": pd.to_datetime(["2030-01-01"] * 3),
         "p_elo_1": [0.5, 0.5, 0.5]}
    )  # fmt: skip
    block = score_live(picks, {"elo": "p_elo_1"})["elo"]
    assert block["events"] < MIN_EVENTS and "paired_vs_model" not in block


def test_torn_files_scored_without_repair(tmp_path):
    log, fights = build(tmp_path, BOUTS)
    lines = log.with_suffix(".lines.csv")
    lines.write_text(
        "fight_id,fighter_1,fighter_2,later_ml_1,later_ml_2,later_p_market_1,later_logged_at\n"
        "1,Ccc Three,Ddd Four,-150,130,0.58,2026-03-06T12:00:00Z\n"
    )
    log.write_bytes(log.read_bytes() + b"invalid,row\n")
    for file in (log, lines):
        file.write_bytes(file.read_bytes() + b'2,"torn')
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    report = live_eval.evaluate(log, fights, NOW)
    assert report["n"] == 3 and report["vs_later_market"]["n"] == 1
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
