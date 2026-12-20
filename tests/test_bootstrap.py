import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import evaluate


def test_paired_bootstrap_keeps_cards_intact_and_weights_by_fight():
    # Card A splits wins with the benchmark. Card B is a single model win.
    fights = pd.DataFrame(
        {
            "event": ["A", "A", "B"],
            "result": [1, 0, 1],
            "p_model": [0.75, 0.75, 0.75],
            "p_elo": [0.25, 0.25, 0.25],
        }
    )
    result = evaluate.paired_bootstrap(fights, "p_elo")
    assert result == evaluate.paired_bootstrap(fights, "p_elo")
    # AA, AB/BA, BB give accuracy differences 0, 1/3, 1. Fight sampling permits -1.
    assert result["accuracy"]["delta"] == pytest.approx(1 / 3)
    assert result["accuracy"]["ci95"] == [0, 1]
    assert result["log_loss"]["delta"] == pytest.approx(-np.log(3) / 3)
    assert result["log_loss"]["ci95"] == pytest.approx([-np.log(3), 0])


def test_identical_predictions_have_zero_width_even_for_ties_and_extremes():
    fights = pd.DataFrame({"event": ["A", "B"], "result": [0, 1], "p_model": [1, 0.5]})
    result = evaluate.paired_bootstrap(fights.assign(p_market=fights.p_model), "p_market")
    for metric in ("accuracy", "log_loss"):
        assert result[metric] == {"delta": 0, "ci95": [0, 0]}


def test_report_compares_both_benchmarks_on_matched_fights(tmp_path, monkeypatch, capsys):
    import json

    from scripts.ufc_backtest import report_intervals

    monkeypatch.chdir(tmp_path)
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2010-01-02", "2011-02-03"]),
            "event": ["A", "B"],
            "result": [1, 0],
            "p_model": [0.5, 0.5],
            "p_elo": [0.25, 0.25],
        }
    )
    report_intervals(fights, fights.iloc[:1].assign(p_market=0.75))
    report = json.loads((tmp_path / "reports/ufc_backtest.json").read_text())
    assert report["resamples"] == 5000
    assert report["all"]["model_minus_elo"]["accuracy"]["delta"] == 0
    matched = report["matched"]
    assert matched["events"] == matched["fights"] == 1
    assert matched["model_minus_elo"]["accuracy"]["delta"] == 1
    assert matched["model_minus_market"]["accuracy"]["delta"] == 0
    output = capsys.readouterr().out
    assert "model_minus_market" in output and "95%" in output
