import json

from scripts.ufc_inplay import predict
from ufc_analyzer import inplay_data as feed
from ufc_analyzer.inplay_replay import Book


def test_depth_timestamps(tmp_path, monkeypatch):
    monkeypatch.setattr(feed, "ROOT", tmp_path)
    c = feed.db()
    ticker = "KXUFCFIGHT-TEST"
    market = feed.API + "/markets/" + ticker
    book = market + "/orderbook"

    def state(status):
        return json.dumps({"market": {"ticker": ticker, "status": status}})

    snapshot = json.dumps(
        {
            "orderbook_fp": {
                "yes_dollars": [["0.38", "5"], ["0.4", "2"]],
                "no_dollars": [["0.54", "3"], ["0.3", "7"]],
            }
        }
    )
    with c:
        c.executemany(
            "insert into snapshots values(?,?,?)",
            [
                (0, book, snapshot),
                (1, market, state("active")),
                (2, book, snapshot),
                (3, market, state("inactive")),
                (4, market, state("active")),
                (12, book, snapshot),
            ],
        )
    index = Book(feed.depth_history(c, ticker))
    c.close()
    assert index.at(1, 5) is None
    assert index.at(2, 5) == {"ts": 2, "bid": 0.4, "ask": 0.46, "size": 3, "status": "active"}
    assert index.at(3, 5) is None
    assert index.at(12, 5) is None


def test_cli_clock():
    a = [1500, 0.5, 0.16, 0.16, 0.16, 0.16]
    p = predict({"prior_a": a, "prior_b": a, "total": 3, "seconds": 30})
    assert p["source"] == "clock_and_priors"
    assert 0 < p["finish30"] < p["finish60"] < 1


def test_isolated_clip_evaluation():
    import numpy as np
    import pytest

    from scripts.ufc_clip import normalized, report

    r = report(["guard", "guard", "clinch"], ["guard", "mount", "clinch"])
    assert r["macro_recall"] == 0.75
    assert r["accuracy"] == pytest.approx(2 / 3)
    np.testing.assert_allclose(normalized(np.array([[3, 4]])), [[0.6, 0.8]])
    with pytest.raises(ValueError, match="degenerate embeddings"):
        normalized(np.zeros((2, 3)))


def test_paired_event_bootstrap():
    import numpy as np

    from ufc_analyzer.inplay_replay import paired_error

    y = np.array([1, 1, 0])
    p = np.array([0.9, 0.7, 0.1])
    result = paired_error(y, p, p, ["one", "one", "two"])
    assert result["days"] == 2 and result["brier_ci"] == [0.0, 0.0]
    assert result["loss_ci"] == [0.0, 0.0]
