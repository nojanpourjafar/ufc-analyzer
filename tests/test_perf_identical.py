import pandas as pd

from ufc_analyzer.features import build_features
from ufc_analyzer.live import train_live
from ufc_analyzer.site import rankings_page


def test_recent_form_uses_last_three_completed_results_in_card_order():
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-02-01", "2020-03-01", "2020-04-01"]),
            "fighter_a": "A",
            "fighter_b": list("BCDEF"),
            "result": [1.0, 0.5, 0.0, 0.0, 1.0],
        },
        index=[7, 3, 9, 4, 1],
    ).assign(event="Card", bout=lambda f: f.fighter_b, minutes=15, method="Decision")
    stats = pd.DataFrame(columns=["event", "bout", "fighter"])
    fighters = pd.DataFrame(columns=["name", "dob", "height_in", "reach_in"])
    rows, hist = build_features(fights, stats, fighters, 32)
    assert rows.index.equals(fights.index)
    assert rows.ufc_fights_diff.tolist() == [0, 1, 1, 3, 4]
    assert hist.side("A", fights.date.max())["form_last3"] == 1 / 3


def test_rankings_count_both_corners_and_draws_in_the_latest_division():
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2009-01-01", "2009-02-01", "2009-03-01"]),
            "fighter_a": ["A", "B", "A"],
            "fighter_b": ["B", "A", "B"],
            "result": [1.0, 0.0, 0.5],
            "weight_class": ["Heavyweight Bout", "Heavyweight Bout", "Light Heavyweight Bout"],
        }
    ).assign(event="Card", bout="A vs B", method="Decision", minutes=15)
    tables = {
        "fights": fights,
        "fight_stats": pd.DataFrame(columns=["event", "bout", "fighter"]),
        "fighters": pd.DataFrame(columns=["name", "dob", "height_in", "reach_in"]),
    }
    html = rankings_page(fights, train_live(tables))
    assert "<h2>Light Heavyweight</h2>" in html
    assert "<h2>Heavyweight</h2>" not in html
    assert "<td class=num>2–0–1</td>" in html
    assert "<td class=num>0–2–1</td>" in html
