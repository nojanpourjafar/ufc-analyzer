"""The home page leads with the main event: model against market, then a compact list."""

import pandas as pd

from ufc_analyzer.backtest import Backtest
from ufc_analyzer.site import about_page, current_card, lineup_row, main_event

NOW = pd.Timestamp("2030-02-03T20:00Z")


def _card(market):
    return current_card(
        pd.DataFrame(
            {
                "fight_id": ["1", "2"],
                "event": "UFC Test",
                "start": NOW,
                "bout_order": [2, 1],
                "fighter_1": ["Alex Smith", "Jo Fast"],
                "fighter_2": ["Sam Jones", "Riley Lee"],
                "weight_class": "Flyweight",
                "p_1": [0.40, 0.65],
                "p_elo_1": [0.45, 0.60],
                "p_market_1": market,
                "predicted_at": "2030-02-02T20:00:00Z",
                "result_1": float("nan"),
                "status": "no result",
                "edge_1": "",
                "edge_2": "",
            }
        ),
        NOW,
    )


def test_main_event_compares_model_with_market_when_a_line_exists():
    main = _card([0.55, 0.5]).iloc[0]
    html = main_event(main)
    assert "Model picks <b>Sam Jones</b>" in html and ">60%<" in html and ">55%<" in html
    assert "No market line" not in html and "No line at prediction time" not in html


def test_main_event_says_so_when_there_is_no_market_line():
    html = main_event(_card([float("nan")] * 2).iloc[0])
    assert "No line at prediction time" in html and "Market" not in html
    assert "yet" not in html and "legacy forecast" in html


def test_lineup_row_marks_the_pick_and_can_drop_the_market_column():
    row = _card([float("nan")] * 2).iloc[1]
    html = lineup_row(row, market=False)
    assert "<b>Jo Fast</b>" in html and "65%" in html and html.count("row-p") == 1
    assert "No line at prediction time" in html


def test_pick_details_follow_the_logged_row():
    card = _card([0.55, float("nan")]).assign(
        model_version=["v<2>", float("nan")],
        logged_at=["2030-02-02T20:01:02Z", float("nan")],
        known_1=[True, False],
        known_2=[False, True],
        edge_1=["longer reach", ""],
        edge_2=["higher Elo & younger", float("nan")],
    )
    main, other = card.itertuples()
    html = main_event(main)
    assert "v&lt;2&gt;" in html and "2030-02-02 20:01:02 UTC" in html
    assert "Sam Jones" in html and "possible UFC debut" in html
    assert "longer reach" in html and "higher Elo &amp; younger" in html
    row = lineup_row(other, market=True)
    assert "legacy forecast" in row and "2030-02-02 20:00:00 UTC" in row
    assert "Jo Fast" in row and "possible UFC debut" in row
    assert "No line at prediction time" in row and "nan" not in row and "Why" not in row


def test_main_event_without_optional_context():
    main = _card([0.55, 0.5]).drop(columns=["edge_1", "edge_2"]).iloc[0]
    html = main_event(main)
    assert "legacy forecast" in html and "debut" not in html and 'class="edge"' not in html


def test_about_scoreboard_uses_only_current_matched_fights():
    scored = pd.DataFrame(
        {
            "date": pd.date_range("2024-03-01", periods=4),
            "result": [1, 0, 0, 1],
            "p_elo": [0.4, 0.6, 0.6, 0.9],
            "p_model": [0.75, 0.25, 0.75, 0.9],
        }
    )
    matched = scored.iloc[:3].assign(p_market=[0.8, 0.2, 0.2])
    html = about_page(Backtest(scored, matched, pd.DataFrame({"profit": [-1]}), 32))
    assert "figures/scoreboard-" not in html
    table = html.split("<table>")[1].split("</table>")[0]
    assert "3 fights with odds" in table and "2024-03-01 to 2024-03-03" in table
    for name, acc, loss in (
        ("Coin flip", "33.3%", "0.693"),
        ("Elo", "0.0%", "0.916"),
        ("Model", "66.7%", "0.654"),
        ("Betting market", "100.0%", "0.223"),
    ):
        assert f"<th scope=row>{name}</th><td class=num>{acc}</td><td class=num>{loss}</td>" in table

    assert "kicker" not in html
    assert "counts all 4 fights" in html and "quotes 66.7%, which counts only the 3 fights" in html

    empty = about_page(Backtest(scored, matched.iloc[:0], pd.DataFrame(), 32))
    assert "No matched fights with odds" in empty and "nan%" not in empty
