"""The home page leads with the main event: model against market, then a compact list."""

import pandas as pd

from ufc_analyzer.site import current_card, lineup_row, main_event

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
