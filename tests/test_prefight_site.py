"""Offline checks for the shared layout and pre-fight site data."""

import json

import pandas as pd
import pytest

from ufc_analyzer.backtest import Backtest
from ufc_analyzer.layout import page
from ufc_analyzer.site import current_card, fight_card, next_json, timemachine_page

NOW = pd.Timestamp("2030-02-03T20:00Z")
EVENT = 'UFC <Toronto> & "Friends\' Night"'
FIGHTER = 'Jo <Fast> & "Lucky" O\'Neil'


def test_page_escapes_title_and_preview_attributes():
    html = page(EVENT, "<h1>Next card</h1>", "index.html", description=FIGHTER)
    event = "UFC &lt;Toronto&gt; &amp; &quot;Friends&#x27; Night&quot;"
    fighter = "Jo &lt;Fast&gt; &amp; &quot;Lucky&quot; O&#x27;Neil"

    assert f"<title>{event}</title>" in html
    assert f'<meta property="og:title" content="{event}">' in html
    assert f'<meta name="description" content="{fighter}">' in html
    assert f'<meta property="og:description" content="{fighter}">' in html
    assert '<a href="index.html" class="active" aria-current="page">Next card</a>' in html
    assert "<h1>Next card</h1>" in html


@pytest.fixture
def pick_log():
    return pd.DataFrame(
        {
            "fight_id": ["1", "2"],
            "event": EVENT,
            "start": NOW,
            "bout_order": [1, 2],
            "fighter_1": ["Alex Smith", FIGHTER],
            "fighter_2": ["Sam Jones", "Riley Lee"],
            "weight_class": "Flyweight",
            "p_1": [0.40, 0.65],
            "p_elo_1": [0.45, 0.60],
            "p_market_1": [0.55, float("nan")],
            "predicted_at": "2030-02-02T20:00:00Z",
            "result_1": [float("nan"), 0.5],
            "status": ["no result", "draw"],
            "known_1": True,
            "known_2": True,
            "edge_1": "",
            "edge_2": "",
        }
    )


def test_fight_cards_escape_names_and_never_show_a_winner_for_draw_or_nc(pick_log):
    draw, nc = map(fight_card, current_card(pick_log, NOW).itertuples())

    assert '<div class="matchup">Jo &lt;Fast&gt; &amp; &quot;Lucky&quot; O&#x27;Neil' in draw
    assert '<div class="result ">Draw</div>' in draw
    assert " won</div>" not in draw
    assert 'class="result ' not in nc


def test_next_json_preserves_names_and_draw_or_no_result_status(pick_log):
    payload = json.loads(next_json(pick_log, NOW))

    assert payload["event"] == EVENT
    draw, no_result = payload["fights"]
    assert draw == {
        "fighter_1": FIGHTER,
        "fighter_2": "Riley Lee",
        "weight_class": "Flyweight",
        "start": "2030-02-03T20:00:00Z",
        "p_1": 0.65,
        "p_elo_1": 0.60,
        "p_market_1": None,
        "predicted_at": "2030-02-02T20:00:00Z",
        "status": "draw",
    }
    assert no_result["status"] == "no result"
    assert no_result["p_market_1"] == 0.55


@pytest.mark.parametrize("empty_log", [True, False], ids=["empty-log", "past-card"])
def test_next_json_without_a_current_card(pick_log, empty_log):
    log = pick_log.iloc[:0] if empty_log else pick_log.assign(start=NOW - pd.Timedelta(days=2))

    assert json.loads(next_json(log, NOW)) == {
        "generated_at": "2030-02-03T20:00:00Z",
        "event": None,
        "fights": [],
    }


def test_timemachine_page_embeds_newest_events_first_with_names_and_odds():
    scored = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-04", "2020-02-01"]),
            "event": ["UFC January", EVENT],
            "fighter_a": ["Alex Smith", FIGHTER],
            "fighter_b": ["Sam Jones", "Riley Lee"],
            "p_model": [0.4567, 0.6543],
            "p_elo": [0.402, 0.61],
            "result": [0, 1],
        }
    )
    matched = scored.iloc[:1].assign(p_market=0.5476)
    backtest = Backtest(scored, matched, pd.DataFrame(), 32)

    html = timemachine_page(backtest)
    blob = html.split('<script type="application/json" id="events">', 1)[1].split("</script>", 1)[0]

    assert json.loads(blob) == [
        ["2020-02-01", EVENT, [[FIGHTER, "Riley Lee", 0.654, 0.61, None, 1]]],
        ["2020-01-04", "UFC January", [["Alex Smith", "Sam Jones", 0.457, 0.402, 0.548, 0]]],
    ]
