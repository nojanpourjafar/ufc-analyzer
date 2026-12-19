import re

import numpy as np

from ufc_analyzer import inplay_history, inplay_training


def test_training_features_exclude_price_and_odds_columns(monkeypatch, tmp_path):
    monkeypatch.setattr(inplay_history, "ROOT", tmp_path)
    results, events, stats = (tmp_path / filename for filename in inplay_history.FILES)
    events.write_text('EVENT,DATE\nTest Card,"February 01, 2026"\n')
    results.write_text(
        "EVENT,BOUT,OUTCOME,WEIGHTCLASS,METHOD,ROUND,TIME,TIME FORMAT\n"
        "Test Card,Alpha vs. Bravo,W/L,Lightweight,KO/TKO,2,1:10,3 Rnd (5-5-5)\n"
    )
    header = "EVENT,BOUT,FIGHTER,ROUND,KD,SIG.STR.,TD,SUB.ATT,CTRL,market_price,opening_odds\n"

    def dataset(price, odds):
        stats.write_text(
            header
            + f"Test Card,Alpha vs. Bravo,Alpha,Round 1,1,20 of 30,1 of 2,0,0:45,{price},{odds}\n"
            + f"Test Card,Alpha vs. Bravo,Bravo,Round 1,0,15 of 25,0 of 1,1,0:30,{1 - price},{-odds}\n"
        )
        return inplay_training.dataset()

    first = dataset(0.1, 900)
    second = dataset(0.9, -900)

    for frame in (first, second):
        assert frame["n"].tolist() == [1]
        assert not {name for name in frame.columns if re.search("price|odds", name, re.IGNORECASE)}

    # The trainer consumes positional x and c vectors from the frame.
    for name in ("x", "c"):
        np.testing.assert_array_equal(np.stack(first[name]), np.stack(second[name]))
