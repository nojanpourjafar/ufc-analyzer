import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import inplay_anchor as anchor


def bar(ts, mid):
    return {"ts": ts, "bid": mid - 0.01, "ask": mid + 0.01, "size": 5.0, "status": "active"}


def name(prefix, i):
    return f"{prefix} {chr(97 + i // 26)}{chr(97 + i % 26)}"  # name_key drops digits


def rows():
    rng = np.random.default_rng(0)
    out = []
    for year in range(2010, 2014):
        for i in range(40):
            x = rng.normal(size=22)
            out.append(
                {
                    "date": f"{year}-05-{i % 20 + 1:02}",
                    "a": name("Alpha", i),
                    "b": name("Bravo", i),
                    "n": 1,
                    "total": 3,
                    "x": x,
                    "y": float(rng.random() < 1 / (1 + np.exp(-2 * x[13]))),
                }
            )
    return pd.DataFrame(out)


def test_prefight_price_never_uses_round_one_or_later():
    start = 10_000
    bars = [bar(start - 90, 0.60), bar(start - 30, 0.70), bar(start, 0.90), bar(start + 60, 0.95)]
    assert anchor.quote_before(bars, start) == bars[0]
    assert anchor.quote_before(bars[1:], start) is None
    with pytest.raises(ValueError):
        anchor.quote_before(bars, start, margin=0)


def test_pair_prob_rescales_both_books():
    assert anchor.pair_prob(bar(0, 0.62), bar(0, 0.42)) == pytest.approx(0.62 / 1.04)
    assert anchor.pair_prob(bar(0, 0.62), None) is None


def test_odds_join_follows_names_not_corners():
    odds = pd.DataFrame(
        [
            {
                "date": "2010-05-01",
                "red": name("Bravo", 0),
                "blue": name("Alpha", 0),
                "red_odds": -300,
                "blue_odds": 250,
            }
        ]
    )
    joined = anchor.with_odds(rows().head(3), odds)
    assert len(joined) == 1
    assert joined.p_market[0] == pytest.approx((2 / 7) / (2 / 7 + 0.75))


def test_model_is_corner_symmetric_and_chooses_every_variant():
    frame = rows().assign(p_market=0.7)
    w = anchor.fit(frame, "price+rounds+fade", 5)
    swapped = frame.assign(p_market=0.3, x=[-x for x in frame.x])
    np.testing.assert_allclose(
        anchor.predict(w, frame, "price+rounds+fade") + anchor.predict(w, swapped, "price+rounds+fade"), 1
    )
    scores, price = anchor.choose(frame)
    assert len(scores) == len(anchor.FEATURES) * len(anchor.L2)
    assert price["rows"] == 80  # only 2012 and 2013 fall in the walk-forward years
    assert scores["price+rounds", 5]["loss"] < price["loss"]


def test_sample_takes_first_fresh_quote_per_ticker():
    signal = {"fight": "f", "ticker": "t", "stop": 2000, "p": 0.5, "y": 1}
    books = {"t": [bar(1000, 0.4), bar(1300, 0.6)]}
    first = anchor.sample([dict(signal, ts=1300), dict(signal, ts=1000)], books)
    assert first["f", "t"]["mid"] == pytest.approx(0.4)
