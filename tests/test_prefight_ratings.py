"""Test the Elo and beta-binomial priors and their updates."""

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer.elo import run_elo
from ufc_analyzer.inplay_bench import bayes


def test_elo_draw_moves_unequal_ratings_together_and_respects_corner_swap():
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]),
            "fighter_a": ["A", "A", "A"],
            "fighter_b": ["B", "B", "C"],
            "result": [1.0, 0.5, 0.5],
        }
    )
    before_draw, after_win = run_elo(fights.iloc[:1])
    probabilities, after_draw = run_elo(fights.iloc[:2])
    assert before_draw.tolist() == [0.5]
    assert after_win.ratings == {"A": 1516.0, "B": 1484.0}
    assert 0.5 < probabilities[1] < 1
    assert 1500 < after_draw.rating("A") < 1516
    assert 1484 < after_draw.rating("B") < 1500
    assert after_draw.rating("A") + after_draw.rating("B") == pytest.approx(3000)
    assert after_draw.rating("C") == 1500

    original, ratings = run_elo(fights)
    assert 0.5 < original[2] < probabilities[1]
    swapped = fights.rename(columns={"fighter_a": "fighter_b", "fighter_b": "fighter_a"})
    reverse, reverse_ratings = run_elo(swapped.assign(result=1 - swapped["result"]))
    np.testing.assert_allclose(reverse, 1 - original)
    assert reverse_ratings.ratings == pytest.approx(ratings.ratings)


def test_bayes_counts_draw_as_half_a_win_and_keeps_prior_in_an_unseen_cell():
    train = np.array([[0, 1, 1], [0, -1, 1]])
    test = np.array([[0, 1, 1], [0, -1, 1], [400, 1, 1]])
    # From the stronger round's perspective: one win and one draw.
    actual = bayes(train, [1, 0.5], test, strength=2)
    np.testing.assert_allclose(actual, [5 / 8, 3 / 8, 10 / 11])
