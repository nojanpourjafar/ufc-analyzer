"""Elo ratings for UFC fighters.

- Win probability: 1 / (1 + 10^(-(r_a - r_b)/400)). No home advantage; fights are on neutral ground.
- Draws count as half a win for each fighter.
- Every fighter starts at the same rating on their UFC debut.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class EloModel:
    k: float = 32.0
    mean: float = 1500.0
    # shortcut: fighters are keyed by name, so two fighters sharing a name share a rating; use ufcstats
    # fighter ids if that ever matters
    ratings: dict[str, float] = field(default_factory=dict)

    def rating(self, fighter: str) -> float:
        return self.ratings.get(fighter, self.mean)

    def win_prob(self, a: str, b: str) -> float:
        """Probability that fighter a beats fighter b."""
        return 1.0 / (1.0 + 10 ** ((self.rating(b) - self.rating(a)) / 400.0))

    def update(self, a: str, b: str, result: float) -> None:
        """Apply one result: 1 if a won, 0 if b won, 0.5 for a draw."""
        shift = self.k * (result - self.win_prob(a, b))
        self.ratings[a] = self.rating(a) + shift
        self.ratings[b] = self.rating(b) - shift


def run_elo(fights: pd.DataFrame, k: float = 32.0) -> tuple[np.ndarray, EloModel]:
    """Return the pre-fight probability that fighter_a wins, for every fight, plus the final model.

    Fights must be sorted by date. Every fight on a date is predicted before any of them updates
    ratings, so a card's results never feed into predictions for the same card.
    """
    if not fights["date"].is_monotonic_increasing:
        raise ValueError("fights must be sorted by date")
    model = EloModel(k=k)
    dates = fights["date"].to_numpy()
    a = fights["fighter_a"].to_numpy()
    b = fights["fighter_b"].to_numpy()
    result = fights["result"].to_numpy(dtype=float)
    probs = np.empty(len(fights))
    start = 0
    while start < len(fights):
        end = start
        while end < len(fights) and dates[end] == dates[start]:
            end += 1
        for i in range(start, end):
            probs[i] = model.win_prob(a[i], b[i])
        for i in range(start, end):
            model.update(a[i], b[i], result[i])
        start = end
    return probs, model
