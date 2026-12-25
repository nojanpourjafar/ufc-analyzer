"""Elo ratings for UFC fighters.

- Win probability: 1 / (1 + 10^(-(r_a - r_b)/400)). No home advantage; fights are on neutral ground.
- Draws count as half a win for each fighter.
- Every fighter starts at the same rating on their UFC debut.

The pre-fight model reads two more ratings beside Elo: Glicko-1, and an Elo whose K depends on the method.
"""

from __future__ import annotations

from collections import defaultdict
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
        if result not in (0.0, 0.5, 1.0):
            raise ValueError("fight result must be 0, 0.5 or 1")
        shift = self.k * (result - self.win_prob(a, b))
        self.ratings[a] = self.rating(a) + shift
        self.ratings[b] = self.rating(b) - shift


def method_weight(method: str, finish: float, split: float) -> float:
    """The multiplier on K: stoppages and split decisions count differently from other results."""
    method = str(method)
    if method.startswith(("KO", "TKO", "Submission")):
        return finish
    return split if "Split" in method else 1


class Glicko:
    """Glicko-1: uncertain ratings move more and predict closer to even.

    rd_per_day is the variance growth: rd^2 rises by rd_per_day^2 for every day without a fight.
    Every fight on a date must be read with `logit` before any of them is applied.
    """

    Q = np.log(10) / 400

    def __init__(self, start_rd: float = 300.0, rd_per_day: float = 4.0):
        self.start_rd, self.rd_per_day = start_rd, rd_per_day
        self.rating: dict[str, float] = defaultdict(lambda: 1500.0)
        self.rd: dict[str, float] = {}
        self.last: dict[str, pd.Timestamp] = {}

    def _rd(self, f, date):
        days = (date - self.last[f]).days if f in self.last else 0
        grown = np.sqrt(self.rd.get(f, self.start_rd) ** 2 + self.rd_per_day**2 * days)
        return min(grown, self.start_rd)

    def _g(self, rd):
        return 1 / np.sqrt(1 + 3 * self.Q**2 * rd**2 / np.pi**2)

    def logit(self, a: str, b: str, date: pd.Timestamp) -> float:
        rd = np.hypot(self._rd(a, date), self._rd(b, date))
        return self.Q * self._g(rd) * (self.rating[a] - self.rating[b])

    def update(self, a: str, b: str, result: float, date: pd.Timestamp) -> None:
        for f in (a, b):
            self.rd[f], self.last[f] = self._rd(f, date), date
        new = {}
        for me, other, score in ((a, b, result), (b, a, 1 - result)):
            gv = self._g(self.rd[other])
            e = 1 / (1 + 10 ** (-gv * (self.rating[me] - self.rating[other]) / 400))
            precision = 1 / self.rd[me] ** 2 + self.Q**2 * gv**2 * e * (1 - e)
            new[me] = (self.rating[me] + self.Q / precision * gv * (score - e), np.sqrt(1 / precision))
        for f, (rating, rd) in new.items():
            self.rating[f], self.rd[f] = rating, rd


def run_elo(fights: pd.DataFrame, k: float = 32.0) -> tuple[np.ndarray, EloModel]:
    """Return the pre-fight probability that fighter_a wins, for every fight, plus the final model.

    Fights must be sorted by date. Every fight on a date is predicted before any of them updates
    ratings, so a card's results never feed into predictions for the same card.
    """
    if not fights["date"].is_monotonic_increasing:
        raise ValueError("fights must be sorted by date")
    model = EloModel(k=k)
    dates = fights["date"].dt.normalize().to_numpy()
    a = fights["fighter_a"].to_numpy()
    b = fights["fighter_b"].to_numpy()
    result = fights["result"].to_numpy(dtype=float)
    probs = np.empty(len(fights))
    start = 0
    boundaries = np.flatnonzero(dates[1:] != dates[:-1]) + 1
    for end in [*boundaries, len(fights)]:
        for i in range(start, end):
            probs[i] = model.win_prob(a[i], b[i])
        for i in range(start, end):
            model.update(a[i], b[i], result[i])
        start = end
    return probs, model
