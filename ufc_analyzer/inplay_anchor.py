"""Separate research experiment: start from a market's pre-fight price, then add completed rounds.

This model takes odds. The main winner model never does, and nothing in the product imports this module.
"""

import numpy as np
import pandas as pd

from .inplay import beta
from .inplay_compare import walk_forward
from .inplay_replay import Book
from .market import attach_odds
from .model import _sigmoid

YEARS = range(2012, 2021)  # walk-forward choice; the bookmaker odds stop in March 2020
MARGIN = 60  # seconds before the recorded start of round 1, to absorb event clock error
L2 = (1, 5, 20, 50)
# x from inplay.features: 0-5 priors, 6-12 last round, 13-19 round sums, 20-21 judged margin.
FEATURES = {
    "price": (slice(0), False),
    "price+margin": (slice(20, 22), False),
    "price+rounds": (slice(6, 22), False),
    "price+priors+rounds": (slice(0, 22), False),
    "price+rounds+fade": (slice(6, 22), True),
}


def logit(p):
    p = np.clip(np.asarray(p, float), 0.001, 0.999)
    return np.log(p / (1 - p))


def design(frame, name):
    """Every column changes sign when the corners are swapped, and there is no intercept."""
    cols, fade = FEATURES[name]
    z = logit(frame.p_market)[:, None]
    parts = [z, np.stack(frame.x)[:, cols]]
    if fade:
        parts.append(z * (frame.n / frame.total).to_numpy()[:, None])
    return np.hstack(parts)


def fit(past, name, l2):
    return np.array(beta(design(past, name), past.y, l2))


def predict(w, now, name):
    return _sigmoid(design(now, name) @ w)


def with_odds(rows, odds):
    """Keep the in-fight rows whose fight has a bookmaker price, adding p_market for side a."""
    fights = rows[["date", "a", "b"]].drop_duplicates()
    fights = fights.assign(date=pd.to_datetime(fights.date)).rename(
        columns={"a": "fighter_a", "b": "fighter_b"}
    )
    priced = attach_odds(fights, odds.assign(date=pd.to_datetime(odds.date)))
    priced = priced.assign(date=priced.date.dt.strftime("%Y-%m-%d")).rename(
        columns={"fighter_a": "a", "fighter_b": "b"}
    )
    return rows.merge(priced[["date", "a", "b", "p_market"]], on=["date", "a", "b"], validate="many_to_one")


def choose(frame):
    """Walk-forward log loss of every variant on the same rows, plus the untouched price."""
    scores = {}
    for name in FEATURES:
        for l2 in L2:
            p = walk_forward(frame, lambda past, now, n=name, k=l2: predict(fit(past, n, k), now, n), YEARS)
            scores[name, l2] = _score(frame, p)
    return scores, _score(frame, np.where(frame.date.str[:4].astype(int).isin(YEARS), frame.p_market, np.nan))


def _score(frame, p):
    use = ~np.isnan(p)
    y, p = frame.y.to_numpy()[use], p[use]
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
    return {"rows": int(use.sum()), "loss": float(loss), "brier": float(np.mean((p - y) ** 2))}


def quote_before(bars, start, margin=MARGIN):
    """Last one-minute bar closing at least `margin` seconds before round 1, or None if not usable."""
    if margin <= 0:
        raise ValueError("the price must come from before round 1")
    return Book(bars).at(start - margin, 60)


def pair_prob(a, b):
    """P(a) from both YES books: midpoints rescaled to sum to 1. None unless both sides are quoted."""
    if not a or not b:
        return None
    ma, mb = ((q["bid"] + q["ask"]) / 2 for q in (a, b))
    return ma / (ma + mb)


def sample(signals, books, delay=15, order=2, ttl=59):
    """First eligible quote per fight and ticker, exactly as inplay_replay.run scores it."""
    indices = {k: Book(v) for k, v in books.items()}
    first = {}
    for s in sorted(signals, key=lambda item: (item["ts"], item["ticker"])):
        decision = s["ts"] + delay - order
        quote = indices[s["ticker"]].at(decision, ttl)
        if quote is None or decision >= s["stop"]:
            continue
        first.setdefault((s["fight"], s["ticker"]), dict(s, mid=(quote["bid"] + quote["ask"]) / 2))
    return first
