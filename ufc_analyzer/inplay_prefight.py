"""The pre-fight model's forecast as an input to the in-fight winner model.

Every logit comes from a fit on earlier years, with features from earlier dates, so the rows used to
train the in-fight model carry the same kind of forecast as the rows it is tested on.
"""

import numpy as np

from .backtest import live_k
from .data import load_tables
from .features import build_features
from .inplay import beta
from .inplay_history import dataset
from .market import name_key
from .model import _sigmoid, walk_forward_model

# The first round-level rows are from 1999; results from 1993-98 train that first fit.
FIRST_YEAR = 1999
ELO = 0  # position of the K=32 rating difference in a row's x
PRIORS = 6  # x starts with this many career priors (rating, win rate, sub and KO counts)


def prefight_logits(fights, fight_stats, fighters, first_year=FIRST_YEAR):
    """logit P(fighter_a wins) per fight, NaN before first_year."""
    # K keeps its own cutoff (fights before 2010) whatever first_year is.
    X, _ = build_features(fights, fight_stats, fighters, live_k(fights))
    p = np.clip(walk_forward_model(fights, X, first_year), 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def attach(rows, fights, logits):
    """Add `pre`, oriented to each row's fighter a, and `pre_status`. No row is dropped.

    A row without a forecast gets 0, which favours neither corner.
    """
    lookup = {}
    for date, a, b, z in zip(fights.date, fights.fighter_a, fights.fighter_b, logits):
        day, a, b = str(date.date()), name_key(a), name_key(b)
        if (day, a, b) in lookup:
            raise ValueError(f"two fights match {day} {a} {b}")
        lookup[day, a, b] = z
        lookup[day, b, a] = -z
    z = [lookup.get((r.date, name_key(r.a), name_key(r.b))) for r in rows.itertuples()]
    status = ["unmatched" if v is None else "before_first_year" if np.isnan(v) else "forecast" for v in z]
    pre = [v if s == "forecast" else 0.0 for v, s in zip(z, status)]
    return rows.assign(pre=pre, pre_status=status)


def load():
    """The in-fight rows with their pre-fight forecasts, from the files under data/."""
    tables = load_tables()
    logits = prefight_logits(tables["fights"], tables["fight_stats"], tables["fighters"])
    return attach(dataset(), tables["fights"], logits)


# name -> (first column of x kept, extra columns built from the logit and the rounds done and scheduled)
VARIANTS = {
    "add": (0, lambda z, n, total: [z]),
    "replace_elo": (ELO + 1, lambda z, n, total: [z]),
    "replace_priors": (PRIORS, lambda z, n, total: [z]),
    "add_by_done": (0, lambda z, n, total: [z, z * n / total]),
    "add_by_left": (0, lambda z, n, total: [z, z / (total - n)]),
    "replace_priors_by_done": (PRIORS, lambda z, n, total: [z, z * n / total]),
}


def design(frame, variant):
    start, extra = VARIANTS[variant]
    columns = extra(frame.pre.to_numpy(), frame.n.to_numpy(), frame.total.to_numpy())
    return np.column_stack((np.stack(frame.x)[:, start:], *columns))


def candidate(variant, l2=1):
    """A predict(past, now) for inplay_compare, with the shipped model's ridge strength."""

    def predict(past, now):
        return _sigmoid(design(now, variant) @ beta(design(past, variant), past.y, l2))

    return predict
