"""The pre-fight model's forecast as an input to the in-fight winner model.

Every logit comes from a fit on earlier years, with features from earlier dates, so the rows used to
train the in-fight model carry the same kind of forecast as the rows it is tested on.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import live_k
from .data import load_tables
from .features import FEATURES, build_features
from .inplay import beta
from .inplay_history import dataset
from .market import name_key
from .model import _sigmoid, fit, predict, walk_forward_model

# The first round-level rows are from 1999; results from 1993-98 train that first fit.
FIRST_YEAR = 1999
ELO = 0  # position of the K=32 rating difference in a row's x
PRIORS = 6  # x starts with this many career priors (rating, win rate, sub and KO counts)


def prefight_logits(fights, fight_stats, fighters, first_year=FIRST_YEAR):
    """logit P(fighter_a wins) per fight, NaN before first_year."""
    # K keeps its own cutoff (fights before 2010) whatever first_year is.
    X, _ = build_features(fights, fight_stats, fighters, live_k(fights))
    return _logit(walk_forward_model(fights, X, first_year))


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _refuse_damaged(data_dir):
    """Cheap signs of an empty or half-copied table, which would otherwise just give another number."""
    for name in ("fights", "fight_stats", "fighters"):
        path = Path(data_dir) / f"{name}.csv"
        if not path.exists():
            continue  # load_tables names what is missing
        with path.open("rb") as stream:
            if not stream.readline() or not stream.readline():
                raise ValueError(f"{path.name} has no rows")
            stream.seek(-1, 2)
            if stream.read() != b"\n":
                raise ValueError(f"{path.name} is half-written")


def matchup(cutoff, day, a, b, *, exact=False, data_dir="data"):
    """(logit P(a wins), last card read) for one bout, computed as prefight_logits computes a past one.

    Only fights dated before `cutoff` are read and the fit uses years before `day`'s. A name with neither a
    fight nor a profile is a debutant when `exact` says the names are the stats source's own, as in
    training. From another feed any name without a fight raises ValueError, as an ambiguous one does.
    """
    _refuse_damaged(data_dir)
    tables = load_tables(data_dir)
    fights, fighters, stats = tables["fights"], tables["fighters"], tables["fight_stats"]
    past = fights[fights.date < pd.Timestamp(cutoff)]
    # Every bout since 2000 has stats rows: the latest card without any, or many gaps, means a short table.
    modern = past[past.date.dt.year >= 2000]
    have = set(zip(stats.event, stats.bout))
    found = pd.Series([key in have for key in zip(modern.event, modern.bout)], index=modern.index)
    if len(found) and (not found[modern.date == modern.date.max()].any() or found.mean() < 0.99):
        raise ValueError("fight_stats.csv is behind fights.csv")
    day = pd.Timestamp(day)
    X, hist = build_features(past, tables["fight_stats"], fighters, live_k(fights))
    ids = fighters["fighter_id"].fillna(fighters["name"]) if "fighter_id" in fighters else fighters["name"]
    known = {}
    for key, name in [*zip(ids, fighters["name"]), *hist.names.items()]:
        known.setdefault(name_key(name), {})[key] = name
    # A fighter with UFC fights wins over a profile under the same name.
    for name, keys in known.items():
        fought = {k: v for k, v in keys.items() if k in hist.names}
        # A live name with a profile but no fights may be a veteran filed under another spelling.
        known[name] = fought or (keys if exact else {})
    pair = []
    for name in (a, b):
        found = known.get(name_key(name), {})
        if not found and exact:
            found = {name: name}
        if len(found) != 1:
            raise ValueError(f"{'ambiguous' if found else 'unknown'} fighter {name}")
        pair.append(next(iter(found.items())))
    swapped = pair[0][1] > pair[1][1]  # training rows are in name order
    (first, _), (second, _) = pair[::-1] if swapped else pair
    train = ((past.date.dt.year < day.year) & (past.result != 0.5)).to_numpy()
    model = fit(X[FEATURES].to_numpy(float)[train], past.result.to_numpy(float)[train])
    row = hist.features(first, second, day)
    z = float(_logit(predict(model, [[row[f] for f in FEATURES]]))[0])
    return (-z if swapped else z), str(past.date.max().date())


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
