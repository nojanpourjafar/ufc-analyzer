"""Compare in-fight winner models on the same past fights, each year predicted from earlier years only."""

import numpy as np

from .inplay import beta
from .inplay_replay import paired_error
from .model import _sigmoid

TUNE = range(2010, 2022)  # choose features and settings here
CONFIRM = range(2022, 2026)  # score the final choice here once


def baseline(past, now, l2=1):
    """The shipped winner model."""
    return _sigmoid(np.stack(now.x) @ beta(np.stack(past.x), past.y, l2))


def walk_forward(frame, predict, years=TUNE):
    """predict(past, now) -> P(a wins) for each row of now. Rows outside years stay NaN."""
    p = np.full(len(frame), np.nan)
    for year in years:
        now = (frame.date.str[:4] == str(year)).to_numpy()
        past = (frame.date < str(year)).to_numpy()
        if now.any() and past.any():
            # The outcome columns are withheld from the rows being predicted.
            p[now] = predict(frame[past], frame[now].drop(columns=["y", "m", "finish"], errors="ignore"))
    return p


def compare(frame, candidate, years=TUNE, reference=baseline):
    """Candidate minus reference errors with event-day intervals, overall and by completed round."""
    p, q = (walk_forward(frame, f, years) for f in (candidate, reference))
    scored = ~np.isnan(q)
    if not scored.any() or np.isnan(p[scored]).any():
        raise ValueError("the candidate must score every row the reference scores")
    out = {}
    for name, use in [("all", scored)] + [
        (str(n), scored & (frame.n == n).to_numpy()) for n in sorted(frame.n[scored].unique())
    ]:
        out[name] = {
            "n": int(use.sum()),
            **paired_error(frame.y[use].to_numpy(), p[use], q[use], frame.date[use].to_numpy()),
        }
    return out
