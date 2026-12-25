"""Extra winner features from completed rounds: strike splits, a scorecard estimate and context effects.

Every feature is odd in the corners (swapping fighters flips its sign), so a linear or bias-free tanh model
gives exactly mirrored probabilities. A row only ever reads rounds 1..n of its own fight.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .inplay import JUDGE_NAMES, ROOT, beta, score
from .model import _sigmoid

PAIRS = {  # source column -> (landed, attempted)
    "SIG.STR.": "sig",
    "TOTAL STR.": "str",
    "TD": "td",
    "HEAD": "head",
    "BODY": "body",
    "LEG": "leg",
    "DISTANCE": "distance",
    "CLINCH": "clinch",
    "GROUND": "ground",
}
NAMES = [f"{v}_{k}" for v in PAIRS.values() for k in ("l", "a")] + ["kd", "sub", "rev", "ctrl"]
COL = {name: i for i, name in enumerate(NAMES)}
SPLITS = [COL[f"{k}_l"] for k in ("head", "body", "leg", "distance", "clinch", "ground")]
# The fixed margin of the shipped features, used here as a round-winner rule.
FIXED = {"kd": 2, "sig_l": 0.09, "td_l": 0.4, "sub": 0.4, "ctrl": 0.006}
JUDGE = [COL[k] for k in JUDGE_NAMES]
# What a live feed has to supply per corner and round: the shipped seven (inplay.ROUND_FIELDS order), then more.
STATS = (
    "kd", "sig_l", "sig_a", "td_l", "td_a", "sub", "ctrl",
    "rev", "head_l", "body_l", "leg_l", "ground_l",
)  # fmt: skip
USED = [COL[k] for k in STATS]


def round_table(table):
    """{(event, bout, fighter, round): values in NAMES order}; duplicated rows are dropped."""
    keys = ["EVENT", "BOUT", "FIGHTER", "ROUND"]
    t = table.dropna(subset=keys).copy()
    for k in keys:
        t[k] = t[k].astype(str).str.strip()
    t["ROUND"] = t.ROUND.str.extract(r"Round\s+(\d+)", expand=False)
    t = t.dropna(subset=["ROUND"]).drop_duplicates(keys, keep=False)
    cols = []
    for source in PAIRS:
        parts = t[source].astype(str).str.extract(r"(\d+)\s+of\s+(\d+)").astype(float)
        cols += [parts[0], parts[1]]
    cols += [pd.to_numeric(t[c], errors="coerce") for c in ("KD", "SUB.ATT", "REV.")]
    ctrl = t.CTRL.astype(str).str.extract(r"^\s*(\d+):(\d+)\s*$").astype(float)
    cols.append(ctrl[0] * 60 + ctrl[1])
    values = np.column_stack(cols)
    return {(e, b, f, int(n)): v for e, b, f, n, v in zip(t.EVENT, t.BOUT, t.FIGHTER, t.ROUND, values)}


def prefix(table, event, a, b, n):
    """(n, 2, fields) array for rounds 1..n, corner A first; None if any of it is missing."""
    for bout in (f"{a} vs. {b}", f"{b} vs. {a}"):
        try:
            r = np.array([[table[event, bout, who, i] for who in (a, b)] for i in range(1, n + 1)])
        except KeyError:
            continue
        return r if np.isfinite(r).all() else None
    return None


def scorecard(p, total):
    """Expected round lead and P(win most rounds) - 0.5, the unfought rounds being coin flips."""
    won = np.ones(1)  # distribution of rounds won by A
    for q in [*p, *[0.5] * (total - len(p))]:
        won = np.convolve(won, [1 - q, q])
    return np.array([(2 * np.asarray(p) - 1).sum(), won[total // 2 + 1 :].sum() - 0.5])


def _diff(r, cols):
    """Last-round and cumulative A-minus-B differences."""
    d = r[:, 0, cols] - r[:, 1, cols]
    return np.r_[d[-1], d.sum(0)]


def _share(r, name, k):
    a, b = r[:, :, COL[name]].sum(0)
    return (a - b) / (a + b + k)


def _accuracy(r, name):
    a, b = (r[:, :, COL[f"{name}_l"]].sum(0) + 1) / (r[:, :, COL[f"{name}_a"]].sum(0) + 2)
    return a - b


def _root(r, name):
    a, b = np.sqrt(r[:, :, COL[name]].sum(0))
    return a - b


# name -> f(extra rounds, shipped x, completed rounds, scheduled rounds)
GROUPS = {
    "ground_head": lambda r, x, n, total: _diff(r, [COL["head_l"], COL["ground_l"]]),
    "splits": lambda r, x, n, total: np.r_[
        _diff(r, [*SPLITS, COL["rev"]]), _diff(r, [COL["str_l"]]) - _diff(r, [COL["sig_l"]])
    ],
    "missed": lambda r, x, n, total: (
        _diff(r, [COL[f"{k}_a"] for k in ("head", "body", "leg", "distance", "clinch", "ground")])
        - _diff(r, SPLITS)
    ),
    "accuracy": lambda r, x, n, total: np.array(
        [_accuracy(r, k) for k in ("sig", "head", "distance", "ground", "td")]
    ),
    "share": lambda r, x, n, total: np.array(
        [_share(r, "sig_l", 10), _share(r, "head_l", 5), _share(r, "ctrl", 60), _share(r, "ground_l", 5)]
    ),
    # Concave totals: the tenth strike absorbed matters more than the hundredth.
    "damage": lambda r, x, n, total: np.array(
        [_root(r, k) for k in ("head_l", "sig_l", "ground_l", "ctrl", "kd")]
    ),
    "trend": lambda r, x, n, total: np.array(
        [
            (r[-1, 0, i] - r[-1, 1, i]) - (r[0, 0, i] - r[0, 1, i])
            for i in (COL["sig_l"], COL["head_l"], COL["td_l"], COL["ctrl"])
        ]
    ),
    "judge_fixed": lambda r, x, n, total: scorecard(
        _sigmoid((r[:, 0] - r[:, 1]) @ np.array([FIXED.get(k, 0) for k in NAMES])), total
    ),
    "by_round": lambda r, x, n, total: np.r_[x[:6], x[13:20]] * (n - 1),
    "by_length": lambda r, x, n, total: x[13:20] * (total == 5),
}
CONTEXT = {"by_round", "by_length"}  # need only the shipped columns, so never missing


def attach(frame, table=None):
    """Return frame with an `r` column (extra round data) and one `f_<group>` column per group."""
    if table is None:
        table = round_table(pd.read_csv(ROOT / "ufc_fight_stats.csv"))
    frame = frame.copy()
    rounds = [prefix(table, r.event, r.a, r.b, r.n) for r in frame.itertuples()]
    frame["r"] = pd.Series(rounds, index=frame.index, dtype=object)
    for name, f in GROUPS.items():
        values = []
        for r, x, n, total in zip(rounds, frame.x, frame.n, frame.total):
            if r is None and name not in CONTEXT:
                values.append(None)  # filled with zeros ("no known difference") below
            else:
                values.append(f(r, x, n, total))
        width = next((len(v) for v in values if v is not None), 0)
        values = [np.zeros(width) if v is None else v for v in values]
        frame[f"f_{name}"] = pd.Series(values, index=frame.index, dtype=object)
    return frame


def design(frame, groups):
    return np.column_stack([np.stack(frame.x), *[np.stack(frame[f"f_{g}"]) for g in groups]])


def judge_weights(past):
    """Round-win weights learned from earlier fights that reached the judges."""
    cards = past[(past.m == 2) & (past.n == past.total - 1) & past.r.notna()]
    if cards.empty:
        raise ValueError("No earlier decision fights with round data to learn the scorecard from")
    return beta(np.stack([(r[:, 0] - r[:, 1])[:, JUDGE].sum(0) for r in cards.r]), cards.y, 5)


def judged(r, total, w):
    return scorecard(_sigmoid((r[:, 0] - r[:, 1])[:, JUDGE] @ w), total)


def learned_judge(past, now):
    w = judge_weights(past)

    def features(frame):
        return np.stack([np.zeros(2) if r is None else judged(r, t, w) for r, t in zip(frame.r, frame.total)])

    return features(past), features(now)


def layout(stats):
    """(rounds, 2, len(STATS)) from a feed -> the NAMES layout. Columns no feature reads stay NaN."""
    r = np.full((len(stats), 2, len(NAMES)), np.nan)
    r[:, :, USED] = stats
    return r


def combined_x(x, r, total, pre, judge):
    """The combined winner model's inputs, in inplay.COMBINED_NAMES order."""
    share, trend = (GROUPS[k](r, x, len(r), total) for k in ("share", "trend"))
    return np.r_[x, pre, share, trend, judged(r, total, judge)]


def winner(w, x, c, r, total, pre):
    """(score() result, {"winner", "why"}) after len(r) rounds: the one winner path for every caller.

    x, c come from inplay.features, r is in the NAMES layout (corner A first) and pre is the pre-fight
    logit for corner A. Without all of them the shipped head scores, and `why` says what is missing.
    """
    why = (
        "weights have no combined model"
        if "combined" not in w
        else "no pre-fight forecast"
        if pre is None or not np.isfinite(pre)
        else "round detail missing"
        if r is None or not np.isfinite(r[:, :, USED]).all()
        else ""
    )
    key = x if why else np.r_[x, pre, (r[:, 0] - r[:, 1])[:, USED].ravel()]
    # Both slot orders are scored in one orientation, so swapping corners mirrors exactly.
    flipped = next((value for value in key if value), 0) < 0
    if flipped:
        x = -x
    wide = None
    if not why:
        r, pre = (r[:, ::-1], -pre) if flipped else (r, pre)
        wide = combined_x(x, r, total, pre, w["combined"]["judge"])
    p = score(w, x, c, wide)
    if flipped:
        p = {("b" if k[0] == "a" else "a") + k[1:]: value for k, value in p.items()}
    return p, {"winner": "shipped" if why else "combined", "why": why}


def tanh_net(x, y, test, l2, hidden=8, seed=7):
    """One hidden tanh layer without bias terms, hence odd in the features."""
    scale = np.sqrt((x**2).mean(0))
    scale[scale == 0] = 1
    z, k = x / scale, x.shape[1]
    start = np.random.default_rng(seed).normal(0, 0.1, k * hidden + hidden + k)

    def split(v):
        return v[: k * hidden].reshape(k, hidden), v[k * hidden : k * hidden + hidden], v[-k:]

    def loss(v):
        w, out, linear = split(v)
        h = np.tanh(z @ w)
        logit = h @ out + z @ linear
        error = _sigmoid(logit) - y
        grad = np.r_[(z.T @ (error[:, None] * out * (1 - h**2))).ravel(), h.T @ error, z.T @ error]
        return np.logaddexp(0, logit).sum() - y @ logit + l2 * v @ v / 2, grad + l2 * v

    w, out, linear = split(minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 300}).x)
    return _sigmoid(np.tanh(test / scale @ w) @ out + test / scale @ linear)


def candidate(groups=(), l2=1, judge=False, kind="ridge"):
    """predict(past, now) for inplay_compare. kind: ridge, per_round (a fit per round) or tanh."""

    def predict(past, now):
        x, v = design(past, groups), design(now, groups)
        if judge:
            jx, jv = learned_judge(past, now)
            x, v = np.column_stack((x, jx)), np.column_stack((v, jv))
        y = past.y.to_numpy(dtype=float)
        if kind == "tanh":
            return tanh_net(x, y, v, l2)
        if kind == "per_round":
            p = np.empty(len(now))
            for k in (1, 2, 3):
                use = np.minimum(now.n.to_numpy(), 3) == k
                train = np.minimum(past.n.to_numpy(), 3) == k
                if use.any():
                    p[use] = _sigmoid(v[use] @ beta(x[train], y[train], l2))
            return p
        return _sigmoid(v @ beta(x, y, l2))

    return predict
