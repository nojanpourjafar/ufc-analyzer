"""Candidate pre-fight models, scored against the shipped one. Nothing here changes a shipped forecast.

Every feature comes from earlier dates (a card's fights are all described before any of them is applied),
every fit uses earlier years only, and every column is odd under swapping the fighters, so the model
without an intercept gives exactly 1 - p. Height, reach, date of birth and stance are today's profile
snapshot, not fight-night records.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from itertools import groupby

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .backtest import live_k
from .features import FEATURES, SIDE_FEATURES, FighterHistory, build_features, keyed_fights
from .model import _sigmoid, fit, predict, walk_forward_model

FIRST_YEAR = 1999
BASE_HALFLIFE = 730.0  # the decay FighterHistory applies to stat totals
HEAVY = {"Flyweight": -3, "Bantamweight": -2, "Featherweight": -1, "Lightweight": 0, "Welterweight": 1}
HEAVY |= {"Middleweight": 2, "Light Heavyweight": 3, "Heavyweight": 4, "Strawweight": -4}
ADJUSTED = ("sig_off", "sig_def", "td_off", "td_def", "ctrl")


class _History(FighterHistory):
    """FighterHistory with another stat half-life, plus opponent-adjusted and career-shape totals."""

    def __init__(self, fighters, k, halflife=BASE_HALFLIFE):
        super().__init__(fighters, k)
        self.halflife = halflife
        self.stance = {}
        if "stance" in fighters:
            keys = fighters["name"]
            if "fighter_id" in fighters:
                keys = fighters["fighter_id"].astype("string").fillna(keys)
            self.stance = dict(zip(keys, fighters["stance"]))
        self.adj = defaultdict(lambda: dict.fromkeys([*ADJUSTED, "minutes"], 0.0))
        self.shape = defaultdict(lambda: {"opp": 0.0, "over": 0.0, "ko_losses": 0, "last_ko": 0, "sig": 0.0})
        self.dates = defaultdict(lambda: deque(maxlen=6))
        self.weight = {}

    def extra(self, f, date, weight):
        """Per-fighter values beyond SIDE_FEATURES, read before the card is applied."""
        side = self.side(f, date)
        adj, shape = self.adj[f], self.shape[f]
        n = self.record[f]["fights"]
        age, gap = side["age"], side["days_since_last"]
        out = {f"adj_{key}": adj[key] / (adj["minutes"] + 15) for key in ADJUSTED}
        out |= {
            "age_over31": max(age - 31, 0) if pd.notna(age) else np.nan,
            "age_over35": max(age - 35, 0) if pd.notna(age) else np.nan,
            "log_gap": np.log1p(gap),
            "gap_year": float(gap > 365),
            "gap_two": float(gap > 730),
            "busy": sum((date - d).days <= 365 for d in self.dates[f]),
            "opp_elo": shape["opp"] / (n + 3),
            "over": shape["over"] / (n + 3),
            "ko_losses": shape["ko_losses"],
            "last_ko": shape["last_ko"],
            "wear": np.log1p(shape["sig"]),
            "southpaw": float(self.stance.get(f) == "Southpaw"),
            "class_move": weight - self.weight[f] if f in self.weight else np.nan,
            "n": n,
        }
        return side | out

    def apply(self, fight, stats_a, stats_b, weight):
        a, b, result, date = fight.fighter_a, fight.fighter_b, fight.result, fight.date
        minutes = fight.minutes
        before = {f: self.side(f, date) for f in (a, b)}
        p = self.elo.win_prob(a, b)
        ratings = {f: self.elo.rating(f) for f in (a, b)}
        ko = isinstance(fight.method, str) and fight.method.startswith(("KO", "TKO"))
        for me, other, score, expected, theirs in (
            (a, b, result, p, stats_b),
            (b, a, 1 - result, 1 - p, stats_a),
        ):
            shape = self.shape[me]
            shape["opp"] += (ratings[other] - self.elo.mean) / 400
            shape["over"] += score - expected
            shape["last_ko"] = int(ko and score == 0)
            shape["ko_losses"] += shape["last_ko"]
            if theirs is not None and pd.notna(theirs["sig_landed"]):
                shape["sig"] += theirs["sig_landed"]
            self.dates[me].append(date)
            self.weight[me] = weight
        if stats_a is not None and stats_b is not None and minutes > 0:
            self._adjust(a, b, before, stats_a, stats_b, minutes)
        if self.halflife != BASE_HALFLIFE:
            # update() decays by BASE_HALFLIFE; pre-scaling turns that into self.halflife.
            for f in (a, b):
                if f in self.last_date:
                    days = (date - self.last_date[f]).days
                    scale = 2 ** (days / BASE_HALFLIFE - days / self.halflife)
                    for key in self.totals[f]:
                        self.totals[f][key] *= scale
        self.update(a, b, result, date, fight.method, minutes, stats_a, stats_b)

    def _adjust(self, a, b, before, stats_a, stats_b, minutes):
        """What each did minus what the opponent's earlier record said they usually allow (or do)."""
        for me, other, mine, theirs in ((a, b, stats_a, stats_b), (b, a, stats_b, stats_a)):
            opp = before[other]
            expected = {
                "sig_off": (mine["sig_landed"], opp["sig_absorbed_pm"] * minutes),
                "sig_def": (opp["sig_landed_pm"] * minutes, theirs["sig_landed"]),
                "td_off": (mine["td_landed"], (1 - opp["td_defence"]) * mine["td_attempted"]),
                "td_def": (opp["td_per15"] * minutes / 15, theirs["td_landed"]),
                "ctrl": ((mine["ctrl_sec"] - theirs["ctrl_sec"]) / 60, 0.0),
            }
            for key, (hi, lo) in expected.items():
                if pd.notna(hi - lo):
                    self.adj[me][key] += hi - lo
            # Control counts more against an opponent who usually holds it.
            if pd.notna(mine["ctrl_sec"]):
                self.adj[me]["ctrl"] += opp["ctrl_share"] * minutes * 0.5
            self.adj[me]["minutes"] += minutes


@dataclass
class Frame:
    """Per-fighter values before each fight, one row per fight in `fights` order."""

    a: dict[str, np.ndarray]
    b: dict[str, np.ndarray]
    elo: np.ndarray
    heavy: np.ndarray
    women: np.ndarray
    year: np.ndarray
    y: np.ndarray
    extra_elo: dict[str, np.ndarray] = field(default_factory=dict)

    def diff(self, name):
        return self.a[name] - self.b[name]


def weight_of(label):
    """(position of the division around lightweight, is a women's bout); unknown divisions count as 0."""
    label = str(label)
    matches = [name for name in HEAVY if name in label]
    return (HEAVY[max(matches, key=len)] if matches else 0), float("Women" in label)


def build(tables, halflife=BASE_HALFLIFE, k=None):
    fights = tables["fights"]
    if not fights["date"].is_monotonic_increasing:
        raise ValueError("fights must be sorted by date")
    k = live_k(fights) if k is None else k
    stats = tables["fight_stats"].set_index(["event", "bout", "fighter"]).to_dict("index")
    hist = _History(tables["fighters"], k, halflife)
    keyed = keyed_fights(fights)
    keyed["date"] = keyed["date"].dt.normalize()
    labels = fights["weight_class"] if "weight_class" in fights else [""] * len(fights)
    divisions = [weight_of(label) for label in labels]
    keyed["name_a"], keyed["name_b"] = fights["fighter_a"], fights["fighter_b"]
    rows_a, rows_b, elo = [], [], []
    for date, group in groupby(zip(keyed.itertuples(index=False), divisions), lambda pair: pair[0].date):
        day = list(group)
        for f, (weight, _) in day:
            rows_a.append(hist.extra(f.fighter_a, date, weight))
            rows_b.append(hist.extra(f.fighter_b, date, weight))
            p = hist.elo.win_prob(f.fighter_a, f.fighter_b)
            elo.append(np.log(p / (1 - p)))
        for f, (weight, _) in day:
            hist.apply(
                f, stats.get((f.event, f.bout, f.name_a)), stats.get((f.event, f.bout, f.name_b)), weight
            )
    columns = rows_a[0].keys()
    return Frame(
        *({c: np.array([r[c] for r in rows], float) for c in columns} for rows in (rows_a, rows_b)),
        elo=np.array(elo),
        heavy=np.array([d[0] for d in divisions], float),
        women=np.array([d[1] for d in divisions], float),
        year=fights["date"].dt.year.to_numpy(),
        y=fights["result"].to_numpy(float),
    )


def ratings(
    fights, k=96.0, finish=1.0, split=1.0, newcomer=0.0, idle_halflife=None, mean=1500.0
) -> np.ndarray:
    """Pre-fight logit from an Elo variant.

    finish / split multiply K for stoppages and split decisions, newcomer adds newcomer/(1+fights)
    times K for short records, idle_halflife pulls an inactive fighter back toward the mean.
    """
    keyed = keyed_fights(fights)
    rating, count, last, out = defaultdict(lambda: mean), defaultdict(int), {}, []
    rows = zip(
        keyed["date"].dt.normalize(), keyed["fighter_a"], keyed["fighter_b"], keyed["result"], keyed["method"]
    )
    for date, group in groupby(rows, lambda r: r[0]):
        day = list(group)
        if idle_halflife:
            for f in {f for r in day for f in r[1:3]}:
                if f in last:
                    rating[f] = mean + (rating[f] - mean) * 2 ** (-(date - last[f]).days / idle_halflife)
        probs = [1 / (1 + 10 ** ((rating[b] - rating[a]) / 400)) for _, a, b, _, _ in day]
        out += [np.log(p / (1 - p)) for p in probs]
        for _, a, b, result, method in day:
            method = str(method)
            weight = (
                finish
                if method.startswith(("KO", "TKO", "Submission"))
                else split
                if "Split" in method
                else 1
            )
            shift = k * weight * (result - 1 / (1 + 10 ** ((rating[b] - rating[a]) / 400)))
            for f, sign in ((a, 1), (b, -1)):
                rating[f] += sign * shift * (1 + newcomer / (1 + count[f]))
                count[f] += 1
                last[f] = date
    return np.array(out)


def glicko(fights, start_rd=300.0, rd_per_day=4.0) -> np.ndarray:
    """Pre-fight logit from Glicko-1: uncertain ratings move more and predict closer to even.

    rd_per_day is the variance growth: rd^2 rises by rd_per_day^2 for every day without a fight.
    """
    q = np.log(10) / 400
    keyed = keyed_fights(fights)
    rating, rd, last, out = defaultdict(lambda: 1500.0), {}, {}, []

    def g(value):
        return 1 / np.sqrt(1 + 3 * q**2 * value**2 / np.pi**2)

    rows = zip(keyed["date"].dt.normalize(), keyed["fighter_a"], keyed["fighter_b"], keyed["result"])
    for date, group in groupby(rows, lambda r: r[0]):
        day = list(group)
        for f in {f for r in day for f in r[1:3]}:
            days = (date - last[f]).days if f in last else 0
            rd[f] = min(np.sqrt(rd.get(f, start_rd) ** 2 + rd_per_day**2 * days), start_rd)
            last[f] = date
        out += [q * g(np.hypot(rd[a], rd[b])) * (rating[a] - rating[b]) for _, a, b, _ in day]
        for _, a, b, result in day:
            new = {}
            for me, other, score in ((a, b, result), (b, a, 1 - result)):
                gv = g(rd[other])
                e = 1 / (1 + 10 ** (-gv * (rating[me] - rating[other]) / 400))
                precision = 1 / rd[me] ** 2 + q**2 * gv**2 * e * (1 - e)
                new[me] = (rating[me] + q / precision * gv * (score - e), np.sqrt(1 / precision))
            for f, (r, d) in new.items():
                rating[f], rd[f] = r, d
    return np.array(out)


# Every Elo variant tried: name -> pre-fight logit per fight.
ELO_VARIANTS = {
    "k48": lambda f: ratings(f, k=48),
    "k160": lambda f: ratings(f, k=160),
    "method": lambda f: ratings(f, finish=1.3, split=0.6),
    "newcomer": lambda f: ratings(f, k=64, newcomer=2.0),
    "idle4y": lambda f: ratings(f, idle_halflife=1461),
    "idle2y": lambda f: ratings(f, idle_halflife=730),
    "glicko": lambda f: glicko(f),
    "glicko_fast": lambda f: glicko(f, start_rd=350, rd_per_day=7),
}


def base_block(z):
    columns = {f"{name}_diff": z.diff(name) for name in SIDE_FEATURES}
    return {"elo_logit": z.elo, **columns}


def _product(z, name, context):
    return np.nan_to_num(z.diff(name)) * context


def style_block(z):
    a, b = z.a, z.b

    def cross(f):
        return f(a, b) - f(b, a)

    return {
        "td_vs_tdd": cross(lambda x, o: x["td_per15"] * (1 - o["td_defence"])),
        "strike_vs_def": cross(lambda x, o: x["sig_landed_pm"] * (1 - o["sig_defence"])),
        "pace_vs_absorb": cross(lambda x, o: x["sig_landed_pm"] * o["sig_absorbed_pm"]),
        "sub_vs_td": cross(lambda x, o: x["sub_att_per15"] * o["td_per15"]),
        "ctrl_vs_tdd": cross(lambda x, o: x["ctrl_share"] * (1 - o["td_defence"])),
        "kd_vs_ko": cross(lambda x, o: x["kd_per15"] * o["ko_losses"]),
    }


def reliability_block(z):
    fewest = np.minimum(z.a["n"], z.b["n"])
    trust = fewest / (fewest + 3)
    rates = ("sig_landed_pm", "sig_absorbed_pm", "td_per15", "ctrl_share", "win_rate")
    return {
        "elo_x_trust": z.elo * trust,
        "age_x_trust": _product(z, "age", trust),
        **{f"{name}_x_trust": _product(z, name, trust) for name in rates},
    }


def weight_block(z):
    return {
        "heavy_elo": z.elo * z.heavy,
        **{f"heavy_{n}": _product(z, n, z.heavy) for n in ("age", "reach_in", "kd_per15", "days_since_last")},
        "women_elo": z.elo * z.women,
        "women_age": _product(z, "age", z.women),
        "class_move": z.diff("class_move"),
    }


def _diffs(*names):
    return lambda z: {f"{n}_diff": z.diff(n) for n in names}


BLOCKS = {
    "age": _diffs("age_over31", "age_over35"),
    "layoff": _diffs("log_gap", "gap_year", "gap_two", "busy"),
    "oppadj": _diffs(*(f"adj_{key}" for key in ADJUSTED)),
    "schedule": _diffs("opp_elo", "over"),
    "damage": _diffs("ko_losses", "last_ko", "wear"),
    "stance": _diffs("southpaw"),
    "style": style_block,
    "reliability": reliability_block,
    "weight": weight_block,
}
# Rate features recomputed with another half-life and added beside the 730-day ones.
RATES = SIDE_FEATURES[SIDE_FEATURES.index("sig_landed_pm") :]
HALFLIVES = {"rates1y": 365.0, "rates_all": np.inf}


@dataclass(frozen=True)
class Spec:
    blocks: tuple = ()
    l2: float = 5.0
    elo: tuple = ()  # Elo variants added beside the shipped rating
    drop_elo: bool = False  # drop the shipped rating when a variant replaces it
    train_halflife: float | None = None  # years; older training fights count less
    hidden: int = 0  # >0: one-hidden-layer network, made odd by f(x) - f(-x)


def prepare(tables, spec, frame=None) -> Frame:
    """The Frame with whatever extra ratings and rate columns `spec` needs, added to `frame` if given."""
    frame = build(tables) if frame is None else frame
    for name in spec.blocks:
        if name in HALFLIVES and f"{name}:{RATES[0]}" not in frame.a:
            other = build(tables, HALFLIVES[name])
            for column in RATES:
                frame.a[f"{name}:{column}"], frame.b[f"{name}:{column}"] = other.a[column], other.b[column]
    for name in spec.elo:
        if name not in frame.extra_elo:
            frame.extra_elo[name] = ELO_VARIANTS[name](tables["fights"])
    return frame


def design(frame, spec) -> np.ndarray:
    columns = base_block(frame)
    if spec.drop_elo:
        del columns["elo_logit"]
    for name in spec.blocks:
        if name in HALFLIVES:
            columns |= {f"{name}:{c}": frame.diff(f"{name}:{c}") for c in RATES}
        else:
            columns |= BLOCKS[name](frame)
    columns |= {f"elo_{name}": frame.extra_elo[name] for name in spec.elo}
    return np.nan_to_num(np.column_stack(list(columns.values())))


def _weighted_fit(x, y, weight, l2):
    scale = np.sqrt((x**2).mean(axis=0))
    scale[scale == 0] = 1
    z, coef = x / scale, np.zeros(x.shape[1])
    for _ in range(50):
        p = _sigmoid(z @ coef)
        hessian = (z * (weight * p * (1 - p))[:, None]).T @ z + l2 * np.eye(len(coef))
        step = np.linalg.solve(hessian, z.T @ (weight * (p - y)) + l2 * coef)
        coef -= step
        if np.abs(step).max() < 1e-9:
            break
    return scale, coef


def _network(x, y, l2, hidden):
    """P(a wins) function from a small tanh network on top of a linear term, odd in x by construction."""
    scale = np.sqrt((x**2).mean(axis=0))
    scale[scale == 0] = 1
    z = x / scale
    d = z.shape[1]

    def logit(w, data):
        linear, inner, outer = np.split(w, [d, d + hidden * (d + 1)])
        inner = inner.reshape(hidden, d + 1)
        h, offset = data @ inner[:, :d].T, inner[:, d]
        plus, minus = np.tanh(offset + h), np.tanh(offset - h)
        return data @ linear + (plus - minus) @ outer, (plus, minus, outer)

    def loss(w):
        value, (plus, minus, outer) = logit(w, z)
        error = _sigmoid(value) - y
        d_plus = error[:, None] * outer * (1 - plus**2)
        d_minus = -error[:, None] * outer * (1 - minus**2)
        grad = np.concatenate(
            [
                z.T @ error,
                np.column_stack(((d_plus - d_minus).T @ z, (d_plus + d_minus).sum(axis=0))).ravel(),
                (plus - minus).T @ error,
            ]
        )
        total = np.logaddexp(0, value).sum() - y @ value + 0.5 * l2 * (w @ w)
        return total, grad + l2 * w

    start = np.random.default_rng(0).normal(0, 0.1, d + hidden * (d + 2))
    w = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
    return lambda data: _sigmoid(logit(w, data / scale)[0])


def walk_forward_probs(x, year, y, spec, first_year=FIRST_YEAR) -> np.ndarray:
    """P(fighter_a wins) from first_year on, each year fitted on decisive fights of earlier years."""
    p = np.full(len(y), np.nan)
    for test_year in range(first_year, int(year.max()) + 1):
        train, now = (year < test_year) & (y != 0.5), year == test_year
        if not now.any():
            continue
        if spec.hidden:
            p[now] = _network(x[train], y[train], spec.l2, spec.hidden)(x[now])
        elif spec.train_halflife:
            weight = 2 ** (-(test_year - year[train]) / spec.train_halflife)
            scale, coef = _weighted_fit(x[train], y[train], weight, spec.l2)
            p[now] = _sigmoid((x[now] / scale) @ coef)
        else:
            p[now] = predict(fit(x[train], y[train], spec.l2), x[now])
    return p


def probs(tables, spec, first_year=FIRST_YEAR) -> np.ndarray:
    frame = prepare(tables, spec)
    return walk_forward_probs(design(frame, spec), frame.year, frame.y, spec, first_year)


def current_probs(tables, first_year=FIRST_YEAR) -> np.ndarray:
    """The shipped pre-fight model, as inplay_prefight.prefight_logits fits it."""
    fights = tables["fights"]
    x, _ = build_features(fights, tables["fight_stats"], tables["fighters"], live_k(fights))
    return walk_forward_model(fights, x[FEATURES], first_year)


# Picked on 2010-2021: layoff and opponent-adjusted rates, two more ratings, a stronger ridge.
FROZEN = Spec(blocks=("layoff", "oppadj"), elo=("glicko_fast", "method"), l2=50)


def prefight_probs(tables, first_year=FIRST_YEAR) -> np.ndarray:
    """The chosen model: P(fighter_a wins) for every row of tables["fights"], NaN before first_year."""
    return probs(tables, FROZEN, first_year)
