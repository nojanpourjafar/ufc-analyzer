"""Danger stage: chance of a submission attempt within a fixed horizon, per attacking fighter.

Labels come from three sources, recorded on every event:
  person  - the founder's contact windows and confirmed attempts (most trusted)
  result  - an official submission finish at its finish time (strong)
  pbp     - a timestamped play-by-play submission attempt (weak; it only proposes a moment, no attacker)
Only contact windows use video time. Attempt and finish targets use active seconds.
"Position allows a submission" (possible) and "attempt happening" (attempt/finish) are separate targets.
"""

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import minimize

from ufc_analyzer.vision import gates
from ufc_analyzer.vision.position_model import CONTROLS, POSITIONS, Matrix, PositionModel, read_labels
from ufc_analyzer.vision.types import Danger, Perception, Tracks

HORIZON = 30.0
ROUND_SECONDS = 300.0
MINIMUMS = {"attempts": 30, "fights": 4}
MIN_POSITIVES = 5  # a head with fewer positives stays untrained and answers None
FEATURES = (*(f"p_{p}" for p in POSITIONS), "control_mass", "control_gap", "log_dwell", "clock", "round")
STEP_GAP = 10.0  # rows further apart than this (or in another round) end an alert run
SOURCES = ("person", "result", "pbp")


def write_atomic(path, text):
    """Write beside the target then replace, so a crash never leaves a truncated file."""
    path = Path(path)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(text)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def active(round_number, clock, length=ROUND_SECONDS):
    return (round_number - 1) * length + clock


def features(position_probs, control_probs, dwell, round_number, clock):
    """Symmetric in the two fighters: control enters only as a sum and a gap."""
    probs = {("apart" if k == "standing" else k): v for k, v in position_probs.items()}
    c0, c1, _ = control_probs
    return np.array(
        [probs.get(p, 0.0) for p in POSITIONS]
        + [c0 + c1, abs(c0 - c1), math.log1p(dwell), clock / ROUND_SECONDS, round_number / 5.0]
    )


def row_features(row):
    return features(row["position_probs"], row["control_probs"], row["dwell"], row["round"], row["clock"])


class Dwell:
    """Seconds spent in the current most likely position, fed in time order."""

    def __init__(self):
        self.pos, self.since = None, 0.0

    def update(self, t, position_probs):
        top = max(position_probs, key=position_probs.get)
        if top != self.pos or t < self.since:
            self.pos, self.since = top, t
        return t - self.since


def add_dwell(rows):
    """Fill row['dwell'] for rows sorted by (fight, round, active)."""
    state, last = Dwell(), None
    for r in rows:
        if last != (r["fight"], r["round"]):
            state, last = Dwell(), (r["fight"], r["round"])
        r["dwell"] = state.update(r["active"], r["position_probs"])
    return rows


# ---------- labels ----------


def founder_events(path):
    """Latest founder marks per key and footage, in log order. Unmarked windows are 'clear'."""
    out, seen = [], set()
    for r in reversed(read_labels(path, latest_only=False)):
        if r.get("origin") != "proposal" or "t0" not in r or "t1" not in r:
            continue
        sha256 = r.get("sha256") or ""
        if not isinstance(sha256, str):
            continue
        key = (r["key"], sha256)
        if key in seen:
            continue
        seen.add(key)
        kind = "possible" if r.get("submission") else "false_alarm" if r.get("false_alarm") else "clear"
        out.append(
            {
                "fight": str(r["fight"]),
                "kind": kind,
                "t0": r["t0"],
                "t1": r["t1"],
                "attacker": r.get("attacker"),
                "sub_type": r.get("sub_type"),
                "source": "person",
                "axis": "video",
            }
            | ({"sha256": sha256} if sha256 else {})
        )
    out.reverse()
    return out


def pbp_events(fight, plays):
    """Weak attempt events plus the round length, from ESPN plays (clock counts down)."""
    starts = [float(p["clock"]["value"]) for p in plays if p["type"]["text"] == "Round Start"]
    length, out = (starts[0] if starts else ROUND_SECONDS), []
    for p in plays:
        if p["type"]["text"] == "Submission Attempt" and p["period"]["number"] > 0:
            t = active(p["period"]["number"], length - float(p["clock"]["value"]), length)
            out.append(
                {
                    "fight": fight,
                    "kind": "attempt",
                    "t": t,
                    "attacker": None,
                    "source": "pbp",
                    "axis": "active",
                }
            )
    return out, length


def result_event(fight, round_number, minutes, length=ROUND_SECONDS):
    """The results file already includes the actual minutes of completed rounds."""
    t = minutes * 60.0
    if round_number < 1 or not active(round_number, 0, length) <= t <= round_number * length:
        raise ValueError(f"fight {fight}: finish at {minutes} min is outside round {round_number}")
    return {
        "fight": fight,
        "kind": "finish",
        "t": t,
        "attacker": None,
        "source": "result",
        "axis": "active",
    }


def attempt_events(events, fight, merge=15.0):
    """Keep the source of each distinct attempt for both scoring and reporting."""
    ev = [e for e in events if e["fight"] == fight and e["axis"] == "active"]
    answers = [e for e in ev if e.get("source", "person") == "person"]
    attempts = [e for e in answers if e["kind"] == "attempt"]
    # shortcut: weak timestamps within two seconds of the first count once, revisit with attempt IDs.
    last = -math.inf
    for e in sorted(ev, key=lambda e: e["t"]):
        if e["kind"] == "attempt" and e.get("source") == "pbp" and e["t"] - last > 2:
            last = e["t"]
            if not any(abs(last - mark["t"]) <= 2 for mark in answers):
                attempts.append(e)
    for e in ev:
        if e["kind"] == "finish" and not any(0 <= e["t"] - a["t"] <= merge for a in attempts):
            attempts.append(e)
    return attempts


def attempt_times(events, fight, merge=15.0):
    return sorted(e["t"] for e in attempt_events(events, fight, merge))


def attempt_target(a, times, horizon=HORIZON):
    return any(a < t <= a + horizon for t in times)


def possible_label(row, founder):
    """Use the latest compatible mark for the exact interval. Unlabeled windows never count as negatives."""
    for e in reversed(founder):
        if e.get("axis") == "active":
            continue
        if (e["fight"], e["t0"], e["t1"]) == (row["fight"], row.get("t0"), row.get("t1")):
            if e.get("sha256") and row.get("sha256") and e["sha256"] != row["sha256"]:
                continue  # a mark made on other footage never matches by time alone
            return e["kind"] == "possible"
    return None


# ---------- model ----------


class Logit:
    """L2 logistic regression on standardized features. Sums of weights are tiny: near calibrated, not Platt-fitted."""

    # shortcut: no Platt step; add one when reliability on held-out folds drifts.
    def __init__(self, c=1.0):
        self.c = c

    def fit(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("non-finite training row")
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        z = (x - self.mean) / self.std
        n, d = z.shape

        def loss(w):
            p = 1 / (1 + np.exp(-np.clip(z @ w[:d] + w[d], -30, 30)))
            nll = -(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)).mean()
            g = (p - y) / n
            return nll + (w[:d] ** 2).sum() / (2 * self.c * n), np.append(
                z.T @ g + w[:d] / (self.c * n), g.sum()
            )

        self.w = minimize(loss, np.zeros(d + 1), jac=True, method="L-BFGS-B").x
        return self

    def predict(self, x):
        z = (np.atleast_2d(x) - self.mean) / self.std
        return 1 / (1 + np.exp(-np.clip(z @ self.w[:-1] + self.w[-1], -30, 30)))

    def dump(self):
        return {k: getattr(self, k).tolist() for k in ("mean", "std", "w")} | {"c": self.c}

    @classmethod
    def load(cls, blob):
        m = cls(blob["c"])
        m.mean, m.std, m.w = (np.array(blob[k]) for k in ("mean", "std", "w"))
        return m


def fit_head(x, y, c=1.0):
    y = np.asarray(y, bool)
    if y.sum() < MIN_POSITIVES or (~y).sum() < MIN_POSITIVES:
        return None
    return Logit(c).fit(x, y)


def split_by_control(p, control_probs):
    """p is the chance somebody attacks; the attacker is split by control, evenly when nobody leads."""
    c0, c1, _ = control_probs
    share = c0 / (c0 + c1) if c0 + c1 > 1e-6 else 0.5
    return (p * share, p * (1 - share))


class DangerStage:
    """Implements DangerModel. Untrained heads return None, never a made-up number.

    clock_of maps a time t to (round, clock) or None. Without it the clock features are unknown and every head answers None.
    """

    def __init__(self, heads=None, clock_of=None, horizon=HORIZON):
        self.heads = heads or {"attempt": None, "possible": None, "finish": None}
        self.clock_of, self.horizon, self.dwell, self.round = clock_of, horizon, Dwell(), None

    @property
    def trained(self):
        return any(self.heads.values())

    def update(self, tracks: Tracks, perception: Perception) -> Danger:
        none = Danger(perception.t, self.horizon, None, None, None)
        probs, ctrl = perception.position_probs, perception.control_probs
        rc = self.clock_of(perception.t) if self.clock_of else None
        if not self.trained or not probs or ctrl is None or rc is None:
            return none
        if not np.isfinite([*rc, *probs.values(), *ctrl]).all():
            return none
        if rc[0] != self.round:  # training resets Dwell per round on active seconds
            self.dwell, self.round = Dwell(), rc[0]
        x = features(probs, ctrl, self.dwell.update(active(*rc), probs), *rc)
        if not np.isfinite(x).all():
            return none
        out = {
            k: None if h is None else split_by_control(float(h.predict(x)[0]), ctrl)
            for k, h in self.heads.items()
        }
        return Danger(perception.t, self.horizon, out["possible"], out["attempt"], out["finish"])

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        blob = {
            "horizon": self.horizon,
            "features": FEATURES,
            "heads": {k: h and h.dump() for k, h in self.heads.items()},
        }
        write_atomic(Path(folder) / "danger.json", json.dumps(blob, allow_nan=False))

    @classmethod
    def load(cls, folder, clock_of=None):
        blob = json.loads((Path(folder) / "danger.json").read_text())
        if tuple(blob["features"]) != FEATURES:
            raise ValueError("feature list changed since training")
        return cls({k: h and Logit.load(h) for k, h in blob["heads"].items()}, clock_of, blob["horizon"])


# ---------- G3 ----------


def baseline_scores(train, test, name):
    """Probabilities for test rows. constant: training rate. position: rate by most likely position."""
    y = np.array([r["y"] for r in train], float)
    if name == "constant":
        return np.full(len(test), y.mean() if len(y) else 0.0)
    top = lambda r: max(r["position_probs"], key=r["position_probs"].get)
    rate = {}
    for r in train:
        rate.setdefault(top(r), []).append(r["y"])
    base = y.mean() if len(y) else 0.0
    return np.array([np.mean(rate[top(r)]) if top(r) in rate else base for r in test])


def tune_tau(scores, y):
    """Cut-off with the best row-level F1 on training rows; alerts everywhere when nothing beats that."""
    scores, y = np.asarray(scores), np.asarray(y, bool)
    best, tau = -1.0, float("inf")
    for t in np.unique(scores):
        a = scores >= t
        tp = (a & y).sum()
        f = 2 * tp / (a.sum() + y.sum()) if tp else 0.0
        if f > best + 1e-12:
            best, tau = f, float(t)
    return tau


def alert_starts(rows, scores, tau, horizon=HORIZON):
    """Start (active seconds) of every run of consecutive rows scoring >= tau. rows sorted by time.

    A run re-arms after `horizon` s so a scorer that always alerts (the constant baseline) pays one alert per
    horizon, not one per round; every scorer gets the same rule.
    """
    starts, prev = [], None
    for r, s in zip(rows, scores):
        if s >= tau:
            if (
                prev is None
                or prev["round"] != r["round"]
                or r["active"] - prev["active"] > STEP_GAP
                or r["active"] - starts[-1] >= horizon
            ):
                starts.append(r["active"])
            prev = r
        else:
            prev = None
    return starts


def score_fight(rows, scores, tau, times, horizon=HORIZON):
    starts = alert_starts(rows, scores, tau, horizon)
    # Match the oldest eligible alert first, since it expires first.
    warns, i = [], 0
    for t in times:
        while i < len(starts) and starts[i] + horizon < t:
            i += 1
        if i < len(starts) and starts[i] < t:
            warns.append(t - starts[i])
            i += 1
    return {
        "alerts": len(starts),
        "true_alerts": len(warns),
        "attempts": len(times),
        "warned": len(warns),
        "warning": warns,
        "rounds": len({r["round"] for r in rows}),
    }


def pool(parts):
    a = sum(p["alerts"] for p in parts)
    w = sum(p["warned"] for p in parts)
    n = sum(p["attempts"] for p in parts)
    rounds = sum(p["rounds"] for p in parts)
    warn = [x for p in parts for x in p["warning"]]
    precision = sum(p["true_alerts"] for p in parts) / a if a else 0.0
    recall = w / n if n else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_alarms_per_round": (a - sum(p["true_alerts"] for p in parts)) / rounds if rounds else 0.0,
        "median_warning_s": float(np.median(warn)) if warn else None,
        "attempts": n,
        "alerts": a,
    }


def position_rows(rows, sharing, excluded):
    """Refit inside the outer split. Each target fight also excludes its own fighters."""
    if any(not r.get("has_data") or not sharing.get(r["fight"]) for r in rows):
        return None
    m = Matrix.from_rows(rows)
    proposals = [
        i for i, r in enumerate(rows) if r.get("origin") == "proposal" and r["fight"] not in excluded
    ]
    out = [r.copy() for r in rows]
    for fight in sorted({r["fight"] for r in rows}):
        train = [i for i in proposals if rows[i]["fight"] not in sharing[fight]]
        positions = [rows[i]["position"] for i in train]
        if len(set(positions)) < 2:
            return None
        control = [rows[i]["control"] if rows[i].get("control") in CONTROLS else None for i in train]
        model = PositionModel().fit(m.take(train), positions, control)
        if model.control is None:
            return None
        test = [i for i, r in enumerate(rows) if r["fight"] == fight]
        target = m.take(test)
        for i, pp, cp in zip(test, model.position_probs(target), model.control_probs(target)):
            out[i]["position_probs"] = dict(zip(POSITIONS, pp))
            out[i]["control_probs"] = cp
    return add_dwell(out)


def g3(rows, events, athletes, protocol="fight", horizon=HORIZON, draws=1000, seed=0, c=1.0):
    """Whole-fight held-out scoring of the model and two baselines. rows: sorted dicts with fight, round, active, t, features.

    Returns {"verdict": "insufficient", "missing": [...]} below the minimum samples; never a result.
    """
    times = {f: attempt_times(events, f) for f in {r["fight"] for r in rows}}
    for r in rows:
        r["y"] = attempt_target(r["active"], times[r["fight"]], horizon)
    fights = sorted(times)
    n = sum(len(t) for t in times.values())
    k = sum(bool(t) for t in times.values())
    if n < MINIMUMS["attempts"] or k < MINIMUMS["fights"]:
        return {
            "verdict": "insufficient",
            "missing": [
                f"attempts: {n} over {k} fights, need {MINIMUMS['attempts']} over {MINIMUMS['fights']}"
            ],
        }
    sharing = gates.holdout_sets(athletes)
    parts = {name: {} for name in ("model", "constant", "position")}
    for fight in fights:
        excluded = sharing.get(fight, set())
        gone = excluded if protocol == "fighter" else {fight}
        fold = position_rows(
            [
                r
                for r in rows
                if r["fight"] == fight or (r["fight"] not in gone and r.get("origin") != "audit")
            ],
            sharing,
            excluded,
        )
        if fold is None:
            return {"verdict": "insufficient", "missing": [f"{fight}: incomplete position/control fold"]}
        if not np.isfinite([row_features(r) for r in fold]).all():
            return {"verdict": "insufficient", "missing": [f"{fight}: non-finite feature row"]}
        train = [r for r in fold if r["fight"] != fight]
        test = [r for r in fold if r["fight"] == fight]
        if any(not any(r["active"] < t <= r["active"] + horizon for r in test) for t in times[fight]):
            return {"verdict": "insufficient", "missing": [f"{fight}: attempt without a prediction window"]}
        head = fit_head(np.array([row_features(r) for r in train]), [r["y"] for r in train], c)
        if head is None:
            return {"verdict": "insufficient", "missing": [f"{fight}: untrainable attempt fold"]}
        scorers = {
            "model": (
                head.predict(np.array([row_features(r) for r in train])),
                head.predict(np.array([row_features(r) for r in test])),
            ),
            "constant": (baseline_scores(train, train, "constant"), baseline_scores(train, test, "constant")),
            "position": (baseline_scores(train, train, "position"), baseline_scores(train, test, "position")),
        }
        for name, (s_train, s_test) in scorers.items():
            tau = tune_tau(s_train, [r["y"] for r in train])
            parts[name][fight] = score_fight(test, s_test, tau, times[fight], horizon)
    scored = sorted(parts["model"])
    attempts = [p["attempts"] for p in parts["model"].values()]
    if (
        scored != fights
        or sum(attempts) < MINIMUMS["attempts"]
        or sum(bool(n) for n in attempts) < MINIMUMS["fights"]
    ):
        return {"verdict": "insufficient", "missing": ["incomplete held-out attempt coverage"]}
    result = {"protocol": protocol, "horizon": horizon, "fights": len(scored)}
    for name, p in parts.items():
        result[name] = pool([p[f] for f in scored]) | {"per_fight": {f: p[f] for f in scored}}
    verdict = {}
    for base in ("constant", "position"):

        def delta(sel, base=base):
            pick = [scored[i] for i in sel]
            return pool([parts["model"][f] for f in pick])["f1"] - pool([parts[base][f] for f in pick])["f1"]

        lo, hi = gates.bootstrap(delta, scored, draws, seed)
        point = delta(list(range(len(scored))))
        verdict[base] = {"delta_f1": point, "ci": [lo, hi], "verdict": "pass" if lo > 0 else "inconclusive"}
    result["vs"] = verdict
    result["verdict"] = "pass" if all(v["verdict"] == "pass" for v in verdict.values()) else "not shown"
    return result
