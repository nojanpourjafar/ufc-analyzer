"""Gate scoring for the contact model: held-out by fight and by fighter, audit windows only.

Thresholds are tuned inside each training fold. Intervals resample whole fights.
"""

from collections import Counter

import numpy as np

from ufc_analyzer.vision.contact_features import GEOMETRY, SHARED
from ufc_analyzer.vision.position_model import CONTROLS, POSITIONS, Matrix, PositionModel

MINIMUMS = {
    "audit_contacts": 200,
    "audit_fights": 5,
    "clear_control": 100,
    "control_fights": 4,
    "class_windows": 30,
    "class_fights": 3,
}
THRESHOLDS = {
    "f1": 0.75,
    "control_accuracy": 0.80,
    "coverage": 0.60,
    "joint": 0.48,
    "margin": 0.05,
}
IDENTITY = {"exits": 100, "swaps": 2, "lost": 30}
BASELINES = ("majority", "geometry", "lr_geometry")


def pilot_progress(rows):
    """Counts behind the pilot minimums: audit contacts, clear-control labels, and the fights each spans."""
    audit = [r for r in rows if r["origin"] == "audit"]
    contacts = [r for r in audit if r["position"] != "apart"]
    clear = [r for r in contacts if r["control"] in CONTROLS]
    return {
        "audit": audit,
        "contacts": len(contacts),
        "contact_fights": len({r["fight"] for r in contacts}),
        "clear": len(clear),
        "clear_fights": len({r["fight"] for r in clear}),
    }


def pilot_minimums(rows):
    """Return (missing list, supported classes). Rows are dicts with fight, origin, position, control."""
    p = pilot_progress(rows)
    audit = p["audit"]
    missing = []
    if p["contacts"] < MINIMUMS["audit_contacts"] or p["contact_fights"] < MINIMUMS["audit_fights"]:
        missing.append(
            f"audit contacts: {p['contacts']} over {p['contact_fights']} fights, "
            f"need {MINIMUMS['audit_contacts']} over {MINIMUMS['audit_fights']}"
        )
    if p["clear"] < MINIMUMS["clear_control"] or p["clear_fights"] < MINIMUMS["control_fights"]:
        missing.append(
            f"clear control labels: {p['clear']} over {p['clear_fights']} fights, "
            f"need {MINIMUMS['clear_control']} over {MINIMUMS['control_fights']}"
        )
    supported = [
        p
        for p in POSITIONS
        if sum(r["position"] == p for r in audit) >= MINIMUMS["class_windows"]
        and len({r["fight"] for r in audit if r["position"] == p}) >= MINIMUMS["class_fights"]
    ]
    return missing, supported


def holdout_sets(athletes):
    """fight -> every fight sharing a fighter with it (itself included)."""
    return {f: {g for g, other in athletes.items() if set(a) & set(other)} for f, a in athletes.items()}


def f1(truth, pred, label):
    tp = sum(t == label and p == label for t, p in zip(truth, pred))
    fp = sum(t != label and p == label for t, p in zip(truth, pred))
    fn = sum(t == label and p != label for t, p in zip(truth, pred))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def macro_f1(truth, pred):
    labels = sorted(set(truth) | (set(pred) - {None}))  # a class only the model invents scores 0
    return float(np.mean([f1(truth, pred, k) for k in labels])) if labels else 0.0


def is_clear(position, control):
    """A contact window the founder labeled A, B or none. Apart windows never count; unclear is excluded."""
    return position != "apart" and control in CONTROLS


def control_scores(truth, pred, position):
    """Over clear contact windows: accuracy among answered, coverage. The caller adds joint (A/B only)."""
    clear = [i for i, c in enumerate(truth) if is_clear(position[i], c)]
    answered = [i for i in clear if pred[i] is not None]
    right = sum(pred[i] == truth[i] for i in answered)
    return {
        "n": len(clear),
        "accuracy": right / len(answered) if answered else 0.0,
        "coverage": len(answered) / len(clear) if clear else 0.0,
    }


def tune_threshold(conf, correct, min_coverage=THRESHOLDS["coverage"]):
    """Lowest confidence cut-off with the best accuracy among those keeping coverage >= min_coverage."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    if len(conf) == 0:
        return 0.0
    best, best_acc = 0.0, -1.0
    for tau in np.unique(conf[np.isfinite(conf)]):
        keep = conf >= tau
        if keep.mean() >= min_coverage and correct[keep].mean() > best_acc + 1e-12:
            best, best_acc = float(tau), float(correct[keep].mean())
    return best


def _geometry(m: Matrix):
    cols = [SHARED.index(n) for n in GEOMETRY]
    return Matrix(m.shared[:, cols], np.zeros((len(m.a), 0)), np.zeros((len(m.a), 0)), m.has_data)


def geometry_rule(m: Matrix):
    """Fixed a priori: no region held -> apart; a wide region -> ground; otherwise clinch."""
    contact, aspect = m.shared[:, SHARED.index("contact_frac")], m.shared[:, SHARED.index("aspect")]
    return [
        None if not h else "apart" if c < 0.5 else "ground" if a > np.log(1.2) else "clinch"
        for h, c, a in zip(m.has_data, contact, aspect)
    ]


def cross_predict(rows, m: Matrix, athletes, protocol, c=1.0, seed=0):
    """Audit windows never train. Held-out predictions for every audit window. protocol: 'fight' or 'fighter'.

    Returns {name: list} aligned to the audit rows plus 'index' (their positions in rows).
    """
    sharing = holdout_sets(athletes)
    fights = sorted({r["fight"] for r in rows})
    position = [r["position"] for r in rows]
    control = [r["control"] if r["control"] in CONTROLS else None for r in rows]
    out = {k: {} for k in ("model", "control", "majority", "geometry", "lr_geometry", "conf")}

    def hold(fight):
        return sharing[fight] if protocol == "fighter" else {fight}

    for fight in fights:
        gone = hold(fight)
        train = [
            i
            for i, r in enumerate(rows)
            if r["fight"] not in gone and r["origin"] == "proposal" and m.has_data[i]
        ]  # audit only scores
        test = [i for i, r in enumerate(rows) if r["fight"] == fight and r["origin"] == "audit"]
        if not test or len({rows[i]["position"] for i in train}) < 2:
            continue
        inner = []
        train_fights = sorted({rows[i]["fight"] for i in train})
        if len(train_fights) >= 3:
            for g in train_fights:
                drop = hold(g)
                inner.append(
                    (
                        [i for i in train if rows[i]["fight"] not in drop],
                        [i for i in train if rows[i]["fight"] == g],
                    )
                )
        inner = [(a, b) for a, b in inner if len({position[i] for i in a}) > 1]
        model = PositionModel(c, seed).fit(
            m.take(train), [position[i] for i in train], [control[i] for i in train]
        )
        if model.control is None:
            continue
        if inner:  # tuned on training fights only
            model.threshold = _inner_threshold(m, position, control, inner, c, seed)
        pos, ctrl, conf = model.predict(m.take(test))
        majority = Counter(position[i] for i in train).most_common(1)[0][0]
        lr = PositionModel(c, seed).fit(
            _geometry(m.take(train)), [position[i] for i in train], [None] * len(train)
        )
        probs = lr.position_probs(_geometry(m.take(test)))
        lr_pos = [POSITIONS[int(p.argmax())] if h else None for p, h in zip(probs, m.has_data[test])]
        rule = geometry_rule(m.take(test))
        for j, i in enumerate(test):
            out["model"][i], out["control"][i], out["conf"][i] = pos[j], ctrl[j], conf[j]
            out["majority"][i] = majority if m.has_data[i] else None
            out["geometry"][i], out["lr_geometry"][i] = rule[j], lr_pos[j]
    index = sorted(out["model"])
    result = {k: [out[k][i] for i in index] for k in out}
    result["index"] = index
    return result


def _inner_threshold(m, position, control, inner, c, seed):
    conf, ok = [], []
    for train, test in inner:
        model = PositionModel(c, seed).fit(
            m.take(train), [position[i] for i in train], [control[i] for i in train]
        )
        if model.control is None:
            continue
        _, pred, confidence = model.predict(m.take(test))
        for i, p, cf in zip(test, pred, confidence):
            if control[i] is not None and position[i] != "apart":
                conf.append(
                    cf if p is not None else -np.inf
                )  # an unanswered tie is never kept at any cut-off
                ok.append(p == control[i])
    return tune_threshold(conf, ok)


def bootstrap(stat, fights, draws=1000, seed=0):
    """95% interval of stat(indices) when whole fights are resampled. fights: fight id per scored row."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, f in enumerate(fights):
        groups.setdefault(f, []).append(i)
    keys = sorted(groups)
    values = []
    for _ in range(draws):
        pick = rng.integers(0, len(keys), len(keys))
        values.append(stat(np.concatenate([groups[keys[k]] for k in pick])))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def score_protocol(rows, pred, supported, draws=1000, seed=0):
    """All scores for one protocol from cross_predict output (audit rows only)."""
    idx = pred["index"]
    audit = [i for i, r in enumerate(rows) if r["origin"] == "audit"]
    scored = [i for i, p in zip(idx, pred["model"]) if p is not None]
    missing, eligible = pilot_minimums([rows[i] for i in scored])
    if sorted(scored) != audit:
        missing.append(f"incomplete audit predictions: {len(scored)} of {len(audit)}")
    if not set(supported) <= set(eligible):
        missing.append("insufficient scored windows for supported classes")
    fights = [rows[i]["fight"] for i in idx]
    truth = [rows[i]["position"] for i in idx]
    truth_c = [rows[i]["control"] for i in idx]

    def pick(values, sel):
        return [values[i] for i in sel]

    def pos_f1(sel, name="model"):
        return macro_f1(pick(truth, sel), pick(pred[name], sel))

    def control(sel):
        s = control_scores(pick(truth_c, sel), pick(pred["control"], sel), pick(truth, sel))
        clear = [i for i in sel if truth[i] != "apart" and truth_c[i] in ("A", "B")]
        joint = sum(pred["model"][i] == truth[i] and pred["control"][i] == truth_c[i] for i in clear)
        return s | {"joint": joint / len(clear) if clear else 0.0}

    everyone = list(range(len(idx)))
    result = {"n": len(idx), "position_macro_f1": pos_f1(everyone), "control": control(everyone)}
    result["missing"] = missing
    if idx:
        result["position_macro_f1_ci"] = bootstrap(pos_f1, fights, draws, seed)
        result["joint_ci"] = bootstrap(lambda s: control(s)["joint"], fights, draws, seed)
    result["per_fight"] = {}
    for f in sorted(set(fights)):
        sel = [i for i, g in enumerate(fights) if g == f]
        result["per_fight"][f] = {"n": len(sel), "position_macro_f1": pos_f1(sel), "control": control(sel)}
    g2 = {}
    for cls in supported:
        if missing:
            g2[cls] = {"best_baseline": None, "delta_f1": None, "ci": None, "verdict": "inconclusive"}
            continue
        base = max(BASELINES, key=lambda b: f1(truth, pred[b], cls))

        def delta(sel, cls=cls, base=base):
            return f1(pick(truth, sel), pick(pred["model"], sel), cls) - f1(
                pick(truth, sel), pick(pred[base], sel), cls
            )

        point = delta(everyone)
        lo, hi = bootstrap(delta, fights, draws, seed)
        verdict = "inconclusive" if lo <= 0 else "pass" if point >= THRESHOLDS["margin"] else "below margin"
        g2[cls] = {"best_baseline": base, "delta_f1": point, "ci": [lo, hi], "verdict": verdict}
    result["g2"] = g2
    return result


def g1_contact(score):
    """Verdicts from one protocol's scores. Measured containment is reported beside it, not gated."""
    if score.get("missing"):
        return dict.fromkeys(("position_macro_f1", "control_accuracy", "joint"))
    c = score["control"]
    return {
        "position_macro_f1": score["position_macro_f1"] >= THRESHOLDS["f1"],
        "control_accuracy": c["accuracy"] >= THRESHOLDS["control_accuracy"]
        and c["coverage"] >= THRESHOLDS["coverage"],
        "joint": c["joint"] >= THRESHOLDS["joint"],
    }


def g1_identity(exits):
    """Require one validated outcome per distinct (fight, exit_id) pair."""
    counts = Counter()
    seen = set()
    for row in exits:
        if not isinstance(row, dict) or row.get("outcome") not in ("ok", "swap", "lost"):
            continue
        fight, key = row.get("fight"), row.get("exit_id")
        if not isinstance(fight, str) or type(key) not in (int, str):
            continue
        pair = fight.strip(), str(key).strip()
        if not all(pair) or pair in seen:
            continue
        seen.add(pair)
        counts[row["outcome"]] += 1
    out = {"exits": len(seen), "swaps": counts["swap"], "lost": counts["lost"]}
    if len(seen) != len(exits) or len(seen) < IDENTITY["exits"]:
        return out | {"verdict": "unresolved"}
    return out | {
        "verdict": "pass"
        if counts["swap"] <= IDENTITY["swaps"] and counts["lost"] <= IDENTITY["lost"]
        else "fail"
    }
