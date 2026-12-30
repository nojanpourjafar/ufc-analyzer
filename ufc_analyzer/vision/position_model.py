"""Regularized multinomial logistic regression for position, plus a shared-scorer control model.

Position reads symmetric features. Control scores each fighter with the same weights on (own - other),
so swapping A and B swaps the two control probabilities exactly. numpy and scipy only.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ufc_analyzer.inplay_training import save
from ufc_analyzer.vision import labels

POSITIONS = labels.POSITIONS
CONTROLS = ("A", "B", "none")  # unclear is a label to leave out of training, not a class
FORMAT = 1


@dataclass(frozen=True)
class Matrix:
    """Features of n windows: shared (n, s), fighter A (n, f), fighter B (n, f), has_data (n,)."""

    shared: np.ndarray
    a: np.ndarray
    b: np.ndarray
    has_data: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        return cls(*(np.array([r[k] for r in rows]) for k in ("shared", "a", "b", "has_data")))

    def take(self, index):
        return Matrix(self.shared[index], self.a[index], self.b[index], self.has_data[index])


def _position_inputs(m: Matrix):
    return np.hstack([m.shared, np.abs(m.a - m.b), m.a + m.b])


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _fit_position(x, y, weight, c):
    n, d = x.shape
    k = len(POSITIONS)
    onehot = np.eye(k)[y]

    def loss(theta):
        w, b = theta[: d * k].reshape(d, k), theta[d * k :]
        p = _softmax(x @ w + b)
        nll = -(weight * np.log(p[np.arange(n), y] + 1e-12)).sum() / weight.sum()
        g = weight[:, None] * (p - onehot) / weight.sum()
        return nll + (w**2).sum() / (2 * c * n), np.concatenate([(x.T @ g + w / (c * n)).ravel(), g.sum(0)])

    return minimize(loss, np.zeros(d * k + k), jac=True, method="L-BFGS-B").x


def _control_logits(theta, d, z):
    w, v, b = theta[: d.shape[1]], theta[d.shape[1] : -1], theta[-1]
    s = d @ w
    return np.stack([s, -s, z @ v + b], axis=1)


def _fit_control(d, z, y, weight, c):
    n = len(y)
    onehot = np.eye(3)[y]

    def loss(theta):
        p = _softmax(_control_logits(theta, d, z))
        nll = -(weight * np.log(p[np.arange(n), y] + 1e-12)).sum() / weight.sum()
        g = weight[:, None] * (p - onehot) / weight.sum()
        grad = np.concatenate([d.T @ (g[:, 0] - g[:, 1]), z.T @ g[:, 2], [g[:, 2].sum()]])
        reg = np.concatenate([theta[:-1], [0.0]])
        return nll + (reg**2).sum() / (2 * c * n), grad + reg / (c * n)

    return minimize(loss, np.zeros(d.shape[1] + z.shape[1] + 1), jac=True, method="L-BFGS-B").x


def _balance(y, k):
    counts = np.bincount(y, minlength=k).astype(float)
    return (len(y) / (k * np.maximum(counts, 1)))[y]


class PositionModel:
    def __init__(self, c=1.0, seed=0):
        self.c, self.seed = c, seed
        self.position = None
        self.control = None
        self.threshold = 0.0

    def fit(self, m: Matrix, position, control):
        """position: labels from POSITIONS; control: labels from CONTROLS or None (unclear / unknown)."""
        if not all(np.isfinite(v).all() for v in (m.shared, m.a, m.b)):
            raise ValueError("training features contain NaN or infinity")
        y = np.array([POSITIONS.index(p) for p in position])
        self.shared_cols, self.fighter_cols = m.shared.shape[1], m.a.shape[1]
        x = _position_inputs(m)
        self.px_mean, self.px_std = x.mean(0), x.std(0) + 1e-6
        theta = _fit_position((x - self.px_mean) / self.px_std, y, _balance(y, len(POSITIONS)), self.c)
        self.position = theta
        keep = np.array([c is not None and p != "apart" for c, p in zip(control, position)])
        if keep.sum() >= 3:
            d = (m.a - m.b)[keep]
            z = np.hstack([m.shared, np.abs(m.a - m.b), m.a + m.b])[keep]
            self.cd_std = d.std(0) + 1e-6
            self.cz_mean, self.cz_std = z.mean(0), z.std(0) + 1e-6
            yc = np.array([CONTROLS.index(c) for c in np.array(control, dtype=object)[keep]])
            self.control = _fit_control(
                d / self.cd_std, (z - self.cz_mean) / self.cz_std, yc, _balance(yc, 3), self.c
            )
        return self

    def position_probs(self, m: Matrix):
        d = len(self.px_mean)
        w, b = self.position[: d * len(POSITIONS)].reshape(d, -1), self.position[d * len(POSITIONS) :]
        return _softmax(((_position_inputs(m) - self.px_mean) / self.px_std) @ w + b)

    def control_probs(self, m: Matrix):
        d = (m.a - m.b) / self.cd_std
        z = (np.hstack([m.shared, np.abs(m.a - m.b), m.a + m.b]) - self.cz_mean) / self.cz_std
        return _softmax(_control_logits(self.control, d, z))

    def predict(self, m: Matrix):
        """Per window: position (or None without data), control (or None when abstaining), confidence.

        Lost identity forces control=None: the fighters in contact cannot be told apart. Shorts seen in
        the window stand in for continuity, but only to say who controls a contact position.
        """
        finite = np.isfinite(m.shared).all(1) & np.isfinite(m.a).all(1) & np.isfinite(m.b).all(1)
        with np.errstate(invalid="ignore", over="ignore"):
            pos = self.position_probs(m)
            ctrl = self.control_probs(m) if self.control is not None else None  # no control model: abstain
        identity_ok = (m.shared[:, SHARED_IDENTITY] >= 0.5) | (m.shared[:, SHARED_CONTACT] == 0)
        seen = m.a[:, SHOWN] + m.b[:, SHOWN] > 0
        positions, controls, confidence = [], [], []
        for i in range(len(pos)):
            if not m.has_data[i] or not finite[i]:  # unreadable features never become an answer
                positions.append(None), controls.append(None), confidence.append(0.0)
                continue
            p = POSITIONS[int(pos[i].argmax())]
            positions.append(p)
            if p == "apart":
                control, conf = "none", float(pos[i].max())
            elif ctrl is None:
                controls.append(None), confidence.append(0.0)
                continue
            else:
                control, conf = CONTROLS[int(ctrl[i].argmax())], float(ctrl[i].max())
                if conf - np.sort(ctrl[i])[-2] <= 1e-12:
                    control = None
            confidence.append(conf)
            known = identity_ok[i] or (p != "apart" and seen[i])
            controls.append(control if known and conf >= self.threshold else None)
        return positions, controls, np.array(confidence)

    def save(self, folder, config, data_hash):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        blob = {
            "format": FORMAT,
            "config": {**config, "c": self.c, "seed": self.seed},
            "features": _columns(),
            "columns": [self.shared_cols, self.fighter_cols],
            "data_hash": data_hash,
            "threshold": self.threshold,
            "position": self.position.tolist(),
            "control": None if self.control is None else self.control.tolist(),
        }
        for name in ("px_mean", "px_std", "cd_std", "cz_mean", "cz_std"):
            if hasattr(self, name):
                blob[name] = getattr(self, name).tolist()
        save(folder / "model.json", blob)

    @classmethod
    def load(cls, folder):
        blob = json.loads((Path(folder) / "model.json").read_text())
        if blob["format"] != FORMAT:
            raise ValueError("unknown model format")
        unknown = set(blob.get("features") or ["<missing>"]) - set(_columns())
        if unknown:
            raise ValueError(f"model uses features outside the allow-list: {sorted(unknown)}")
        # the matrix columns, not a caller-declared list, decide whether this model fits today's features
        if blob.get("features") != _columns() or blob.get("columns") != _column_counts():
            raise ValueError("model columns do not match the current feature set")
        model = cls(blob["config"]["c"], blob["config"]["seed"])
        model.shared_cols, model.fighter_cols = blob["columns"]
        model.threshold = blob["threshold"]
        model.training_fights = blob["config"].get("training_fights")
        model.position = np.array(blob["position"])
        model.control = None if blob["control"] is None else np.array(blob["control"])
        for name in ("px_mean", "px_std", "cd_std", "cz_mean", "cz_std"):
            if name in blob:
                setattr(model, name, np.array(blob[name]))
        return model


def _columns():
    from ufc_analyzer.vision import contact_features as cf

    return [*cf.SHARED, *cf.FIGHTER]


def _column_counts():
    from ufc_analyzer.vision import contact_features as cf

    return [len(cf.SHARED), len(cf.FIGHTER)]


def _index():
    from ufc_analyzer.vision.contact_features import FIGHTER, SHARED

    return SHARED.index("identity_known_frac"), SHARED.index("contact_frac"), FIGHTER.index("shorts_shown")


SHARED_IDENTITY, SHARED_CONTACT, SHOWN = _index()


def data_hash(matrix: Matrix, rows):
    h = hashlib.sha256()
    for part in (matrix.shared, matrix.a, matrix.b):
        h.update(np.ascontiguousarray(part).tobytes())
    h.update(json.dumps([[r["key"], r["origin"], r["position"], r["control"]] for r in rows]).encode())
    return h.hexdigest()


def read_labels(path, *, require_window=False, latest_only=True):
    """Active founder labels: undone rows removed, blind repeats left out, person source only.

    Consumers of the label's window times pass require_window so a row without both times is skipped.
    """
    live = [r for r in labels.live(path, require_window=require_window) if r["source"] == "person"]
    if not latest_only:  # footage-aware readers must filter before picking the latest answer
        return [r for r in live if not labels.is_blind(r)]
    active = labels.latest(live)  # an undone relabel falls back to the earlier label
    return [r for r in active.values() if not labels.is_blind(r)]
