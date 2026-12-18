"""Fight state: win, method and round chances from pre-fight history, round stats and the clock.

The numbers come from the existing round model (weights in inplay_weights.json). Video enters only
through an optional shift that is ignored unless the perception model is trained AND the caller turns
it on after it has improved unseen fights.
"""

import json
from collections import deque
from types import SimpleNamespace

import numpy as np

from ufc_analyzer.inplay import WEIGHTS, features, score
from ufc_analyzer.inplay_risk import ROUND
from ufc_analyzer.inplay_training import timing

from .types import Danger, FightState, Frame, Perception


def load_weights(path=WEIGHTS):
    return json.loads(path.read_text()) if path.exists() else None


def inputs(a, b, rounds, total):
    """Round-model features; with no completed round the round terms are zero (a prior-only reading)."""
    if rounds:
        return features(a, b, rounds, total)
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.concatenate((a - b, np.zeros(16)))
    return x, np.concatenate(([1], a + b, [0, total], np.zeros(7)))


def forecast(w, a, b, rounds, total):
    """Win chance of fighter 0, method chances and round-finish chances after len(rounds) rounds."""
    x, c = inputs(a, b, rounds, total)
    p = score(w, x, c)
    row = SimpleNamespace(x=x, c=c, n=len(rounds), total=total)
    finish = timing(w["timing"], row, p) if w.get("timing") else None
    return p, finish


class StateModel:
    def __init__(self, weights=None, perception_shift=None, use_perception=False):
        self.weights = weights if weights is not None else load_weights()
        self.shift = perception_shift  # perception -> logit shift on fighter 0
        self.use_perception = use_perception
        self.history = deque()
        self.priors = None
        self.rounds = []
        self.total = None
        self.evidence = []  # (kind, round, win0 before, win0 after): every reason maps to one entry
        self.method = self.round_finish = None
        self._wins = []

    def start(self, a, b, total):
        self.priors, self.total, self.rounds, self.evidence = (a, b), total, [], []
        self._wins = []
        self._refit()
        self.evidence.append(("prior", 0, 0.5, self._wins[-1]))

    def complete_round(self, row):
        """row: seven A-minus-B round stats (the order in inplay.ROUND_FIELDS)."""
        self.rounds.append(row)
        self._refit()
        self.evidence.append(("round", len(self.rounds), self._wins[-2], self._wins[-1]))

    def _refit(self):
        p, self.round_finish = forecast(self.weights, *self.priors, self.rounds, self.total)
        self.method = {k: v for k, v in p.items() if k not in ("a", "b")}
        self._wins.append(p["a"])

    def update(self, frame: Frame, perception: Perception, danger: Danger) -> FightState:
        if self.weights is None or self.priors is None:
            return FightState(frame.t, (0.5, 0.5), None, False, ("No pre-fight history loaded",))
        win0, reasons = self._wins[-1], []
        reasons.append(f"pre-fight history: fighter 0 at {self.evidence[0][3]:.0%}")
        for kind, n, before, after in self.evidence[1:][-3:]:
            reasons.append(
                f"round {n} {'won' if after > before else 'lost'} on the round model: {100 * (after - before):+.0f} pp"
            )
        used = self.use_perception and self.shift is not None and perception.position_trained
        if used:
            z = np.log(win0 / (1 - win0)) + self.shift(perception)
            moved = 1 / (1 + np.exp(-z)) - win0
            win0 += moved
            reasons.append(f"video: {100 * moved:+.0f} pp")
        # trained = every input in use is real: stats up to the current round are in, and video only if used.
        complete = frame.round is not None and frame.round - 1 <= len(self.rounds)
        if not complete:
            reasons.append("round stats missing: win chance is from earlier rounds")
        momentum = None
        if frame.clock is not None and frame.round is not None:
            active = (frame.round - 1) * ROUND + frame.clock
            if self.history and active < self.history[-1][0]:
                self.history.clear()
            if self.history and active == self.history[-1][0]:
                self.history.pop()
            self.history.append((active, win0))
            while len(self.history) > 1 and self.history[1][0] <= active - 60:
                self.history.popleft()
            if self.history[0][0] <= active - 60:
                momentum = win0 - self.history[0][1]
        return FightState(frame.t, (win0, 1 - win0), momentum, complete, tuple(reasons))
