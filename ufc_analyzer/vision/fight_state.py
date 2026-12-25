"""Fight state: win, method and round chances from pre-fight history, round stats and the clock.

The numbers come from the existing round model (weights in inplay_weights.json). Video enters only
through an optional shift that is ignored unless the perception model is trained AND the caller turns
it on after it has improved unseen fights.

Optional stats in-round layer: timestamped play events (takedowns, knockdowns, ...) up to the current clock
rescale the round model's logit, so the win chance can move inside a round. The plays do not say which
fighter acted, so this is not video and not a who-is-ahead signal. Without plays, win moves only at breaks.
"""

from collections import deque
from types import SimpleNamespace

import numpy as np

from ufc_analyzer import inplay_rounds as detail
from ufc_analyzer.inplay import WEIGHTS, features, score
from ufc_analyzer.inplay import load_weights as read_weights
from ufc_analyzer.inplay_risk import ACTIONS, ROUND
from ufc_analyzer.inplay_training import timing

from .types import Danger, FightState, Frame, Perception


def load_weights(path=WEIGHTS):
    return read_weights(path) if path.exists() else None


KINDS = ACTIONS  # measurable events visible on video; the play feed does not say which fighter did them
WINDOW = 60


def play_events(items):
    """(active seconds, kind) per timestamped play, from its round and countdown clock."""
    seen, out = set(), []
    for r in items:
        kind = ((r.get("type") or {}).get("text") or "").lower().strip()
        n = int((r.get("period") or {}).get("number") or 0)
        left = (r.get("clock") or {}).get("value")
        if kind in KINDS and n >= 1 and left is not None and 0 <= left <= ROUND and r.get("id") not in seen:
            seen.add(r.get("id"))
            out.append(((n - 1) * ROUND + ROUND - float(left), kind))
    return sorted(out)


def in_round_inputs(events, t):
    """Unsigned inputs at active second t from events up to t only: round progress, last-60 s and fight counts."""
    last, cum = np.zeros(len(KINDS)), np.zeros(len(KINDS))
    for s, kind in events:
        if s <= t:
            cum[KINDS.index(kind)] += 1
            last[KINDS.index(kind)] += s > t - WINDOW
    return np.concatenate(([(t % ROUND) / ROUND], last, cum))


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.maximum(z, -700)))  # exp(710) overflows; the clip only touches p < 1e-304


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)  # a certain win would otherwise be log(0)
    return float(np.log(p / (1 - p)))


def in_round_logit(z, u, w):
    """z is the round model's logit for fighter 0 (odd under a swap); u is unsigned, so the output stays odd."""
    v = (u - np.asarray(w["mu"])) / np.asarray(w["sd"])
    return z * (1 + w["beta"][0] + np.dot(w["beta"][1:], v))


def inputs(a, b, rounds, total):
    """Round-model features; with no completed round the round terms are zero (a prior-only reading)."""
    if rounds:
        return features(a, b, rounds, total)
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.concatenate((a - b, np.zeros(16)))
    return x, np.concatenate(([1], a + b, [0, total], np.zeros(7)))


def forecast(w, a, b, rounds, total, pre=None, stats=()):
    """Win chance of fighter 0, method chances, round-finish chances and the winner model used.

    stats holds one (2, len(inplay_rounds.STATS)) row pair per completed round and pre the pre-fight
    logit for fighter 0; the combined model needs both, else the shipped one scores.
    """
    x, c = inputs(a, b, rounds, total)
    if rounds:
        r = detail.layout(np.stack(stats)) if len(stats) == len(rounds) else None
        p, used = detail.winner(w, x, c, r, total, pre)
    else:
        p, used = score(w, x, c), {"winner": "shipped", "why": "no completed round"}
    row = SimpleNamespace(x=x, c=c, n=len(rounds), total=total)
    finish = timing(w["timing"], row, p) if w.get("timing") else None
    return p, finish, used


class StateModel:
    def __init__(self, weights=None, perception_shift=None, use_perception=False, inround=None):
        self.weights = weights if weights is not None else load_weights()
        self.shift = perception_shift  # perception -> logit shift on fighter 0
        self.use_perception = use_perception
        self.inround = inround  # fitted in-round weights; off unless given AND plays() was called
        self.events = None  # None: no play feed, so the win chance only moves at round breaks
        self.history = deque()
        self.priors = None
        self.rounds = []
        self.total = None
        self.evidence = []  # (kind, round, win0 before, win0 after): every reason maps to one entry
        self.method = self.round_finish = None
        self._wins = []

    def start(self, a, b, total, pre=None):
        self.priors, self.total, self.rounds, self.evidence = (a, b), total, [], []
        self.pre, self.stats = pre, []
        self._wins = []
        self._refit()
        self.evidence.append(("prior", 0, 0.5, self._wins[-1]))

    def complete_round(self, row, stats=None):
        """row: seven A-minus-B round stats (the order in inplay.ROUND_FIELDS).

        stats: the same round per fighter, (2, len(inplay_rounds.STATS)), for the combined model.
        """
        self.rounds.append(row)
        if stats is not None:
            self.stats.append(stats)
        self._refit()
        self.evidence.append(("round", len(self.rounds), self._wins[-2], self._wins[-1]))

    def plays(self, items):
        """Give the stage the play feed (raw plays). An empty feed still counts as live."""
        self.events = play_events(items)

    def _refit(self):
        p, self.round_finish, self.model = forecast(
            self.weights, *self.priors, self.rounds, self.total, self.pre, self.stats
        )
        self.method = {k: v for k, v in p.items() if k not in ("a", "b")}
        self._wins.append(p["a"])

    def update(self, frame: Frame, perception: Perception, danger: Danger) -> FightState:
        if self.weights is None or self.priors is None:
            return FightState(frame.t, (0.5, 0.5), None, False, ("No pre-fight history loaded",))
        win0, reasons = self._wins[-1], []
        reasons.append(f"pre-fight history: fighter 0 at {self.evidence[0][3]:.0%}")
        if self.rounds:
            why = f" ({self.model['why']})" if self.model["why"] else ""
            reasons.append(f"winner model: {self.model['winner']}{why}")
        for kind, n, before, after in self.evidence[1:][-3:]:
            reasons.append(
                f"round {n} {'won' if after > before else 'lost'} on the round model: {100 * (after - before):+.0f} pp"
            )
        if frame.clock is not None and frame.round is not None and self.events is not None and self.inround:
            t = (frame.round - 1) * ROUND + frame.clock
            u, z = in_round_inputs(self.events, t), _logit(win0)
            win0 = _sigmoid(in_round_logit(z, u, self.inround))
            for i, kind in enumerate(KINDS):
                if u[1 + i]:
                    v = u.copy()
                    v[1 + i] = 0
                    pp = 100 * (win0 - _sigmoid(in_round_logit(z, v, self.inround)))
                    n = int(u[1 + i])
                    reasons.append(f"{n} {kind}{'s' if n > 1 else ''} in last {WINDOW} s: {pp:+.0f} pp")
        used = self.use_perception and self.shift is not None and perception.position_trained
        if used:
            z = _logit(win0) + self.shift(perception)
            moved = _sigmoid(z) - win0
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
            if active - 75 <= self.history[0][0] <= active - 60:  # a sparser anchor is not a 60 s change
                momentum = win0 - self.history[0][1]
        return FightState(frame.t, (win0, 1 - win0), momentum, complete, tuple(reasons))
