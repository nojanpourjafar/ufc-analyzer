"""Mid-round forecasts of either fighter finishing. Horizons use active fight seconds.

ESPN event times approximate observation times. Playback must add publication latency.
The clock-only experiment is intentionally independent of the event archive.
"""

from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path

import numpy as np

from .inplay import ROOT, beta, metrics
from .inplay_data import db, match, timeline
from .inplay_history import history
from .inplay_training import save
from .model import _sigmoid

WEIGHTS = Path(__file__).with_name("risk_weights.json")
ACTIONS = ("submission attempt", "takedown", "takedown attempt", "knockdown", "reversal")
TARGETS = ("submission", "finish30", "finish60", "finish_round", "submission60")
CLOCK = (
    "intercept",
    "seconds_remaining",
    "round_seconds",
    "rounds_completed",
    "absolute_elo_gap",
    "submission_win_sum",
    "submission_loss_sum",
    "ko_win_sum",
    "ko_loss_sum",
)
STEP = 15
DECAY = 45
ROUND = 300


def ticks(items):
    """Yield (wall time, active seconds, cumulative and decayed event counts).

    Generate ticks strictly before each event boundary. A play exactly at a tick
    is observed before scoring. A stop or pause takes priority over a same-time tick.
    """
    counts = np.zeros(len(ACTIONS))
    recent = counts.copy()
    previous = None
    number = 0
    active = False
    elapsed = due = 0
    for now, kind, period in timeline(items):
        if not np.isfinite(now):
            raise ValueError("invalid play timestamp")
        if previous is None:
            previous = now
        gap = now - previous
        if active:
            boundary = min(ROUND * number, elapsed + gap)
            while due < boundary:
                when = previous + (due - elapsed)
                yield when, due, np.concatenate((counts, recent * np.exp((previous - when) / DECAY)))
                due += STEP
            elapsed = boundary
        # Bursts fade during stoppages and breaks even though fight time is frozen.
        recent *= np.exp(-gap / DECAY)
        previous = now
        if kind == "fight over":
            return
        if kind == "round start":
            if period != number + 1 or period > 5:
                return
            elapsed = due = number * ROUND
            number = period
            active = True
        elif kind in ("round pause", "round end") and period in (0, number):
            active = False
        elif kind == "round unpause" and number and period in (0, number):
            active = True
        elif active and period in (0, number) and kind in ACTIONS:
            index = ACTIONS.index(kind)
            counts[index] += 1
            recent[index] += 1


def design(a, b, total, seconds, events=None):
    """All inputs are either known before the bout or generated from an observed prefix."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (6,) or b.shape != (6,) or not np.isfinite([a, b]).all():
        raise ValueError("invalid fighter priors")
    t = np.asarray(seconds, dtype=float)
    if t.ndim != 1 or total not in (3, 5) or not ((t >= 0) & (t < total * ROUND)).all():
        raise ValueError("invalid fight clock")
    base = np.array([abs(a[0] - b[0]), *(a[2:] + b[2:])])
    x = np.column_stack(
        (np.ones_like(t), total * ROUND - t, t % ROUND, t // ROUND, np.tile(base, (len(t), 1)))
    )
    if events is not None:
        if np.shape(events) != (len(t), 2 * len(ACTIONS)):
            raise ValueError("invalid event vectors")
        x = np.column_stack((x, events))
    if not np.isfinite(x).all():
        raise ValueError("nonfinite feature")
    return x


def _sample(c):
    exclusions = Counter()
    identities = set()
    inputs = []
    labels = []
    ids = []
    for fight, total, method, a, b in history():
        day = fight.date.date().isoformat()
        if day >= "2027" or day < ("2025" if c is not None else "2001"):
            continue
        if not np.isfinite(fight.minutes) or not 0 < fight.minutes <= total * 5:
            exclusions["bad_duration"] += 1
            continue
        # The observed duration defines the at-risk set and labels only.
        stop = round(fight.minutes * 60)
        if c is None:
            key = f"{day}/{fight.fighter_a}/{fight.fighter_b}"
            seconds = np.arange(0, stop, STEP)
            stamps = [None] * len(seconds)
            events = None
        else:
            try:
                key, items = match(c, day, fight.fighter_a, fight.fighter_b)
            except ValueError:
                exclusions["unmatched_or_ambiguous"] += 1
                continue
            if not any(kind == "fight over" for _, kind, _ in timeline(items)):
                exclusions["missing_end"] += 1
                continue
            observed = [sample for sample in ticks(items) if sample[1] < stop]
            if not observed:
                exclusions["no_active_clock"] += 1
                continue
            stamps, active, events = zip(*observed)
            seconds = np.array(active)
        if key in identities:
            raise ValueError(f"duplicate fight {key}")
        identities.add(key)
        inputs.append(design(a, b, total, seconds, events))
        ids.extend((day, key, ts) for ts in stamps)
        finish = method in (0, 1)
        labels.append(
            np.column_stack(
                (
                    np.full(len(seconds), method == 0),
                    finish & (stop - seconds <= 30),
                    finish & (stop - seconds <= 60),
                    finish & (seconds // ROUND + 1 == fight.round),
                    (method == 0) & (stop - seconds <= 60),
                )
            )
        )
    if not ids:
        raise ValueError(f"No eligible observations. Check historical sources. Exclusions {dict(exclusions)}")
    return ids, np.concatenate(inputs), np.concatenate(labels), dict(exclusions)


def risk(pbp=False):
    """Train through 2025. Report observation-weighted forecast errors on 2026 only."""
    with closing(db()) if pbp else nullcontext() as c:
        ids, x, y, excluded = _sample(c)
    split = sum(day < "2026" for day, _, _ in ids)
    if not 0 < split < len(ids):
        raise ValueError("Need training fights before 2026 and held-out fights in 2026")
    if any(day < "2026" for day, _, _ in ids[split:]):
        raise ValueError("Nonchronological data")
    names = list(CLOCK)
    if pbp:
        names.extend(ACTIONS)
        names.extend("decayed " + k for k in ACTIONS)
    weights = {"cutoff": "2026", "features": names, "step_seconds": STEP, "l2": 5}
    if pbp:
        weights["decay_seconds"] = DECAY
    report = {
        "source": "espn_play_by_play" if pbp else "clock_and_priors",
        "horizons": "active seconds",
        "exclusions": excluded,
        "train_fights": len({key for _, key, _ in ids[:split]}),
        "train_rows": split,
        "holdout_fights": len({key for _, key, _ in ids[split:]}),
        "holdout_rows": len(ids) - split,
    }
    forecasts = []
    print(report)
    for i, name in enumerate(TARGETS):
        # Require distinct fights, not just many ticks from one positive case.
        positives = len({key for (_, key, _), label in zip(ids[:split], y[:split, i]) if label})
        if positives < 30 or report["train_fights"] - positives < 30:
            if i == 0:
                raise ValueError("Insufficient distinct pre-2026 submission or non-submission fights")
            report[name] = {"skipped": "insufficient distinct fights", "positive_fights": positives}
            continue
        weights[name] = beta(x[:split], y[:split, i], weights["l2"])
        p = _sigmoid(x[split:] @ weights[name])
        holdout = metrics(y[split:, i], p)
        base_rate = float(y[:split, i].mean())
        report[name] = {
            "positive_fights": positives,
            "holdout": holdout,
            "train_rate": base_rate,
            "constant_brier": float(np.mean((y[split:, i] - base_rate) ** 2)),
        }
        print(name, "Brier", holdout["brier"], "loss", holdout["loss"])
        if pbp and i == 0:
            forecasts = [
                {"day": day, "fight": key, "ts": ts, "p": float(prob)}
                for (day, key, ts), prob in zip(ids[split:], p)
            ]
    if pbp:
        save(ROOT / "pbp_weights.json", weights)
        save(ROOT / "risk.json", forecasts)
        save(ROOT / "pbp_report.json", report)
    else:
        save(WEIGHTS, weights)
        save(Path("clock_report.json"), report)
    return report
