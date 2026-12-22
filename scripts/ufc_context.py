"""Export pre-card fighter context and a full scheduled clock grid for historical playback.

Example: python scripts/ufc_context.py --date 2026-12-12 --a 'Diego Lopes' --b 'Charles Oliveira'
The player must stop the clock during breaks and stop rendering at the observed end.
"""

import argparse
import json
import sys
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ufc_cli import cli_errors, staged_files
from ufc_analyzer import inplay_risk as risk
from ufc_analyzer.inplay import beta
from ufc_analyzer.inplay_history import history
from ufc_analyzer.inplay_training import save
from ufc_analyzer.market import name_key
from ufc_analyzer.model import _sigmoid


def clock_weights(year):
    """Never score a match using weights fitted on that card or later cards."""
    stored = json.loads(risk.WEIGHTS.read_text())
    if tuple(stored["features"]) != risk.CLOCK or stored["step_seconds"] != risk.STEP:
        raise ValueError("Incompatible clock weights")
    if year >= int(stored["cutoff"]):
        return stored
    ids, x, y, _ = risk._sample(None)
    # Only earlier years enter the fit. Do not replace the saved 2026 weights.
    use = np.array([int(day[:4]) < year for day, _, _ in ids])
    keys = np.array([key for _, key, _ in ids])[use]
    x, y = x[use], y[use]
    weights = {"cutoff": str(year)}
    n = len(set(keys))
    for i, name in enumerate(risk.TARGETS):
        positives = len(set(keys[y[:, i]]))
        if min(positives, n - positives) < 30:
            raise ValueError("Too few earlier fights to train historical clock models")
        weights[name] = beta(x, y[:, i], 5)
    return weights


def trends(earlier, name):
    """Summarize only decisive, standard-format appearances supplied by history()."""
    bouts = [
        (f.date.date().isoformat(), f.result if f.fighter_a == name else 1 - f.result, m)
        for f, m in earlier
        if name in (f.fighter_a, f.fighter_b)
    ]
    recent = bouts[-5:]
    return {
        "eligible_fights": len(bouts),
        "last_five": "".join("W" if win else "L" for _, win, _ in recent),
        "last_fight": recent[-1][0] if recent else None,
        "submission_wins": sum(1 for _, win, m in bouts if win and m == 0),
        "submission_losses": sum(1 for _, win, m in bouts if not win and m == 0),
        "ko_wins": sum(1 for _, win, m in bouts if win and m == 1),
        "ko_losses": sum(1 for _, win, m in bouts if not win and m == 1),
    }


def context(day, a, b):
    """Keep requested A/B order. Do not serialize bout order, result or finishing time."""
    selected = date.fromisoformat(day)
    if selected.year >= 2027:
        raise ValueError("2027 and later are reserved")
    names = [name_key(a), name_key(b)]
    if not all(names) or names[0] == names[1]:
        raise ValueError("Specify two distinct fighter names")
    earlier = []
    matches = []
    for f, total, method, pa, pb in history():
        current = f.date.date()
        if current > selected:
            break
        if current < selected:
            if name_key(f.fighter_a) in names or name_key(f.fighter_b) in names:
                earlier.append((f, method))
            continue
        corners = [(f.fighter_a, pa), (f.fighter_b, pb)]
        if {name_key(s) for s, _ in corners} == set(names):
            if name_key(corners[0][0]) != names[0]:
                corners.reverse()
            matches.append((f.event, total, *corners))
    if len(matches) != 1:
        raise ValueError("Expected one eligible historical bout for this date and pair")
    event, total, (a, pa), (b, pb) = matches[0]
    weights = clock_weights(selected.year)
    seconds = np.arange(0, risk.ROUND * total, risk.STEP)
    design = risk.design(pa, pb, total, seconds)
    coefficients = np.array([weights[name] for name in risk.TARGETS], float)
    if coefficients.shape != (len(risk.TARGETS), design.shape[1]) or not np.isfinite(coefficients).all():
        raise ValueError("Invalid clock coefficients")
    risks = _sigmoid(design @ coefficients.T)
    win = float(_sigmoid((pa[0] - pb[0]) * np.log(10) / 400))
    return {
        "source": "historical_clock_and_priors",
        "date": selected.isoformat(),
        "cutoff": selected.isoformat(),
        "clock_training_before": weights["cutoff"] + "-01-01",
        "event": event,
        "a": a,
        "b": b,
        "total": total,
        "prior_a": pa.tolist(),
        "prior_b": pb.tolist(),
        "elo_win_a": win,
        "elo_win_b": 1 - win,
        "trends_a": trends(earlier, a),
        "trends_b": trends(earlier, b),
        "step_seconds": risk.STEP,
        "clock": [
            {"seconds": int(t), **dict(zip(risk.TARGETS, row.tolist()))} for t, row in zip(seconds, risks)
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out", type=Path, default=Path("data/context.json"), help="Use - for stdout")
    args = p.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            payload = context(args.date, args.a, args.b)
        if args.out == Path("-"):
            print(json.dumps(payload, allow_nan=False))
        else:
            if args.out.suffix.lower() != ".json":
                raise ValueError("Use a JSON output path")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with staged_files(args.out.parent) as staging:
                save(staging / args.out.name, payload)
            print(args.out)
    except FileNotFoundError as e:
        if Path(e.filename or "").name.startswith("ufc_"):
            raise SystemExit(f"{e.filename} is missing: python scripts/ufc_inplay.py fetch") from None
        raise


if __name__ == "__main__":
    with cli_errors():
        main()
