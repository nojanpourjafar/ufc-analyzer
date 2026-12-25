"""Does the pre-fight model improve the in-fight winner model? Prints tables and writes nothing.

python scripts/ufc_prior_study.py             the variants, then the best on later years
python scripts/ufc_prior_study.py --adopted   combined model, new pre-fight logit against old, 2010-2021
python scripts/ufc_prior_study.py --final     the same on 2022-2025 and 2026: run once
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ufc_analyzer import inplay_prefight as prefight
from ufc_analyzer import inplay_rounds as rounds
from ufc_analyzer import inplay_training as training
from ufc_analyzer import prefight_study
from ufc_analyzer.data import load_tables
from ufc_analyzer.inplay_compare import CONFIRM, TUNE, baseline, compare
from ufc_analyzer.inplay_history import dataset
from ufc_analyzer.inplay_prefight import VARIANTS, candidate, load
from ufc_analyzer.model import _sigmoid

RETROSPECTIVE = range(2026, 2027)


def table(title, result):
    print(f"\n{title}")
    print("rounds     n days   brier  (base)   d_brier [95% interval]      d_loss [95% interval]")
    for name, r in result.items():
        print(
            f"{name:>6} {r['n']:>5} {r['days']:>4}  {r['model_brier']:.4f} ({r['market_brier']:.4f})  "
            + "  ".join(
                "{:+.4f} [{:+.4f}, {:+.4f}]".format(r[key], *r[key + "_ci"]) for key in ("brier", "loss")
            )
        )


def combined(past, now):
    """The product's combined winner head, fitted on `past`; the earlier head where an input is missing."""
    head = training.combined_head(past)
    p = baseline(past, now)
    for i, r in enumerate(now.itertuples()):
        if r.r is not None and r.pre is not None and np.isfinite(r.r[:, :, rounds.USED]).all():
            x = rounds.combined_x(r.x, r.r, r.total, r.pre, head["judge"])
            p[i] = _sigmoid(np.dot(head["win"], x))
    return p


def with_old_logit(past, now):
    old = [f.assign(pre=f.pre_old) for f in (past, now)]
    return combined(*old)


def adopted(final):
    """New against old pre-fight logit inside the combined model, event-day intervals."""
    tables = load_tables()
    fights = tables["fights"]
    old = prefight._logit(prefight_study.current_probs(tables, prefight.FIRST_YEAR))
    frame = training.with_combined(dataset())
    before = prefight.attach(frame[["date", "a", "b"]].copy(), fights, old)
    frame["pre_old"] = before.pre.astype(object).where(before.pre_status == "forecast", None)
    spans = (
        [("CONFIRM 2022-2025", CONFIRM), ("2026, retrospective", range(2026, 2027))]
        if final
        else [("TUNE 2010-2021", TUNE)]
    )
    for label, years in spans:
        table(
            f"{label}: combined model, new logit (brier) against old logit (base)",
            compare(frame, combined, years, with_old_logit),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--adopted", action="store_true")
    group.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.adopted or args.final:
        adopted(args.final)
        return
    frame = load()
    fights = frame.drop_duplicates(["date", "a", "b"])
    print(f"rows {len(frame)}, fights {len(fights)}")
    print("rows by forecast status:", frame.pre_status.value_counts().to_dict())
    tune = {name: compare(frame, candidate(name), TUNE) for name in VARIANTS}
    print(f"\nTUNE {TUNE[0]}-{TUNE[-1]}, {len(VARIANTS)} variants, candidate minus current model")
    print("variant                    d_brier   d_loss  loss interval")
    for name, result in tune.items():
        r = result["all"]
        print("{:<24} {:+.5f} {:+.5f}  [{:+.5f}, {:+.5f}]".format(name, r["brier"], r["loss"], *r["loss_ci"]))
    best = min(tune, key=lambda name: tune[name]["all"]["loss"])
    table(f"TUNE by rounds completed: {best}", tune[best])
    table(f"CONFIRM {CONFIRM[0]}-{CONFIRM[-1]}: {best}", compare(frame, candidate(best), CONFIRM))
    table(f"2026, RETROSPECTIVE (already inspected): {best}", compare(frame, candidate(best), RETROSPECTIVE))


if __name__ == "__main__":
    main()
