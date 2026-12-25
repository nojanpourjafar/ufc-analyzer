"""Does the pre-fight model improve the in-fight winner model? Prints tables and writes nothing."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ufc_analyzer.inplay_compare import CONFIRM, TUNE, compare
from ufc_analyzer.inplay_prefight import VARIANTS, candidate, load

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


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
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
