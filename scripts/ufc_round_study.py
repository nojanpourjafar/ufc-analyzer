"""Winner forecast with richer round data, against the shipped features. Prints; writes nothing.

python -m scripts.ufc_round_study            every variant on the tuning years
python -m scripts.ufc_round_study --final    the chosen variant on the confirmation years and 2026
"""

import argparse

from ufc_analyzer.inplay_compare import CONFIRM, TUNE, compare
from ufc_analyzer.inplay_history import dataset
from ufc_analyzer.inplay_rounds import GROUPS, attach, candidate

STRENGTHS = (1, 5, 20, 50, 100)
VARIANTS = {"base": {}}
VARIANTS |= {name: {"groups": (name,)} for name in GROUPS}
VARIANTS |= {"judge_learned": {"judge": True}, "per_round": {"kind": "per_round"}}
COMBOS = [
    ("share", "damage"),
    ("share", "judge"),
    ("damage", "judge"),
    ("share", "damage", "judge"),
    ("share", "damage", "judge", "accuracy"),
    ("share", "damage", "judge", "trend"),
    ("share", "damage", "judge", "ground_head"),
    ("share", "damage", "judge", "accuracy", "trend", "ground_head"),
    ("share", "damage", "judge", "accuracy", "trend", "ground_head", "splits"),
    ("share", "trend"),
    ("share", "judge", "trend"),
    ("damage", "judge", "trend"),
]
for combo in COMBOS:
    groups = tuple(g for g in combo if g != "judge")
    VARIANTS["+".join(combo)] = {"groups": groups, "judge": "judge" in combo}
# The one nonlinear try, on the shipped features and on the best small set.
BEST = {"groups": ("share", "damage", "trend"), "judge": True}
VARIANTS |= {"tanh base": {"kind": "tanh"}, "tanh share+damage+judge+trend": {**BEST, "kind": "tanh"}}
# Lowest tuning-year log loss of all variants.
CHOSEN = {"groups": ("share", "trend"), "judge": True, "l2": 50}


def row(name, out):
    r = out["all"]
    lo, hi = r["loss_ci"]
    rounds = " ".join(f"{out[k]['loss']:+.4f}" for k in out if k != "all")
    print(
        f"{name:<34} loss {r['loss']:+.4f} [{lo:+.4f},{hi:+.4f}] brier {r['brier']:+.4f} | by round {rounds}",
        flush=True,
    )


def report(out):
    for name, r in out.items():
        line = f"round {name:<4} n={r['n']:>5} days={r['days']}"
        for key in ("brier", "loss"):
            lo, hi = r.get(f"{key}_ci", (float("nan"),) * 2)
            line += (
                f" | {key} {r['model_' + key]:.4f} vs {r['market_' + key]:.4f}"
                f" diff {r[key]:+.4f} [{lo:+.4f},{hi:+.4f}]"
            )
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    frame = attach(dataset())
    print(f"rows {len(frame)}, without extra round data {int(frame.r.isna().sum())}")
    if args.final:
        for label, years in (("CONFIRM 2022-2025", CONFIRM), ("2026, retrospective", range(2026, 2027))):
            print(f"\n{label}: {CHOSEN} vs shipped features (model_ = chosen, second = shipped)")
            report(compare(frame, candidate(**CHOSEN), years))
        return
    print("TUNE 2010-2021, candidate minus shipped (negative is better)")
    for name, spec in VARIANTS.items():
        for l2 in STRENGTHS:
            row(f"{name} l2={l2}", compare(frame, candidate(l2=l2, **spec), TUNE))


if __name__ == "__main__":
    main()
