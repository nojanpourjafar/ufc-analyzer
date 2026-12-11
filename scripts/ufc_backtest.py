"""Walk-forward Elo backtest over data/fights.csv, scored against a coin-flip baseline.

Usage:  python scripts/ufc_backtest.py [--first-year 2010]
Fights before --first-year only warm up ratings. Each later year is predicted with a K chosen
from earlier fights only.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.backtest import walk_forward
from ufc_analyzer.elo import run_elo
from ufc_analyzer.evaluate import calibration_table, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fights", default="data/fights.csv")
    ap.add_argument("--first-year", type=int, default=2010)
    ap.add_argument("--out", default="data/predictions.csv")
    args = ap.parse_args()

    if not Path(args.fights).exists():
        sys.exit(f"{args.fights} not found; run python scripts/ufc_fetch.py first.")
    fights = pd.read_csv(args.fights, parse_dates=["date"])
    scored = walk_forward(fights, first_year=args.first_year)
    scored.to_csv(args.out, index=False)

    p, y = scored["p_a"].to_numpy(), scored["result"].to_numpy()
    print(
        f"Scored {len(scored)} decisive fights, {scored['date'].min():%Y-%m-%d} .. "
        f"{scored['date'].max():%Y-%m-%d} (warm-up from {fights['date'].min():%Y})\n"
    )
    print(f"  {'':<10} {'accuracy':>9} {'brier':>8} {'log_loss':>9}")
    for name, m in summarize(p, y).items():
        print(f"  {name:<10} {m['accuracy']:>9.4f} {m['brier']:>8.4f} {m['log_loss']:>9.4f}")

    print("\nK chosen for each year (from earlier fights only):")
    per_year = scored.groupby(scored["date"].dt.year)["k"].first().astype(int)
    print("  " + "  ".join(f"{yr}:{k}" for yr, k in per_year.items()))

    print("\nCalibration (predicted vs actual P(fighter_a wins)):")
    print(calibration_table(p, y).to_string())

    last_k = float(per_year.iloc[-1])
    _, model = run_elo(fights, k=last_k)
    cutoff = fights["date"].max() - pd.Timedelta(days=730)
    recent = fights[fights["date"] >= cutoff]
    active = set(recent["fighter_a"]) | set(recent["fighter_b"])
    print(f"\nTop 10 ratings, fighters active in the last 2 years (K={last_k:g}):")
    top = sorted(((r, f) for f, r in model.ratings.items() if f in active), reverse=True)[:10]
    for r, f in top:
        print(f"  {r:6.0f}  {f}")


if __name__ == "__main__":
    main()
