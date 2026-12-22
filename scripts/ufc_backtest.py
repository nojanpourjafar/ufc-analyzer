"""Walk-forward backtest: Elo, the fight model and the betting market, side by side.

Usage:  python scripts/ufc_backtest.py [--first-year 2010] [--min-edge 0.05]
Fights before --first-year only warm up ratings and train the first model. Every later prediction
uses only fights dated before it.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ufc_cli import cli_errors, staged_files
from ufc_analyzer.backtest import live_k, run_backtest
from ufc_analyzer.data import load_tables
from ufc_analyzer.evaluate import (
    BOOTSTRAP_SEED,
    RESAMPLES,
    accuracy,
    brier,
    calibration_table,
    log_loss,
    paired_bootstrap,
)
from ufc_analyzer.features import FEATURES, build_features
from ufc_analyzer.model import coefficients, fit
from ufc_analyzer.vision.danger import write_atomic


def score_table(df, columns: dict[str, str]) -> None:
    y = df["result"].to_numpy()
    print(f"  {'':<12} {'accuracy':>9} {'brier':>8} {'log_loss':>9}")
    for name, col in columns.items():
        p = np.full(len(df), 0.5) if col is None else df[col].to_numpy()
        print(f"  {name:<12} {accuracy(p, y):>9.1%} {brier(p, y):>8.4f} {log_loss(p, y):>9.4f}")


def report_intervals(scored, matched, path=Path("reports/ufc_backtest.json")) -> None:
    report = {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED, "method": "paired event percentile"}
    print(f"\nPaired event bootstrap (95% CIs, {RESAMPLES:,} resamples, seed {BOOTSTRAP_SEED})")
    for cohort, fights, benchmarks in (("all", scored, ("elo",)), ("matched", matched, ("elo", "market"))):
        summary = {"fights": len(fights), "events": fights["event"].nunique()}
        report[cohort] = summary
        if fights.empty:
            continue
        summary["start"] = str(fights["date"].min().date())
        summary["end"] = str(fights["date"].max().date())
        print(f"  {cohort} ({len(fights)} fights, {summary['events']} events)")
        for benchmark in benchmarks:
            key = f"model_minus_{benchmark}"
            summary[key] = paired_bootstrap(fights, f"p_{benchmark}")
            for metric, values in summary[key].items():
                lo, hi = values["ci95"]
                print(f"    {key} {metric}: {values['delta']:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"  Saved {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--first-year", type=int, default=2010)
    ap.add_argument("--min-edge", type=float, default=0.05)
    ap.add_argument("--no-csv", action="store_true", help="Leave predictions.csv untouched")
    args = ap.parse_args()

    try:
        tables = load_tables(args.data_dir)
    except FileNotFoundError as e:
        sys.exit(str(e))
    bt = run_backtest(tables, args.first_year, args.min_edge)
    s, m, bets = bt.scored, bt.matched, bt.bets
    if not args.no_csv:
        with staged_files(Path(args.data_dir)) as staging:
            s.to_csv(staging / "predictions.csv", index=False)

    print(f"1) All decisive fights {s['date'].min():%Y-%m-%d} .. {s['date'].max():%Y-%m-%d}  (n={len(s)})\n")
    score_table(s, {"coin flip": None, "elo": "p_elo", "model": "p_model"})

    if m.empty:
        print("\n2) No fights with matched odds")
    else:
        print(
            f"\n2) Against the betting market, fights with odds {m['date'].min():%Y-%m-%d} .. "
            f"{m['date'].max():%Y-%m-%d}  (n={len(m)})\n"
        )
        score_table(m, {"coin flip": None, "elo": "p_elo", "model": "p_model", "market": "p_market"})
    report_intervals(s, m, Path(args.data_dir).resolve().parent / "reports" / "ufc_backtest.json")

    roi = bets["profit"].sum() / len(bets) if len(bets) else float("nan")
    print(
        f"\n3) Paper betting: 1 unit whenever the model beats the no-vig market price by {args.min_edge:.0%}"
    )
    print(
        f"  bets {len(bets)}   won {(bets['profit'] > 0).mean():.1%}   "
        f"profit {bets['profit'].sum():+.1f} units   ROI {roi:+.1%}"
    )

    print("\n4) Model calibration, all scored fights (predicted vs actual P(fighter_a wins)):")
    print(calibration_table(s["p_model"].to_numpy(), s["result"].to_numpy()).to_string())

    fights = tables["fights"]
    k = live_k(fights)
    X, hist = build_features(fights, tables["fight_stats"], tables["fighters"], k)
    decisive = (fights["result"] != 0.5).to_numpy()
    model = fit(X[FEATURES].to_numpy(float)[decisive], fights["result"].to_numpy()[decisive])
    print(
        "\n5) Model trained on every fight so far; what it weighs most (log-odds per standard deviation, fighter_a minus fighter_b):"
    )
    for name, w in coefficients(model).head(8).items():
        print(f"  {w:+.3f}  {name}")

    recent = fights[fights["date"] >= fights["date"].max() - np.timedelta64(730, "D")]
    active = set(recent["fighter_a"]) | set(recent["fighter_b"])
    top = sorted(((r, f) for f, r in hist.elo.ratings.items() if f in active), reverse=True)[:10]
    print(f"\n6) Top 10 Elo ratings, fighters active in the last 2 years (K={k:g}):")
    for r, f in top:
        print(f"  {r:6.0f}  {f}")


if __name__ == "__main__":
    with cli_errors():
        main()
