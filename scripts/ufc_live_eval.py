"""Score the logged live picks prospectively: model vs Elo vs the betting line.

Usage:  python scripts/ufc_live_eval.py [--data-dir data] [--log predictions/picks.csv] [--out reports/live_eval.json]
Reads the committed pick log, its settlements and the local results; nothing under predictions/ is written.
Only decisive graded picks count (draws and no-contests are left out). The line at prediction time
(p_market_1) and a later line (later_p_market_1) are scored separately; odds never feed the model.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.evaluate import score_live
from ufc_analyzer.live import BOUT_COLUMNS, grade, read_log

MIN_N = 100  # below this the intervals are too wide to separate skill from luck
BENCHMARKS = {
    "vs_elo": "p_elo_1",
    "vs_market_at_prediction": "p_market_1",
    "vs_later_market": "later_p_market_1",
}


def decisive_picks(log_path: Path, fights: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    log = read_log(log_path)
    settled = log_path.with_suffix(".settlements.csv")
    if settled.exists() and settled.stat().st_size:  # read-only: grade() uses these to keep old results
        prior = pd.read_csv(settled, dtype=dict.fromkeys(BOUT_COLUMNS, str))
        log = log.merge(prior, how="left", on=BOUT_COLUMNS, validate="one_to_one")
    graded = grade(log, fights, now)
    won = graded[graded["status"].isin(["won", "lost"])]  # draws have result 0.5 and are excluded
    return won.assign(
        p_model=won["p_1"], result=won["result_1"], date=won["start"].dt.tz_convert(None).dt.normalize()
    )


def evaluate(log_path: Path, fights: pd.DataFrame, now: pd.Timestamp | None = None) -> dict:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    picks = decisive_picks(log_path, fights, now)
    report = score_live(picks, BENCHMARKS)
    report["note"] = (
        f"Only {len(picks)} decisive graded picks: too few to conclude anything either way."
        if len(picks) < MIN_N
        else "Prospective picks; intervals are paired event bootstraps (model minus benchmark)."
    )
    return report


def _fmt(block: dict) -> str:
    return f"acc {block['accuracy']:.3f}  logloss {block['log_loss']:.3f}  brier {block['brier']:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--log", default="predictions/picks.csv")
    ap.add_argument("--out", default="reports/live_eval.json")
    args = ap.parse_args()
    fights = pd.read_csv(Path(args.data_dir) / "fights.csv", parse_dates=["date"])
    report = evaluate(Path(args.log), fights)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")

    print(f"Live picks: N={report['n']} decisive graded, {report['events']} events", end="")
    print(f", {report['start']} .. {report['end']}" if report["n"] else "")
    if report["n"]:
        print(f"  model              {_fmt(report['model'])}")
        for key, label in (("vs_elo", "Elo"), ("vs_market_at_prediction", "line at prediction"),
                           ("vs_later_market", "later line")):  # fmt: skip
            b = report[key]
            if not b["n"]:
                print(f"  {label:<18} no picks with this line")
                continue
            print(f"  {label:<18} {_fmt(b['benchmark'])}  (N={b['n']})")
            d = b.get("paired_vs_model")
            if d is None:
                print(f"      model-minus: no interval from {b['events']} event(s)")
                continue
            print(f"      model-minus: logloss {d['log_loss']['delta']:+.3f} {d['log_loss']['ci95'][0]:+.3f}..{d['log_loss']['ci95'][1]:+.3f}"
                  f"  acc {d['accuracy']['delta']:+.3f} {d['accuracy']['ci95'][0]:+.3f}..{d['accuracy']['ci95'][1]:+.3f}")  # fmt: skip
    print(report["note"])


if __name__ == "__main__":
    main()
