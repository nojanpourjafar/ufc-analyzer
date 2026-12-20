"""Predict the next card, grade past picks and rebuild the website in docs/.

Usage:  python scripts/ufc_live.py [--no-fetch]
Run by .github/workflows/live.yml on a schedule; each run that adds a pick or a result is committed,
so the repository history proves every pick came before its fight.
"""

import argparse
import sys
import urllib.error
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer import site
from ufc_analyzer.backtest import run_backtest
from ufc_analyzer.data import fetch_all, load_tables
from ufc_analyzer.espn import fetch_card
from ufc_analyzer.live import (
    LOG_COLUMNS,
    append_picks,
    bout_day,
    grade_log,
    make_picks,
    open_bouts,
    train_live,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--log", default="predictions/picks.csv")
    ap.add_argument("--site", default="docs")
    ap.add_argument("--no-fetch", action="store_true", help="use the data already in --data-dir")
    args = ap.parse_args()

    if not args.no_fetch:
        try:
            fetch_all(args.data_dir)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
            sys.exit(f"Download failed ({e}); nothing was predicted or rebuilt.")
    tables = load_tables(args.data_dir)
    lm = train_live(tables)

    try:
        card = fetch_card()
    except (OSError, ValueError, TypeError) as e:
        print(f"Could not read the next card from ESPN ({e}); grading and rebuilding only.")
        card = None
    now = pd.Timestamp.now(tz="UTC")
    picks = pd.DataFrame(columns=LOG_COLUMNS)
    if card is not None and len(card):
        too_old = card["start"].map(bout_day) <= lm.trained_through.normalize()
        upcoming = open_bouts(card, now)
        for bout in card.loc[too_old & upcoming].itertuples():
            print(
                f"Skipping {bout.fighter_1} vs. {bout.fighter_2}: "
                "bout date is on or before the training cutoff."
            )
        picks = make_picks(card.loc[upcoming & ~too_old], lm, now)
    log, added = append_picks(Path(args.log), picks)
    graded = grade_log(Path(args.log), log, tables["fights"], now)

    bt = run_backtest(tables)
    written = site.build(Path(args.site), tables, bt, lm, graded, now, roster=card)

    if card is not None and len(card):
        print(f"Card: {card['event'].iloc[0]}, {len(card)} fights; {added} new picks logged")
    counts = graded["status"].value_counts().to_dict()
    print(f"Log: {len(graded)} picks {counts}")
    print(f"Site: {len(written)} files in {args.site}/")


if __name__ == "__main__":
    main()
