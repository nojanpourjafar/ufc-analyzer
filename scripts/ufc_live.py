"""Predict the next card, grade past picks and rebuild the website in docs/.

Usage:  python scripts/ufc_live.py [--no-fetch]
Run by .github/workflows/live.yml on a schedule; each run that adds a pick or a result is committed,
so the repository history proves every pick came before its fight.
"""

import argparse
import sys
import urllib.error
from http.client import HTTPException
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
    grade_log,
    make_picks,
    open_bouts,
    train_live,
)


def main(*, build_site=None) -> None:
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
    except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError) as e:
        print(f"Could not read the next card from ESPN ({e}); grading and rebuilding only.")
        card = None
    now = pd.Timestamp.now(tz="UTC")
    picks = pd.DataFrame(columns=LOG_COLUMNS)
    if card is not None and len(card):
        # Both the archive and the public card require a nonblank event title.
        named = card["event"].map(lambda title: isinstance(title, str) and bool(title.strip()))
        if not named.all():
            print(f"ESPN skipped {int((~named).sum())} bouts without an event title.")
            card = card.loc[named]
        upcoming = card.loc[open_bouts(card, now)]
        days = upcoming["start"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        too_old = days <= lm.trained_through.normalize()
        for bout in upcoming.loc[too_old].itertuples():
            print(
                f"Skipping {bout.fighter_1} vs. {bout.fighter_2}: "
                "bout date is on or before the training cutoff."
            )
        eligible = upcoming.loc[~too_old].reset_index(drop=True)
        picks = make_picks(eligible, lm, now).join(eligible.filter(["id_1", "id_2"]))
    path = Path(args.log)
    if path.exists() and not picks.empty:
        log, added = append_picks(path, picks, tables["fights"])
    else:
        log, added = append_picks(path, picks)
    graded = grade_log(path, log, tables["fights"], now)

    bt = run_backtest(tables)
    build_site = build_site or site.build
    written = build_site(Path(args.site), tables, bt, lm, graded, now, roster=card)

    if card is not None and len(card):
        print(f"Card: {card['event'].iloc[0]}, {len(card)} fights; {added} new picks logged")
    statuses = graded.loc[graded["status"] != "duplicate", "status"]
    print(f"Log: {len(statuses)} picks {statuses.value_counts().to_dict()}")
    print(f"Site: {len(written)} files in {args.site}/")


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors, staged_files

    def publish(out, tables, bt, *args, **kwargs):
        if bt.scored["date"].dt.year.nunique() < 2:
            raise ValueError("The yearly chart needs at least two scored years")
        out.mkdir(parents=True, exist_ok=True)
        with staged_files(out) as staging:
            return site.build(staging, tables, bt, *args, **kwargs)

    with cli_errors():
        main(build_site=publish)
