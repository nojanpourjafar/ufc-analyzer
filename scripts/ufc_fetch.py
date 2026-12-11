"""Download UFC results, fight stats, fighter attributes and betting odds into data/.

Usage:  python scripts/ufc_fetch.py [--data-dir data]
"""

import argparse
import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer import data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    print("Downloading from ufcstats.com (via Greco1899/scrape_ufc_stats) and OpenML ...")
    try:
        results = data.download_csv(data.RESULTS_URL)
        events = data.download_csv(data.EVENTS_URL)
        stats = data.download_csv(data.STATS_URL)
        tott = data.download_csv(data.FIGHTERS_URL)
        odds_text = data.download(data.ODDS_URL).decode("utf-8")
    except (urllib.error.URLError, TimeoutError) as e:
        sys.exit(f"Download failed ({e}). Check your connection and retry; no data was written.")

    fights, unmatched = data.to_fights(results, events)
    tables = {
        "fights.csv": fights,
        "fight_stats.csv": data.to_fight_stats(stats),
        "fighters.csv": data.to_fighters(tott),
        "odds.csv": data.parse_odds_arff(odds_text),
    }
    out = Path(args.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / name, index=False)

    no_contests = int((results["OUTCOME"].str.strip() == data.NO_CONTEST).sum())
    odds = tables["odds.csv"]
    print(
        f"\n  fights       {len(fights):>6}  {fights['date'].min():%Y-%m-%d} .. {fights['date'].max():%Y-%m-%d}"
    )
    print(
        f"  fighters     {len(set(fights['fighter_a']) | set(fights['fighter_b'])):>6}  "
        f"({len(tables['fighters.csv'])} with a profile)"
    )
    print(f"  fight stats  {len(tables['fight_stats.csv']):>6}  fighter-fight rows")
    print(f"  odds         {len(odds):>6}  {odds['date'].min():%Y-%m-%d} .. {odds['date'].max():%Y-%m-%d}")
    print(f"  draws        {int((fights['result'] == 0.5).sum()):>6}")
    print(
        f"  dropped      {no_contests} no-contests, {unmatched} fights whose event has no date in the source"
    )
    print(f"\nWrote {', '.join(tables)} to {out}/")


if __name__ == "__main__":
    main()
