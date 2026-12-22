"""Download UFC results, fight stats, fighter attributes and betting odds into data/.

Usage:  python scripts/ufc_fetch.py [--data-dir data]
"""

import argparse
import http.client
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.data import fetch_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    print("Downloading from ufcstats.com (via Greco1899/scrape_ufc_stats) and OpenML ...")
    try:
        got = fetch_all(args.data_dir)
    except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
        sys.exit(f"Download failed ({e}). Check your connection and retry; no data was written.")

    t = got["tables"]
    fights, odds = t["fights.csv"], t["odds.csv"]
    print(
        f"\n  fights       {len(fights):>6}  {fights['date'].min():%Y-%m-%d} .. {fights['date'].max():%Y-%m-%d}"
    )
    print(
        f"  fighters     {len(set(fights['fighter_a']) | set(fights['fighter_b'])):>6}  "
        f"({len(t['fighters.csv'])} with a profile)"
    )
    print(f"  fight stats  {len(t['fight_stats.csv']):>6}  fighter-fight rows")
    print(f"  odds         {len(odds):>6}  {odds['date'].min():%Y-%m-%d} .. {odds['date'].max():%Y-%m-%d}")
    print(f"  draws        {int((fights['result'] == 0.5).sum()):>6}")
    print(
        f"  dropped      {got['no_contests']} no-contests, {got['unmatched']} fights whose event has no date in the source"
    )
    print(f"\nWrote {', '.join(t)} to {got['out']}/")


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors

    with cli_errors():
        main()
