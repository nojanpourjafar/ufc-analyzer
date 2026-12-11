"""Download UFC fight results and write one row per fight to data/fights.csv.

Usage:  python scripts/ufc_fetch.py [--out data/fights.csv]
"""

import argparse
import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.data import EVENTS_URL, RESULTS_URL, download_csv, to_fights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fights.csv")
    args = ap.parse_args()

    try:
        results = download_csv(RESULTS_URL)
        events = download_csv(EVENTS_URL)
    except (urllib.error.URLError, TimeoutError) as e:
        sys.exit(f"Download failed ({e}). Check your connection and retry; no data was written.")

    fights, unmatched = to_fights(results, events)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fights.to_csv(out, index=False)

    no_contests = int((results["OUTCOME"].str.strip() == "NC/NC").sum())
    print(f"Downloaded {len(results)} fight rows from {len(events)} events")
    print(f"Wrote {len(fights)} fights to {out}")
    print(f"  dates     {fights['date'].min():%Y-%m-%d} .. {fights['date'].max():%Y-%m-%d}")
    print(f"  fighters  {len(set(fights['fighter_a']) | set(fights['fighter_b']))}")
    print(f"  draws     {int((fights['result'] == 0.5).sum())}")
    print(f"  dropped   {no_contests} no-contests, {unmatched} fights whose event has no date in the source")


if __name__ == "__main__":
    main()
