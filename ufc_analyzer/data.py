"""Download UFC fight results and turn them into one clean row per fight.

Source: github.com/Greco1899/scrape_ufc_stats, a public scrape of ufcstats.com that is updated daily.
"""

from __future__ import annotations

import io
import urllib.request

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main/"
RESULTS_URL = BASE_URL + "ufc_fight_results.csv"
EVENTS_URL = BASE_URL + "ufc_event_details.csv"

OUTCOME_SCORE = {"W/L": 1.0, "L/W": 0.0, "D/D": 0.5}  # score for the fighter named first in BOUT
NO_CONTEST = "NC/NC"
COLUMNS = ["date", "event", "fighter_a", "fighter_b", "result", "method", "weight_class"]


def download_csv(url: str, timeout: float = 60) -> pd.DataFrame:
    req = urllib.request.Request(url, headers={"User-Agent": "ufc-analyzer"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return pd.read_csv(io.BytesIO(resp.read()))


def to_fights(results: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Join fight results to event dates and return (fights, fights dropped for having no event date).

    `result` is 1 if fighter_a won, 0 if fighter_b won and 0.5 for a draw. No-contests are dropped.
    Fighters are put in alphabetical order: the source lists the winner first most of the time,
    so keeping its order would leak the result into the model.
    """
    res = results[["EVENT", "BOUT", "OUTCOME", "WEIGHTCLASS", "METHOD"]].apply(lambda col: col.str.strip())
    unknown = set(res["OUTCOME"]) - set(OUTCOME_SCORE) - {NO_CONTEST}
    if unknown:
        raise ValueError(f"unexpected OUTCOME values: {sorted(unknown)}")
    pairs = res["BOUT"].str.split(" vs. ", regex=False)
    if (pairs.str.len() != 2).any():
        raise ValueError(f"cannot split BOUT: {res.loc[pairs.str.len() != 2, 'BOUT'].tolist()[:5]}")

    ev = pd.DataFrame(
        {
            "EVENT": events["EVENT"].str.strip(),
            "date": pd.to_datetime(events["DATE"].str.strip(), format="%B %d, %Y"),
        }
    )
    df = res.assign(first=pairs.str[0], second=pairs.str[1]).merge(ev, on="EVENT", how="left")
    unmatched = int(df["date"].isna().sum())
    df = df[df["date"].notna() & (df["OUTCOME"] != NO_CONTEST)]

    score = df["OUTCOME"].map(OUTCOME_SCORE)
    swap = df["first"] > df["second"]
    fights = pd.DataFrame(
        {
            "date": df["date"],
            "event": df["EVENT"],
            "fighter_a": df["second"].where(swap, df["first"]),
            "fighter_b": df["first"].where(swap, df["second"]),
            "result": (1 - score).where(swap, score),
            "method": df["METHOD"],
            "weight_class": df["WEIGHTCLASS"],
        }
    )
    return fights.sort_values("date", kind="stable").reset_index(drop=True)[COLUMNS], unmatched
