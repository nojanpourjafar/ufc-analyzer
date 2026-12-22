"""Download UFC data and turn it into tidy tables.

Sources:
- github.com/Greco1899/scrape_ufc_stats: a public scrape of ufcstats.com, updated daily
  (results, event dates, per-round fight stats, fighter height/reach/date of birth).
- OpenML dataset 43464 (CC BY 4.0): betting odds for UFC fights from March 2010 to March 2020.
"""

from __future__ import annotations

import csv
import io
import os
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main/"
RESULTS_URL = BASE_URL + "ufc_fight_results.csv"
EVENTS_URL = BASE_URL + "ufc_event_details.csv"
STATS_URL = BASE_URL + "ufc_fight_stats.csv"
FIGHTERS_URL = BASE_URL + "ufc_fighter_tott.csv"
ODDS_URL = "https://openml.org/data/v1/download/22102289/UFC-Fights-(2010---2020)-with-Betting-Odds.arff"

OUTCOME_SCORE = {"W/L": 1.0, "L/W": 0.0, "D/D": 0.5}  # score for the fighter named first in BOUT
NO_CONTEST = "NC/NC"
COLUMNS = [
    "date",
    "event",
    "bout",
    "fighter_a",
    "fighter_b",
    "result",
    "method",
    "round",
    "minutes",
    "weight_class",
]


def download(url: str, timeout: float = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ufc-analyzer"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_csv(url: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(download(url)))


def fight_minutes(rnd: float, time: str, time_format: str) -> float:
    """Minutes fought: the full length of every finished round plus the clock in the last one.

    Round lengths come from the format, e.g. "3 Rnd (5-5-5)" or "1 Rnd + OT (12-3)"; unknown
    formats count earlier rounds as 5 minutes.
    """
    if pd.isna(rnd) or not isinstance(time, str) or ":" not in time:
        return float("nan")
    mins, secs = time.split(":")
    inside = re.search(r"\(([\d-]+)\)", time_format if isinstance(time_format, str) else "")
    lengths = [int(x) for x in inside.group(1).split("-")] if inside else []
    rnd = int(rnd)
    return float(sum((lengths + [5] * rnd)[: rnd - 1]) + int(mins) + int(secs) / 60)


def to_fights(results: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Join fight results to event dates and return (fights, fights dropped for having no event date).

    `result` is 1 if fighter_a won, 0 if fighter_b won and 0.5 for a draw. No-contests are dropped.
    Fighters are put in alphabetical order: the source lists the winner first most of the time,
    so keeping its order would leak the result into the model.
    """
    text = ["EVENT", "BOUT", "OUTCOME", "WEIGHTCLASS", "METHOD", "TIME", "TIME FORMAT"]
    res = results[text].apply(lambda col: col.str.strip()).assign(ROUND=results["ROUND"])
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
    ev = ev.drop_duplicates()  # a repeated event row would otherwise copy every fight of that event
    clash = ev["EVENT"][ev["EVENT"].duplicated()]
    if len(clash):
        raise ValueError(f"events listed with different dates: {sorted(clash.unique())[:5]}")
    df = res.assign(first=pairs.str[0], second=pairs.str[1]).merge(ev, on="EVENT", how="left")
    unmatched = int(df["date"].isna().sum())
    df = df[df["date"].notna() & (df["OUTCOME"] != NO_CONTEST)]

    score = df["OUTCOME"].map(OUTCOME_SCORE)
    swap = df["first"] > df["second"]
    fights = pd.DataFrame(
        {
            "date": df["date"],
            "event": df["EVENT"],
            "bout": df["BOUT"],
            "fighter_a": df["second"].where(swap, df["first"]),
            "fighter_b": df["first"].where(swap, df["second"]),
            "result": (1 - score).where(swap, score),
            "method": df["METHOD"],
            "round": df["ROUND"],
            "minutes": [fight_minutes(*r) for r in zip(df["ROUND"], df["TIME"], df["TIME FORMAT"])],
            "weight_class": df["WEIGHTCLASS"],
        }
    )
    return fights.sort_values("date", kind="stable").reset_index(drop=True)[COLUMNS], unmatched


def _landed_attempted(col: pd.Series) -> tuple[pd.Series, pd.Series]:
    parts = col.str.extract(r"(\d+)\s+of\s+(\d+)").astype(float)
    return parts[0], parts[1]


def to_fight_stats(stats: pd.DataFrame) -> pd.DataFrame:
    """Sum per-round stats into one row per fighter per fight, keyed by (event, bout, fighter)."""
    s = stats.dropna(subset=["FIGHTER"])
    s = s[["EVENT", "BOUT", "FIGHTER", "KD", "SIG.STR.", "TD", "SUB.ATT", "CTRL"]].apply(
        lambda col: col.astype(str).str.strip()
    )
    if "ROUND" in stats:
        # A same-card rematch can share the bout key, so neither set of rounds is attributable.
        repeated = s.assign(ROUND=stats["ROUND"]).duplicated(["EVENT", "BOUT", "FIGHTER", "ROUND"])
        s = s[~repeated.groupby([s["EVENT"], s["BOUT"]]).transform("any")]
    sig_l, sig_a = _landed_attempted(s["SIG.STR."])
    td_l, td_a = _landed_attempted(s["TD"])
    ctrl = s["CTRL"].str.extract(r"^(\d+):(\d+)$").astype(float)
    per_round = pd.DataFrame(
        {
            "event": s["EVENT"],
            "bout": s["BOUT"],
            "fighter": s["FIGHTER"],
            "kd": pd.to_numeric(s["KD"], errors="coerce"),
            "sig_landed": sig_l,
            "sig_attempted": sig_a,
            "td_landed": td_l,
            "td_attempted": td_a,
            "sub_att": pd.to_numeric(s["SUB.ATT"], errors="coerce"),
            "ctrl_sec": ctrl[0] * 60 + ctrl[1],
        }
    )
    rounds = per_round.groupby(["event", "bout", "fighter"])
    complete = rounds.count().eq(rounds.size(), axis=0)
    return rounds.sum().where(complete).reset_index()


def _inches(col: pd.Series) -> pd.Series:
    """'5\\' 11"' -> 71, '72"' -> 72, '--' -> NaN."""
    feet_in = col.str.extract(r"(\d+)'\s*(\d+)")
    plain = col.str.extract(r'^(\d+(?:\.\d+)?)"$')[0].astype(float)
    return (feet_in[0].astype(float) * 12 + feet_in[1].astype(float)).fillna(plain)


def to_fighters(tott: pd.DataFrame) -> pd.DataFrame:
    """One row per fighter name: height and reach in inches, stance, date of birth.

    shortcut: names shared by several fighters are dropped (their features stay unknown); key by
    ufcstats fighter URL if that ever matters.
    """
    t = tott[["FIGHTER", "HEIGHT", "REACH", "STANCE", "DOB"]].apply(lambda col: col.astype(str).str.strip())
    t = t[~t["FIGHTER"].duplicated(keep=False)]
    return pd.DataFrame(
        {
            "name": t["FIGHTER"],
            "height_in": _inches(t["HEIGHT"]),
            "reach_in": _inches(t["REACH"]),
            "stance": t["STANCE"].mask(t["STANCE"].isin(["nan", ""])),
            "dob": pd.to_datetime(t["DOB"], format="%b %d, %Y", errors="coerce"),
        }
    ).reset_index(drop=True)


def load_tables(data_dir: str = "data") -> dict[str, pd.DataFrame]:
    """Read what scripts/ufc_fetch.py wrote: fights, fight_stats, fighters, odds."""
    d = Path(data_dir)
    missing = [n for n in ("fights", "fight_stats", "fighters", "odds") if not (d / f"{n}.csv").exists()]
    if missing:
        raise FileNotFoundError(
            f"missing {', '.join(missing)} in {d}/; run python scripts/ufc_fetch.py first"
        )
    return {
        "fights": pd.read_csv(
            d / "fights.csv", parse_dates=["date"], dtype={"fighter_a_id": str, "fighter_b_id": str}
        ),
        "fight_stats": pd.read_csv(d / "fight_stats.csv"),
        "fighters": pd.read_csv(d / "fighters.csv", parse_dates=["dob"], dtype={"fighter_id": str}),
        "odds": pd.read_csv(d / "odds.csv", parse_dates=["date"]),
    }


def parse_odds_arff(text: str) -> pd.DataFrame:
    """Parse the OpenML odds file: one row per fight with American odds for each corner."""
    attrs, rows, in_data = [], [], False
    for line in text.splitlines():
        if not in_data:
            if line.upper().startswith("@ATTRIBUTE"):
                attrs.append(line.split()[1])
            in_data = line.upper().startswith("@DATA")
        elif line.strip() and not line.startswith("%"):
            rows.append(next(csv.reader([line], quotechar="'", escapechar="\\")))
    df = pd.DataFrame(rows, columns=attrs).replace("?", np.nan)
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["date"], format="%m/%d/%Y"),
            "red": df["R_fighter"],
            "blue": df["B_fighter"],
            "red_odds": pd.to_numeric(df["R_odds"], errors="coerce"),
            "blue_odds": pd.to_numeric(df["B_odds"], errors="coerce"),
            "winner": df["Winner"],
        }
    )
    return out.dropna(subset=["red_odds", "blue_odds"]).reset_index(drop=True)


def fetch_all(data_dir: str = "data") -> dict:
    """Download every source, write the four tables to data_dir and return a summary for printing.

    Raises urllib.error.URLError (or TimeoutError) when a download fails; nothing is written then.
    Raises ValueError before writing if any table is empty or loses more than 1% of its rows.
    """
    results = download_csv(RESULTS_URL)
    events = download_csv(EVENTS_URL)
    stats = download_csv(STATS_URL)
    tott = download_csv(FIGHTERS_URL)
    odds_text = download(ODDS_URL).decode("utf-8")

    fights, unmatched = to_fights(results, events)
    tables = {
        "fights.csv": fights,
        "fight_stats.csv": to_fight_stats(stats),
        "fighters.csv": to_fighters(tott),
        "odds.csv": parse_odds_arff(odds_text),
    }
    out = Path(data_dir)
    for name, df in tables.items():
        if df.empty:
            raise ValueError(f"upstream {name} is empty; nothing was written")
        old = out / name
        if old.exists():
            with old.open(encoding="utf-8", newline="") as previous:
                rows = csv.reader(previous)
                next(rows, None)
                before = sum(1 for _ in rows)
            if len(df) * 100 < before * 99:
                raise ValueError(f"upstream {name} shrank from {before} to {len(df)}; nothing was written")
    out.mkdir(parents=True, exist_ok=True)
    temps = {name: out / (name + ".tmp") for name in tables}
    try:
        for name, df in tables.items():
            df.to_csv(temps[name], index=False)
    except BaseException:
        for t in temps.values():
            t.unlink(missing_ok=True)
        raise
    for name in sorted(
        temps, key=lambda n: n == "fights.csv"
    ):  # fights last: a crash never leaves it ahead of its stats
        os.replace(temps[name], out / name)
    return {
        "tables": tables,
        "no_contests": int((results["OUTCOME"].str.strip() == NO_CONTEST).sum()),
        "unmatched": unmatched,
        "out": out,
    }
