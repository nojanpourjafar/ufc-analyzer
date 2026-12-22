"""Time-ordered historical feature store with event-day barriers."""

import sys
from collections import defaultdict
from datetime import date as calendar_date
from hashlib import sha256

import numpy as np
import pandas as pd

from .data import NO_CONTEST, to_fight_stats, to_fights
from .elo import EloModel
from .inplay import ROOT, features
from .market import name_key

FILES = ["ufc_fight_results.csv", "ufc_event_details.csv", "ufc_fight_stats.csv"]


def hashes():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


def method(label):
    if label == "Submission":
        return 0
    if label.startswith(("KO/TKO", "TKO")):
        return 1
    if label.startswith("Decision"):
        return 2
    return -1


def history():
    yield from _walk()


def replay_history():
    yield from _walk(replay=True)


def priors(day: str, a: str, b: str):
    cutoff = calendar_date.fromisoformat(day)
    if cutoff.year >= 2027:
        raise ValueError("2027 and later are reserved")
    if not name_key(a) or not name_key(b) or name_key(a) == name_key(b):
        raise ValueError("Specify two distinct fighters")
    return next(_walk(cutoff, (a, b)))


def _walk(cutoff=None, pair=None, *, replay=False):
    raw, events = (pd.read_csv(ROOT / file) for file in FILES[:2])
    fights, missing = to_fights(raw, events)
    if replay:
        # Use the draw representation to parse NC rows, but keep them out of rating updates.
        nc, _ = to_fights(raw.loc[raw.OUTCOME.str.strip() == NO_CONTEST].assign(OUTCOME="D/D"), events)
        fights = pd.concat([fights, nc.assign(result=np.nan)], ignore_index=True)
    if missing:
        print(
            f"In-play history: skipped {missing} fight result{'s' if missing != 1 else ''} "
            f"without an event date in {FILES[1]}",
            file=sys.stderr,
        )
    schedule = {"3 Rnd (5-5-5)": 3, "5 Rnd (5-5-5-5-5)": 5}
    durations = {
        (e.strip(), b.strip()): schedule.get(str(t).strip())
        for e, b, t in zip(raw.EVENT, raw.BOUT, raw["TIME FORMAT"])
    }
    counts = defaultdict(lambda: np.zeros(6))
    ratings = EloModel()

    def prior(name):
        row = counts[name]
        return np.r_[ratings.rating(name), (row[1] + 2) / (row[0] + 4), (row[2:] + 1) / (row[0] + 6)]

    for date, day in fights.groupby("date", sort=True):
        if date.year >= 2027 or (cutoff and date.date() >= cutoff):
            break
        changes = []
        for fight in day.itertuples():
            a, b, y = fight.fighter_a, fight.fighter_b, fight.result
            m = method(fight.method)
            total = durations.get((fight.event, fight.bout))
            if not pd.isna(y):
                changes.append((a, b, y, m))
            eligible = m >= 0 and y in (0, 1) and 1 <= fight.round <= (total or 0)
            if not cutoff and total and (replay or eligible):
                yield fight, total, m, prior(a), prior(b)
        for a, b, y, m in changes:
            ratings.update(a, b, y)
            for fighter, won in ((a, y), (b, 1 - y)):
                counts[fighter] += np.array(
                    [1, won, won * (m == 0), (1 - won) * (m == 0), won * (m == 1), (1 - won) * (m == 1)]
                )

    if pair:

        def resolve(name):
            matches = [name] if name in counts else [n for n in counts if name_key(n) == name_key(name)]
            if len(matches) > 1:
                raise ValueError("Ambiguous fighter history")
            return prior(matches[0] if matches else name)

        yield tuple(map(resolve, pair))


def round_index():
    table = pd.read_csv(ROOT / FILES[2])
    keys = ["EVENT", "BOUT", "FIGHTER"]
    for k in keys:
        table[k] = table[k].str.strip()
    out = {}
    for n, rows in table.groupby(table.ROUND.str.extract(r"Round\s+(\d+)", expand=False)):
        rows = rows.dropna(subset=keys).drop_duplicates(keys, keep=False)
        for event, bout, name, *v in to_fight_stats(rows).itertuples(index=False, name=None):
            if np.isfinite(v).all():
                out[event, bout, name, int(n)] = np.asarray(v)
    return out


def dataset():
    index = round_index()
    samples = []
    for f, total, m, a, b in history():
        rounds = []
        for n in range(1, f.round):
            try:
                row = index[f.event, f.bout, f.fighter_a, n] - index[f.event, f.bout, f.fighter_b, n]
            except KeyError:
                break
            rounds.append(row)
            x, c = features(a, b, rounds, total)
            samples.append(
                {
                    "date": str(f.date.date()),
                    "event": f.event,
                    "a": f.fighter_a,
                    "b": f.fighter_b,
                    "n": n,
                    "total": total,
                    "x": x,
                    "c": c,
                    "y": f.result,
                    "m": m,
                    "finish": f.round,
                }
            )
    df = pd.DataFrame(samples)
    if df.duplicated(["date", "a", "b", "n"]).any():
        raise ValueError("ambiguous bout identity")
    return df
