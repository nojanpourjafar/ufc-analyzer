"""Price-anchored in-fight experiment. `choose` uses 2010-2020 only; `test` scores 2026 Kalshi rows.

Read-only on every input. Prints to stdout.
"""

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ufc_analyzer import inplay_anchor as anchor
from ufc_analyzer.inplay import ROOT
from ufc_analyzer.inplay_history import dataset
from ufc_analyzer.inplay_markets import fight_clock, read_books
from ufc_analyzer.inplay_replay import paired_error, run

# Fixed from the output of `choose`, before `test` was first run.
FINAL = ("price+rounds", 20)


def training(rows):
    frame = anchor.with_odds(rows[rows.date < "2021"], pd.read_csv(ROOT / "odds.csv"))
    fights = frame[["date", "a", "b"]].drop_duplicates()
    print(
        f"training: {len(fights)} fights, {len(frame)} fight-rounds, {frame.date.min()} to {frame.date.max()}"
    )
    return frame


def choose(rows):
    scores, price = anchor.choose(training(rows))
    print(f"walk-forward {anchor.YEARS[0]}-{anchor.YEARS[-1]}, {len(scores)} variants (log loss, Brier)")
    print(f"  raw bookmaker price, no rounds     {price['loss']:.4f} {price['brier']:.4f} n={price['rows']}")
    for (name, l2), s in sorted(scores.items(), key=lambda kv: kv[1]["loss"]):
        print(f"  {name:22} l2={l2:<3}        {s['loss']:.4f} {s['brier']:.4f} n={s['rows']}")


def kalshi(rows):
    """Contracts, clocks, quotes and the shipped forecasts, built the same way as inplay_markets.replay."""
    c = sqlite3.connect(f"file:{ROOT / 'archive.sqlite'}?mode=ro", uri=True)
    # The published tables compare against the earlier winner model's frozen forecasts.
    earlier = json.loads((ROOT / "rounds_v1.json").read_text())
    shipped = {(r["date"], r["a"], r["b"], r["n"]): r for r in earlier}
    mine = {(r.date, r.a, r.b, r.n): i for i, r in zip(rows.index, rows.itertuples())}
    books, signals, fights = {}, [], {}
    with (ROOT / "contracts.csv").open() as file:
        for r in csv.DictReader(file):
            ticker, key = r["ticker"], r["espn_id"]
            (plays,) = c.execute("select plays from fights where id=?", (key,)).fetchone()
            starts, end = fight_clock(json.loads(plays), key)
            (meta,) = c.execute("select metadata from markets where ticker=?", (ticker,)).fetchone()
            books[ticker] = read_books(c, ticker)
            result = json.loads(meta).get("result")
            if result not in ("yes", "no"):
                continue
            fights.setdefault(key, {})[r["target"]] = ticker, starts[1]
            for n in range(1, 5):
                k = r["date"], r["a"], r["b"], n
                if k not in shipped or n + 1 not in starts:
                    continue
                known = r.get("available_" + str(n))
                if known:
                    raise ValueError("receipt times are not handled here")
                if starts[n + 1] >= end:
                    continue
                signals.append(
                    {
                        "ticker": ticker,
                        "fight": key,
                        "day": r["date"],
                        "stop": end,
                        "ts": starts[n + 1],
                        "y": int(result == "yes"),
                        "n": n,
                        "side": r["target"],
                        "row": mine[k],
                        "p": shipped[k]["prob"][r["target"]],
                    }
                )
    c.close()
    return books, signals, fights


def price_table(books, fights):
    prices, spreads, totals = {}, [], []
    for key, sides in fights.items():
        if set(sides) != {"a", "b"}:
            continue
        start = sides["a"][1]
        quotes = {s: anchor.quote_before(books[t], start) for s, (t, _) in sides.items()}
        p = anchor.pair_prob(quotes["a"], quotes["b"])
        if p is None:
            continue
        prices[key] = p
        spreads += [q["ask"] - q["bid"] for q in quotes.values()]
        totals.append(sum((q["bid"] + q["ask"]) / 2 for q in quotes.values()))
    print(
        f"pre-fight price: {len(prices)} of {len(fights)} contract fights; median spread "
        f"{np.median(spreads):.3f}; median mid sum {np.median(totals):.3f}"
    )
    return prices


def line(label, y, p, q, days):
    r = paired_error(y, p, q, days)
    print(
        f"  {label:26} Brier {r['brier']:+.4f} [{r['brier_ci'][0]:+.4f}, {r['brier_ci'][1]:+.4f}]  "
        f"log {r['loss']:+.4f} [{r['loss_ci'][0]:+.4f}, {r['loss_ci'][1]:+.4f}]"
    )
    return r


def arrays(first, keys):
    return {k: np.array([first[i][k] for i in keys]) for k in ("y", "p", "mid", "day")}


def test(rows):
    books, signals, fights = kalshi(rows)

    published = run(signals, books, 15, order=2, ttl=59)
    a, m = published["model"]["brier"], published["market"]["brier"]
    print(
        f"reproduction, all rows: shipped {a:.4f}, midpoint {m:.4f}, {published['model']['n']} comparisons, "
        f"{published['eligible']} fights, net {published['net']:+.2f} on {published['count']} entries"
    )
    if (round(a, 4), round(m, 4)) != (0.2026, 0.1802):
        raise SystemExit("published figures not reproduced; stop")

    name, l2 = FINAL
    past = training(rows)
    w = anchor.fit(past, name, l2)
    print(f"final model {name} l2={l2}; coefficient on price logit {w[0]:.3f}")

    prices = price_table(books, fights)
    signals = [s for s in signals if s["fight"] in prices]
    now = rows.loc[[s["row"] for s in signals]].assign(p_market=[prices[s["fight"]] for s in signals])
    pa = anchor.predict(w, now, name)
    models = {
        "(a) shipped": [s["p"] for s in signals],
        "(b) pre-fight price": [
            prices[s["fight"]] if s["side"] == "a" else 1 - prices[s["fight"]] for s in signals
        ],
        "(c) price + rounds": [p if s["side"] == "a" else 1 - p for s, p in zip(signals, pa)],
    }
    variants = {k: [dict(s, p=float(p)) for s, p in zip(signals, v)] for k, v in models.items()}
    firsts = {k: anchor.sample(v, books) for k, v in variants.items()}
    keys = sorted(firsts["(a) shipped"])
    data = {k: arrays(f, keys) for k, f in firsts.items()}
    base = data["(a) shipped"]
    y, mid, days = base["y"], base["mid"], base["day"]
    runs = {k: run(v, books, 15, order=2, ttl=59) for k, v in variants.items()}
    for k, d in data.items():
        assert np.isclose(np.mean((d["p"] - y) ** 2), runs[k]["model"]["brier"])
    assert np.isclose(np.mean((mid - y) ** 2), runs["(a) shipped"]["market"]["brier"])
    data["(d) in-fight midpoint"] = {"p": mid}

    fights_n = len({f for f, _ in keys})
    print(f"\nsame rows: {len(keys)} comparisons, {fights_n} fights, {len(set(days))} event days")
    for k, d in data.items():
        p = np.clip(d["p"], 1e-12, 1 - 1e-12)
        print(
            f"  {k:26} Brier {np.mean((p - y) ** 2):.4f}  log {-np.mean(np.log(np.where(y, p, 1 - p))):.4f}"
        )
    print("paired differences, negative favours the first; 95% event-day intervals")
    c, a_, b = (data[k]["p"] for k in ("(c) price + rounds", "(a) shipped", "(b) pre-fight price"))
    gap = line("(c) - (d) midpoint", y, c, mid, days)
    line("(c) - (a) shipped", y, c, a_, days)
    line("(c) - (b) price alone", y, c, b, days)
    line("(a) - (d) midpoint", y, a_, mid, days)
    line("(b) - (d) midpoint", y, b, mid, days)

    print("\n(c) vs (d) by completed round (every fight with a quote at that break)")
    for n in range(1, 5):
        first = anchor.sample([s for s in variants["(c) price + rounds"] if s["n"] == n], books)
        if not first:
            continue
        d = arrays(first, sorted(first))
        print(
            f"  after round {n}: {len(first)} comparisons, (c) {np.mean((d['p'] - d['y']) ** 2):.4f}, "
            f"(d) {np.mean((d['mid'] - d['y']) ** 2):.4f}"
        )
        if len(set(d["day"])) > 1:
            line(f"  (c) - (d), n={n}", d["y"], d["p"], d["mid"], d["day"])

    print("\npaper result, existing rules (15 s delay, one YES per fight, fee + 1c, 5 point edge)")
    for k, r in runs.items():
        ci = r["net_ci"]
        print(
            f"  {k:26} {r['count']} entries, net ${r['net']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}], "
            f"ROI {r['roi']:+.2%} [{r['roi_ci'][0]:+.2%}, {r['roi_ci'][1]:+.2%}], refused {r['rejections']}"
        )

    for label, key in (("Brier", "brier"), ("log loss", "loss")):
        lo, hi = gap[key + "_ci"]
        se = (hi - lo) / 3.92
        need = fights_n * (2.8 * se / gap[key]) ** 2
        print(
            f"power ({label}): gap {gap[key]:+.4f}, SE {se:.4f}; about {need:,.0f} new fights for 80% power "
            f"at 5% two-sided if the true gap were this size"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("choose", "test"))
    stage = parser.parse_args().stage
    {"choose": choose, "test": test}[stage](dataset())
