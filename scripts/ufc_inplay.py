"""Ringside, a read-only UFC research workstation."""

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ufc_analyzer import inplay as model
from ufc_analyzer import inplay_data as data
from ufc_analyzer import inplay_markets as markets
from ufc_analyzer import inplay_risk as risk
from ufc_analyzer import inplay_rounds as detail
from ufc_analyzer.inplay_history import FILES, ROOT
from ufc_analyzer.inplay_training import experiment
from ufc_analyzer.model import _sigmoid


def predict(item):
    a, b = item["prior_a"], item["prior_b"]
    total = item["total"]
    if "seconds" in item:
        w = json.loads(risk.WEIGHTS.read_text())
        x = risk.design(a, b, total, [item["seconds"]])[0]
        return {
            "source": "clock_and_priors",
            **{name: float(_sigmoid(x @ w[name])) for name in risk.TARGETS if name in w},
        }
    x, c = model.features(np.array(a), np.array(b), item["rounds"], total)
    # "pre" and "round_stats" (rounds x fighters x inplay_rounds.STATS) select the combined model.
    r = detail.layout(np.array(item["round_stats"], float)) if "round_stats" in item else None
    if r is not None and (
        len(r) != len(item["rounds"])
        or not np.array_equal(
            np.array(item["round_stats"])[:, 0, :7] - np.array(item["round_stats"])[:, 1, :7], item["rounds"]
        )
    ):
        raise ValueError("round_stats do not match rounds")
    p, used = detail.winner(model.load_weights(), x, c, r, total, item.get("pre"))
    return {**p, "model": used}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name, help_text in [
        ("fetch", "download raw UFCStats CSV files"),
        ("train", "fit round and timing models"),
        ("train-all", "fit round, timing, clock and archived ESPN models in sequence"),
        ("clock", "fit active-clock risks"),
        ("pbp", "fit ESPN event risks"),
        ("candidates", "write a conservative shortlist for manual contract review"),
        ("winners", "verify paired winner contracts into data/winners.csv"),
        ("benchmark", "compare optional model families on validation data"),
    ]:
        sub.add_parser(name, help=help_text)
    score = sub.add_parser("score", help="score a local input JSON file")
    score.add_argument("input", type=Path)
    methods = sub.add_parser("methods", help="cache archived method-of-victory price bars")
    methods.add_argument("--since", type=date.fromisoformat, metavar="YYYY-MM-DD")
    methods.add_argument("--limit", type=int, metavar="N", help="maximum fights with matched method markets")
    for key in ("espn", "catalog"):
        source = sub.add_parser(key, help="cache public records")
        if key == "espn":
            source.add_argument("year", type=int)
        source.add_argument("--refresh", action="store_true")
    live = sub.add_parser("snapshot", help="capture unsigned market and optional ESPN snapshots")
    live.add_argument("ticker")
    live.add_argument("--ids", help="event,fight,athlete")
    live.add_argument("--count", type=int, default=1)
    live.add_argument("--interval", type=float, default=float(os.getenv("UFC_POLL_SECONDS", "10")))
    replay = sub.add_parser("replay", help="minute-bar paper scenarios on reviewed mappings")
    replay.add_argument(
        "--depth", action="store_true", help="use archived order-book snapshots instead of minute bars"
    )
    replay.add_argument(
        "--books", type=Path, metavar="FILE", help="recorded X.books.sqlite to read with --depth"
    )
    replay.add_argument("--download", action="store_true")
    replay.add_argument("--prints", action="store_true", help="also download public trades")
    replay.add_argument("--strict", action="store_true", help="require recorded publication timestamps")
    replay.add_argument(
        "--order", type=float, default=0, help="seconds of total delay reserved for execution"
    )
    args = p.parse_args()
    if args.action == "score":
        try:
            item = json.loads(args.input.read_text())
            if not isinstance(item, dict):
                raise TypeError("expected a JSON object")
            if not {"prior_a", "prior_b", "total"} <= item.keys() or not {"rounds", "seconds"} & item.keys():
                raise ValueError("expected prior_a, prior_b, total, and either rounds or seconds")
        except (OSError, TypeError, ValueError) as error:
            raise SystemExit(f"cannot read {args.input}: {error}") from None
        print(json.dumps(predict(item), indent=2))
    elif args.action == "train-all":
        gone = [f for f in FILES if not (ROOT / f).exists()]
        if gone:
            raise SystemExit(f"{ROOT / gone[0]} is missing: run python scripts/ufc_inplay.py fetch first")
        for name, fit in [
            ("Round and method", experiment),
            ("Clock", risk.risk),
            ("ESPN", lambda: risk.risk(True)),
        ]:
            start = time.monotonic()
            print(f"Training {name}", flush=True)
            fit()
            print(f"{name} completed in {time.monotonic() - start:.2f}s", flush=True)
    elif args.action == "benchmark":
        from ufc_analyzer.inplay_bench import benchmark

        benchmark()
    elif args.action == "espn":
        fetch = data.get
        calls = [0]

        def get(*a, **k):  # progress on stderr: a season takes minutes with no other output
            calls[0] += 1
            if calls[0] % 50 == 0:
                print(f"espn {args.year}: {calls[0]} requests so far...", file=sys.stderr, flush=True)
            return fetch(*a, **k)

        data.get = get
        data.espn(args.year, args.refresh)
    elif args.action == "catalog":
        data.catalog(args.refresh)
    elif args.action == "snapshot":
        if args.interval < 2 or not 1 <= args.count <= 10000:
            p.error("use at least 2 seconds and 1 to 10000 samples")
        for i in range(args.count):
            if i:
                time.sleep(args.interval)
            data.snapshot(args.ticker, args.ids)
    elif args.action == "methods":
        if args.limit is not None and args.limit < 0:
            p.error("--limit must be nonnegative")
        return markets.methods(args.since, args.limit)
    elif args.action == "replay":
        try:
            results = markets.replay(
                args.download or args.prints, args.prints, args.order, args.strict, args.depth, args.books
            )
        except ValueError as error:
            p.error(str(error))
        print(results["warning"])
        for k, group in results.items():
            if k not in ("warning", "no_trade"):
                for delay, r in group.items():
                    print(
                        k,
                        delay,
                        "s",
                        r["eligible"],
                        "eligible",
                        r["count"],
                        "entries",
                        round(r["net"], 2),
                        "net",
                    )
    else:
        {
            "train": experiment,
            "fetch": data.fetch,
            "pbp": lambda: risk.risk(True),
            "clock": risk.risk,
            "candidates": markets.candidates,
            "winners": markets.winners,
        }[args.action]()


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors

    with cli_errors(TypeError, IndexError):
        sys.exit(main())
