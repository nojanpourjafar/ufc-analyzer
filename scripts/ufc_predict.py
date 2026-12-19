"""Predict a matchup with the model trained on every fight so far.

Usage:  python scripts/ufc_predict.py "Islam Makhachev" "Arman Tsarukyan"
"""

import argparse
import difflib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.backtest import live_k
from ufc_analyzer.data import load_tables
from ufc_analyzer.features import FEATURES, build_features
from ufc_analyzer.model import fit, predict


def resolve(name: str, known: set[str]) -> str:
    if name in known:
        return name
    lower = {k.lower(): k for k in known}
    if name.lower() in lower:
        return lower[name.lower()]
    close = difflib.get_close_matches(name, known, n=3, cutoff=0.6)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    sys.exit(f'No UFC fights found for "{name}".{hint}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fighter_1")
    ap.add_argument("fighter_2")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    try:
        tables = load_tables(args.data_dir)
    except FileNotFoundError as e:
        sys.exit(str(e))
    fights = tables["fights"]
    known = set(fights["fighter_a"]) | set(fights["fighter_b"])
    f1, f2 = resolve(args.fighter_1, known), resolve(args.fighter_2, known)
    if f1 == f2:
        sys.exit("Pick two different fighters.")

    k = live_k(fights)
    X, hist = build_features(fights, tables["fight_stats"], tables["fighters"], k)
    decisive = (fights["result"] != 0.5).to_numpy()
    model = fit(X[FEATURES].to_numpy(float)[decisive], fights["result"].to_numpy()[decisive])

    today = pd.Timestamp.today().normalize()
    row = hist.features(f1, f2, today)
    p1 = float(predict(model, np.array([[row[f] for f in FEATURES]], dtype=float))[0])
    p_elo = hist.elo.win_prob(f1, f2)

    s1, s2 = hist.side(f1, today), hist.side(f2, today)
    width = max(len(f1), len(f2))
    print(f"\n  {f1:<{width}}  {p1:6.1%}  {'█' * round(p1 * 30)}")
    print(f"  {f2:<{width}}  {1 - p1:6.1%}  {'█' * round((1 - p1) * 30)}")
    print(
        f"\n  Elo alone: {p_elo:.1%} / {1 - p_elo:.1%}  (ratings {hist.elo.rating(f1):.0f} vs {hist.elo.rating(f2):.0f})\n"
    )
    rows = [
        ("UFC fights", "ufc_fights", "{:.0f}"),
        ("Win rate", "win_rate", "{:.0%}"),
        ("Age", "age", "{:.1f}"),
        ("Reach (in)", "reach_in", "{:.0f}"),
        ("Sig. strikes landed/min", "sig_landed_pm", "{:.2f}"),
        ("Sig. strikes absorbed/min", "sig_absorbed_pm", "{:.2f}"),
        ("Takedowns/15 min", "td_per15", "{:.2f}"),
        ("Days since last fight", "days_since_last", "{:.0f}"),
    ]
    for label, key, fmt in rows:
        a, b = (fmt.format(v) if pd.notna(v) else "-" for v in (s1[key], s2[key]))
        print(f"  {label:<26} {a:>8} {b:>8}")
    print(
        f"\n  Trained on {int(decisive.sum())} fights through {fights['date'].max():%Y-%m-%d}. "
        "Backtested accuracy is about 61%; bookmakers do better."
    )


if __name__ == "__main__":
    main()
