"""Draw the README charts into docs/, in a light and a dark version each.

Usage:  python scripts/ufc_charts.py   (needs: pip install -e ".[charts]")
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.backtest import live_k, run_backtest
from ufc_analyzer.data import load_tables
from ufc_analyzer.elo import EloModel
from ufc_analyzer.evaluate import accuracy, log_loss
from ufc_analyzer.features import FEATURES, build_features
from ufc_analyzer.model import coefficients, fit

THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e8e8e8",
        "model": "#257de0",
        "market": "#f47230",
        "elo": "#00b894",
        "neg": "#ec4647",
    },
    "dark": {
        "surface": "#0d1117",
        "text": "#e6edf3",
        "muted": "#9198a1",
        "grid": "#262c36",
        "model": "#338ced",
        "market": "#e76624",
        "elo": "#00a888",
        "neg": "#eb6263",
    },
}
LABELS = {
    "elo_logit": "Elo rating",
    "age_diff": "Age",
    "form_last3_diff": "Recent form (last 3)",
    "sig_absorbed_pm_diff": "Strikes absorbed / min",
    "td_per15_diff": "Takedowns / 15 min",
    "sig_landed_pm_diff": "Strikes landed / min",
    "sig_defence_diff": "Strike defence",
    "win_rate_diff": "UFC win rate",
    "ufc_fights_diff": "UFC experience",
    "reach_in_diff": "Reach",
    "td_defence_diff": "Takedown defence",
    "finished_rate_diff": "Times finished",
    "kd_per15_diff": "Knockdowns / 15 min",
    "finish_rate_diff": "Finish rate",
    "ctrl_share_diff": "Control time share",
    "td_accuracy_diff": "Takedown accuracy",
    "sig_accuracy_diff": "Strike accuracy",
    "sub_att_per15_diff": "Sub attempts / 15 min",
    "days_since_last_diff": "Days since last fight",
    "height_in_diff": "Height",
}


def style(t: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 11,
            "figure.facecolor": t["surface"],
            "axes.facecolor": t["surface"],
            "savefig.facecolor": t["surface"],
            "text.color": t["text"],
            "axes.labelcolor": t["muted"],
            "xtick.color": t["muted"],
            "ytick.color": t["text"],
            "axes.edgecolor": t["grid"],
            "axes.grid": True,
            "grid.color": t["grid"],
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.titlelocation": "left",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
        }
    )


def title(fig, text: str, sub: str, t: dict) -> None:
    fig.text(0.03, 0.95, text, fontsize=15, fontweight="bold", color=t["text"], va="top")
    fig.text(0.03, 0.885, sub, fontsize=11, color=t["muted"], va="top")


def scoreboard(m: pd.DataFrame, t: dict, out: Path) -> None:
    y = m["result"].to_numpy()
    rows = [
        ("Coin flip", np.full(len(m), 0.5), t["muted"]),
        ("Elo", m["p_elo"].to_numpy(), t["elo"]),
        ("Model", m["p_model"].to_numpy(), t["model"]),
        ("Betting market", m["p_market"].to_numpy(), t["market"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (name, fn, fmt) in zip(
        axes,
        [
            ("Accuracy  (higher is better)", accuracy, "{:.1%}"),
            ("Log loss  (lower is better)", log_loss, "{:.3f}"),
        ],
    ):
        vals = [fn(p, y) for _, p, _ in rows]
        ax.hlines(range(4), min(vals) - (max(vals) - min(vals)) * 0.15, vals, color=t["grid"], linewidth=2)
        for i, ((label, _, color), v) in enumerate(zip(rows, vals)):
            ax.plot(v, i, "o", markersize=11, color=color, markeredgecolor=t["surface"], markeredgewidth=2)
            ax.annotate(
                fmt.format(v),
                (v, i),
                xytext=(10, 0),
                textcoords="offset points",
                va="center",
                color=t["text"],
                fontsize=11,
            )
        ax.set_yticks(range(4), [r[0] for r in rows])
        ax.set_title(name, fontsize=12)
        span = max(vals) - min(vals)
        ax.set_xlim(min(vals) - span * 0.15, max(vals) + span * 0.35)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, 3.6)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, f=fmt: f.format(v)))
    title(
        fig,
        "The model beats Elo; the bookmakers beat both",
        f"{len(m):,} UFC fights with betting odds, {m['date'].min():%b %Y} to {m['date'].max():%b %Y}, "
        "every prediction made before the fight",
        t,
    )
    fig.subplots_adjust(left=0.13, right=0.98, top=0.68, bottom=0.1, wspace=0.45)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def calibration(s: pd.DataFrame, m: pd.DataFrame, t: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], color=t["muted"], linewidth=1, linestyle=(0, (4, 4)))
    ax.annotate(
        "perfect",
        (0.84, 0.84),
        xytext=(-6, 10),
        textcoords="offset points",
        color=t["muted"],
        rotation=40,
        fontsize=10,
        ha="right",
    )
    for label, df, col, color in (
        ("Model", s, "p_model", t["model"]),
        ("Market", m, "p_market", t["market"]),
    ):
        p, y = df[col].to_numpy(), df["result"].to_numpy()
        b = np.clip((p * 10).astype(int), 0, 9)
        g = (
            pd.DataFrame({"b": b, "p": p, "y": y})
            .groupby("b")
            .agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        )
        g = g[g["n"] >= 30]
        ax.plot(
            g["p"],
            g["y"],
            "-o",
            color=color,
            linewidth=2,
            markersize=8,
            markeredgecolor=t["surface"],
            markeredgewidth=2,
        )
        ax.annotate(
            label,
            (g["p"].iloc[-1], g["y"].iloc[-1]),
            xytext=(8, -4),
            textcoords="offset points",
            color=t["text"],
            fontsize=11,
            fontweight="bold",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted chance of winning")
    ax.set_ylabel("How often that fighter actually won")
    pct = matplotlib.ticker.PercentFormatter(1.0)
    ax.xaxis.set_major_formatter(pct)
    ax.yaxis.set_major_formatter(pct)
    ax.tick_params(axis="y", colors=t["muted"])
    title(
        fig, "When it says 70%, it means 70%", "Fights grouped by predicted chance (buckets of 30+ fights)", t
    )
    fig.subplots_adjust(left=0.15, right=0.95, top=0.8, bottom=0.12)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def bankroll(bets: pd.DataFrame, min_edge: float, t: dict, out: Path) -> None:
    b = bets.sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 4))
    cum = b["profit"].cumsum().to_numpy()
    ax.axhline(0, color=t["muted"], linewidth=1)
    ax.plot(b["date"], cum, color=t["model"], linewidth=2)
    ax.annotate(
        f"{cum[-1]:+.0f} units after {len(b):,} bets  ({cum[-1] / len(b):+.1%} per bet)",
        (b["date"].iloc[-1], cum[-1]),
        xytext=(-12, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=t["text"],
        fontsize=11,
        fontweight="bold",
    )
    ax.set_ylabel("Profit, 1-unit flat bets")
    ax.tick_params(axis="y", colors=t["muted"])
    ax.grid(axis="x", visible=False)
    title(
        fig,
        "Betting the model against the bookmakers loses money",
        f"Paper trading only: a bet whenever the model's chance beat the market's by {min_edge:.0%} or more",
        t,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.1)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def feature_weights(coefs: pd.Series, t: dict, out: Path) -> None:
    c = coefs.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [t["model"] if v > 0 else t["neg"] for v in c]
    ax.set_axisbelow(True)
    ax.barh([LABELS.get(k, k) for k in c.index], c.to_numpy(), height=0.55, color=colors)
    ax.axvline(0, color=t["muted"], linewidth=1)
    for i, v in enumerate(c):
        ax.annotate(
            f"{v:+.2f}",
            (v, i),
            xytext=(6 if v > 0 else -6, 0),
            textcoords="offset points",
            ha="left" if v > 0 else "right",
            va="center",
            color=t["text"],
            fontsize=10,
        )
    lim = abs(c).max() * 1.3
    ax.set_xlim(-lim, lim)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in win log-odds per standard deviation of advantage over the opponent")
    title(
        fig,
        "What the model looks at",
        "Blue helps the fighter who has more of it, red hurts. "
        "Weights are joint, so related stats share credit.",
        t,
    )
    fig.subplots_adjust(left=0.3, right=0.96, top=0.8, bottom=0.12)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def rating_snapshots(fights: pd.DataFrame, k: float, start: str, step_months: int = 3):
    """Every step_months: (date, every rating so far, fighters who fought in the previous two years)."""
    elo, snaps, i = EloModel(k=k), [], 0
    rows = list(fights.itertuples())
    last_fight: dict[str, pd.Timestamp] = {}
    end = fights["date"].max() + pd.Timedelta(days=1)  # the last snapshot includes every fight
    for when in [*pd.date_range(start, end, freq=f"{step_months}MS"), end]:
        while i < len(rows) and rows[i].date < when:
            f = rows[i]
            elo.update(f.fighter_a, f.fighter_b, f.result)
            last_fight[f.fighter_a] = last_fight[f.fighter_b] = f.date
            i += 1
        cutoff = when - pd.Timedelta(days=730)
        active = {n for n, d in last_fight.items() if d >= cutoff}
        snaps.append((when, dict(elo.ratings), active))
    return snaps


def rating_race(fights: pd.DataFrame, k: float, t: dict, out: Path, top: int = 10, sub: int = 3) -> None:
    """Bar chart race of the top Elo ratings; positions and bar lengths glide between snapshots."""
    snaps = rating_snapshots(fights, k, "2000-01-01")
    ranks = [
        {n: r for r, n in enumerate(sorted(active, key=lambda n: -ratings[n])[:top])}
        for _, ratings, active in snaps
    ]
    xmax = max(max(ratings.values()) for _, ratings, _ in snaps if ratings) + 60
    last = len(snaps) - 1
    # glide between snapshots, then finish exactly on the last one
    steps = [(j, s / sub) for j in range(last) for s in range(sub)] + [(last, 0.0)]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=100)
    frames = []
    for j, w in steps:
        nxt = min(j + 1, last)
        w = w * w * (3 - 2 * w)  # ease in and out
        ax.clear()
        ax.set_xlim(1500, xmax)
        ax.set_ylim(top - 0.4, -0.8)
        ax.axis("off")
        for n in set(ranks[j]) | set(ranks[nxt]):
            pos = (1 - w) * ranks[j].get(n, top + 0.5) + w * ranks[nxt].get(n, top + 0.5)
            if pos > top - 0.5:
                continue
            rating = (1 - w) * snaps[j][1].get(n, 1500) + w * snaps[nxt][1].get(n, 1500)
            ax.barh(pos, rating - 1500, left=1500, height=0.62, color=t["model"])
            ax.text(1508, pos, n, va="center", ha="left", color="#ffffff", fontsize=10.5, fontweight="bold")
            ax.text(rating + 8, pos, f"{rating:.0f}", va="center", ha="left", color=t["text"], fontsize=10)
        when = snaps[j][0] + (snaps[nxt][0] - snaps[j][0]) * w
        ax.text(
            0.99,
            0.04,
            f"{when:%Y}",
            transform=ax.transAxes,
            ha="right",
            fontsize=34,
            fontweight="bold",
            color=t["muted"],
            alpha=0.6,
        )
        ax.set_title(
            "Top 10 UFC Elo ratings, fighters active in the past 2 years",
            loc="left",
            fontsize=13,
            color=t["text"],
        )
        fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(64))
    plt.close(fig)
    durations = [70] * (len(frames) - 1) + [3000]  # hold the final standings
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="docs")
    ap.add_argument("--min-edge", type=float, default=0.05)
    args = ap.parse_args()

    try:
        tables = load_tables(args.data_dir)
    except FileNotFoundError as e:
        sys.exit(str(e))
    bt = run_backtest(tables, min_edge=args.min_edge)
    fights = tables["fights"]
    k = live_k(fights)
    X, _ = build_features(fights, tables["fight_stats"], tables["fighters"], k)
    decisive = (fights["result"] != 0.5).to_numpy()
    coefs = coefficients(fit(X[FEATURES].to_numpy(float)[decisive], fights["result"].to_numpy()[decisive]))

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    for name, t in THEMES.items():
        style(t)
        scoreboard(bt.matched, t, out / f"scoreboard-{name}.png")
        calibration(bt.scored, bt.matched, t, out / f"calibration-{name}.png")
        bankroll(bt.bets, args.min_edge, t, out / f"bankroll-{name}.png")
        feature_weights(coefs, t, out / f"features-{name}.png")
        rating_race(fights, k, t, out / f"rating-race-{name}.gif")
        print(f"drew {name} charts")
    for f in sorted(out.iterdir()):
        print(f"  {f}  {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
