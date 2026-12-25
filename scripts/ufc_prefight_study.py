"""Score pre-fight model variants on 2010-2021 against the 22-input model. Prints tables and writes nothing."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from ufc_analyzer import prefight_study as study
from ufc_analyzer.data import load_tables
from ufc_analyzer.evaluate import _losses, paired_bootstrap
from ufc_analyzer.market import attach_odds

TUNE = range(2010, 2022)


def screen():
    """name -> Spec for the one-idea-at-a-time round."""
    spec = study.Spec
    out = {"current": spec()}
    out |= {f"ridge{l2}": spec(l2=l2) for l2 in (1, 20, 50, 100, 200)}
    out |= {name: spec(blocks=(name,)) for name in (*study.BLOCKS, *study.HALFLIVES)}
    out |= {f"elo+{name}": spec(elo=(name,)) for name in study.ELO_VARIANTS}
    out |= {f"elo={name}": spec(elo=(name,), drop_elo=True) for name in study.ELO_VARIANTS}
    out |= {f"trainhl{years}y": spec(train_halflife=years) for years in (4, 8)}
    return out


class Scorer:
    def __init__(self, tables):
        fights = tables["fights"]
        self.tables = tables
        year, result = fights["date"].dt.year, fights["result"]
        self.keep = (year.isin(TUNE) & (result != 0.5)).to_numpy()
        self.rows = fights[self.keep].assign(event=fights["date"][self.keep].dt.strftime("%F"))
        self.year = self.rows["date"].dt.year.to_numpy()
        self.y = self.rows["result"].to_numpy(float)
        self.base = None
        self.p = {"current": study.current_probs(tables, TUNE[0])[self.keep]}

    def run(self, name, spec):
        # build() is slow, so one Frame is shared and gains columns as specs ask for them.
        self.base = study.prepare(self.tables, spec, self.base)
        x = study.design(self.base, spec)
        p = study.walk_forward_probs(x, self.base.year, self.base.y, spec, TUNE[0])
        self.p[name] = p[self.keep]
        return self.report(name)

    def report(self, name, base="current", p=None, rows=None):
        rows = self.rows if rows is None else rows
        p = self.p[name] if p is None else p
        r = paired_bootstrap(rows.assign(p_model=p, base=self.p[base]), "base")
        loss = _losses(p, self.y).mean()
        d = r["log_loss"]
        wins = sum(
            _losses(p[self.year == t], self.y[self.year == t]).mean()
            < _losses(self.p[base][self.year == t], self.y[self.year == t]).mean()
            for t in TUNE
        )
        print(
            f"{name:<28} loss {loss:.5f}  d {d['delta']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}]"
            f"  acc {r['accuracy']['delta'] * 100:+.2f}pp  years better {wins}/{len(TUNE)}  vs {base}",
            flush=True,
        )
        return d["delta"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data", help="folder written by scripts/ufc_fetch.py")
    args = parser.parse_args()
    tables = load_tables(args.data)
    # Later years are dropped before anything is computed, so they cannot be scored here.
    tables["fights"] = tables["fights"][tables["fights"]["date"].dt.year <= TUNE[-1]].reset_index(drop=True)
    score = Scorer(tables)

    print(f"TUNE fights {len(score.y)}; negative d = lower log loss than the current model\n\n# screen")
    shipped = score.p["current"]
    specs = screen()
    delta = {name: score.run(name, spec) for name, spec in specs.items()}
    assert np.allclose(score.p["current"], shipped), "Spec() no longer reproduces the shipped model"

    print("\n# combined: every block and added rating that lowered the loss on its own")
    blocks = tuple(n for n in (*study.BLOCKS, *study.HALFLIVES) if delta[n] < 0)
    elos = [n for n in study.ELO_VARIANTS if delta[f"elo+{n}"] < 0]
    elos = tuple(sorted(elos, key=lambda n: delta[f"elo+{n}"])[:2])
    print(f"blocks {blocks}  ratings {elos}")
    grid = (5, 20, 50, 100, 200)
    combined = {f"all_l2_{l2}": study.Spec(blocks=blocks, elo=elos, l2=l2) for l2 in grid}
    for name, spec in combined.items():
        delta[name] = score.run(name, spec)
    specs |= combined
    best = min(combined, key=lambda n: delta[n])
    chosen = combined[best]

    print(f"\n# ablation of {best}: positive d means the part was helping")
    for part in (*chosen.blocks, *chosen.elo):
        spec = study.Spec(
            blocks=tuple(b for b in chosen.blocks if b != part),
            elo=tuple(e for e in chosen.elo if e != part),
            l2=chosen.l2,
        )
        score.run(f"minus_{part}", spec)
        specs[f"minus_{part}"] = spec
        score.report(f"minus_{part}", best)

    print("\n# second round: drop the parts that added nothing, try the method rating, refine the ridge")
    two = ("layoff", "oppadj")
    short = {
        f"lean_{'+'.join(elo)}_l2_{l2}": study.Spec(blocks=two, elo=elo, l2=l2)
        for elo in (("glicko_fast",), ("glicko_fast", "method"))
        for l2 in (20, 50, 100, 200)
    }
    short["lean_replace_elo_l2_50"] = study.Spec(
        blocks=two, elo=("glicko_fast", "method"), drop_elo=True, l2=50
    )
    short["ratings_only_l2_50"] = study.Spec(elo=("glicko_fast", "method"), l2=50)
    for name, spec in short.items():
        delta[name] = score.run(name, spec)
        score.report(name, best)
    specs |= short

    print("\n# one nonlinear try: odd tanh network on the combined columns, and logit average")
    for name, spec in {
        "net4": study.Spec(blocks=chosen.blocks, elo=chosen.elo, l2=chosen.l2, hidden=4),
    }.items():
        delta[name] = score.run(name, spec)
        specs[name] = spec
        score.report(name, best)

    print("\n# choosing by earlier TUNE years only (what picking among all of the above is worth)")
    names = [n for n in score.p]
    nested = score.p["current"].copy()
    for year in TUNE[2:]:
        past = score.year < year
        pick = min(names, key=lambda n: _losses(score.p[n][past], score.y[past]).mean())
        nested[score.year == year] = score.p[pick][score.year == year]
        print(f"  {year}: {pick}")
    score.report("nested choice", p=nested)

    print("\n# frozen choice, its parts removed one at a time (positive d: the part was helping)")
    best = "frozen"
    score.run(best, study.FROZEN)
    score.report(best, "ratings_only_l2_50")
    for part in (*study.FROZEN.blocks, *study.FROZEN.elo):
        spec = replace(
            study.FROZEN,
            blocks=tuple(b for b in study.FROZEN.blocks if b != part),
            elo=tuple(e for e in study.FROZEN.elo if e != part),
        )
        score.run(f"frozen_minus_{part}", spec)
        score.report(f"frozen_minus_{part}", best)

    print("\n# without height, reach, birth date and stance (today's snapshot)")
    fighters = tables["fighters"].assign(height_in=np.nan, reach_in=np.nan, dob=pd.NaT, stance=np.nan)
    blind = Scorer(tables | {"fighters": fighters})
    blind.run("frozen_no_profiles", study.FROZEN)  # against the current model, blinded too

    print(f"\n# by year: current, {best}")
    for year in TUNE:
        now = score.year == year
        a, b = (_losses(score.p[n][now], score.y[now]).mean() for n in ("current", best))
        print(f"  {year} n={now.sum():4d}  {a:.5f}  {b:.5f}  {b - a:+.5f}")

    print("\n# same TUNE fights that have odds (market shown for context only, never used to choose)")
    fights = score.rows.assign(row=np.arange(len(score.rows)))
    matched = attach_odds(fights, tables["odds"])
    at = matched["row"].to_numpy()
    y = score.y[at]
    print(
        f"n={len(at)}  market {_losses(matched['p_market'].to_numpy(), y).mean():.5f}  "
        + "  ".join(f"{n} {_losses(score.p[n][at], y).mean():.5f}" for n in ("current", best))
    )
    print(f"\nfrozen: {study.FROZEN}")


if __name__ == "__main__":
    main()
