# UFC Fight Analyzer

[![tests](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/tests.yml)

Predicts UFC fights from public data, then checks every prediction against what actually happened and against the bookmakers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rating-race-dark.gif">
  <img alt="Bar chart race of the ten highest Elo ratings among active UFC fighters, from 2000 to 2026" src="docs/figures/rating-race-light.gif">
</picture>

Every UFC fight since 1993 goes through Elo ratings and a model built on fight stats. The model reads each fighter's age, reach, striking and grappling rates, experience and recent form, all taken from earlier fights only. Over 7,620 fights from 2010 to 2026 it picks the winner **60.6%** of the time, against 56.1% for Elo alone. Then it goes up against the betting market, and loses: bookmakers get 65.5% on the same fights. The point of the project is to measure that gap honestly, not to hide it.

## Why

Most fight "prediction" projects quietly cheat. They train on the future, keep the source's winner-first ordering, or report accuracy with nothing to compare it to. This one is built around a stricter rule: **a prediction may only use what was known the night before the fight.**

- **Walk-forward:** each year is predicted by a model trained only on earlier years. Even the Elo K factor is chosen from the past.
- **No ordering leak:** ufcstats.com lists the winner first in 64% of fights, so the two fighters are put in alphabetical order before anything else happens.
- **Same-card rule:** every fight on a card is predicted before any result from that card updates a rating.
- **A real benchmark:** the market's no-vig odds, not just a coin flip.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/scoreboard-dark.png">
  <img alt="Dot plots of accuracy and log loss: coin flip 51.1% and 0.693, Elo 55.8% and 0.686, model 59.6% and 0.670, betting market 65.5% and 0.613" src="docs/figures/scoreboard-light.png">
</picture>

| Fights | Predictor | Accuracy | Brier | Log loss |
|---|---|---:|---:|---:|
| 7,620 fights, 2010 to 2026 | Coin flip | 50.3% | 0.2500 | 0.6931 |
| | Elo | 56.1% | 0.2448 | 0.6828 |
| | **Model** | **60.6%** | **0.2337** | **0.6602** |
| 3,905 fights with odds, 2010 to 2020 | Coin flip | 51.1% | 0.2500 | 0.6931 |
| | Elo | 55.8% | 0.2461 | 0.6855 |
| | Model | 59.6% | 0.2383 | 0.6704 |
| | **Betting market** | **65.5%** | **0.2124** | **0.6126** |

Brier score and log loss measure the probabilities, not just the pick; lower is better. A coin flip scores 0.25 and 0.693.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/calibration-dark.png">
  <img alt="Calibration curves: model and market both track the diagonal from about 20% to 80%" src="docs/figures/calibration-light.png" width="49%">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/features-dark.png">
  <img alt="Model weights: Elo rating and youth help most; absorbing strikes hurts; takedowns, strikes landed and strike defence help" src="docs/figures/features-light.png" width="49%">
</picture>

The model is well calibrated: fighters it gives 60 to 70% win 64% of the time. Its biggest signals are the Elo rating and **age**, where the younger fighter has a strong edge. After those come strikes absorbed per minute, takedown rate and striking output. Recent form and UFC experience come out slightly negative once Elo is known; they overlap with it, so the weights share credit.

### Can it beat the bookmakers?

No. Betting 1 unit every time the model disagreed with the market by 5 or more points would have lost 172 units over 3,023 bets (-5.7% per bet). The bigger the disagreement, the more often the market was right. Public stats are already priced in.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/bankroll-dark.png">
  <img alt="Cumulative paper-betting profit falling from 0 to about -170 units between 2010 and 2020" src="docs/figures/bankroll-light.png">
</picture>

## Quick start

Needs Python 3.10 or newer.

```bash
git clone https://github.com/nojanpourjafar/ufc-analyzer.git && cd ufc-analyzer
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q                  # 18 offline tests

python scripts/ufc_fetch.py          # download every UFC result, fight stats, fighter profiles and odds into data/
python scripts/ufc_backtest.py       # the full walk-forward backtest (a few seconds)
```

To redraw the charts in `docs/figures/`: `pip install -e ".[charts]"`, then `python scripts/ufc_charts.py`.

## Predict a fight

```
$ python scripts/ufc_predict.py "Islam Makhachev" "Arman Tsarukyan"

  Islam Makhachev   64.2%  ███████████████████
  Arman Tsarukyan   35.8%  ███████████

  Elo alone: 72.3% / 27.7%  (ratings 1966 vs 1800)

  UFC fights                       19       13
  Win rate                        90%      80%
  Age                            35.1     30.2
  Reach (in)                       70       72
  Sig. strikes landed/min        2.27     3.78
  Sig. strikes absorbed/min      1.42     1.77
  Takedowns/15 min               3.22     3.25
  Days since last fight           117       82
```

Names are matched loosely, so `"Conor Mcgregr"` gets a "Did you mean: Conor McGregor?".

## How it works

| Step | File | What it does |
|---|---|---|
| Data | `ufc_analyzer/data.py` | Downloads and cleans results, per-round fight stats, fighter profiles and betting odds |
| Elo | `ufc_analyzer/elo.py` | Ratings that start at 1500 and move after every fight, with draws as half a win |
| Features | `ufc_analyzer/features.py` | Walks through history and describes each matchup as fighter A minus fighter B: Elo, age, reach, height, strike and takedown rates, defence, control time, finish rates, form, layoff |
| Model | `ufc_analyzer/model.py` | Ridge-regularised logistic regression in plain numpy. With no intercept, swapping the fighters gives exactly 1 - p |
| Backtest | `ufc_analyzer/backtest.py` | Refits every year on earlier fights only; picks the Elo K the same way |
| Market | `ufc_analyzer/market.py` | Matches odds to fights, removes the bookmaker margin, replays flat paper bets |
| Scoring | `ufc_analyzer/evaluate.py` | Accuracy, Brier score, log loss, calibration |

The tests (`tests/`) run offline and check the rules that keep the backtest honest. Changing future results must not move any earlier feature or prediction. The model must be exactly symmetric. Odds must match whichever corner a fighter was in.

## Data

- **Results, fight stats, fighter profiles:** [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats), a daily-updated scrape of [ufcstats.com](http://ufcstats.com). About 8,900 fights from 1993 on.
- **Betting odds:** [OpenML dataset 43464](https://www.openml.org/d/43464) (CC BY 4.0), about 4,200 fights from March 2010 to March 2020. 3,905 of them matched to the results by both names and the date.

Downloaded data goes into `data/` and is not committed.

## Known limits

- Fighters are matched by name. Two fighters who share a name share a history, and the few duplicate names in the profiles are left without height, reach or age.
- The odds stop in March 2020, so the market comparison covers 2010 to 2020 only.
- Debuts are guesses: a fighter's first UFC fight has no UFC history, and fights outside the UFC are not in the data.
- The source updates daily, so numbers drift slightly between runs.
