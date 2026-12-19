# UFC Fight Analyzer

[![tests](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/tests.yml)
[![live](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/live.yml/badge.svg)](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/live.yml)

Predicts UFC fights from public data, then checks every prediction against what actually happened and against the bookmakers. It runs **live**: every card is predicted before the first fight and committed here, so the record can't be edited afterwards.

**[Live site](https://nojanpourjafar.github.io/ufc-analyzer/)** &middot; [Record](https://nojanpourjafar.github.io/ufc-analyzer/record.html) &middot;
[Rankings](https://nojanpourjafar.github.io/ufc-analyzer/rankings.html) &middot; [Matchup](https://nojanpourjafar.github.io/ufc-analyzer/matchup.html) &middot;
[Time machine](https://nojanpourjafar.github.io/ufc-analyzer/timemachine.html) &middot; [Case study](https://nojanpourjafar.github.io/ufc-analyzer/about.html) &middot;
[JSON feed](https://nojanpourjafar.github.io/ufc-analyzer/api/next.json)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rating-race-dark.gif">
  <img alt="Bar chart race of the ten highest Elo ratings among active UFC fighters, from 2000 to 2026" src="docs/figures/rating-race-light.gif">
</picture>

Every UFC fight since 1993 goes through Elo ratings and a model built on fight stats. The model reads each fighter's age, reach, striking and grappling rates, experience and recent form, all taken from earlier fights only. Over 7,620 fights from 2010 to 2026 it picks the winner **60.6%** of the time, against 56.1% for Elo alone. Then it goes up against the betting market, and loses: bookmakers get 65.5% on the same fights. The point of the project is to measure that gap honestly, not to hide it.

## Live fight model

[![Ringside replaying Gaethje vs Pimblett: the win, method and submission odds change as each round finishes](docs/figures/ringside.gif)](https://nojanpourjafar.github.io/ufc-analyzer/ringside.html)

Ringside updates each fighter's chance to win, how the fight might end and the submission risk while it is going on. This is a replay of Gaethje vs Pimblett; the model only sees what had happened up to the cursor. **[Replay it yourself](https://nojanpourjafar.github.io/ufc-analyzer/ringside.html)** or [train and run it locally](INPLAY.md).

- **Trained on** 11,164 completed rounds from 5,903 fights. After round one it picked the winner in 65.4% of 373 fights from 2026.
- **Against live prices it loses.** Kalshi's market was more accurate on the matched fights, and the paper trades lost $5.23 on $77.23.
- **Video is still in progress.** It can follow two fighters and collect submission labels, but it does not recognise strikes or submissions yet, so video does not affect these odds.

### Reading the fight from video

![Ringside tracking Joshua Van and Tatsuro Taira in round 4, with skeletons on both fighters, win chances and movement speed](docs/figures/fight-vision.gif)

The tracker following Van vs Taira in round 4. The skeletons, tracking confidence and movement come from the video; the win chances come from the round model, using only rounds 1 to 3. This is one of its better moments: it handles standing exchanges, but still loses fighters in the clinch and on the ground.

Clinches and ground exchanges are now tracked as one shared contact region, and a model trained on hand labels reads the position and who is in control. Labeling, retraining and the accuracy page are described in [INPLAY.md](INPLAY.md#fight-vision). No video gate has passed yet.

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

## The live site

A [GitHub Actions job](.github/workflows/live.yml) runs every 3 hours. It downloads the latest results, reads the next card and its DraftKings lines from ESPN, predicts every fight with exactly the backtested model, and rebuilds **[the site](https://nojanpourjafar.github.io/ufc-analyzer/)**:

- **The next card**, with the model's pick for every fight, Elo's and the market's, and the reasons ("higher Elo; younger").
- **The record**, graded the day after each card, next to Elo and the market, plus the backtest year by year.
- **Rankings** by division, from Elo.
- **A matchup tool**: pick any two fighters and the model runs in your browser.
- **A time machine**: all 658 events since 2010 as the backtest saw them before the first fight.
- **A case study** of what worked and where the market still wins.

Each pick is an append-only row in [`predictions/picks.csv`](predictions/picks.csv). A fight's first pick is never changed, and fights within 5 minutes of starting are skipped, so the commit history proves every pick came first.

## Quick start

Needs Python 3.10 or newer.

```bash
git clone https://github.com/nojanpourjafar/ufc-analyzer.git && cd ufc-analyzer
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q                  # 23 offline tests

python scripts/ufc_fetch.py          # download every UFC result, fight stats, fighter profiles and odds into data/
python scripts/ufc_backtest.py       # the full walk-forward backtest (a few seconds)
```

To predict the next card and rebuild the site locally: `python scripts/ufc_live.py` (then open `docs/index.html`).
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
| Live | `ufc_analyzer/espn.py`, `live.py` | Reads the next card and its lines from ESPN, logs picks once, grades them |
| Site | `ufc_analyzer/site.py`, `layout.py` | Builds the static site in `docs/`, in the same design as [NBA win probabilities](https://nojanpourjafar.github.io/nba-analyzer/) |

The tests (`tests/`) run offline and check the rules that keep the backtest honest. Changing future results must not move any earlier feature or prediction. The model must be exactly symmetric. Odds must match whichever corner a fighter was in.

## Data

- **Results, fight stats, fighter profiles:** [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats), a daily-updated scrape of [ufcstats.com](http://ufcstats.com). About 8,900 fights from 1993 on.
- **Next card and live lines:** ESPN's public scoreboard and odds API (DraftKings moneylines).
- **Betting odds:** [OpenML dataset 43464](https://www.openml.org/d/43464) (CC BY 4.0), about 4,200 fights from March 2010 to March 2020. 3,905 of them matched to the results by both names and the date.

Downloaded data goes into `data/` and is not committed.

## Known limits

- Fighters are matched by name. Two fighters who share a name share a history, and the few duplicate names in the profiles are left without height, reach or age.
- The historical odds stop in March 2020, so the backtest's market comparison covers 2010 to 2020; the live record carries it forward.
- Live picks are graded from ufcstats.com, which updates the day after a card. A pick whose fight is cancelled or whose names the two sources spell differently is marked "no result".
- Debuts are guesses: a fighter's first UFC fight has no UFC history, and fights outside the UFC are not in the data.
- The source updates daily, so numbers drift slightly between runs.

## In-play research

Open the separate offline dashboard with `python3 scripts/ufc_dashboard.py --open`.
See [Ringside research and reproducibility](INPLAY.md) for the round models, receipt-time replay,
authorized video review, benchmark results and evidence still needed to evaluate a trading edge.
