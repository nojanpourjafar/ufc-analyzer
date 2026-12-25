# UFC Fight Analyzer

[![tests](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/tests.yml)
[![live](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/live.yml/badge.svg)](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/live.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)


I built a UFC fight predictor and tested it against the bookmakers. The result is short: it beats Elo, it does not beat the market, and I have kept a list of where it goes wrong. A separate in-fight model (Ringside) updates the odds between rounds, and I am working on reading fighters from video, which has not yet earned a place in any forecast.

**[Live site](https://nojanpourjafar.github.io/ufc-analyzer/)** &middot; [Record](https://nojanpourjafar.github.io/ufc-analyzer/record.html) &middot;
[Rankings](https://nojanpourjafar.github.io/ufc-analyzer/rankings.html) &middot; [Matchup](https://nojanpourjafar.github.io/ufc-analyzer/matchup.html) &middot;
[Time machine](https://nojanpourjafar.github.io/ufc-analyzer/timemachine.html) &middot; [Case study](https://nojanpourjafar.github.io/ufc-analyzer/about.html) &middot;
[JSON feed](https://nojanpourjafar.github.io/ufc-analyzer/api/next.json)

![Ringside tracking Joshua Van and Tatsuro Taira in round 4, with skeletons on both fighters, win chances and movement speed](docs/figures/fight-vision.gif)

*The video tracker on Van vs Taira, round 4. It follows both fighters while they are apart; [clinches and ground exchanges still defeat it](#where-the-model-fails).*

## Contents

[Results](#results) · [Sixty seconds](#sixty-seconds) · [Where the model fails](#where-the-model-fails) · [Why it is built this way](#why-it-is-built-this-way) · [The live site](#the-live-site) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Data](#data) · [Operations and video](#operations-and-video)

## Results

The question: how much do age, reach, layoffs, striking and grappling stats add to Elo, and does that get anywhere near the betting market? Every prediction is walk-forward: each year is fit on earlier years only. The market is used only to score the picks, never as an input.

**Same fights for all three.** 3,905 decisive fights with odds, 2010-03-21 to 2020-03-14. Brackets are 95% intervals from 5,000 paired bootstraps over events (seed 42).

| Predictor | Accuracy | Log loss | Log loss minus model |
|---|---:|---:|---:|
| Elo | 55.8% | 0.6855 | +0.0301 [+0.0213, +0.0388] |
| **Model** | **61.9%** | **0.6555** | |
| Betting market | 65.5% | 0.6126 | −0.0429 [−0.0537, −0.0319] |

The model beats Elo on log loss (−0.0301 [−0.0388, −0.0213]) and accuracy (+6.1 points [+4.2, +7.9]). The market beats the model on log loss (by 0.0429 [0.0319, 0.0537]) and accuracy (+3.7 points [+1.9, +5.4]). Neither interval is close to zero, so the ordering Elo < model < market is not noise on this sample.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/scoreboard-dark.png">
  <img alt="Accuracy and log loss on the 3,905 fights with odds: betting market 65.5% and 0.613, model 61.9% and 0.655, Elo 55.8% and 0.686, coin flip 51.1% and 0.693" src="docs/figures/scoreboard-light.png">
</picture>

**All decisive fights, 2010 to 2026** (7,632 fights, 659 events; no odds exist after March 2020):

| Predictor | Accuracy | Brier | Log loss |
|---|---:|---:|---:|
| Coin flip | 50.3% | 0.2500 | 0.6931 |
| Elo | 56.1% | 0.2449 | 0.6830 |
| **Model** | **62.7%** | **0.2279** | **0.6475** |

Against Elo the log loss gap is −0.0354 [−0.0416, −0.0291]. Lower Brier and log loss are better; the coin flip assigns 50% to each fighter. The scorer breaks a 50–50 tie by picking the first fighter alphabetically, so accuracy varies slightly by sample. The numbers come from [`reports/ufc_backtest.json`](reports/ufc_backtest.json), written by `scripts/ufc_backtest.py` on results through 2026-12-12.

**The pre-fight model changed on 2026-12-25.** It added layoffs, striking and grappling measured against what each opponent usually allows, two more ratings and a stronger ridge. The inputs were picked on 2010–2021 from about 65 variants, then checked once on 2022–2025 (2,036 fights): log loss 0.6383 → 0.6331, difference −0.0052 [−0.0101, −0.0005]. That passes, narrowly. The odds fights above fall inside the years used to pick the inputs, so that table flatters the new model a little. Picks already logged are unchanged.

**The earlier shrinkage experiment was inconclusive.** Shrinking striking and takedown rates toward priors for short records moved log loss from 0.65395 to 0.65294 and accuracy from 61.85% to 62.14%. The paired interval for that change includes zero: log loss −0.00101 [−0.00217, +0.00012], accuracy +0.29 points [−0.20, +0.80]. I kept it, but I would not call it an improvement. I also chose these features after looking at the same history, so the gains over the earlier model still need confirming on future cards ([model card](docs/MODEL_CARD.md#pre-fight-model-changes-2026-12-19)).

**Picks made before the fight.** Everything above is a backtest. The only evidence that can't be tuned after the fact is the picks the live site logs before each card (`predictions/picks.csv`, committed by the scheduled job). `python scripts/ufc_live_eval.py` scores them against Elo and the betting line and writes [`reports/live_eval.json`](reports/live_eval.json). So far that is 12 decided fights from one card (7–5, model log loss 0.775 against 0.709 for the line), far too few to say anything either way.

## Sixty seconds

1. **A historical prediction.** Run `python scripts/ufc_predict.py "Islam Makhachev" "Arman Tsarukyan"` (after the [quick start](#quick-start)). It prints the win chance, Elo alone and the inputs behind the pick. As of 2026-12-25, using results through 2026-12-12, the model gave Makhachev 58.3% against Elo's 77.4%. Ages and layoffs depend on the day you run it. To see picks as the backtest saw them before each fight, open the [time machine](https://nojanpourjafar.github.io/ufc-analyzer/timemachine.html).
   ```
   $ python scripts/ufc_predict.py "Islam Makhachev" "Arman Tsarukyan"

     Islam Makhachev   58.3%  █████████████████
     Arman Tsarukyan   41.7%  █████████████

     Elo alone: 77.4% / 22.6%  (ratings 2155 vs 1941)

     UFC fights                       19       13
     Win rate                        90%      80%
     Age                            35.2     30.2
     Reach (in)                       70       72
     Sig. strikes landed/min        2.23     3.87
     Sig. strikes absorbed/min      1.93     2.29
     Takedowns/15 min               2.95     2.83
     Days since last fight           132       97
   ```

2. **A Ringside replay.** [Replay it yourself](https://nojanpourjafar.github.io/ufc-analyzer/ringside.html): move the cursor through a fight and watch the win, method and submission odds change. The model sees only what happened up to the cursor.

   [![Ringside replaying Gaethje vs Pimblett: the win, method and submission odds change as each round finishes](docs/figures/ringside.gif)](https://nojanpourjafar.github.io/ufc-analyzer/ringside.html)

3. **The withheld gates.** I wrote the video pass/fail rules before training anything: held-out fights, thresholds tuned inside training folds only, a frozen audit set that never trains a model, and a verdict that is withheld unless every held-out window is scored. [No video gate has passed](#where-the-model-fails), so video does not touch a forecast. I would rather show an empty gate than a number I cannot defend. The rules are in the [model card](docs/MODEL_CARD.md#gates-fixed-before-training-none-passed-yet).

## Where the model fails

- **The market is better.** 61.9% against 65.5% on the same fights, with the log loss gap above. A one-unit bet whenever the model beat the margin-adjusted market price by 5 points lost 62.1 units on 2,917 bets (−2.1% ROI).
- **It is overconfident at the top.** In the 90% and above group, 9 of 12 fighters won (75%), against a mean forecast of 92.1%; in the 80% to 90% group, 77% of 157 won against a forecast of 83%. In the 60% to 70% range the model is close: 1,255 fights, forecast 64.7%, win rate 66.3%. See [calibration at high probabilities](docs/MODEL_CARD.md#calibration-at-high-probabilities).
- **Profiles are not time-stamped.** Age, height and reach come from current profiles, because I have no fight-night snapshots. Refitting without profiles raised log loss from 0.64754 to 0.65816 on the same 7,632 fights, so they matter, and I cannot rule out that later corrections leak into old predictions ([profile sensitivity](docs/MODEL_CARD.md#profile-sensitivity)).
- **The features were chosen after looking at the history.** The walk-forward is clean in time, but feature selection is not, so these are exploratory numbers until future cards confirm them. The [live record](https://nojanpourjafar.github.io/ufc-analyzer/record.html) is where that happens: each pick is an append-only row written before the fight.
- **The in-fight model lost to Kalshi.** Across 266 fights in [historical replay](INPLAY.md#frozen-winner-experiment--2026-retrospective), the market midpoint scored 0.1802 Brier against the model's 0.2026. Paper trades lost $5.23 on $77.23. That was the earlier model. The [combined model](INPLAY.md#winner-model) now in use scores 0.1954 on the same fights: Kalshi is still better, its paper result (+$0.64 [−8.41, +10.38]) cannot be told apart from zero, these years had been looked at before, and there is no evidence of an edge.
- **Video does not work yet where it matters.** The position, control and danger models are untrained, and no gate has passed. Tracking is fine when fighters are apart but fails in contact: both fighters were found in 0 of 12 checked ground frames and 1 of 28 clinch frames. Only eight fights are in the pilot, so everything from video is a pilot result, not a performance claim.
- **Smaller limits.** Fighters are matched by name, so two fighters sharing a name share a history. The model has no data on fights outside the UFC. The source updates daily, so numbers drift slightly between runs. More in [INPLAY.md](INPLAY.md#status-and-limits).

## Why it is built this way

A walk-forward test can still leak results through the order of the fighters or the timing of rating updates. I use four checks.

- Fit each year on earlier years. The model uses an Elo update factor of K = 96, chosen on pre-2010 fights. The standalone Elo benchmark selects K again each year using only prior results.
- Sort fighters alphabetically. UFCStats lists the winner first in 64% of decisive fights.
- Predict every fight on a date before updating ratings or stats with any result from that date.
- Compare the model and market on exactly the same fights, with the bookmaker’s margin removed.


## The live site

A [GitHub Actions job](.github/workflows/live.yml) runs every 3 hours. It downloads the latest results, reads the next card and its DraftKings lines from ESPN, predicts every fight with exactly the backtested model, and rebuilds **[the site](https://nojanpourjafar.github.io/ufc-analyzer/)**:

- **The next card**, with the model's pick for every fight, Elo's and the market's, and the reasons ("higher Elo; younger").
- **The record**, graded as results arrive, next to Elo and the market, plus the backtest year by year.
- **Rankings** by division, from Elo.
- **A matchup tool**: pick any two fighters and the model runs in your browser.
- **A time machine**: events since 2010 as the backtest saw them before the first fight.
- **A case study** of what worked and where the market still wins.

Each pick is an append-only row in [`predictions/picks.csv`](predictions/picks.csv). A fight's first pick is never changed, and fights within 5 minutes of starting are skipped, so the commit history proves every pick came first.

Schedule changes, athlete IDs and name corrections go in `predictions/picks.schedule.csv`. Within a bout, either corner order can match. Each fighter needs a shared ESPN ID or a matching normalized name, including previously recorded aliases. When either listing lacks an ID, name matching also ignores quoted nicknames and Jr., Sr. and II–IV suffixes. A shared ID alone cannot identify the opponent.

Later odds and results go in `picks.lines.csv` and `picks.settlements.csv`. During repair, parsed picks that fail validation are copied to `picks.quarantine.csv`. An undecodable or unparseable final record is saved as `picks.quarantine-<hash>.bin`. Blank, overwide and already sealed records are skipped. These files are created as needed.


## Quick start

Needs Python 3.10 or newer (macOS: `brew install python`; the system `python3` is 3.9 and its old pip fails with a misleading "setup.py not found").

```bash
git clone https://github.com/nojanpourjafar/ufc-analyzer.git && cd ufc-analyzer
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q                  # offline tests; video tests skip without the vision extra; a ResourceWarning or FutureWarning fails the run

python scripts/ufc_fetch.py          # needs the internet: every UFC result, fight stats, fighter profiles and odds into data/
python scripts/ufc_backtest.py       # the full walk-forward backtest (a few seconds); rewrites reports/ufc_backtest.json
python scripts/ufc_predict.py "Islam Makhachev" "Arman Tsarukyan"
```

Run every command from the repository root: the scripts read and write `data/` relative to it. On a checkout without `data/`, the scripts stop with a one-line message naming the missing file and the command that fetches it. Names are matched loosely, so `"Conor Mcgregr"` gets a "Did you mean: Conor McGregor?". Other commands (rebuilding the site, redrawing charts, the video extra) are in [INPLAY.md](INPLAY.md#other-commands). A fresh fetch includes cards after 2026-12-05, so your numbers and `reports/ufc_backtest.json` will drift slightly from the ones above. Ringside needs the in-play setup first (fetch, `espn`, `train-all`); see [INPLAY.md](INPLAY.md).

## How it works

| Step | File | What it does |
|---|---|---|
| Data | `ufc_analyzer/data.py` | Downloads and cleans results, per-round fight stats, fighter profiles and betting odds |
| Elo | `ufc_analyzer/elo.py` | Ratings that start at 1500 and move after every fight, with draws as half a win |
| Features | `ufc_analyzer/features.py` | Walks through history and describes each matchup as fighter A minus fighter B: Elo, two more ratings, age, reach, height, strike and takedown rates (also against what the opponent usually allows), defence, control time, finish rates, form, layoffs |
| Model | `ufc_analyzer/model.py` | Ridge-regularised logistic regression in plain numpy. With no intercept, swapping the fighters gives exactly 1 - p |
| Backtest | `ufc_analyzer/backtest.py` | Refits annually on earlier years and freezes the model’s Elo K before the first test year |
| Market | `ufc_analyzer/market.py` | Matches odds to fights, removes the bookmaker margin, replays flat paper bets |
| Scoring | `ufc_analyzer/evaluate.py` | Accuracy, Brier score, log loss, calibration |
| Live | `ufc_analyzer/espn.py`, `live.py` | Reads the next card and its lines from ESPN, logs picks once, grades them |
| Site | `ufc_analyzer/site.py`, `layout.py` | Builds the static site in `docs/`, in the same design as [NBA win probabilities](https://nojanpourjafar.github.io/nba-analyzer/) |

The tests (`tests/`) run offline and check the rules that keep the backtest honest. Changing future results must not move any earlier feature or prediction. The model must be exactly symmetric. Odds must match whichever corner a fighter was in.

```mermaid
flowchart LR
  subgraph pre["Pre-fight"]
    D["ufcstats via Greco1899<br/>data.py"] --> F["features.py<br/>past-only"]
    E["ESPN card<br/>espn.py"] --> L["live.py"]
    F --> M["elo.py + model.py"] --> L
    L --> P["predictions/picks.csv<br/>append-only"]
    P --> G["grade: results<br/>vs Elo and market.py"]
    G --> S["site.py to docs/<br/>live.yml, every 3 h"]
  end
  subgraph inplay["In-play"]
    V["own footage"] --> T["vision/pose.py<br/>cached by video hash in pipeline.py"]
    T --> C["vision/contact.py<br/>stages.py"]
    C --> R["ufc_ringside.py<br/>replay page"]
    C --> X["gates G1-G5<br/>vision/gates.py"]
    H["contact labels<br/>ufc_ringside.py --contact"] --> X
    X --> Q["ufc_proof.py<br/>proof page"]
    K["Kalshi prices"] -.->|paper trades and charts, never a model input| R
  end
  O["market odds"] -.->|benchmark only| G
```

Pre-fight picks are written once, before the fight, from past-only features, and graded against the betting market, which is never an input. In-play video passes through fixed gates, fed by my hand labels, before it can affect anything shown on Ringside or the proof page; Kalshi prices only score paper trades.

## Data

- **Results, fight stats, fighter profiles:** [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats), a daily-updated scrape of [ufcstats.com](http://ufcstats.com). About 9,000 fights from 1993 (the count grows with every card).
- **Next card and live lines:** ESPN's public scoreboard and odds API (DraftKings moneylines).
- **Betting odds:** [OpenML dataset 43464](https://www.openml.org/d/43464) (CC BY 4.0), 4,240 rows from March 2010 to March 2020. I matched 3,905 to decisive fights by both names and dates within one day.

Downloaded data goes into `data/` and is not committed.


## Operations and video

Ringside, the video pipeline, its evaluation design, labeling, safeguards, the run table and recent changes are in [INPLAY.md](INPLAY.md#moved-from-the-readme). The offline dashboard opens with `python3 scripts/ufc_dashboard.py --open`. [INPLAY.md](INPLAY.md) also covers the round models, receipt-time replay, video review, benchmarks and the evidence still needed to evaluate a trading edge.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rating-race-dark.gif">
  <img alt="Bar chart race of the ten highest Elo ratings among active UFC fighters, from 2000 to 2026" src="docs/figures/rating-race-light.gif">
</picture>
