# UFC Fight Analyzer

[![tests](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/tests.yml)
[![live](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/live.yml/badge.svg)](https://github.com/nojanpourjafar/ufc-analyzer/actions/workflows/live.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

I built a UFC fight predictor and tested it against the bookmakers. A separate in-fight model updates the odds between rounds while I work on tracking fighters from video.

**[Live site](https://nojanpourjafar.github.io/ufc-analyzer/)** &middot; [Record](https://nojanpourjafar.github.io/ufc-analyzer/record.html) &middot;
[Rankings](https://nojanpourjafar.github.io/ufc-analyzer/rankings.html) &middot; [Matchup](https://nojanpourjafar.github.io/ufc-analyzer/matchup.html) &middot;
[Time machine](https://nojanpourjafar.github.io/ufc-analyzer/timemachine.html) &middot; [Case study](https://nojanpourjafar.github.io/ufc-analyzer/about.html) &middot;
[JSON feed](https://nojanpourjafar.github.io/ufc-analyzer/api/next.json)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rating-race-dark.gif">
  <img alt="Bar chart race of the ten highest Elo ratings among active UFC fighters, from 2000 to 2026" src="docs/figures/rating-race-light.gif">
</picture>

**What is interesting technically**

- **No odds in the model.** It predicts from Elo, fighter profiles and prior bouts. Odds enter only when scoring the picks.
- **Walk-forward testing.** Each annual fit uses earlier years. On fights with odds, the model trails the market by 4.5 percentage points.
- **Video tracking with a held-out test.** I reserve 30% of windows for evaluation. [No video gate has passed](#status-and-limits), so video stays out of the forecasts.

## Contents

- [Overview](#overview) · [Results](#results) · [Why it is built this way](#why-it-is-built-this-way) · [The live site](#the-live-site)
- [Quick start](#quick-start) · [Predict a fight](#predict-a-fight) · [How it works](#how-it-works) · [Data](#data)
- [Live fight model](#live-fight-model) · [Reading the fight from video](#reading-the-fight-from-video) · [Status and limits](#status-and-limits) · [In-play research](#in-play-research) · [Recent changes](#recent-changes)

## Overview

How much do age, reach, striking and grappling stats add to Elo? Across 7,620 decisive fights, the model picked **61.9%** of winners, compared with **56.1%** for Elo alone. It still loses to the bookmakers. On the 3,905 fights with odds, the model scored **61.0%** and the market **65.5%**.

## Results

The [model card](docs/MODEL_CARD.md#pre-fight-model-changes-2026-12-19) covers 658 events from **2010-01-02 through 2026-12-05**. I chose the revised features after reviewing this history, so the improvement still needs confirmation on future cards.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/scoreboard-dark.png">
  <img alt="Dot plots of accuracy and log loss: coin flip 51.1% and 0.693, Elo 55.8% and 0.686, model 61.0% and 0.663, betting market 65.5% and 0.613" src="docs/figures/scoreboard-light.png">
</picture>

| Fights | Predictor | Accuracy | Brier | Log loss |
|---|---|---:|---:|---:|
| 7,620 fights, 2010 to 2026 | Coin flip | 50.3% | 0.2500 | 0.6931 |
| | Elo | 56.1% | 0.2448 | 0.6828 |
| | **Model** | **61.9%** | **0.2308** | **0.6539** |
| 3,905 with odds, 2010-03-21 to 2020-03-14 | Coin flip | 51.1% | 0.2500 | 0.6931 |
| | Elo | 55.8% | 0.2461 | 0.6855 |
| | Model | 61.0% | 0.2347 | 0.6628 |
| | **Betting market** | **65.5%** | **0.2124** | **0.6126** |

Lower Brier scores and log losses mean better probability estimates. The coin flip assigns 50% to each fighter. The scorer breaks a 50–50 tie by picking the first fighter alphabetically, so accuracy varies slightly by sample.

**Calibration depends on the range.** In 1,288 fights where the first fighter had a forecast between 60% and 70%, the average forecast was 64.4% and the win rate was 65.0%. At the high end the model was overconfident. Only 10 of 15 fighters in the [90% and above group](docs/MODEL_CARD.md#calibration-at-high-probabilities) won.

### Can it beat the bookmakers?

No. I simulated a one-unit bet whenever the model put a fighter’s win probability at least 5 percentage points above the market’s margin-adjusted estimate. The strategy **lost 84.2 units on 3,016 bets** (−2.8% ROI).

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

## Quick start

Needs Python 3.10 or newer (macOS: `brew install python`; the system `python3` is 3.9 and its old pip fails with a misleading "setup.py not found").

```bash
git clone https://github.com/nojanpourjafar/ufc-analyzer.git && cd ufc-analyzer
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q                  # offline tests; video tests skip without the vision extra

python scripts/ufc_fetch.py          # download every UFC result, fight stats, fighter profiles and odds into data/
python scripts/ufc_backtest.py       # the full walk-forward backtest (a few seconds)
```

Run every command from the repository root: the scripts read and write `data/` relative to it. On a checkout without `data/`, the scripts stop with a one-line message naming the missing file and the command that fetches it.

More things to run:

- **Predict the next card and rebuild the site:** `python scripts/ufc_live.py`, then open `docs/index.html`.
- **Heads up:** `ufc_live.py` and `ufc_charts.py` rewrite the published site files in `docs/` (and `api/`); don't commit them, run `git checkout docs api` to reset.
- **Redraw the charts in `docs/figures/`:** `pip install -e ".[charts]"`, then `python scripts/ufc_charts.py`.
- **Video tools (pose tracking, Ringside, labeling):** `pip install -e ".[vision]"`. The pose model files in `data/models/` are not in the repo; see [docs/LICENSES.md](docs/LICENSES.md).
- **Fail on a missing video decoder instead of skipping:** `UFC_FULL=1 python -m pytest -q`.

## Predict a fight

Example run on 2026-12-19 with results through 2026-12-05. Ages and layoffs depend on the day you run it.

```
$ python scripts/ufc_predict.py "Islam Makhachev" "Arman Tsarukyan"

  Islam Makhachev   59.9%  ██████████████████
  Arman Tsarukyan   40.1%  ████████████

  Elo alone: 77.4% / 22.6%  (ratings 2155 vs 1941)

  UFC fights                       19       13
  Win rate                        90%      80%
  Age                            35.1     30.2
  Reach (in)                       70       72
  Sig. strikes landed/min        2.23     3.87
  Sig. strikes absorbed/min      1.93     2.29
  Takedowns/15 min               2.95     2.83
  Days since last fight           126       91
```

Names are matched loosely, so `"Conor Mcgregr"` gets a "Did you mean: Conor McGregor?".

## How it works

| Step | File | What it does |
|---|---|---|
| Data | `ufc_analyzer/data.py` | Downloads and cleans results, per-round fight stats, fighter profiles and betting odds |
| Elo | `ufc_analyzer/elo.py` | Ratings that start at 1500 and move after every fight, with draws as half a win |
| Features | `ufc_analyzer/features.py` | Walks through history and describes each matchup as fighter A minus fighter B: Elo, age, reach, height, strike and takedown rates, defence, control time, finish rates, form, layoff |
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

- **Results, fight stats, fighter profiles:** [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats), a daily-updated scrape of [ufcstats.com](http://ufcstats.com). About 8,900 fights from 1993 (the count grows with every card).
- **Next card and live lines:** ESPN's public scoreboard and odds API (DraftKings moneylines).
- **Betting odds:** [OpenML dataset 43464](https://www.openml.org/d/43464) (CC BY 4.0), 4,240 rows from March 2010 to March 2020. I matched 3,905 to decisive fights by both names and dates within one day.

Downloaded data goes into `data/` and is not committed.

## Live fight model

[![Ringside replaying Gaethje vs Pimblett: the win, method and submission odds change as each round finishes](docs/figures/ringside.gif)](https://nojanpourjafar.github.io/ufc-analyzer/ringside.html)

Ringside updates each fighter's chance to win, how the fight might end and the submission risk while it is going on. This is a replay of Gaethje vs Pimblett; the model only sees what had happened up to the cursor. **[Replay it yourself](https://nojanpourjafar.github.io/ufc-analyzer/ringside.html)** or [train and run it locally](INPLAY.md).

- **Trained on** 11,164 completed rounds from 5,903 fights. After round one it picked the winner in 65.4% of 373 fights from 2026.
- **The model lost to Kalshi in [historical replay](INPLAY.md#frozen-winner-experiment--2026-retrospective).** Across 266 fights, the market midpoint scored 0.1802 Brier against the model’s 0.2026. Paper trades lost $5.23 on $77.23.
- **Video is still in progress.** The video pipeline below runs end to end but its models are untrained, so video does not affect these odds.

### Reading the fight from video

![Ringside tracking Joshua Van and Tatsuro Taira in round 4, with skeletons on both fighters, win chances and movement speed](docs/figures/fight-vision.gif)

The tracker following Van vs Taira in round 4. The skeletons and movement come from the video; the win chances come from the round model, using only rounds 1 to 3. This is one of its better moments: standing exchanges track well, while the clinch and the ground do not.

#### What it does

Given a fight video it follows both fighters, finds where they are in contact, estimates who has position, flags submission danger, and feeds a paper-trading ledger. It runs on a laptop, offline, on footage that never leaves the machine.

#### Pipeline

Code in `ufc_analyzer/vision/`, with fixed data types between stages:

1. **Decode** frames at one sample per second.
2. **Pose and tracking:** a generic pretrained person and pose detector (RTMO-s, Apache-2.0) finds bodies and joints; a tracker keeps each fighter's identity across frames and camera cuts. Nothing pretrained knows about fighting; ImageNet features are banned from every fighting model.
3. **Contact region:** when fighters touch, skeletons stop being reliable, so a clinch or ground exchange is tracked as one shared region.
4. **Position and control model:** regularised logistic regression on symmetric geometry, motion and pose features, labelled apart, clinch, ground, back or scramble, plus who is in control. Swapping fighters A and B swaps the output exactly (tested).
5. **Danger:** separate heads for "this position allows a submission" and "an attempt is happening", over a 30 second horizon.
6. **Fight state:** win chances and momentum (change in win chance over 60 active seconds). Video is not used here yet; this is still the round model.
7. **Paper trading:** decisions against market prices, settled at the result in a persisted paper ledger. No real money.

The round, clock and fighter names are read from the broadcast score bug for display only; no feature or model uses them.

#### Evaluation design

Every rule was fixed before any model was trained (`docs/MODEL_CARD.md`, `docs/DATASET.md`):

- Leave-one-fight-out, and also hold out every fight that shares a fighter with the test fight, so a model cannot learn a fighter's look.
- A frozen audit set: random, non-overlapping 30% of windows, drawn outside the labeling queue. Audit labels never train any model.
- Thresholds are tuned inside training folds only; reported scores use out-of-fold predictions.
- Gates are fixed in advance (for example position macro-F1 of at least 0.75 and each supported class beating the best baseline by 0.05 F1 with a fight-level 95% interval).
- A verdict is withheld unless every held-out window is scored in every fold, and per-fight scores are always shown.
- A leakage test blocks odds, names and later events from any feature list, and a saved model with an unlisted feature will not load.

#### Measured so far

Run on one fight not used for tuning, at one sample per second and 640x360 (`scripts/ufc_e2e.py`, `data/e2e/401436431.json`; 149 frames):

| Measure | Result |
|---|---|
| Exceptions | 0 |
| Latency per sampled frame | 0.136 s median, 0.152 s p95, 0.238 s max |
| Throughput | 7.5 frames/s (7.6 s of video per second) |
| Peak memory | 356 MB |
| Pose model share of latency | 0.119 s of 0.136 s median |
| Same output with the network blocked | yes; odds removed also checked |

These are speed and robustness checks on untrained stages; the trading quotes in that run were synthetic, so its decisions are not evidence. Three other measurements:

- **Contact region.** In a hand check, tracker v6 enclosed the contact in 77 of 93 frames (82.8%). After two runs missed the 90% target, I switched to full frames. [Tracker v10](ufc_analyzer/vision/containment.json) drew a region on 82 of 93 contact frames and 13 of 107 apart frames. Those counts measure how often a box appeared, leaving its placement unverified.
- **Score-bug reader** (template matching, no OCR package): on 40 frames checked by eye, bug present or absent was right 40 of 40. On the 30 frames with a bug, round 30 of 30, clock within a second 30 of 30, names 27 of 30. The templates were cut from other frames of the same eight broadcasts, so this shows it works on this footage, not on an unseen layout.
- **Tracking in contact:** with RTMO-s and RTMO-m, no checked ground frame had both fighters (0 of 12), and clinch 1 of 28. This is why contact is handled as a region.

#### What Ringside shows

The replay screen, run locally on archived or live fights, has:

- **Input health:** whether the score bug and the file's audio track are present, so a blank reading has a stated reason.
- **Score bug:** round, clock and fighter names read from the broadcast graphic (display only).
- **KO and submission prices** per fighter from stored Kalshi method markets. When a market had no price yet, the screen says "no quote yet" instead of guessing; `python scripts/ufc_inplay.py methods` collects them for archived fights.
- **Momentum plot** that works from the keyboard as well as the mouse.
- **Paper trading** with a persisted ledger. Positions settle per contract at what Kalshi actually paid, including 50/50 resolutions for ties and no contests. A fight cancelled for more than two weeks (Kalshi pays a "fair price" that cannot be known offline) stays unsettled rather than getting an invented price. The ledger is locked across processes and settlement can be repeated safely.

#### Labeling

Hand labels are what the models are waiting for. The labeler (`python -m scripts.ufc_ringside --contact --open`) orders 3-second windows by likely contact across all fights, preloads the next clip, shows progress toward the minimums, and has **L** for "same as last". About 10% of audit windows come back blind so I can measure how consistently I label them (agreement and kappa, shown on the accuracy page once there are enough pairs). Check where labeling stands, and what to label next, with `python -m scripts.ufc_label_status`; the counts change as labels are added, so they are not copied here.

#### Safeguards


- Scoring: a verdict is withheld unless every held-out window is scored; audit labels never train; reported scores are out-of-fold only; a window whose features are unreadable or not finite abstains rather than getting a guess.
- Files: JSON writes go through a temp file and fsync, label and ledger writes are locked across processes, and the label log is validated on read and write.
- Server: Ringside binds to loopback only, checks the Host and Origin headers, accepts settlement only by POST (never from a GET), and never takes file paths from the browser.

#### Run it

Install the video extra first: `pip install -e ".[vision]"`.

| To | Command |
|---|---|
| Replay a fight (first `python scripts/ufc_inplay.py fetch`, `espn 2025`, `espn 2026`, then `train-all`; see [INPLAY.md](INPLAY.md#website-and-training)) | `python scripts/ufc_ringside.py --open` |
| Label footage † (needs your own footage indexed in `data/videos/index.json`) | `python -m scripts.ufc_ringside --contact --open` |
| See labeling progress | `python -m scripts.ufc_label_status` |
| Track one video † | `python scripts/ufc_fightvision.py cache <fight id>` |
| Retrain and score † | `python -m scripts.ufc_train_position`, then `ufc_danger`, `ufc_fight_state`, `ufc_reproduce`, `ufc_proof` |
| Speed check † | `python -m scripts.ufc_e2e` |
| Run diagnostics (read-only) | `python -m scripts.ufc_doctor` |

† Needs the author's private footage or model files (`data/videos/`, `data/models/`), so it is not reproducible from a clone.

The full ordered sequence, with footage setup, is in [INPLAY.md](INPLAY.md#fight-vision).

![Ringside replaying Adesanya vs Kopylov in round 1, with the momentum plot and Kalshi paper prices for the win, KO and submission markets](docs/figures/ringside.png)

Ringside's momentum plot and Kalshi paper prices (win, KO and submission) in round 1 of Adesanya vs Kopylov, shown without video.

## Status and limits

### Video and Ringside

- No video gate has passed. The position, control and danger models are untrained, so video does not affect the odds or any ranking.
- The position and control tests need at least 200 contact windows across 5 fights, 100 clear control labels across 4 fights and 30 windows per scored class across 3 fights. Only audit windows count. The danger test needs 30 submission attempts across at least 4 fights.
- Eight fights are in the pilot, so every result is a pilot result, not a performance claim.
- Contact tracking, the weakest stage, and identity through clinches are open problems (figures above).
- The market result is unchanged: the model lost to Kalshi on matched fights.

Model card and dataset record: [docs/MODEL_CARD.md](docs/MODEL_CARD.md), [docs/DATASET.md](docs/DATASET.md). Check labeling progress with `python -m scripts.ufc_label_status`.

### Data and model

- Fighters are matched by name. Two fighters who share a name share a history, and the few duplicate names in the profiles are left without height, reach or age.
- The historical odds stop in March 2020, so the backtest's market comparison covers 2010 to 2020; the live record carries it forward.
- Live picks are graded when UFCStats publishes results. Picks still unmatched after 3 days are marked "no result" and excluded from scoring.
- The model flags UFC debuts, but it has no data on fights outside the UFC.
- The source updates daily, so numbers drift slightly between runs.

## In-play research

Open the offline dashboard with `python3 scripts/ufc_dashboard.py --open`. [INPLAY.md](INPLAY.md) covers the round models, receipt-time replay, video review, benchmarks and the evidence still needed to evaluate a trading edge.

## Recent changes

- The pre-fight model flags UFC debuts, halves the weight of older stats every 730 days and blends six rates with 15 minutes of baseline data. Live picks and the backtest now use the same pre-2010 Elo K.
- Undo checks the label ID and revision so a stale tab can’t erase a newer edit. Failed saves offer a retry.
- On phones, pick tables stack into cards. Links and status text meet AA contrast on both themes, and charts follow the selected theme.
- The in-round model now trains on out-of-fold predictions. The round model excludes the fight’s entire date when making each training prediction.
- The submission test (G3) counts a fresh alert every 30 seconds while a warning stays active, including for both baselines. There are still too few labeled attempts for a verdict.
- Position weights, danger outputs and the reproduction report now save atomically.
- Missing-data errors give the fetch command in one line. GitHub Actions links test failures to the file and line.
