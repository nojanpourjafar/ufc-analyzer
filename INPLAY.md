# Ringside · UFC research workstation

**Research status** — The round and clock models have been trained on historical UFCStats observations. There is no verified live edge, no matched market result and no validated vision signal. All execution is simulated. The pre-fight site, pick history and workflows remain separate.

## Open locally

Run from the repository root with Python 3.10 or later.

```sh
python3 scripts/ufc_dashboard.py --open
```

The dashboard builds a standalone file at `data/dashboard.html`. It needs no server, account, API key or package install. The bundled forecasts cover 373 fights and 706 completed-round observations. The synthetic demo is labeled. Use Back, Play and Next to reveal successive confirmed round observations. Some fights have only one eligible observation. The probability trajectory is a model change, not a measured physical momentum signal. The 2026 performance panel describes the cohort, not confidence bounds on an individual forecast.

## Reproduce

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,vision]'
python scripts/ufc_inplay.py fetch
python scripts/ufc_inplay.py train
python scripts/ufc_inplay.py clock
python scripts/ufc_inplay.py score examples/round.json
python scripts/ufc_dashboard.py --open
```

The [pinned source](https://github.com/Greco1899/scrape_ufc_stats/tree/32a944381ee622963a979cc40fa6a9c12d401f4e) contains raw results, event dates and individual rounds. The three SHA-256 digests are in [inplay_report.json](inplay_report.json). Daily upstream changes will not alter this snapshot. The existing aggregated pre-fight tables cannot reproduce it. Training refreshes the weights and local replay rows. The dashboard prefers local rows to the bundled forecast snapshot. Keep the raw CSVs, SQLite files, videos, model downloads and annotations in ignored `data/`.

The score input uses two six-element priors in this order — Elo, smoothed win rate, submission wins and losses, knockout wins and losses. Use 1500 at debut, K=32, (wins+2)/(bouts+4) and (method count+1)/(bouts+6). For each completed round supply seven A-minus-B differences in order — knockdowns, significant strikes landed and attempted, takedowns landed and attempted, submission attempts and control seconds. Use scheduled total 3 or 5. For clock-only scoring replace rounds with `"seconds": 135` for active elapsed time. The example is synthetic. No final duration, outcome, settlement or closing odds are accepted as predictors.

## Results and study design

| Completed round | 2026 fights | Accuracy | Brier | Log loss | Six-outcome log loss |
|---|---:|---:|---:|---:|---:|
| 1 | 373 | 65.42% | 0.2150 | 0.6186 | 1.4688 |
| 2 | 286 | 72.73% | 0.1599 | 0.4737 | 1.0052 |
| 3 | 25 | 80.00% | 0.1660 | 0.5048 | 1.1304 |
| 4 | 22 | 72.73% | 0.1675 | 0.5553 | 1.0145 |

The model trained on 11,164 observations in 5,903 fights before 2026, 47 observations and 24 fights more than the preliminary run. The old weights and exact cohort are unavailable. The same test counts do not prove an identical sample. Later rounds are selected survivor populations. Third and fourth rounds have especially wide uncertainty. These results cannot establish whether markets were beaten.

- Fighter order is alphabetical. Ratings and histories update after the full date. Only standard three- and five-round bouts with a decisive outcome in the supported method classes enter training. Draws, no contests, disqualifications and unusual schedules make this a conditional forecast. The source join excluded 27 results with missing event date matches. Missing or ambiguous round rows stop the prefix. Name collisions and retrospective stat corrections remain risks.
- A forecast requires confirmation of another round. The winner logit changes sign when corners swap. Conditional on the winner, a submission model and a KO model among remaining outcomes partition the six fighter-method outcomes. The timing head models conditional finish hazard given a non-decision, with remaining mass in the last round. Fighter-specific round pricing assumes the same timing distribution for either finisher. Decision is an imperfect distance proxy. Check technical decision and void rules before including contracts.
- Annual expanding folds predict 2024 and 2025 from earlier dates. Summed validation loss selects ridge strength 1 among 1, 5, 50 and 200. A separate comparison fitted through 2023 and calibrated on 2024 yielded 2025 log losses of 0.51351 for ridge, 0.51306 for Platt, 0.51710 for isotonic and 0.51568 for a two-ridge average. The selected model retains unscaled probabilities. No tuning used 2026 labels in this run. Because earlier sessions already inspected 2026, treat it as retrospective. Data from 2027 onward is excluded for a future prospective evaluation. No untouched future test has been scored.
- The [validation benchmark](benchmark_report.json) covers 714 observations from 370 fights in 2025. Brier scores were 0.17229 for ridge, 0.17615 for a unidirectional GRU and 0.20133 for a beta-binomial Elo and round-margin update. Run `python scripts/ufc_inplay.py benchmark` with optional `.[bench]` dependencies. The supplied run used CPU PyTorch 2.11. XGBoost, LightGBM and CatBoost were unavailable. The command records missing libraries and overwrites the benchmark report. No HMM or video transformer was trained.
- The [clock baseline](clock_report.json) uses 345,933 fifteen-second observations from 8,019 training fights and 22,392 observations from 533 fights in 2026. Submission Brier was 0.10087 versus 0.10246 for a constant training rate. Briers for a finish within 30 or 60 active seconds and this round were 0.02583, 0.04934 and 0.12867. These are separate binary regressions and can disagree across horizons. Longer bouts contribute more ticks. Durations determine at-risk membership and labels only. These results use no ESPN or video events.

## Public feeds and replay

These commands require outbound HTTPS. They only issue unsigned GET requests. No exchange credentials or paid data are required for these paths. Live API behavior has not been verified in this workspace.

```sh
python scripts/ufc_inplay.py espn 2025
python scripts/ufc_inplay.py espn 2026
python scripts/ufc_inplay.py pbp
python scripts/ufc_inplay.py catalog
python scripts/ufc_inplay.py candidates
```

ESPN's event wallclock anchors play-by-play. Pauses stop active time. Recent event counts decay over 45 wall seconds. Actor attribution is unreliable, so the play model estimates either-fighter submission. No completed competitor totals feed historical scoring. The play model requires distinct positive and negative training fights and writes separate artifacts under data. Missing records block the experiment. Use `--refresh` with espn or catalog to revisit mutable cached responses. API cutoff, archived and current catalogs, page cursors, retries and Retry-After handling are in [inplay_data.py](ufc_analyzer/inplay_data.py). Raw payloads are in data/archive.sqlite. See [Kalshi historical data](https://docs.kalshi.com/getting_started/historical_data) and [trade prints](https://docs.kalshi.com/api-reference/historical/get-historical-trades).

Before looking at results, review data/candidates.csv against contract wording and save confirmed rows as data/contracts.csv. The [header](examples/contracts.csv) is also available directly. Shortlisting uses both surnames and a date tolerance of one day. It is deliberately incomplete. Use the UFCStats date and exact alphabetical A/B names in the forecast file, the precise event ticker, ticker and ESPN ID. Never select contracts by settlement, price move or whether a trade would win. Preserve exclusions and report the fraction of eligible fights mapped. Review identity collisions, cancellations and missing archives before interpreting any result.

| Series | YES target |
|---|---|
| KXUFCFIGHT | a or b |
| KXUFCMOV | a_sub, a_ko, a_decision or b equivalents |
| KXUFCMOF | sub, ko, decision |
| KXUFCDISTANCE | distance |
| KXUFCVICROUND | a_round_2 or corresponding side and future round |
| KXUFCROUNDS | round_2 or corresponding future round |

Supply UTC timestamps with offsets in available_1 through available_4 for when complete stats were actually received. Leave unknown fields empty. Strict mode excludes missing receipt times and all PBP proxies. Default scenarios assume stats by the next round start and ESPN wallclock as the event time. Late publication and subsequent revisions can make these scenarios optimistic.

```sh
python scripts/ufc_inplay.py replay --download --prints
python scripts/ufc_inplay.py replay --strict --order 2
python scripts/ufc_dashboard.py --open
```

Each run replaces data/scenarios.json and data/coverage.json. Compare runs by saving those outputs separately. Minute-close quotes expire after 59 seconds. Positive volume proxies liquidity and cannot establish queue position, available depth, suspensions or fills at any second. Trade prints alone cannot establish the executable spread. **Never infer a ten-second advantage from minute bars.**

The grid uses 0, 5, 10, 15, 20, 30, 45, 60 and 90 seconds total additional delay. Budget broadcast, publication, inference and network time together without double-counting recorded latency. Order delay is capped at total delay. Decision time precedes arrival by that amount. A changing quote can reject the hypothetical order. The comparison samples the first eligible quote per fight and ticker independently of the trading decision. The market baseline is midpoint. The informed forecast averages model and midpoint. One YES contract per fight per experiment, ask plus one cent and a five-point minimum net edge keep hypothetical exposure below $1. Experiments are independent and cannot be added into one portfolio.

The [July 2026 general fee schedule](https://kalshi.com/docs/kalshi-fee-schedule.pdf) gives the one-contract taker fee as 0.07 × price × (1 − price), rounded up to a cent. Verify effective series terms for each period before financial interpretation. ROI divides net P&L by debit including fees. Drawdown follows entry order. Net P&L and paired forecast errors use 3,000 event-day block resamples. Negative paired error favors the model. Intervals are descriptive, with no multiple-comparison adjustment. No positive finding is claimed.

## Capture and inspect read-only feeds

```sh
python scripts/ufc_inplay.py snapshot TICKER --ids EVENT_ID,FIGHT_ID,ATHLETE_ID --count 60 --interval 3
python scripts/ufc_inplay.py replay --depth --strict
```

Replace the placeholders with public identifiers. Omit --ids for Kalshi alone. The dashboard can inspect data/snapshot.json or monitor the selected file in compatible browsers. Receipt age and HTTP latency are separate from broadcast latency. The order-book scenario uses a five-second maximum age, requires a prior active status and derives YES asks from the complementary NO bid and displayed size. See [order-book definitions](https://docs.kalshi.com/api-reference/market/get-market-orderbook). Account for gaps between snapshots. Capture is independent of settlement and does not transmit an order. ESPN statistics reliability still needs live measurement across several cards.

Traditional sportsbook prices are excluded from all exchange metrics. [The Odds API MMA feed](https://the-odds-api.com/sports/mma-ufc-odds.html) lists live and upcoming events and paid historical coverage. Its [bookmaker list](https://the-odds-api.com/sports-odds-data/bookmaker-apis.html) includes DraftKings, FanDuel, BetMGM, Caesars and Pinnacle with plan and regional differences. Availability of precise in-round markets needs verification. No subscription was purchased.

## Authorized footage and QA

```sh
python scripts/ufc_vision.py data/clip.mp4 --boxes 20 40 100 200 400 50 100 200
python scripts/ufc_dashboard.py --open
```

Replace both x y width height regions with the actual first-frame boxes. Use camera:0 with --max-frames for a bounded authorized camera capture. The OpenCV tracker uses local optical flow. Reinitialize on a new clip after camera cuts or identity loss. Camera motion can contaminate activity. No automatic fatigue estimate is validated. Optional --pose expects a local raw YOLO COCO pose ONNX model with shape [1,56,N] and 640-square input. Optional --model expects a 224-square RGB classifier returning 14 probabilities in [LABELS order](scripts/ufc_vision.py). Smoothed predictions below threshold default to unknown. Only synthetic tracking and camera cuts were verified.

To review a clip beside each fighter's pre-fight history and the clock model, export the context and then a new annotated AVI. The boxes are the same two first-frame regions and `--seconds` is the active fight time at the first frame.

```sh
python scripts/ufc_context.py --date 2026-01-24 --a 'Justin Gaethje' --b 'Paddy Pimblett'
python scripts/ufc_monitor.py data/clip.mp4 --boxes 20 40 100 200 400 50 100 200 --context data/context.json --seconds 60 --output data/review.avi
```

Leave out --output for an interactive window. Only the AVI export has been run, on a synthetic clip. The dashboard has a similar motion panel for a camera or local video. Motion is measured in the two regions and never changes a probability.

Select a constant-rate local clip and the matching data/tracks.json, step frames and export reviewed annotations. The separate command `python -m scripts.ufc_clip data/clip-model data/clip.mp4 data/annotations.json` needs the clip extra and licensed local [Xenova CLIP files](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/main/onnx), including tokenizer.json and onnx/{text,vision}_model_quantized.onnx. It scores one reviewed label per frame and reports class support and recall. Neither CLIP inference nor a UFC classifier was validated. The [BJJ dataset](https://huggingface.co/datasets/carlosj934/BJJ_Positions_Submissions) lists one sample. It was excluded. No third-party grappling weights were imported. Additional models need licensing review and held-out fights, not random adjacent frames. MediaPipe and ByteTrack remain alternative pose and association approaches. Temporal convolutions, VideoMAE and other video transformers require adequate labeled clips. No vision output influences the forecast.

```sh
python -m pytest -q
ruff check .
ruff format --check .
python scripts/ufc_dashboard.py
node dashboard/smoke.cjs
```

The Node harness checks UI state and simulated inputs. It does not validate browser layout. Network access, actual order-book history, reliable publication times and authorized annotations are still needed for a production claim.
