# Ringside · UFC research workstation

**Paper research only.** The frozen winner test lost money and the market midpoint predicted better. Video remains experimental and cannot change rankings. The site, pick history and workflows stay separate.

## Website and training

[Replay three fights on the website](https://nojanpourjafar.github.io/ufc-analyzer/ringside.html). Move the cursor, jump rounds or play at 1×, 10× or 30×. The public archive shows recorded durations. The model receives only the history through each cursor position. The website contains no private video, review data, account connections or live quotes.

After collecting the UFCStats files and both ESPN seasons, run the full statistical training locally. `.venv/bin/python` below is the same as `python` once the venv is activated.

```sh
.venv/bin/python scripts/ufc_inplay.py fetch      # raw UFCStats CSVs, needed first
.venv/bin/python scripts/ufc_inplay.py espn 2025  # minutes each, progress prints to stderr
.venv/bin/python scripts/ufc_inplay.py espn 2026
.venv/bin/python -u scripts/ufc_inplay.py train-all
.venv/bin/python -m scripts.ufc_replay_page
```

The first command prints live results for four regularization settings in each season from 2010 through 2025. Each fit uses earlier seasons only. The original 2024–25 selection rule remains fixed. The round, clock and ESPN models refit in sequence. This replaces their local weights and reports. The second command explicitly rebuilds the static replay after training. Ordinary card updates preserve this page. The model code lives on the [research branch](https://github.com/nojanpourjafar/ufc-analyzer/tree/inplay-round-model).

## Run Ringside

From the prepared project root, start the five-round Gaethje–Pimblett replay with one command.

```sh
.venv/bin/python scripts/ufc_ringside.py --open
```

Select Play at 30× or press +60 s eight times. The first completed-round forecast appears at +440 s. A is Justin Gaethje, B is Paddy Pimblett. Compare likelihood and value separately. Round 2 starts with B at 62.2%, which can still be overpriced. The monitor binds to loopback. Stop with Ctrl-C.

```sh
.venv/bin/python scripts/ufc_ringside.py --live --open
.venv/bin/python scripts/ufc_ringside.py --live 600057024/401836543 --open
.venv/bin/python scripts/ufc_ringside.py --replay 600057025/401836550 --open
```

The first live command requires a unique active 2026 ESPN bout. The second demonstrates the public feeds for a **completed** fight and must abstain. Replace EVENT/FIGHT with the ESPN event and competition IDs to select a bout. The 2027 holdout is locked. Startup requires ESPN metadata for live mode and local history for both modes. See Reproduce and Public feeds below for a fresh clone.

- A/B follow alphabetical order. Live history conservatively excludes the previous UTC date to avoid importing the same local card. Newcomers and unmatched names receive debut priors. During round one only Elo and clock/event risks are available. Live cumulative stats are differenced at breaks and released after the next start. A missed break can prevent later rankings. The estimates stay conditional on the latest completed round.
- Live ranking requires an active round, complete earlier rounds, a favorite at 55% or more, and fresh ESPN plays, both stats feeds and Kalshi responses within five seconds. Only matching open winner YES contracts with positive size qualify. Likelihood sorts by probability. Value requires at least five percentage points over ask plus a cent and the estimated fee. This extra confidence filter is a dashboard decision, outside the frozen experiment.
- A feed failure suppresses live rankings while other panels continue. Feed age includes HTTP Date/Age. Last-play age measures the latest event. Neither measures the broadcast delay. Polling waits two seconds between batches and the screen refreshes each second. Five completed-fight polls gave median response times of 119 ms for plays, 109/118 ms for stats and 79 ms for Kalshi. No simultaneously active fight and market were observed.
- Replay uses the same state and ranking functions. It releases UFCStats at the next ESPN round start and uses closed minute bars. Only already revealed inputs are scored. Actual publication delays, retrospective corrections, suspensions and fills are unknown. Footage has its own controls. Align it manually.

## Feedback and video pilot

Choose an authorized local file or camera in Ringside. For an older fight use `.venv/bin/python scripts/ufc_ringside.py --review 600055376/401806336 --open`. Camera mode does not record. Keep an independently authorized, synchronized copy with the displayed filename if reusing those marks. Loopback frame and label requests stay on this Mac. Public data calls are GET only.

Press **P** at the onset of a possible submission. Mark an actual attempt separately with **1** rear naked choke, **2** guillotine, **3** armbar, **4** triangle or **5** other. **A/B** assigns the fighter on this tab's newest saved mark (after a page reload, mark a moment first), **F** rejects a false alarm for both labels, **U** removes the mark it saved, by id, so two open tabs never undo each other. Saves and undos run in the order pressed. **S/C/W** mark striking, control and leader, followed by side. **G/M/H/D/K/E** label guard, mount, half guard, side control, back control or standing. Marks include fight ID, video basename, media seconds and receipt time in `data/feedback.json`. Next review seeks to a queued moment for this file.

Supply at least **eight distinct, complete, authorized fights** for a pilot. Use four through 2025 for training and four fully reviewed 2026 fights for testing. In each group include two with threats and attempts and two without, spanning both fighter sides, stand-up and ground exchanges. Mark every onset once, include explicit false alarms, and label both sides and multiple positions for those optional classifiers. Eight is a workflow pilot, insufficient for reliable performance claims.

Use one constant-frame-rate H.264 MP4 per fight under `data/videos/`, preferably 720p. Create `data/videos/index.json` as an array. This **synthetic schema example** has illustrative media offsets only. Measure each [start,end) in seconds from the actual file. Use the canonical ESPN ID with /competitions/ and set continuous only for unedited rounds. Use reviewed only after complete manual review. Never relabel an old recording as a new fight or split the same fight across cohorts.

```json
[{"fight":"EXAMPLE","video":"example.mp4","year":2025,"rounds":[[12,312],[373,520]],"continuous":true,"reviewed":false}]
```

```sh
.venv/bin/python -m scripts.ufc_feedback scan
.venv/bin/python -m scripts.ufc_feedback train
```

Run scan again after training and restart the monitor to load the model. Scan queues pre-2026 ESPN attempt neighborhoods and uncertain model windows. Without either source, start with manual marks. Training uses three causal samples at 1 Hz and pooled [MobileNet v2](https://github.com/onnx/models/blob/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx) features with class centroids. On a fresh machine save that ONNX file as `data/mobilenet.onnx` (SHA-256 `c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f`, [repository license Apache 2.0](https://github.com/onnx/models/blob/main/LICENSE)). Weak ESPN attempts contribute at most 10% of the positive attempt centroid. Threats require trusted labels. Scores are uncalibrated whole-frame associations. Fighter identity through camera cuts is unverified.

`data/vision_report.json` compares warnings to a 30-second periodic baseline by whole reviewed fight. A score of 0.5 triggers a warning with a 10-second cooldown. Each warning can match one onset 0–10 seconds later in the same round. Report precision, recall, false alarms per round and median lead time separately for possible and attempted submissions. No authorized clips or trusted marks were available. Only the pipeline ran on synthetic frames, with median warm extraction of 8.25 ms over 14 samples. Never feed these outputs into paper probabilities without an independent held-out improvement.

## Official UFC viewing references

Search results identified these full-fight uploads on UFC's verified channel. No explicit reuse license was verified for any of the eight. Treat each as viewing only under [YouTube terms](https://www.youtube.com/t/terms) and [license guidance](https://support.google.com/youtube/answer/2797468). No videos were downloaded. Check availability in your region. ESPN offsets are elapsed wall time after that round started, including pauses. They are **not** player timestamps. A missing attempt record does not establish a negative label.

| Fight on UFC YouTube | ESPN event/competition | ESPN attempt offset |
|---|---|---|
| [Dvalishvili–O'Malley 2](https://www.youtube.com/watch?v=vmhY-qvIvvI) | 600053672/401766387 | R3 +4m33s |
| [Oliveira–Gamrot](https://www.youtube.com/watch?v=L4tww4sNdm0) | 600055376/401806336 | R2 +2m38s |
| [Procházka–Rountree](https://www.youtube.com/watch?v=cDP604urgHg) | 600054473/401804714 | None recorded |
| [Lopes–Silva](https://www.youtube.com/watch?v=0FlMvfWELZ8) | 600053664/401766298 | None recorded |
| [Volkanovski–Lopes 2](https://www.youtube.com/watch?v=Wn6Q1xnIW0w) | 600057025/401836550 | R2 +4m27s |
| [Gamrot–Ribovics](https://www.youtube.com/watch?v=1UvtIoOk6N8) | 600058745/401863176 | R2 +4m05s |
| [Strickland–Hernandez](https://www.youtube.com/watch?v=kQ8NRlPTML0) | 600057329/401838301 | None recorded |
| [Evloev–Murphy](https://www.youtube.com/watch?v=YtjBjqf7ZGk) | 600057365/401838357 | None recorded |

Other sources checked include [Grapple Flows](https://github.com/grapple-flows/bjj-data) (CC BY 4.0 reference vocabulary, no footage), [MMA-82](https://huggingface.co/datasets/lpynow/MMA-82) (gated noncommercial research/education terms, no access requested), [RNCV](https://github.com/NathanielBierig/RNCV) (derived data, no video rights supplied) and [MMA Fight – Official media day](https://commons.wikimedia.org/wiki/File:TUF_18_Finale_Media_Day_with_Raquel_Pennington.webm) (CC BY 3.0, interview footage). None supplied complete licensed fight video for this experiment.

## Standalone offline dashboard

Run from the repository root with Python 3.10 or later.

```sh
python3 scripts/ufc_dashboard.py --open
```

The dashboard builds a standalone file at `data/dashboard.html`. It needs no server, account, API key or package install. The bundled forecasts cover 373 fights and 706 completed-round observations. The synthetic demo is labeled. Use Back, Play and Next to reveal successive confirmed round observations. Some fights have only one eligible observation. The probability trajectory is a model change, not a measured physical momentum signal. The 2026 performance panel describes the cohort, not confidence bounds on an individual forecast.

## Reproduce

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,vision]' 'opencv-python-headless<5'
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

## Frozen winner experiment · 2026 retrospective

Collected 571 ESPN bouts in 2025 and 595 in 2026, with plays for 414 and 594. The PBP model used 343 training and 514 test fights. Its 60-second submission Brier was 0.01644 versus 0.01591 for the constant training rate. Treat it as experimental. The separate clock model scored 0.01577 versus 0.01582 on its own sample. The cohorts differ.

Across 13,211 Kalshi contracts and 12,536 provisional candidate rows, both YES clauses, paired labels, date and unique ESPN matchup matched **269 of 373** forecast fights (72.1%). The winner-only audit used no outcomes to select contracts. There were 538 tickers with 10,506 bars. Five matched ESPN dates differed by one day. Other series remain outside this test.

The protocol was frozen locally in DECISIONS.md before replay. Score the first eligible quote per ticker against midpoint and enter at most one YES per fight in timestamp then ticker order. Use 15 seconds total delay including two seconds for arrival. Require five points after a one-cent buffer and general taker fee. Volume must be positive and the most recent closed bar at most 59 seconds old. The [series metadata](https://external-api.kalshi.com/trade-api/v2/series/KXUFCFIGHT) returned quadratic multiplier 1. Historical fee treatment remains an assumption.

| Measure | Estimate | 95% event-day interval |
|---|---:|---:|
| Model Brier | 0.2026 | 0.1843 to 0.2205 |
| Midpoint Brier | 0.1802 | 0.1605 to 0.1999 |
| Paired Brier difference | +0.0224 | +0.0035 to +0.0421 |
| Model log loss | 0.5900 | 0.5474 to 0.6315 |
| Midpoint log loss | 0.5330 | 0.4876 to 0.5780 |
| Paired log loss difference | +0.0570 | +0.0140 to +0.1022 |
| Paper net on $77.23 debit | −$5.23 | −$15.34 to +$5.51 |
| Paper return after costs | −6.77% | −20.26% to +6.90% |

There were 532 comparisons across 266 fights, 41 event days and 196 hypothetical entries. Positive loss differences favor the market. We resampled whole event days 3,000 times with seed 42 and omitted zero-debit samples from ROI. All nine delays showed negative net. The predeclared minimum was 100 eligible fights, 20 days and 50 entries plus strict confirmation and favorable intervals on net and Brier difference. **No edge demonstrated.** Strict replay has no recorded round-stat receipts, so it saves the exclusion audit and an empty scenario and exits with a missing-data error. Its accuracy and return are undefined. The test does not measure live dashboard performance.

## Public feeds and replay

These commands require outbound HTTPS. They only issue unsigned GET requests. No exchange credentials or paid data are required for these paths. Live in-bout behavior still needs an active card. The archive stops new requests below 13 GiB free to reserve 12 GiB plus write space.

```sh
python scripts/ufc_inplay.py espn 2025
python scripts/ufc_inplay.py espn 2026
python scripts/ufc_inplay.py catalog
python scripts/ufc_inplay.py pbp
python scripts/ufc_inplay.py candidates
python scripts/ufc_inplay.py winners
cp -n data/winners.csv data/contracts.csv
```

ESPN's event wallclock anchors play-by-play. Pauses stop active time. Recent event counts decay over 45 wall seconds. Actor attribution is unreliable, so the play model estimates either-fighter submission. No completed competitor totals feed historical scoring. The play model requires distinct positive and negative training fights and writes separate artifacts under data. Missing records block the experiment. Use `--refresh` with espn or catalog to revisit mutable cached responses. API cutoff, archived and current catalogs, page cursors, retries and Retry-After handling are in [inplay_data.py](ufc_analyzer/inplay_data.py). Raw payloads are in data/archive.sqlite. See [Kalshi historical data](https://docs.kalshi.com/getting_started/historical_data) and [trade prints](https://docs.kalshi.com/api-reference/historical/get-historical-trades).

The winners command verifies paired clauses into data/winners.csv and logs exclusions in data/exclusions.json. The copy preserves any existing manual data/contracts.csv. Check that file before replay. For other series review data/candidates.csv against exact wording manually before inspecting outcomes. The [header](examples/contracts.csv) is also available directly. Shortlisting uses both surnames and a date tolerance of one day. It is deliberately incomplete. Use the UFCStats date and exact alphabetical A/B names in the forecast file, the precise event ticker, ticker and ESPN ID. Never select contracts by settlement, price move or whether a trade would win. Preserve exclusions and report the fraction of eligible fights mapped. Review identity collisions, cancellations and missing archives before interpreting any result.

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
python scripts/ufc_inplay.py replay --download --order 2
python scripts/ufc_inplay.py replay --strict --order 2
python scripts/ufc_dashboard.py --open
```

Normal runs write data/scenarios.json and data/coverage.json. Strict runs append _strict before .json and depth runs add _depth before the strict suffix. Rerunning a mode replaces its files. Minute-close quotes expire after 59 seconds. Positive volume proxies liquidity and cannot establish queue position, available depth, suspensions or fills at any second. Trade prints alone cannot establish the executable spread. **Never infer a ten-second advantage from minute bars.**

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

An interactive window requires GUI-enabled OpenCV. For the headless wheel use the browser for review. Only the AVI export has been run, on a synthetic clip. The dashboard has a similar motion panel for a camera or local video. Motion is measured in the two regions and never changes a probability.

Select a constant-rate local clip and the matching data/tracks.json, step frames and export reviewed annotations. The separate command `python -m scripts.ufc_clip data/clip-model data/clip.mp4 data/annotations.json` needs the clip extra and licensed local [Xenova CLIP files](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/main/onnx), including tokenizer.json and onnx/{text,vision}_model_quantized.onnx. It scores one reviewed label per frame and reports class support and recall. Neither CLIP inference nor a UFC classifier was validated. The [BJJ dataset](https://huggingface.co/datasets/carlosj934/BJJ_Positions_Submissions) lists one sample. It was excluded. No third-party grappling weights were imported. Additional models need licensing review and held-out fights, not random adjacent frames. MediaPipe and ByteTrack remain alternative pose and association approaches. Temporal convolutions, VideoMAE and other video transformers require adequate labeled clips. No vision output influences the forecast.

```sh
python -m pytest -q
ruff check .
ruff format --check .
python scripts/ufc_dashboard.py
node dashboard/smoke.cjs
```

The Node harness checks UI state and simulated inputs. It does not validate browser layout. A separate headless browser check confirmed both ranking rows at desktop size and no horizontal overflow at 390 px. Order-book history, publication times and authorized annotations are still missing.

## Fight vision

Video reading is experimental and untrained. Nothing here passes a gate yet; see `docs/MODEL_CARD.md`.

The README fight-vision GIF is made with `python -m scripts.ufc_clip_demo 401867610 1208 1216` (needs the registered footage). Replay links accept a moment, such as `ringside#t=R1-2:30` or `#t=150`; a moment past the end of the fight is ignored.

**Label.** Footage stays under `data/videos/` and never leaves this Mac. Start the 3-second window labeler:

```sh
.venv/bin/python -m scripts.ufc_ringside --contact --open
```

Saves go to `data/labels/contact.jsonl`, the real label file. To try the labeler (a demo, say) without touching it, point it at a scratch file: `UFC_CONTACT_LABELS=/tmp/demo-contact.jsonl .venv/bin/python -m scripts.ufc_ringside --contact --open`.

Keys: position **A** apart, **C** clinch, **G** ground, **B** back, **S** scramble. Control **1** fighter A, **2** fighter B, **3** none, **4** unclear. A and B are the fighters as first seen, left and right. **X** marks a submission as possible, **F** a false alarm; after X, **Q**/**W** pick the attacker and **5** choke, **6** arm lock, **7** leg lock, **8** other. **Enter** saves, **Space** plays, **R** replays, **U** undoes the last save. Labels go to `data/labels/contact.jsonl`.

Windows are ordered by likely contact across all fights, the next clip is preloaded, and a progress line shows the distance to the pilot minimums. **L** repeats the previous label. About 10% of windows return blind so the labeler's own consistency can be measured. Every write is locked and validated. Check progress and what to label next at any time, read-only:

```sh
.venv/bin/python -m scripts.ufc_label_status [--json]
```

It prints counts against the minimums, the fights that would reach them soonest, blind-repeat consistency once there are 10 pairs, and an hours-left estimate from your saved pace.

**Ringside prices and paper trading.** KO and submission prices per fighter come from stored Kalshi method markets; collect them for archived fights with `.venv/bin/python scripts/ufc_inplay.py methods [--since YYYY-MM-DD] [--limit N]`. A fight with no stored price shows "no quote yet" or "no method market for this fight". Paper positions settle per contract at what Kalshi paid (a tie or no contest pays 50c on both sides); a cancelled fight stays unsettled. The server accepts settlement only by POST, from a matching Host and Origin on loopback.

**Retrain.** From the project root, after a labeling session. Each step reads the previous one's output:

```sh
for f in $(.venv/bin/python -c "from ufc_analyzer.vision.dataset import INDEX, load_index; print(' '.join(i['fight_id'] for i in load_index(INDEX)))"); do
  .venv/bin/python scripts/ufc_fightvision.py cache "$f"    # pose + contact tracks, once per tracker version
done
.venv/bin/python -m scripts.ufc_windows                      # 3-second windows with round, clock and labels
.venv/bin/python -m scripts.ufc_train_position               # position and control model + G1/G2 report
.venv/bin/python -m scripts.ufc_windows --model data/models/position/<version>
.venv/bin/python -m scripts.ufc_danger                       # submission danger + G3 report (G3 has no result yet)
.venv/bin/python -m scripts.ufc_fight_state                  # win chances + G4 report
.venv/bin/python -m scripts.ufc_reproduce --ran-by "Your Name" # G5: rerun every configured report
.venv/bin/python -m scripts.ufc_proof                        # local accuracy page from the saved reports (serves on port 8770)
```

Gate verdicts require the pilot minimums and complete held-out scoring: a verdict is withheld if any held-out window is unscored, audit labels never train, scores are out-of-fold only, and windows with unreadable or non-finite features abstain. G5 requires a named runner other than the commit author. Add `UFC_FULL=1` to the test command to make a missing video decoder a failure.

**Docs.** `docs/MODEL_CARD.md` (inputs, gates, status), `docs/DATASET.md` (footage, labels, splits, seeds), `docs/LICENSES.md` (pose models, packages, footage).
