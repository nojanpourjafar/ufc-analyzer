# Ringside · UFC research workstation

**Paper research only.** The frozen winner test lost money and the market midpoint predicted better. Video remains experimental and cannot change rankings. The site, pick history and workflows stay separate.

## Website and training

[Replay three fights on the website](https://nojanpourjafar.github.io/ufc-analyzer/ringside.html). Move the cursor, jump rounds or play at 1×, 10× or 30×. The public archive shows recorded durations. The model receives only the history through each cursor position. The website contains no private video, review data, account connections or live quotes.

After collecting the UFCStats files, the pre-fight tables and both ESPN seasons, run the full statistical training locally. `.venv/bin/python` below is the same as `python` once the venv is activated.

```sh
.venv/bin/python scripts/ufc_inplay.py fetch      # raw UFCStats CSVs, needed first
.venv/bin/python scripts/ufc_fetch.py             # pre-fight tables, which the winner model also reads
.venv/bin/python scripts/ufc_inplay.py espn 2025  # minutes each, progress prints to stderr
.venv/bin/python scripts/ufc_inplay.py espn 2026
.venv/bin/python -u scripts/ufc_inplay.py train-all
.venv/bin/python -m scripts.ufc_replay_page
```

`train-all` prints live results for four regularization settings in each season from 2010 through 2025. Each fit uses earlier seasons only. The original 2024–25 selection rule remains fixed. The round, clock and ESPN models refit in sequence. This replaces their local weights and reports. The last command explicitly rebuilds the static replay after training. Ordinary card updates preserve this page. The model code lives on the [research branch](https://github.com/nojanpourjafar/ufc-analyzer/tree/inplay-round-model).

## Run Ringside

From the prepared project root, start the five-round Gaethje–Pimblett replay with one command.

```sh
.venv/bin/python scripts/ufc_ringside.py --open
```

Select Play at 30× or press +60 s eight times. The first completed-round forecast appears at +440 s. A is Justin Gaethje, B is Paddy Pimblett. Compare likelihood and value separately. Round 2 starts with B at 49.8% (the earlier model said 62.2%). Either can be mispriced. The monitor binds to loopback. Stop with Ctrl-C.

```sh
.venv/bin/python scripts/ufc_ringside.py --live --open
.venv/bin/python scripts/ufc_ringside.py --live 600057024/401836543 --open
.venv/bin/python scripts/ufc_ringside.py --replay 600057025/401836550 --open
```

The first live command requires a unique active 2026 ESPN bout. The second demonstrates the public feeds for a **completed** fight and must abstain. Replace EVENT/FIGHT with the ESPN event and competition IDs to select a bout. The 2027 holdout is locked. Startup requires ESPN metadata for live mode and local history for both modes. See Reproduce and Public feeds below for a fresh clone.

- A/B follow alphabetical order. Live history conservatively excludes the previous UTC date to avoid importing the same local card. Newcomers and unmatched names receive debut priors. Live mode also switches to the earlier winner model for a name without a recorded UFC fight, since it could be a veteran under another spelling. True debutants get the earlier model too. During round one only Elo and clock/event risks are available. Live cumulative stats are differenced at breaks and released after the next start. A missed break can prevent later rankings. The estimates stay conditional on the latest completed round.
- Live ranking requires an active round, complete earlier rounds, a favorite at 55% or more, and fresh ESPN plays, both stats feeds and Kalshi responses within five seconds. Only matching open winner YES contracts with positive size qualify. Likelihood sorts by probability. Value requires at least five percentage points over ask plus a cent and the estimated fee. This extra confidence filter is a dashboard decision, outside the frozen experiment.
- A feed failure suppresses live rankings while other panels continue. Feed age includes HTTP Date/Age. Last-play age measures the latest event. Neither measures the broadcast delay. Polling waits two seconds between batches and the screen refreshes each second. No simultaneously active fight and market have been observed.
- Replay uses the same state and ranking functions. It releases UFCStats at the next ESPN round start and uses closed minute bars. Only already revealed inputs are scored. Actual publication delays, retrospective corrections, suspensions and fills are unknown. Footage has its own controls. Align it manually.

## Feedback and video pilot

Choose an authorized local file or camera in Ringside. For an older fight use `.venv/bin/python scripts/ufc_ringside.py --review 600055376/401806336 --open`. Camera mode does not record. Keep an independently authorized, synchronized copy with the displayed filename if reusing those marks. Loopback frame and label requests stay on this Mac. Public data calls are GET only. Every local server answers only requests whose Host and Origin are its own loopback address (a POST without an Origin, or a cross-site fetch, gets 403), limits the request body, and sends `X-Content-Type-Options: nosniff`.

Press **U** at the onset of a possible submission. **1** or **2** assigns fighter A or B to this tab's newest saved mark (after a page reload, mark a moment first), **T** steps through the type (rear naked choke, guillotine, armbar, triangle, other), **X** rejects a false alarm, **Z** removes the mark this tab saved, by id, so two open tabs never undo each other. Saves and undos run in the order pressed. **M** saves a moment, **E** the finish and **Q** opens the review queue for this file. Marks include fight ID, video basename, media seconds and receipt time, in `data/feedback.json` (`data/index_feedback.jsonl` for indexed fights). Position and control labels are made in the contact labeler below, not here.

The pilot is the eight authorized fights indexed in `data/videos/index.json`. Perception is scored leave-one-whole-fight-out, with fights sharing a fighter held out together (`docs/DATASET.md`); eight is a workflow pilot, insufficient for reliable performance claims. Include fights with and without submission attempts, both fighter sides, stand-up and ground exchanges. Mark every onset once and include explicit false alarms.

Use one constant-frame-rate H.264 MP4 per fight under `data/videos/`, preferably 720p. Register each with `.venv/bin/python scripts/ufc_fightvision.py add VIDEO --fight ESPN_ID --date YYYY-MM-DD --athletes ID_A ID_B --source TEXT --license TEXT [--offset SECONDS]`, which writes `data/videos/index.json`, an array. Fights dated 2027 or later are refused. The loader needs `path`, `fight_id`, `date`, `source`, `license`, two distinct `athlete_ids` and a `start_offset`; `add` writes only those; add `names`, `boxes` (first-frame boxes for A and B) and `live` ([start,end) seconds of live action in the file, measured from the actual file) by hand, which Ringside and `ufc_fightvision.py cache` need. This **synthetic schema example** has illustrative values only:

```json
[{"path":"example.mp4","fight_id":"0","date":"2025-01-01","athlete_ids":["1","2"],"source":"supplied by owner","license":"local use only","start_offset":0,"names":["Fighter A","Fighter B"],"boxes":[[10,10,80,200],[120,10,80,200]],"live":[[12,312],[373,520]]}]
```

Never relabel an old recording as a new fight or split the same fight across cohorts. The loader also refuses a fight id that looks like a path, a repeated fight id or a repeated video file. Each entry is tied to its file's SHA-256; if you replace the footage, marks and labels made on the old file are skipped (see Fight vision).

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
python scripts/ufc_fetch.py
python scripts/ufc_inplay.py train
python scripts/ufc_inplay.py clock
python scripts/ufc_inplay.py score examples/round.json
python scripts/ufc_dashboard.py --open
```

The [pinned source](https://github.com/Greco1899/scrape_ufc_stats/tree/32a944381ee622963a979cc40fa6a9c12d401f4e) contains raw results, event dates and individual rounds. The three SHA-256 digests are in [inplay_report.json](inplay_report.json). Daily upstream changes will not alter this snapshot. The aggregated pre-fight tables from `ufc_fetch.py` cannot reproduce it, and they are not pinned: a later fetch can move the pre-fight input slightly. Training refreshes the weights and local replay rows. The dashboard prefers local rows to the bundled forecast snapshot. Keep the raw CSVs, SQLite files, videos, model downloads and annotations in ignored `data/`.

The score input uses two six-element priors in this order — Elo, smoothed win rate, submission wins and losses, knockout wins and losses. Use 1500 at debut, K=32, (wins+2)/(bouts+4) and (method count+1)/(bouts+6). For each completed round supply seven A-minus-B differences in order — knockdowns, significant strikes landed and attempted, takedowns landed and attempted, submission attempts and control seconds. Use scheduled total 3 or 5. For clock-only scoring replace rounds with `"seconds": 135` for active elapsed time. The example is synthetic. Those inputs select the earlier winner model, and the output says so under `model`. For the combined model add `"pre"`, the pre-fight model's logit for the first fighter, and `"round_stats"`, per round and fighter the twelve totals in `inplay_rounds.STATS` order. No final duration, outcome, settlement or closing odds are accepted as predictors.

## Winner model

Since 2026-12-24 the winner forecast after a completed round uses the combined model: the 22 round and history inputs, the pre-fight model's logit, shares of strikes and control, the change from the first to the latest round, and a scorecard estimate learned from earlier decision fights (ridge 50, fixed on 2010–2021). Submission, KO and timing models keep their inputs and settings. Their joint probabilities move only because they are split from the new winner number. Before the first break the screen still shows Elo.

When the combined model lacks an input it does not fill in zeros. It uses the earlier 22-input model and names the reason in the state under `model`: no pre-fight forecast (unknown or ambiguous name, or missing `ufc_fetch.py` tables), or round strike detail missing (a feed field absent, or head, body and leg not adding up to the landed total). Live stats that show no strike thrown by either fighter in a round are treated as not yet updated. `state.model.history_through` is the last card the pre-fight fit read, so run `ufc_fetch.py` before a live card. The static replay export marks frames from the earlier model.

**Pre-fight input changed on 2026-12-25.** The combined winner weights were refitted on the new pre-fight model's logit (same rows, years before 2026). On 2010–2021, new against old logit inside the combined model, 7,095 rows: Brier 0.1698 → 0.1691, difference −0.0007 [−0.0014, +0.0001]; log loss −0.0016 [−0.0035, +0.0002]. No clear gain overall. One check on 2022–2025 (`scripts/ufc_prior_study.py --final`): Brier 0.1695 → 0.1688, log loss −0.0015 [−0.0042, +0.0014]; 2026: 0.1780 → 0.1779. It is not worse, but this is not a shown gain. I kept it so the site and the live model share one pre-fight model. The table below uses the new logit.

| Winner model against the earlier one, rows after completed rounds | Brier | Log loss difference, 95% event-day interval |
|---|---:|---:|
| 2022–2025 (third look) | 0.1766 → 0.1688 | −0.0195 [−0.0279, −0.0109] |
| 2026, all 706 rows (retrospective) | 0.1894 → 0.1779 | −0.0287 [−0.0496, −0.0098] |
| 266 Kalshi fights, 532 rows, 15 s delay (retrospective) | 0.2026 → 0.1954 (midpoint 0.1802) | against the midpoint: +0.0401 [+0.0021, +0.0784] |

**Kalshi is still better.** On the same 532 rows the Brier gap to the midpoint is +0.0151 [−0.0018, +0.0319]. The paper result was +$0.64 [−8.41, +10.38] on 183 entries, which cannot be told apart from zero. These years had all been looked at before. **There is no evidence of an edge.**

- Most of the gain comes from the round features. The pre-fight logit adds −0.0068 log loss on 2022–2025, but its extra gain on 2026 is not shown (−0.0041 [−0.0152, +0.0070]).
- 2022–2025 had already been looked at once for each part, so only unseen fights are a clean test.
- The combined model is slightly under-confident on 2022–2025 (calibration error 0.015 → 0.023). It has not been recalibrated.
- The gain after rounds 3 and 4 alone is not shown on 2022–2025.

## Results and study design

The table below is the **earlier** winner model, as recorded. With the combined model the 2026 retrospective reads:

| Completed round | 2026 fights | Accuracy | Brier | Log loss | Six-outcome log loss |
|---|---:|---:|---:|---:|---:|
| 1 | 373 | 67.29% | 0.2051 | 0.5946 | 1.4449 |
| 2 | 286 | 77.62% | 0.1489 | 0.4513 | 0.9828 |
| 3 | 25 | 80.00% | 0.1375 | 0.4288 | 1.0544 |
| 4 | 22 | 81.82% | 0.1418 | 0.4374 | 0.8966 |

Earlier model:

| Completed round | 2026 fights | Accuracy | Brier | Log loss | Six-outcome log loss |
|---|---:|---:|---:|---:|---:|
| 1 | 373 | 65.42% | 0.2150 | 0.6186 | 1.4688 |
| 2 | 286 | 72.73% | 0.1599 | 0.4737 | 1.0052 |
| 3 | 25 | 80.00% | 0.1660 | 0.5048 | 1.1304 |
| 4 | 22 | 72.73% | 0.1675 | 0.5553 | 1.0145 |

The model trained on 11,164 observations in 5,903 fights before 2026. Later rounds are selected survivor populations. Third and fourth rounds have especially wide uncertainty. These results cannot establish whether markets were beaten.

- Fighter order is alphabetical. Ratings and histories update after the full date. Only standard three- and five-round bouts with a decisive outcome in the supported method classes enter training. Draws, no contests, disqualifications and unusual schedules make this a conditional forecast. The source join excluded 27 results with missing event date matches. Missing or ambiguous round rows stop the prefix. Name collisions and retrospective stat corrections remain risks.
- A forecast requires confirmation of another round. The winner logit changes sign when corners swap. Conditional on the winner, a submission model and a KO model among remaining outcomes partition the six fighter-method outcomes. The timing head models conditional finish hazard given a non-decision, with remaining mass in the last round. Fighter-specific round pricing assumes the same timing distribution for either finisher. Decision is an imperfect distance proxy. Check technical decision and void rules before including contracts.
- Annual expanding folds predict 2024 and 2025 from earlier dates. Summed validation loss selects ridge strength 1 among 1, 5, 50 and 200. A separate comparison fitted through 2023 and calibrated on 2024 yielded 2025 log losses of 0.51351 for ridge, 0.51306 for Platt, 0.51710 for isotonic and 0.51568 for a two-ridge average. The selected model retains unscaled probabilities. No tuning used 2026 labels in this run. Because earlier sessions already inspected 2026, treat it as retrospective. Data from 2027 onward is excluded for a future prospective evaluation. No untouched future test has been scored.
- The [validation benchmark](benchmark_report.json) covers 714 observations from 370 fights in 2025. Brier scores were 0.17229 for ridge, 0.17615 for a unidirectional GRU and 0.20133 for a beta-binomial Elo and round-margin update. Run `python scripts/ufc_inplay.py benchmark` with optional `.[bench]` dependencies. The supplied run used CPU PyTorch 2.11. XGBoost, LightGBM and CatBoost were unavailable. The command records missing libraries and overwrites the benchmark report. No HMM or video transformer was trained.
- The [clock baseline](clock_report.json) uses 345,933 fifteen-second observations from 8,019 training fights and 22,392 observations from 533 fights in 2026. Submission Brier was 0.10087 versus 0.10246 for a constant training rate. Briers for a finish within 30 or 60 active seconds and this round were 0.02583, 0.04934 and 0.12867. These are separate binary regressions and can disagree across horizons. Longer bouts contribute more ticks. Durations determine at-risk membership and labels only. These results use no ESPN or video events.

## Frozen winner experiment · 2026 retrospective

This experiment was run with the earlier winner model and stays as recorded. `train` keeps that model's 2026 forecasts in `data/rounds_v1.json`; `replay` reads `data/rounds.json`, which now holds the combined model's, so copy the earlier file over it to rerun these numbers. The combined model's result on the same rows is under [Winner model](#winner-model).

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

## Record a fight night

For Saturday 16 January 2027 (first bout 17:00 Eastern). This saves the public ESPN and Kalshi feeds. It places no orders and needs no keys.

1. The day before, and again that afternoon, plug in the charger, join Wi-Fi and run:

   ```sh
   cd ~/Desktop/Projects/ufc-analyzer
   .venv/bin/python scripts/ufc_record.py --check
   ```

   The last line says `READY` or `NOT READY:` with what to fix. It takes under a minute. Read the `card:` line too: it must name the card you mean.
2. Any time that afternoon, start the recorder and leave the window open:

   ```sh
   cd ~/Desktop/Projects/ufc-analyzer
   caffeinate -is .venv/bin/python scripts/ufc_record.py
   ```

3. Keep the charger in and the **lid open** until the command returns, about 10 minutes after the last bout. A closed lid sleeps the Mac and loses that stretch.
4. While it runs: `WARNING: nothing received from ESPN` (or `Kalshi`) means check the Wi-Fi; if only one is named, that site is probably down and the other is still being saved. `PAUSED` means free some disk space. Leave it running in both cases. If the window closes or the Mac restarts, run step 2 again; it continues the same file. If it then says `cannot reach the schedule`, stop it with Ctrl-C and add `--event 600062421 --date 2027-01-16T22:00Z` to the command, which starts without the schedule.
5. The next morning:

   ```sh
   cd ~/Desktop/Projects/ufc-analyzer
   .venv/bin/python scripts/ufc_record_check.py data/recordings/card-600062421.sqlite
   ```

   It reports whether fighter statistics moved during rounds, how late they were, which plays could be put on a fighter, and any gaps. It scores no forecast.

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

The Node harness checks UI state and simulated inputs. It does not validate browser layout. Order-book history, publication times and authorized annotations are still missing.

## Fight vision

Video reading is experimental and untrained. Nothing here passes a gate yet; see `docs/MODEL_CARD.md`.

The README fight-vision GIF is made with `python -m scripts.ufc_clip_demo 401867610 1208 1216` (needs the registered footage). Replay links accept a moment, such as `ringside#t=R1-2:30` or `#t=150`; a moment past the end of the fight is ignored.

**Label.** Footage stays under `data/videos/` and never leaves this Mac. Start the 3-second window labeler:

```sh
.venv/bin/python -m scripts.ufc_ringside --contact --open
```

Saves go to `data/labels/contact.jsonl`, the real label file. To try the labeler (a demo, say) without touching it, point it at a scratch file: `UFC_CONTACT_LABELS=/tmp/demo-contact.jsonl .venv/bin/python -m scripts.ufc_ringside --contact --open`.

Keys: position **A** apart, **C** clinch, **G** ground, **B** back, **S** scramble. Control **1** fighter A, **2** fighter B, **3** none, **4** unclear. A and B are the fighters named on the video; A often starts on the right. **X** marks a submission as possible, **F** a false alarm; after X, **Q**/**W** pick the attacker and **5** choke, **6** arm lock, **7** leg lock, **8** other. **Enter** saves, **Space** plays, **R** replays, **U** undoes the last save. Labels go to `data/labels/contact.jsonl`.

Windows are ordered by likely contact across all fights, the next clip is preloaded, and a progress line shows the distance to the pilot minimums. **L** repeats the previous label. About 10% of the audit windows return blind, at least 40 answers after the original, so the labeler's own consistency can be measured. Every write is locked and validated; labels are read back through the same checks. A label made on footage that has since been replaced (its recorded SHA-256 no longer matches the index) is skipped, and the retrain commands say how many. **The labeler refuses to start** (`Not serving the labeling session: …`) if the frozen audit file `data/labels/audit.json` names footage that has changed or is missing from `data/videos/index.json`; the file stays frozen, so restore the original footage rather than editing it. `ufc_train_position` copies the label file and `audit.json` to `data/labels/backups/` once a day, under the same lock and via a temporary file, so an interrupted copy leaves nothing half-written; Ringside and the labeler take a similar locked copy of `data/index_feedback.jsonl` on start. Check progress and what to label next at any time, read-only:

```sh
.venv/bin/python -m scripts.ufc_label_status [--json]
```

It prints counts against the minimums, the fights that would reach them soonest, blind-repeat consistency once there are 10 pairs, and an hours-left estimate from your saved pace.

**Check identities after contact.** Run `.venv/bin/python -m scripts.ufc_ringside --exits --open` after building the pose caches. Each clip starts three seconds before separation and pauses on the first separate sample. Compare the A and B boxes with the names. Choose **C** correct, **S** swapped or **L** lost if a mark is missing or identity is unclear. **Space** plays or pauses, **R** replays, **Enter** saves and advances, and **U** undoes the latest answer. Reopen to resume. Cuts and gaps between samples do not count as exits.

The tool saves one answer per exit in `data/labels/exits.json`. Label status reports current checks against the 100 needed for G1. If it flags stale checks, rebuild missing caches and save a current review. The tool backs up the old file before removing stale entries. Training counts only checks made on the current footage and tracker version.

**Replay readings.** Ringside maps elapsed active time to the indexed fight’s live video intervals. Position and control require the newest position report to pass G1 and G2 under both holdouts and the identity checks to match current tracks. The 30-second attempt estimate also requires G3 under both holdouts. The dashboard flags fights seen in training. Missing evidence leaves the corresponding reading untrained. The replay clock drives these readings independently of any manually opened video. Video readings never affect rankings or paper orders.

**Ringside prices and paper trading.** KO and submission prices per fighter come from stored Kalshi method markets; collect them for archived fights with `.venv/bin/python scripts/ufc_inplay.py methods [--since YYYY-MM-DD] [--limit N]`. A fight with no stored price shows "no quote yet" or "no method market for this fight". Paper positions settle per contract at what Kalshi paid (a tie or no contest pays 50c on both sides); a cancelled fight stays unsettled. The server accepts settlement only by POST, from a matching Host and Origin on loopback. A live sell needs a Kalshi quote under five seconds old and a two-sided active market; otherwise it is refused. One paper order is 1 to 1,000 contracts; Sell all closes the whole position, and may be larger than 1,000, as one row.

**Retrain.** After labeling, run this from the project root.

```sh
.venv/bin/python -m scripts.ufc_retrain
```

Add `--dry-run` to see label counts, missing inputs and which fights need new caches without writing anything. The pipeline uses this checkout's `data/` directory. The cache, danger and static proof commands still use fixed paths.

The command checks labels, rebuilds missing or stale tracks, scores position and control under both fight and fighter holdouts, exports windows using that run's fold models, scores submission danger and writes [the local proof page](data/proof/proof.html). A tracker version change invalidates old caches. Until a fight's tracks are rebuilt, Ringside has no skeletons for it and the labeler has no pose-based proposals.

Each step prints one line. **FAILED** stops the run with a nonzero exit code, the reason and a command to retry. **WITHHELD** means there was too little evidence for a verdict. Without a new position model the run ends successfully before export, leaving any older feed and proof page untouched. A withheld G3 still appears on the new proof page. A measured gate failure also appears there. Check the trained heads line before using any danger predictions.

**Individual commands for reference.** Replace `FIGHT_ID` with an indexed fight and `VERSION` with the directory name printed by position training.

```sh
.venv/bin/python -m scripts.ufc_label_status
.venv/bin/python -m scripts.ufc_fightvision cache FIGHT_ID
.venv/bin/python -m scripts.ufc_train_position
.venv/bin/python -m scripts.ufc_windows --model data/models/position/VERSION
.venv/bin/python -m scripts.ufc_danger
.venv/bin/python -m scripts.ufc_proof --static
```

Raw window export, G4 training, independent G5 reproduction and serving the page remain separate. Regenerate the static page after updating those reports.

```sh
.venv/bin/python -m scripts.ufc_windows
.venv/bin/python -m scripts.ufc_fight_state
.venv/bin/python -m scripts.ufc_reproduce --ran-by "Your Name"
.venv/bin/python -m scripts.ufc_proof  # serves on port 8770
```

Gate verdicts require the pilot minimums and complete held-out scoring: a verdict is withheld if any held-out window is unscored, if a labeled fight is missing from the index or has replaced footage, if a fold is skipped or untrainable, or if a supported class is missing from the scored rows; audit labels never train, scores are out-of-fold only, and windows with unreadable or non-finite features abstain. G5 requires a named runner other than the commit author. Add `UFC_FULL=1` to the test command to make a missing video decoder a failure.

**Docs.** `docs/MODEL_CARD.md` (inputs, gates, status), `docs/DATASET.md` (footage, labels, splits, seeds), `docs/LICENSES.md` (pose models, packages, footage).


## Moved from the README

Operational detail that used to sit in the README, kept whole.

### Live fight model

Ringside updates each fighter's chance to win, how the fight might end and the submission risk while it is going on. This is a replay of Gaethje vs Pimblett; the model only sees what had happened up to the cursor. **[Replay it yourself](https://nojanpourjafar.github.io/ufc-analyzer/ringside.html)** or [train and run it locally](INPLAY.md).

- **Trained on** 11,164 completed rounds from 5,903 fights. After round one it picked the winner in 65.4% of 373 fights from 2026.
- **The model lost to Kalshi in [historical replay](INPLAY.md#frozen-winner-experiment--2026-retrospective).** Across 266 fights, the market midpoint scored 0.1802 Brier against the model’s 0.2026. Paper trades lost $5.23 on $77.23. That was the earlier model. The [combined model](INPLAY.md#winner-model) scores 0.1954 on the same rows: Kalshi is still better, its paper result (+$0.64 [−8.41, +10.38]) cannot be told apart from zero, these years had been looked at before, and there is no evidence of an edge.
- **Video is still in progress.** The video pipeline below runs end to end but its models are untrained, so video does not affect these odds.


### Other commands

- **Predict the next card and rebuild the site:** `python scripts/ufc_live.py`, then open `docs/index.html`.
- **Heads up:** `ufc_live.py` and `ufc_charts.py` rewrite the published site files in `docs/` (including `docs/api/`); don't commit them, run `git checkout docs` to reset.
- **Redraw the charts in `docs/figures/`:** `pip install -e ".[charts]"`, then `python scripts/ufc_charts.py`.
- **Video tools (pose tracking, Ringside, labeling):** `pip install -e ".[vision]"`. The pose model files in `data/models/` are not in the repo; see [docs/LICENSES.md](docs/LICENSES.md).
- **Fail on a missing video decoder instead of skipping:** `UFC_FULL=1 python -m pytest -q`.

#### Reading the fight from video

![Ringside tracking Joshua Van and Tatsuro Taira in round 4, with skeletons on both fighters, win chances and movement speed](docs/figures/fight-vision.gif)

The tracker following Van vs Taira in round 4. The skeletons and movement come from the video; the win chances come from the round model, using only rounds 1 to 3. This is one of its better moments: standing exchanges track well, while the clinch and the ground do not.

##### What it does

Given a fight video it follows both fighters, finds where they are in contact, estimates who has position, flags submission danger, and feeds a paper-trading ledger. It runs on a laptop, offline, on footage that never leaves the machine.

##### Pipeline

Code in `ufc_analyzer/vision/`, with fixed data types between stages:

1. **Decode** frames at one sample per second. Inside each live stretch of a round the first sample is 3 s in and the regular one-per-second grid starts at 6 s, so the first seconds of every round are sampled sparsely.
2. **Pose and tracking:** a generic pretrained person and pose detector (RTMO-s, Apache-2.0) finds bodies and joints; a tracker keeps each fighter's identity across frames and camera cuts. In recorded footage, each fighter's shorts colours are also learned over the whole fight, later frames included, to name whoever shows after a cut; this does not work live. Nothing pretrained knows about fighting; ImageNet features are banned from every fighting model.
3. **Contact region:** when fighters touch, skeletons stop being reliable, so a clinch or ground exchange is tracked as one shared region.
4. **Position and control model:** regularised logistic regression on symmetric geometry, motion, pose and shorts-visibility features, labelled apart, clinch, ground, back or scramble, plus who is in control. Control gives no answer (it abstains) when identity is lost in contact and neither fighter's shorts can be recognised, when two fighters tie exactly, or when confidence is under the tuned threshold; unanswered windows count against coverage, never as correct. Swapping fighters A and B swaps the output exactly (tested).
5. **Danger:** separate heads for "this position allows a submission" and "an attempt is happening", over a 30 second horizon.
6. **Fight state:** win chances and momentum (change in win chance over 60 active seconds). Video is not used here yet; this is still the round model.
7. **Paper trading:** decisions against market prices, settled at the result in a persisted paper ledger. No real money.

The round, clock and fighter names are read from the broadcast score bug for display only; no feature or model uses them.

##### Evaluation design

Every rule was fixed before any model was trained (`docs/MODEL_CARD.md`, `docs/DATASET.md`):

- Leave-one-fight-out, and also hold out every fight that shares a fighter with the test fight, so a model cannot learn a fighter's look.
- A frozen audit set: random, non-overlapping 30% of windows, drawn outside the labeling queue. Audit labels never train any model.
- Thresholds are tuned inside training folds only; reported scores use out-of-fold predictions.
- Gates are fixed in advance (for example position macro-F1 of at least 0.75 and each supported class beating the best baseline by 0.05 F1 with a fight-level 95% interval).
- A verdict is withheld unless every held-out window is scored in every fold, and per-fight scores are always shown.
- A leakage test blocks odds, names and later events from any feature list, and a saved model with an unlisted feature will not load.

##### Measured so far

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

- **Contact region.** In a hand check, tracker v6 enclosed the contact in 77 of 93 frames (82.8%). After two runs missed the 90% target, I switched to full frames. [Tracker v10](ufc_analyzer/vision/containment.json) drew a region on 82 of 93 contact frames and 13 of 107 apart frames. Those counts measure how often a box appeared, leaving its placement unverified. They were taken at tracker version 10 and have not been remeasured at 11. `scripts.ufc_containment` stores its recorded detections as `.npz` with JSON metadata (no pickle); an old `.pkl` cache is refused, so run `record` again.
- **Score-bug reader** (template matching, no OCR package): on 40 frames checked by eye, bug present or absent was right 40 of 40. On the 30 frames with a bug, round 30 of 30, clock within a second 30 of 30, names 27 of 30. The templates were cut from other frames of the same eight broadcasts, so this shows it works on this footage, not on an unseen layout.
- **Tracking in contact:** with RTMO-s and RTMO-m, no checked ground frame had both fighters (0 of 12), and clinch 1 of 28. This is why contact is handled as a region.

##### What Ringside shows

The replay screen, run locally on archived or live fights, has:

- **Input health:** whether the score bug and the file's audio track are present, so a blank reading has a stated reason.
- **Score bug:** round, clock and fighter names read from the broadcast graphic (display only).
- **KO and submission prices** per fighter from stored Kalshi method markets. When a market had no price yet, the screen says "no quote yet" instead of guessing; `python scripts/ufc_inplay.py methods` collects them for archived fights.
- **Momentum plot** that works from the keyboard as well as the mouse.
- **Paper trading** with a persisted ledger. Positions settle per contract at what Kalshi actually paid, including 50/50 resolutions for ties and no contests. A fight cancelled for more than two weeks (Kalshi pays a "fair price" that cannot be known offline) stays unsettled rather than getting an invented price. The ledger is locked across processes and settlement can be repeated safely.

##### Labeling

Hand labels are what the models are waiting for. The labeler (`python -m scripts.ufc_ringside --contact --open`) orders 3-second windows by likely contact across all fights, preloads the next clip, shows progress toward the minimums, and has **L** for "same as last". About 10% of audit windows come back blind so I can measure how consistently I label them (agreement and kappa, shown on the accuracy page once there are enough pairs). Check where labeling stands, and what to label next, with `python -m scripts.ufc_label_status`; the counts change as labels are added, so they are not copied here.

##### Safeguards


- Scoring: a verdict is withheld unless every held-out window is scored; audit labels never train; reported scores are out-of-fold only; a window whose features are unreadable or not finite abstains rather than getting a guess.
- Files: JSON writes go through a temp file and fsync, label and ledger writes are locked across processes, and the label log is validated on read and write.
- Server: Ringside binds to loopback only, checks the Host and Origin headers, accepts settlement only by POST (never from a GET), and never takes file paths from the browser.

##### Run it

Install the video extra first: `pip install -e ".[vision]"`.

| To | Command |
|---|---|
| Replay a fight (first `python scripts/ufc_fetch.py`, `python scripts/ufc_inplay.py fetch`, `espn 2025`, `espn 2026`, then `train-all`; see [INPLAY.md](INPLAY.md#website-and-training)) | `python scripts/ufc_ringside.py --open` |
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


### Status and limits

#### Video and Ringside

- No video gate has passed. The position, control and danger models are untrained, so video does not affect the odds or any ranking.
- The position and control tests need at least 200 contact windows across 5 fights, 100 clear control labels across 4 fights and 30 windows per scored class across 3 fights. Only audit windows count. The danger test needs 30 submission attempts across at least 4 fights.
- Eight fights are in the pilot, so every result is a pilot result, not a performance claim.
- Contact tracking, the weakest stage, and identity through clinches are open problems (figures above).
- The market result is unchanged: the model lost to Kalshi on matched fights.

Model card and dataset record: [docs/MODEL_CARD.md](docs/MODEL_CARD.md), [docs/DATASET.md](docs/DATASET.md). Check labeling progress with `python -m scripts.ufc_label_status`.

#### Data and model

- Fighters are matched by name. Two fighters who share a name share a history, and the few duplicate names in the profiles are left without height, reach or age.
- The historical odds stop in March 2020, so the backtest's market comparison covers 2010 to 2020; the live record carries it forward.
- Live picks are graded when UFCStats publishes results. Picks still unmatched after 3 days are marked "no result" and excluded from scoring.
- The model flags UFC debuts, but it has no data on fights outside the UFC.
- The source updates daily, so numbers drift slightly between runs.


### Recent changes

- The pre-fight model flags UFC debuts, halves the weight of older stats every 730 days and blends six rates with 15 minutes of baseline data. Live picks and the backtest now use the same pre-2010 Elo K.
- Undo checks the label ID and revision so a stale tab can’t erase a newer edit. Failed saves offer a retry.
- On phones, pick tables stack into cards. Links and status text meet AA contrast on both themes, and charts follow the selected theme.
- The in-round model now trains on out-of-fold predictions. The round model excludes the fight’s entire date when making each training prediction.
- The submission test (G3) counts a fresh alert every 30 seconds while a warning stays active, including for both baselines. There are still too few labeled attempts for a verdict.
- Position weights, danger outputs and the reproduction report now save atomically.
- Scripts print a one-line error, with the fix where there is one, instead of a traceback. Missing-data errors give the fetch command. GitHub Actions links test failures to the file and line.

