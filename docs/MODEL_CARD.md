# Model card: Ringside fight vision

Status 2026-12-18: **experimental, untrained, no gate passed.** Stages without trained weights return placeholders marked `trained=False` and the screen shows them as such. Dataset and licences: DATASET.md, LICENSES.md.

## Market result

The frozen winner experiment lost to the market: the Kalshi midpoint beat our model (Brier 0.180 against 0.203), and the paper strategy lost $5.23 on $77.23 staked. There is no evidence of an edge. Video cannot change rankings until it improves unseen fights (G4).

That experiment used the earlier winner model. Since 2026-12-24 the in-fight winner forecast uses a combined model (pre-fight logit, strike and control shares, trends and a learned scorecard added; [INPLAY.md](../INPLAY.md#winner-model)). On the same 532 Kalshi rows it scores Brier 0.195: **Kalshi is still better** (0.180), its paper result (+$0.64 [−8.41, +10.38]) cannot be told apart from zero, these years had been looked at before, and there is no evidence of an edge. On 2022–2025 it moves Brier from 0.1766 to 0.1688.

- Most of the gain comes from the round features. The pre-fight logit adds −0.0068 log loss on 2022–2025, but its extra gain on 2026 is not shown (−0.0041 [−0.0152, +0.0070]).
- 2022–2025 had already been looked at once for each part, so only unseen fights are a clean test.
- It is slightly under-confident on 2022–2025 (calibration error 0.015 → 0.023). It has not been recalibrated.
- The gain after rounds 3 and 4 alone is not shown on 2022–2025.

## What it is

A standalone model. Inputs are video, the round and clock, and fight history from before that fight. Paper research only.

- **Allowed:** what is visible in the video, round and clock, validated pre-fight history.
- **Forbidden:** odds or prices, commentary, crowd noise, fighter names or nationality, popularity, anything that happened later. Market prices appear beside the model, never in it. Guarded by `tests/test_feature_leakage.py`, and `PositionModel.load` refuses a saved model whose feature names are not all on the allow-list (`tests/test_model_files.py`).
- The broadcast score-bug reader shows round, clock and matched names for display only. Its templates are local footage crops under ignored `data/models/`. Checked by eye on 40 sampled frames, 5 per fight: graphic present or absent correct 40 of 40; on the 30 frames showing it, round 30 of 30, clock within 1 s 30 of 30, names 27 of 30 (the misses all on one older graphic style, returned as not read). The templates come from the same eight broadcasts, so this shows it works on this footage, not on an unseen graphic design.
- **Pretrained exception:** a generic person and pose detector (RTMO-s default, RTMO-m tested; Apache-2.0, see LICENSES.md) locates bodies and joints. It knows nothing about fighting. No ImageNet-pretrained features in any fighting model. Everything about fighting is trained here.

## Pre-fight model (2026-12-25)

A ridge logistic regression (ridge 50) on fighter differences: Elo (K = 96), the 20 record, profile and rate inputs, four layoff inputs, five striking, takedown and control totals measured against what each opponent usually allowed, a Glicko-1 rating and an Elo that counts finishes for more. No intercept; odds never enter.

The inputs were picked on 2010–2021 (5,057 decisive fights; about 65 variants were looked at): log loss 0.65993 → 0.65400, difference −0.0059 [−0.0094, −0.0026]. One check on 2022–2025 (2,036 fights): 0.6383 → 0.6331, −0.0052 [−0.0101, −0.0005], a narrow pass. **Bookmakers are still well ahead:** on the 3,905 odds fights from 2010–2020, market 0.6126, this model 0.6555.

Full walk-forward through 2026-12-12 (7,632 decisive fights): accuracy 62.7%, Brier 0.22792, log loss 0.64754; the model it replaced scores 0.65315 on the same fights. Refitting without age, height and reach gives 0.65816. At the top it is overconfident on few fights: 80–90% forecasts (157, mean 83.4%) won 77.1%, and 9 of 12 above 90% won. `scripts/ufc_prefight_study.py` rebuilds the variant comparison; `scripts/ufc_backtest.py` the walk-forward.

The sections below record the earlier 22-input model.

## Pre-fight model changes (2026-12-19)

The revised pre-fight model improved average predictions, but it still overstated confidence in the highest bin. **We chose these changes after examining this same history.** Freeze the settings and confirm the results on future cards before treating the gains as durable.

The model now flags fighters with no earlier UFC fight. At each completed bout, it halves the weight of earlier stat totals for every 730 days since that fighter's previous bout. Career records and Elo retain their usual updates. Six rates include 15 minutes of prior exposure at fixed values of 4 significant strikes landed and 4 absorbed per minute, 1.5 takedowns, 0.3 knockdowns and 0.5 submission attempts per 15 minutes, and 20% control time.

We ran `run_backtest` before and after on 7,620 decisive bouts at 658 events from 2010-01-02 through 2026-12-05. Each annual fit used earlier years only. All bouts on a date received features before any results or stats from that date entered history. Odds never entered the model. Both backtests used the K that minimized decisive-bout Elo log loss before 2010 (96). Live training now uses that same cutoff, replacing K=64 selected on all available history. The measured change therefore comes from the features.

| Metric | Before | After (earlier benchmark, before shrinkage) | Paired change |
|---|---:|---:|---:|
| Log loss | 0.66019 [0.65422, 0.66635] | 0.65388 [0.64743, 0.66059] | −0.00631 [−0.00930, −0.00316] |
| Brier score | 0.23368 [0.23096, 0.23649] | 0.23081 [0.22785, 0.23387] | −0.00288 [−0.00421, −0.00149] |
| Accuracy (%) | 60.64 [59.50, 61.73] | 61.85 [60.71, 62.97] | +1.21 pp [+0.39, +2.02] |

Earlier model (commit `7141521`, with shrinkage, same 7,620 fights): log loss 0.65294, Brier 0.23040, accuracy 62.14%. The "After" column above is the earlier benchmark and is kept for the record of that change.

### Shrinkage of short records (c07cd57)

Striking and takedown rates are now blended toward priors for fighters with short records. The same walk-forward on the same 7,620 fights moved log loss from 0.65395 to **0.65294**, Brier to 0.23040 and accuracy from 61.85% to **62.14%**. The paired event-bootstrap change against the commit before it (5,000 resamples, seed 42) is log loss −0.00101 [−0.00217, +0.00012] and accuracy +0.29 pp [−0.20, +0.80]. Both intervals include zero, so this is not a demonstrated improvement. As above, the change was chosen after looking at this history.

### Per-minute rate correction (c315ac0)

Each rate now uses minutes from bouts where its stat was recorded. With the results cutoff held at 2026-12-05, the corrected model scored log loss 0.65299, Brier 0.23043 and accuracy 62.09% on 7,620 bouts. On the 3,905 bouts with odds, it scored log loss 0.6628 against 0.6855 for Elo and 0.6126 for the market.

### Profile sensitivity

We used current profiles because we lack fight-night snapshots. Later additions or corrections can affect a historical prediction. We also chose features after reviewing the same history, so the annual training cutoff alone cannot rule out bias.

On 2026-12-19 we refit the model without profiles on the same 7,620 decisive fights. Log loss rose from **0.65294** with profiles to **0.66320** without them (lower is better). This measures sensitivity to removing age, height and reach together. It cannot isolate the effect of later edits. Rerunning the comparison after the rate correction, on the same 7,620 bouts, gave **0.65299** with profiles and **0.66324** without them.

For the original comparison, run from the repository root with the local CSVs and code at `7141521`. The SHA-256 prefixes for `fights.csv`, `fight_stats.csv` and `fighters.csv` were `3a41053723da`, `ebb336cf0294` and `80e2e779946a`. Refreshing the inputs can change the scores.

```python
from ufc_analyzer.backtest import run_backtest
from ufc_analyzer.data import load_tables
from ufc_analyzer.evaluate import log_loss

tables = load_tables()
profiles = tables["fighters"]
for fighters in (profiles, profiles.iloc[:0]):
    scored = run_backtest(dict(tables, fighters=fighters)).scored
    loss = log_loss(scored.p_model.to_numpy(), scored.result.to_numpy())
    print(len(scored), f"{loss:.5f}")
```

### Calibration at high probabilities

Bins use fighter A's predicted win probability, including the lower endpoint. Membership changes with the model. The shrinkage rows record the model at `7141521`. After the rate correction, 9 of 13 fighters assigned at least 90% won.

| Model | Bin | Bouts | Mean forecast (%) | Win rate (%) |
|---|---|---:|---:|---:|
| Before | 70–80% | 418 | 73.8 [73.6, 74.1] | 72.5 [68.2, 76.6] |
| Shrinkage | 70–80% | 566 | 74.2 [74.0, 74.4] | 73.0 [69.2, 76.6] |
| Corrected rates | 70–80% | 561 | 74.2 [74.0, 74.4] | 72.9 [68.9, 76.6] |
| Before | 80–90% | 100 | 83.4 [82.9, 83.9] | 82.0 [74.3, 89.0] |
| Shrinkage | 80–90% | 142 | 83.6 [83.2, 84.1] | 81.7 [75.0, 87.7] |
| Corrected rates | 80–90% | 145 | 83.6 [83.1, 84.1] | 81.4 [75.2, 87.5] |
| Before | 90–100% | 14 | 93.0 [91.9, 94.2] | 64.3 [37.5, 88.9] |
| Shrinkage | 90–100% | 13 | 92.8 [91.5, 94.3] | 69.2 [40.0, 92.3] |
| Corrected rates | 90–100% | 13 | 92.8 [91.5, 94.3] | 69.2 [41.7, 92.3] |

Brackets show 95% percentile intervals from 5,000 paired event bootstraps (NumPy `default_rng(42)`). Each draw sampled 658 events with replacement in first-appearance order, kept their bouts together and recomputed bout averages from the original walk-forward predictions. These intervals omit feature selection uncertainty and dependence across events involving the same fighter. Historical snapshots of profile availability were unavailable.

## Parts

| Part | State |
|---|---|
| Tracking and pose | Tracker version 13 (`TRACKER_VERSION` in `ufc_analyzer/vision/pipeline.py`; older caches are ignored). Works when fighters are apart. Fails in contact: no ground frame had both fighters in the checked set (0 of 12 with RTMO-s and RTMO-m), clinch 1 of 28. Only identity-verified bodies fill the two fighter slots: a body that fails the identity checks never fills one, and after a camera cut a slot stays lost until a verified match. Fighters in contact are one shared region (`ufc_analyzer/vision/contact.py`): it ends after 5 consecutive apart samples (5 s at one sample per second), or at once when two confident bodies (both detection scores ≥0.75) are more than 0.8 body heights apart; a weaker body that far away (referee, spectator) neither widens the region nor counts as a separation. The region is dropped after 10 s with no detection. When it ends, the fighters are re-matched by shorts colour, and a failed match leaves both slots lost. Separately, in recorded footage only, shorts colours learned over the whole fight (later frames included) name a fighter whose shorts show (`ufc_analyzer/vision/identity.py`). In 77 sampled names, 4 were read from something other than that fighter's shorts (referee trousers, a shadow, the opponent's waistband); the rule was tuned on these same fights. |
| Position and control | Regularised logistic regression on symmetric geometry, motion, pose-fragment and shorts-visibility features from full-frame tracks (`ufc_analyzer/vision/position_model.py`); swapping A and B swaps the output exactly (tested). When a window contains contact, the identity fraction is the share of contact samples with known identity. Below 50%, control is withheld, even if the predicted position is apart, unless the predicted position is a contact one and a fighter's shorts were recognised in the window. Withholding counts against control coverage on contact windows labeled A, B or none. Joint accuracy counts both position and control correct over all contact windows labeled A or B (`tests/test_position_model.py`). Untrained: needs more labels. |
| Danger | Position-allows-a-submission and attempt-happening are separate targets (`ufc_analyzer/vision/danger.py`). Untrained. |
| Fight state | Still the round and clock model; the video state returns 50/50. |

Momentum is the change in win chance over 60 active seconds, never a made-up score.

## Gates (fixed before training; none passed yet)

- **G1 contact:** position macro-F1 ≥0.75, control accuracy ≥0.80 at ≥0.60 coverage, and joint position and control accuracy ≥0.48. Control accuracy and coverage use contact windows labeled A, B or none. Joint accuracy uses contact windows labeled A or B. Apart windows never count toward control.
- **G1 identity:** at least 100 validated contact exits, unique by fight and exit ID, with at most 2 confident swaps and 30 lost. Status: unresolved.
- **G2:** each supported class beats the best baseline (majority, geometry rule, logistic regression) by at least 0.05 F1 on paired held-out predictions, fight-level 95% interval; a lower bound at or below zero is inconclusive. Status: not run.
- **G3 danger:** horizon 30 s, at least 30 attempts over 4 or more fights; F1 above constant-rate and position-only baselines with bootstrap lower bound above 0 under both holdouts; also precision, recall, false alarms per round, median warning seconds. An alert re-arms every horizon seconds for the model and both baselines, so an always-on baseline pays for each alert. Status: no result yet; founder-marked attempts are far below the minimum (need 30 over 4 fights).
- **G4 win and method:** calibrated, and better than the round model on the same unseen fights. Status: not run.
- **G5:** every configured report must match a clean-checkout rerun by a named person other than the commit author. Status: inconclusive. The last matching run was at commit 8fcff00 (0 of 236 fields differ); the in-round layer has changed since, so the saved fight-state report must be regenerated before the next rerun can match; the other reports need trained models, and no independent person has rerun it.

Containment is measured separately from the gates. In the v6 hand check, the region enclosed the contact at 77 of 93 timestamps (82.8%) and appeared at up to 5 of 107 apart timestamps. On the same timestamps, continuous v10 replay at 1 Hz recorded [region presence](../ufc_analyzer/vision/containment.json) on 82 of 93 contact frames and 13 of 107 apart frames. Presence alone cannot establish containment.

## End-to-end run

`scripts/ufc_e2e.py` measured one fight held out from contact tuning at one sample per second. The saved run (`data/e2e/401436431.json`, 149 frames) recorded zero exceptions, 0.136 s median latency, 7.5 frames/s and 356 MB peak RSS, and model outputs matched with networking blocked and with odds removed. Both used untrained perception and danger stages.

## Paper settlement and method prices

Paper positions settle per contract at what Kalshi stored as paid: a `yes` result pays 100¢, `no` pays 0¢, and a `scalar` result pays its stored settlement value (a tie or no contest resolves 50/50, so every winner contract pays 50¢ on both sides). Fees are as charged. A result with no usable value, such as a fight cancelled or rescheduled for more than two weeks (Kalshi's "fair price" cannot be known offline), stays unsettled: no price is invented (`scripts/ufc_ringside.py`, `ufc_analyzer/paper.py`).

KO/TKO and submission prices per fighter come from stored method markets. Collect them for archived fights with `.venv/bin/python scripts/ufc_inplay.py methods [--since YYYY-MM-DD] [--limit N]`. A market with no stored price shows "no quote yet".

## Splits, seeds, config

Whole-fight splits, two holdout protocols, frozen audit windows, thresholds tuned inside training folds: see DATASET.md. Seed 20261218, `C = 1.0`, feature window 4 s. Each saved model records its config, feature names, seed and data hash in `model.json`.

## Retraining

One command per stage, run once there are enough labels and current tracks:

```sh
.venv/bin/python -m scripts.ufc_train_position   # position and control, scores G1 and G2
.venv/bin/python -m scripts.ufc_danger           # danger heads, scores G3
```

## Known limits

Pilot of eight fights from one source; a pass covers those fights, not new cameras or lighting. Results by weight class, stance, sex, shorts contrast and camera angle will be reported where samples allow, with weak spots stated.

## Tests

`.venv/bin/python -m pytest -q`. A ResourceWarning or FutureWarning (and a deprecation from our own code) fails the suite. Decode tests need cv2 (`pip install -e .[vision]`); without it they skip, shown with `pytest -rs`. Run `UFC_FULL=1 .venv/bin/python -m pytest -q` to make a missing cv2 a failure.
