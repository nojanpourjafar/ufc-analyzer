# Model card: Ringside fight vision

Status 2026-12-18: **experimental, untrained, no gate passed.** Stages without trained weights return placeholders marked `trained=False` and the screen shows them as such. Dataset and licences: DATASET.md, LICENSES.md.

## Market result

The frozen winner experiment lost to the market: the Kalshi midpoint beat our model (Brier 0.180 against 0.203), and the paper strategy lost $5.23 on $77.23 staked. There is no evidence of an edge. Video cannot change rankings until it improves unseen fights (G4).

## What it is

A standalone model. Inputs are video, the round and clock, and fight history from before that fight. Paper research only.

- **Allowed:** what is visible in the video, round and clock, validated pre-fight history.
- **Forbidden:** odds or prices, commentary, crowd noise, fighter names or nationality, popularity, anything that happened later. Market prices appear beside the model, never in it. Guarded by `tests/test_feature_leakage.py`, and `PositionModel.load` refuses a saved model whose feature names are not all on the allow-list (`tests/test_model_files.py`).
- The broadcast score-bug reader shows round, clock and matched names for display only. Its templates are local footage crops under ignored `data/models/`. Checked by eye on 40 sampled frames, 5 per fight: graphic present or absent correct 40 of 40; on the 30 frames showing it, round 30 of 30, clock within 1 s 30 of 30, names 27 of 30 (the misses all on one older graphic style, returned as not read). The templates come from the same eight broadcasts, so this shows it works on this footage, not on an unseen graphic design.
- **Pretrained exception:** a generic person and pose detector (RTMO-s default, RTMO-m tested; Apache-2.0, see LICENSES.md) locates bodies and joints. It knows nothing about fighting. No ImageNet-pretrained features in any fighting model. Everything about fighting is trained here.

## Parts

| Part | State |
|---|---|
| Tracking and pose | Works when fighters are apart. Fails in contact: no ground frame had both fighters in the checked set (0 of 12 with RTMO-s and RTMO-m), clinch 1 of 28. Fighters in contact are handled as one shared region. A body that fails the identity checks never fills a fighter slot; after a camera cut the slot stays lost until a verified match. |
| Position and control | Regularised logistic regression on symmetric geometry, motion and pose-fragment features from full-frame tracks (`ufc_analyzer/vision/position_model.py`); swapping A and B swaps the output exactly (tested). Untrained: needs more labels. |
| Danger | Position-allows-a-submission and attempt-happening are separate targets (`ufc_analyzer/vision/danger.py`). Untrained. |
| Fight state | Still the round and clock model; the video state returns 50/50. |

Momentum is the change in win chance over 60 active seconds, never a made-up score.

## Gates (fixed before training; none passed yet)

- **G1 contact:** position macro-F1 ≥0.75, control accuracy ≥0.80 at ≥0.60 coverage, and joint position and control accuracy ≥0.48. Control accuracy and coverage use contact windows labeled A, B or none. Joint accuracy uses contact windows labeled A or B. Apart windows never count toward control.
- **G1 identity:** at least 100 validated contact exits, unique by fight and exit ID, with at most 2 confident swaps and 30 lost. Status: unresolved.
- **G2:** each supported class beats the best baseline (majority, geometry rule, logistic regression) by at least 0.05 F1 on paired held-out predictions, fight-level 95% interval; a lower bound at or below zero is inconclusive. Status: not run.
- **G3 danger:** horizon 30 s, at least 30 attempts over 4 or more fights; F1 above constant-rate and position-only baselines with bootstrap lower bound above 0 under both holdouts; also precision, recall, false alarms per round, median warning seconds. Status: not run.
- **G4 win and method:** calibrated, and better than the round model on the same unseen fights. Status: not run.
- **G5:** every configured report must match a clean-checkout rerun by a named person other than the commit author. Status: inconclusive. The last run matched the fight-state report (236 of 236 forecasts); the other reports need trained models, and no independent person has rerun it.

Containment is measured separately from the gates. The region covered 77 of 93 contact timestamps (82.8%) and appeared on at most 5 of 107 apart timestamps (a hand count from an earlier tracker version, kept as an upper bound) (`ufc_analyzer/vision/containment.json`).

## End-to-end run

`scripts/ufc_e2e.py` measured one fight held out from contact tuning at one sample per second. The initial run recorded zero exceptions, 0.114 s median latency, 8.1 processed frames/s and 347 MB peak RSS. Model outputs matched with networking blocked and with odds removed. The saved run for the same fight also matched with zero exceptions. Its baseline measured 0.136 s, 7.5 frames/s and 356 MB peak RSS. Both used untrained perception and danger stages.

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

`.venv/bin/python -m pytest -q`. Decode tests need cv2 (`pip install -e .[vision]`); without it they skip, shown with `pytest -rs`. Run `UFC_FULL=1 .venv/bin/python -m pytest -q` to make a missing cv2 a failure.
