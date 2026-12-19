# Dataset record: fight vision

State on 2026-12-18. Founder labels are in progress and the pilot minimums are unmet.

## Footage

- Eight founder-supplied fights (pilot), mixed dates, one constant-frame-rate H.264 MP4 each under `data/videos/`, listed in `data/videos/index.json`. Local only, never committed or published (see LICENSES.md).
- Perception is developed leave-one-whole-fight-out and reported as a pilot only. Win and method forecasting keeps the date split. 2026 fights are retrospective; 2027 stays sealed until a model is frozen.
- A footage census (contact seconds, exchanges and exits per fight) comes before any promise about label counts.

## Labels

Judged by the founder from the video, in 3-second time windows.

- position: apart, clinch, ground, back, scramble.
- control: the fighter in the dominant spot (top on the ground, the one behind on the back), or none. "Unclear" is its own answer and is left out of training. Lost identity forces control to none.
- Submission marks (attempt, attacker, type) for the danger stage.

Source trust, highest first:

1. The founder's confirmed marks (`data/labels/contact.jsonl`, person source only; undone rows and blind repeats are not training rows).
2. Official round stats and results (150 submission finishes).
3. ESPN play-by-play supplies 503 weak attempt labels for G3, with round clock times and no attacker or video timestamp.

A sample is labeled twice, blind, to measure consistency. Every row records its source.

## Splits and audit

- Whole fights only: no fight, re-upload or clip on both sides. Two protocols: leave-one-fight-out, and hold out every fight sharing a test fighter.
- Thresholds are tuned on training folds. Reported scores use out-of-fold predictions. The danger feed uses out-of-fold model outputs, with position and control probabilities rebuilt inside each outer split for G3.
- The audit set is a frozen, random, non-overlapping 30% of windows, stratified by fight and time and drawn outside the proposal queue. Audit labels never train the position, control, possible or attempt heads.
- Position and control pilot minimums count audit windows only. At least 200 contacts across 5 fights, 100 clear contact control labels (A, B or none) across 4 fights, and 30 windows per scored class across 3 fights. G3 needs 30 attempts across at least 4 fights.
- Withhold the verdict unless every held-out audit window or attempt, as applicable, is scored in every outer fold. Recheck the minimums on the scored data and report scores by fight.

## Provenance and seeds

- Seed `20261218` (`scripts/ufc_train_position.py`, `scripts/ufc_feedback.py`); regularisation `C = 1.0`; feature window 4 s; danger horizon 30 s.
- Each trained model stores a data hash over its feature matrix and label rows (`data_hash` in `model.json`); the version is `lr-<first 8 hash characters>`.

## Retraining

Use tracker v7 caches and enough labeled windows to meet the pilot minimums.

```sh
.venv/bin/python -m scripts.ufc_train_position
.venv/bin/python -m scripts.ufc_danger
```

Defaults read `data/labels/contact.jsonl`, `data/cache/tracks` and `data/videos/index.json`, and write `data/models/position/<version>/` (model, `report.json`, `model_card.md`).
