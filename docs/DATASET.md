# Dataset record: fight vision

State on 2026-12-18. **No founder labels exist yet** (`data/labels/` holds only `audit.json`), so nothing has been trained or scored.

## Footage

- Eight founder-supplied fights (pilot), mixed dates, one constant-frame-rate H.264 MP4 each under `data/videos/`, listed in `data/videos/index.json`. Local only, never committed or published (see LICENSES.md).
- Perception is developed leave-one-whole-fight-out and reported as a pilot only. Win and method forecasting keeps the date split. 2026 fights are retrospective; 2027 stays sealed until a model is frozen.
- A footage census (contact seconds, exchanges and exits per fight) comes before any promise about label counts.

## Labels

Judged by the founder from the video, on 3-second time windows, independent of how the model crops. Classes:

- position: apart, clinch, ground, back, scramble.
- control: the fighter in the dominant spot (top on the ground, the one behind on the back), or none. "Unclear" is its own answer and is left out of training. Lost identity forces control to none.
- Submission marks (attempt, attacker, type) for the danger stage.

Source trust, highest first:

1. The founder's confirmed marks (`data/labels/contact.jsonl`, person source only; undone rows and blind repeats are not training rows).
2. Official round stats and results (150 submission finishes).
3. ESPN play-by-play attempts (503): weak, no attacker, no video time; they only propose moments to review.

A sample is labeled twice, blind, to measure consistency. Every row records its source.

## Splits and audit

- Whole fights only: no fight, re-upload or clip on both sides. Two protocols: leave-one-fight-out, and hold out every fight sharing a test fighter.
- Thresholds are tuned inside training folds only.
- The audit set is a frozen, random, non-overlapping 30% of windows, stratified by fight and time, never taken from the review queue.
- Pilot minimums: 200 audit contacts over at least 5 fights; 100 clear control labels over at least 4 fights; 30 per scored class over at least 3 fights; danger needs 30 attempts over at least 4 fights. Per-fight scores are always shown and no fight is dropped.

## Provenance and seeds

- Seed `20261218` (`scripts/ufc_train_position.py`, `scripts/ufc_feedback.py`); regularisation `C = 1.0`; feature window 4 s; danger horizon 30 s.
- Each trained model stores a data hash over its feature matrix and label rows (`data_hash` in `model.json`); the version is `lr-<first 8 hash characters>`.

## Retraining

Both commands exist and are tested on fixtures; they run on real data after the tracking fix lands and labels exist.

```sh
.venv/bin/python -m scripts.ufc_train_position
.venv/bin/python -m scripts.ufc_danger
```

Defaults read `data/labels/contact.jsonl`, `data/cache/tracks` and `data/videos/index.json`, and write `data/models/position/<version>/` (model, `report.json`, `model_card.md`).
