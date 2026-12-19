# Dataset record: fight vision

State on 2026-12-19. Hand labels are in progress and the pilot minimums are unmet.

## Footage

- Eight locally supplied fights (pilot), mixed dates, one constant-frame-rate H.264 MP4 each under `data/videos/`, listed in `data/videos/index.json`. Local only, never committed or published (see LICENSES.md).
- Perception is developed leave-one-whole-fight-out and reported as a pilot only. Win and method forecasting keeps the date split. 2026 fights are retrospective; 2027 stays sealed until a model is frozen.
- A footage census (contact seconds, exchanges and exits per fight) comes before any promise about label counts.

## Labels

Judged by hand from the video, in 3-second time windows.

- position: apart, clinch, ground, back, scramble.
- control: the fighter in the dominant spot (top on the ground, the one behind on the back), or none. "Unclear" is its own answer and is left out of training. Lost identity forces control to none.
- Submission marks (attempt, attacker, type) for the danger stage.

Source trust, highest first:

1. Confirmed hand marks (`data/labels/contact.jsonl`, person source only; undone rows and blind repeats are not training rows).
2. Official round stats and results (150 submission finishes).
3. ESPN play-by-play supplies 503 weak attempt labels for G3, with round clock times and no attacker or video timestamp.

### Label log

`data/labels/contact.jsonl` is append-only JSON lines, read only through `ufc_analyzer/vision/labels.py`. A label row has `id` (32 hex characters, also the request ID, so a repeated save is idempotent), `key`, `window`, `fight`, `sha256`, `t0`, `t1`, `origin` (`audit` or `proposal`), `blind`, `position`, `control`, `submission`, `false_alarm`, `attacker` (A, B or none), `sub_type` (choke, arm lock, leg lock, other), `source` (`person`) and `received`. `position` is one of apart, clinch, ground, back, scramble; `control` is A, B, none or unclear, and is forced to none when position is apart. An undo row is `{id, undo: <target id>, received}`: it removes exactly its target, so undoing a relabel brings the earlier label for that key back. A row with a missing or wrong-typed field, or a position outside the list, is skipped with a warning and never stops a read.

### Blind repeats and consistency

A sample of audit windows is shown again, blind, under key `r:<window key>` with `blind` set. A repeat is paired with its original by window id, never by order; blind repeats are never training rows. `scripts/ufc_label_status.py` reports repeats done against planned, and position and control agreement with Cohen's kappa and a bootstrap 95% interval (seed 20261218) once at least 10 pairs exist. `unclear` is counted as a rate and left out of kappa.

Every row records its source.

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

Use caches built by the current tracker (`TRACKER_VERSION` in `ufc_analyzer/vision/pipeline.py`, 9 now; a cache from another version is never read) and enough labeled windows to meet the pilot minimums.

```sh
.venv/bin/python -m scripts.ufc_train_position
.venv/bin/python -m scripts.ufc_danger
```

Defaults read `data/labels/contact.jsonl`, `data/cache/tracks` and `data/videos/index.json`, and write `data/models/position/<version>/` (model, `report.json`, `model_card.md`).
