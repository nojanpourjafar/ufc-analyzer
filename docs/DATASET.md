# Dataset record: fight vision

State on 2026-12-21. Hand labels are in progress and the pilot minimums are unmet.

## Footage

- Eight locally supplied fights (pilot), mixed dates, one constant-frame-rate H.264 MP4 each under `data/videos/`, listed in `data/videos/index.json`. Local only, never committed or published (see LICENSES.md). The loader refuses a fight id that looks like a path (`/`, `\` or a leading dot), a repeated fight id and a repeated video file, and records each file's SHA-256 in the labels.
- Perception is developed leave-one-whole-fight-out and reported as a pilot only. Win and method forecasting keeps the date split. 2026 fights are retrospective; 2027 stays sealed until a model is frozen.
- A footage census (contact seconds, exchanges and exits per fight) comes before any promise about label counts.

## Labels

Judged by hand from the video, in 3-second time windows.

- position: apart, clinch, ground, back, scramble.
- control: the fighter in the dominant spot (top on the ground, the one behind on the back), or none. "Unclear" is its own answer and is left out of training. A window whose fighters cannot be told apart is labeled none. At prediction time control abstains (no answer) when identity is lost and neither fighter's shorts can be recognised, or on an exact tie between the two fighters; an abstention counts against coverage, never as correct.
- Submission marks (attempt, attacker, type) for the danger stage.

Source trust, highest first:

1. Confirmed hand marks (`data/labels/contact.jsonl`, person source only; undone rows and blind repeats are not training rows). A label whose recorded SHA-256 differs from the indexed file was made on replaced footage and is skipped; training reports those fights, and a labeled fight missing from the index withholds the verdict.
2. Official round stats and results (150 submission finishes).
3. ESPN play-by-play supplies 503 weak attempt labels for G3, with round clock times and no attacker or video timestamp.

### Label log

`data/labels/contact.jsonl` is append-only JSON lines, read only through `ufc_analyzer/vision/labels.py`. A label row has `id` (32 hex characters, also the request ID, so a repeated save is idempotent), `key`, `window`, `fight`, `sha256`, `t0`, `t1`, `origin` (`audit` or `proposal`), `blind`, `position`, `control`, `submission`, `false_alarm`, `attacker` (A, B or none), `sub_type` (choke, arm lock, leg lock, other), `source` (`person`) and `received`. `position` is one of apart, clinch, ground, back, scramble; `control` is A, B, none or unclear, and is forced to none when position is apart. An undo row is `{id, undo: <target id>, received}`: it removes exactly its target, so undoing a relabel brings the earlier label for that key back. A row with a missing or wrong-typed field, or a position outside the list, is skipped with a warning and never stops a read.

### Blind repeats and consistency

About 10% of the audit windows are shown again, blind, at least 40 answers after the original (40 plus up to 19), under key `r:<window key>` with `blind` set. A repeat is paired with its original by window id, never by order; blind repeats are never training rows. `scripts/ufc_label_status.py` reports repeats done against planned, and position and control agreement with Cohen's kappa and a bootstrap 95% interval (seed 20261218) once at least 10 pairs exist. `unclear` is counted as a rate and left out of kappa.

Every row records its source.

## Splits and audit

- Whole fights only: no fight, re-upload or clip on both sides. Two protocols: leave-one-fight-out, and hold out every fight sharing a test fighter.
- Thresholds are tuned on training folds. Reported scores use out-of-fold predictions. The danger feed uses out-of-fold model outputs, with position and control probabilities rebuilt inside each outer split for G3.
- The audit set is a frozen, random, non-overlapping 30% of windows, stratified by fight and time and drawn outside the proposal queue. Audit labels never train the position, control, possible or attempt heads.
- Position and control pilot minimums count audit windows only. At least 200 contacts across 5 fights, 100 clear contact control labels (A, B or none) across 4 fights, and 30 windows per scored class across 3 fights. G3 needs 30 attempts across at least 4 fights.
- Withhold the verdict unless every held-out audit window or attempt, as applicable, is scored in every outer fold; a skipped or untrainable fold, a fight missing from the index, replaced footage under audit windows, or a missing supported class all withhold it. Recheck the minimums on the scored data and report scores by fight.

## Provenance and seeds

- The frozen audit (`data/labels/audit.json`) is never rebuilt. If it names footage that has since changed or left the index, the labeler refuses to start and training withholds the verdict; restore the footage. The label file and `audit.json` are copied to `data/labels/backups/` once a day before training, under the label lock.
- Seed `20261218` (`scripts/ufc_train_position.py`, `scripts/ufc_feedback.py`); regularisation `C = 1.0`; feature window 4 s; danger horizon 30 s.
- Each trained model stores a data hash over its feature matrix and label rows (`data_hash` in `model.json`); the version is `lr-<first 8 hash characters>`.

## Retraining

Use caches built by the current tracker (`TRACKER_VERSION` in `ufc_analyzer/vision/pipeline.py`, 13 now; a cache from another version is never read, so rebuild every fight's cache with `scripts/ufc_fightvision.py cache FIGHT_ID` after an upgrade) and enough labeled windows to meet the pilot minimums. Each live stretch is sampled at 3 s, then once per second from 6 s until the final two seconds. If the reviewed boxes come later, the offline cache uses their appearance to identify fighters in earlier frames and restarts tracking at the reviewed frame. Unidentified contact still supplies position evidence and counts as a control abstention.

Run preflight before rebuilding caches or training. It reads only the index and frozen audit and lists every window with no scheduled sample in the four seconds ending at its label time. The cache command also checks this automatically when an audit exists. Passing verifies timing only. Decode errors or excluded shots can still leave a window unscored and withhold a verdict.

```sh
.venv/bin/python -m scripts.ufc_fightvision preflight || exit 1
.venv/bin/python -m scripts.ufc_train_position
.venv/bin/python -m scripts.ufc_danger
```

Defaults read `data/labels/contact.jsonl`, `data/pose` and `data/videos/index.json`, and write `data/models/position/<version>/` (model, `report.json`, `model_card.md`).
