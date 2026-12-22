# Founder demo (5 minutes)

First run `python -m scripts.ufc_doctor`: one line per check (OK/WARN/FAIL) with the fix, including which fights still need a pose rebuild. After a tracker upgrade (now version 12) every fight shows WARN until you run the `cache` command it prints; step 2 has no skeletons until then.

Run every command from the project root. Nothing here uses real money, odds never reach the model, and the video stays on this Mac. Each step below was run on 2026-12-19, and the pose-dependent counts in step 2 can change once the caches are rebuilt for the current tracker; "Seen" is what the screen showed.

**Before you start (2 minutes, off camera)**

```sh
source .venv/bin/activate        # or prefix commands with .venv/bin/python
lsof -iTCP:8765 -sTCP:LISTEN     # nothing else should hold the port you use
export UFC_CONTACT_LABELS=/tmp/demo-contact.jsonl   # step 4 only: keeps your real labels untouched
```

Run one server at a time and stop it (Ctrl-C) before the next step. Use `--port 8791` if 8765 is busy. The accuracy page (step 6) now has its own default, 8770.



---

## 1. Ringside replay with KO / submission prices (about 1.5 min)

```sh
python scripts/ufc_ringside.py --replay 600062700/401938020 --open
```

This is Adesanya vs Kopylov, 2026-12-05. Say: "The model only sees what had happened up to the cursor."

- **Clock and round** are top centre ("5:00 · Replay clock · Round 1 of 5"). A and B are alphabetical, not corners.
- **Notice line** under the header: "Win chances: round model, trained · video models not trained: position, submission read". Win chances never use video.
- **Win chances** at the left and right start at 56.0% / 44.0% (history only). They change only when a round's stats arrive: press **+60 s** nine times and, once round 1 is in, they jump to **74.0% / 26.0%** (Round 2, 2:11).
- **Kalshi table** ("Kalshi · paper prices"): winner mid and bid/ask, a 60 s change, and **KO** and **Sub** prices. At the start: Adesanya 61¢ (KO 37/40¢), Kopylov 38¢ (KO 26/27¢, Sub 4/5¢). "no quote yet" means the market had no price at that moment.
- **Momentum plot by keyboard:** Tab to the plot (a mouse click on it jumps the replay instead and does not start the keyboard cursor), then **Left / Right** move the cursor 5 s, **Shift+Left / Right** 60 s, **Home / End** jump, **Enter** jumps the replay there. After nine presses of +60 s, Tab to the plot, press **Left** once and the caption under it reads "R2 2:26, Israel Adesanya 0.0 pp over 60 s". Dashed line is the Kalshi price, dotted line your buy price.
- To skip ahead: **+60 s**, or **P** to play at the speed selector (1, 10 or 30 times).

## 2. Local video: skeletons, contact region, score bug (about 1 min)

Two modes, honestly: the replay in step 1 and the video are separate. The replay runs on ESPN data and Kalshi prices; the video is a local file. They only meet when it is the same fight, and Ringside does not line them up for you. Van vs Taira (2026-05-09) is indexed for video **and** replayable, so use it:

```sh
python scripts/ufc_ringside.py --replay 600058947/401867610 --open
```

1. Under "No video loaded" click **Choose File** and pick `data/videos/GREATEST FLYWEIGHT FIGHT OF ALL TIME_ _ Joshua Van vs Tatsuro Taira.mp4`.
2. Seen: the footage appears and the empty-state text is replaced by the file name. Click the video (or press play in its controls).
3. The first ~20 s are an intro, so the line under the video reads "Graphic · not seen". Drag the video to about 11:50 (R3, 4:1x on the bug) and it reads **"Graphic ok · Video: R3 4:09 · Joshua Van vs Tatsuro Taira · Replay clock R1 5:00"** (the seconds follow the video). That is the broadcast score bug, read for display only; the second clock is labelled, not aligned. Near the very end of the file it reads "Video: no clock".
4. Skeletons: both fighters are drawn on the video from the stored samples, and the note at the bottom right reads "Pose sample at 20:12 · 1221 samples" (the time follows the video; the sample count is from the old cache and will differ after a rebuild).
5. Say what is true: the header still says "Replay clock · Round 1 of 5" while the video is in round 3 (the graphic line shows both). Press **+60 s** until the header reads Round 3 if you want them to agree (this alignment was not rehearsed). Win chances stay unchanged by the video. The position and danger panels read "not trained yet"; video does not change the odds.

## 3. Paper trade and settlement (about 1 min)

Go back to the step 1 fight (stop the server, rerun the step 1 command).

1. Press **+60 s** about nine times to reach Round 2.
2. Press **L** (Buy most likely; each paper order is 1 to 1,000 contracts, and Sell all can close a larger position in one row; a live sell needs a Kalshi quote under 5 s old). Seen: a toast "Paper buy filled at the ask" and a row "R2 2:11 · Buy 10 Israel Adesanya · 76¢ · fee $0.13 · Model 74.0% vs ask 76¢ · net -4.0 pts after fees". The reason text says the model thought this was overpriced. That is the point: the model does not beat the market. (**V**, Buy best value, shows "No pick clears the 5-point edge right now" because no pick clears the margin; the page says "No pick · below minimum net margin".)
3. Keep pressing **+60 s** (about 21 more, 30 in all) or play at 30 times until the clock shows **Ended**. Seen: the header names the result ("Result: Roman Kopylov won by decision", from the stored Kalshi settlements), "Final session P&L −$7.73" and a row "Settled 10 Israel Adesanya · 0¢ · Official result: Kalshi paid 0¢ for KXUFCFIGHT-26DEC05ADEKOP-ADE". Kopylov won, so the trade lost its whole stake plus fee. The model had him at 85.3% before the last round.
4. Each rewind or restart forks a new ledger file under `data/paper/` (names end `-r2`, `-r3`).

## 4. Contact labeler, with scratch labels (about 45 s)

```sh
UFC_CONTACT_LABELS=/tmp/demo-contact.jsonl python -m scripts.ufc_ringside --contact --open
```

- Header: "1 of 687 · today 0 · last hour 0", then "audit contacts 0/200 · 0/5 fights · windows with a clear leader 0/100 · 0/4 fights", then Ready.
- Press **C** (clinch), **3** (control none), **Enter**. Seen: "Saved", counters go to "2 of 687 · today 1" and the next 3-second clip loads.
- Press **L**: saves the next window with the same position and control as the last one ("same as last"). Press **U**: undoes the last save ("Undone", counter goes back).
- If the labeler refuses to start with "Not serving the labeling session", the frozen audit file names footage that has changed or is missing from the index; it is not a demo fault.
- Say: these labels are what the position model needs; the real file is untouched because of `UFC_CONTACT_LABELS`.

## 5. Label progress

```sh
python -m scripts.ufc_label_status                                   # real labels
python -m scripts.ufc_label_status --labels /tmp/demo-contact.jsonl  # what you just did
```

Real labels, as of this run: "Audit contacts 23/200 over 4/5 fights; clear control 21/100 over 4/4 fights (42/600 audit windows labeled)", then a per-fight table (labeled, remaining, contacts) and "Label next ... contacts 401766386". Pace line: median 8 s per save over 53 saves, "About 0.9 h of labeling left to both minimums". Under 20 saves it says "not enough saves yet" and gives no hours; undone saves are not counted.

## 6. Accuracy page, with the gates withheld

```sh
python -m scripts.ufc_proof --static          # or without --static: serves on port 8770
open data/proof/proof.html
```

Seen, top to bottom:

- **"The market beat our model"**: Brier 0.180 for Kalshi's midpoint vs 0.203 for ours over 532 comparisons; paper result **−$5.23 on $77.23**; "No edge demonstrated".
- **G1 to G4: "Not yet"**, each with its own reason. G1: pilot minimums not met (audit contacts 23 over 4 fights, need 200 over 5; clear control labels 21 over 4, need 100 over 4). G2: no position report yet. G3: "No danger report with scored windows". G4: no video ablation, the perception model is not trained. Contact region containment is shown as measured, not gated (77 of 93, 0.828; 5 false regions of 107).
- **G5: "Inconclusive"**: the fight-state numbers reproduced exactly (0 of 236 fields differ) at commit 8fcff00; danger and position could not be rerun. The in-round layer has changed since, so a rerun today reports a mismatch until `python -m scripts.ufc_fight_state` regenerates `data/fight_state_report.json`.
- **Unseen fights: 373 test fights** (the table counts forecasts, one per round or fight, and its column says so): round model Brier 0.189, accuracy 0.691, against Elo only 0.247 / 0.552.
- **"What this does not show"** closes the page. Read it out.

The point to make: gates are fixed in advance and withheld rather than faked.

## 7. End-to-end run

```sh
python -m scripts.ufc_e2e --fight 401436431 --out /tmp/e2e-demo.json   # decodes video, about 20 s per pass, needs 1 GB free
```

The command prints the headline numbers and then the output path. Without `--out` it writes `data/e2e/<fight>-<timestamp>.json`, so the saved evidence file is never overwritten. Numbers (from the saved run, `data/e2e/401436431.json`, 149 frames, one per second, 640x360):

| Measure | Result |
|---|---|
| Exceptions | 0 |
| Identical model output with network blocked and with odds removed | yes |
| Latency per frame | 0.136 s median, 0.152 s p95 (pose is 0.119 s of it) |
| Throughput | 7.5 frames/s, 7.6 s of video per wall second |
| Peak memory | 356 MB (380 MB in the other two passes) |
| Network-blocked pass | blocked, 0 connection attempts from the pipeline |

Say: this proves it runs and survives with the network off. The quote was synthetic, so its 127 "paper buy" decisions are not evidence of anything.

---

## Bugs and rough edges, by step

1. **Step 2, no skeletons.** Fixed: the page now finds the stored caches for videos the raw index has no hash for.
2. **Step 2, two clocks.** Fixed by labelling, not aligning: the header says "Replay clock", the graphic line says "Video: R3 4:14" and adds the replay clock when they differ.
3. **Step 1/3, "Models not trained yet".** Fixed: the notice says win chances come from the trained round model and lists which video parts are untrained; the submission block is headed "Submission watch".
4. **Step 3, ended screen.** Fixed: the header names the winner and, where the method markets settled, the method ("by decision" means both method markets paid no).
5. **Step 3, V did nothing visible.** Fixed: "No pick clears the 5-point edge right now".
6. **Step 3, ledger names grow on every rewind.** Left as is on purpose: each rewind opens a new `-rN` file so an earlier timeline's settled trades can never be overwritten. Delete old `data/paper/*-rN.jsonl` files by hand after a demo.
7. **Step 1, Kalshi age.** Fixed: in replay it reads "Kalshi 45s in replay time" (age of the quote at that replay moment), or a dash when unknown.
8. **Step 4, favicon 404.** Fixed: the server answers `/favicon.ico` with 204 and the proof page carries an inline icon.
9. **Step 5, pace line.** Fixed: no hours estimate under 20 saves, undone saves are not counted.
10. **Step 6, port clash.** Fixed: the proof page defaults to 8770. `--static` still always writes `data/proof/` (`--data` only chooses which reports are read); the help text now says so.
11. **Step 6, "373 test fights" next to 706 rows.** Fixed: the column is headed "Forecasts (rounds, not fights)".
12. **Step 7, e2e output.** Fixed: prints the headline numbers, and the default output name carries a timestamp.
13. **Docs.** Fixed: INPLAY.md names `UFC_CONTACT_LABELS` next to the labeler command.
