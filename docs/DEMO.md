# Founder demo (5 minutes)

Run every command from the project root. Nothing here uses real money, odds never reach the model, and the video stays on this Mac. Each step below was run on 2026-12-19; "Seen" is what the screen showed.

**Before you start (2 minutes, off camera)**

```sh
source .venv/bin/activate        # or prefix commands with .venv/bin/python
lsof -iTCP:8765 -sTCP:LISTEN     # nothing else should hold the port you use
export UFC_CONTACT_LABELS=/tmp/demo-contact.jsonl   # step 4 only: keeps your real labels untouched
```

Run one server at a time and stop it (Ctrl-C) before the next step. Use `--port 8791` if 8765 is busy.

> **Known gap before demoing skeletons (step 2):** every cached skeleton file is from an older tracker version, so the page says "pose not built for this tracker version" and draws no skeletons. Rebuild the one fight you will show beforehand (decodes video, takes a while, do not do it live):
> `python scripts/ufc_fightvision.py cache 401867610`
> Then reload step 2 and check that the note under the video reads "Pose from stored samples · one per second". If you cannot rebuild, say plainly that skeletons are shown in the README GIF (`docs/figures/fight-vision.gif`) and skip to the score-bug line.

---

## 1. Ringside replay with KO / submission prices (about 1.5 min)

```sh
python scripts/ufc_ringside.py --replay 600062700/401938020 --open
```

This is Adesanya vs Kopylov, 2026-12-05. Say: "The model only sees what had happened up to the cursor."

- **Clock and round** are top centre ("5:00 · Round 1 of 5"). A and B are alphabetical, not corners.
- **Win chances** at the left and right start at 56.0% / 44.0% (history only). They change only when a round's stats arrive: press **+60 s** nine times and, once round 1 is in, they jump to **74.0% / 26.0%** (Round 2, 2:11).
- **Kalshi table** ("Kalshi · paper prices"): winner mid and bid/ask, a 60 s change, and **KO** and **Sub** prices. At the start: Adesanya 61¢ (KO 37/40¢), Kopylov 38¢ (KO 26/27¢, Sub 4/5¢). "no quote yet" means the market had no price at that moment.
- **Momentum plot by keyboard:** click the plot (or Tab to it), then **Left / Right** move the cursor 5 s, **Shift+Left / Right** 60 s, **Home / End** jump, **Enter** jumps the replay there. The caption under it reads e.g. "R2 2:26, Israel Adesanya 0.0 pp over 60 s". Dashed line is the Kalshi price, dotted line your buy price.
- To skip ahead: **+60 s**, or **P** to play at the speed selector (1, 10 or 30 times).

## 2. Local video: skeletons, contact region, score bug (about 1 min)

Two modes, honestly: the replay in step 1 and the video are separate. The replay runs on ESPN data and Kalshi prices; the video is a local file. They only meet when it is the same fight, and Ringside does not line them up for you. Van vs Taira (2026-05-09) is indexed for video **and** replayable, so use it:

```sh
python scripts/ufc_ringside.py --replay 600058947/401867610 --open
```

1. Under "No video loaded" click **Choose File** and pick `data/videos/GREATEST FLYWEIGHT FIGHT OF ALL TIME_ _ Joshua Van vs Tatsuro Taira.mp4`.
2. Seen: the footage appears with a "Video loaded" note. Click the video (or press play in its controls).
3. After a second or two the line under the video reads **"Graphic ok R3 4:14 · Joshua Van vs Tatsuro Taira"**. That is the broadcast score bug, read for display only.
4. Skeletons and the contact region appear on the video once the cache is rebuilt (see the gap above). The note at the bottom right of the video says "Pose from stored samples · one per second".
5. Say what is true: the header still says "Round 1 of 5 · 5:00" while the video is in round 3. Press **+60 s** until the header reads Round 3 if you want them to agree (this alignment was not rehearsed). The position and danger panels read "not trained yet"; video does not change the odds.

## 3. Paper trade and settlement (about 1 min)

Go back to the step 1 fight (stop the server, rerun the step 1 command).

1. Press **+60 s** about nine times to reach Round 2.
2. Press **L** (Buy most likely). Seen: a toast "Paper buy filled at the ask" and a row "R2 2:11 · Buy 10 Israel Adesanya · 76¢ · fee $0.13 · Model 74.0% vs ask 76¢ · net -4.0 pts after fees". The reason text says the model thought this was overpriced. That is the point: the model does not beat the market. (**V**, Buy best value, does nothing here because no pick clears the 5-point margin; the page says "No pick · below minimum net margin".)
3. Keep pressing **+60 s** (about 25 more) or play at 30 times until the clock shows **Ended**. Seen: "Final session P&L −$7.64" and a row "Settled 10 Israel Adesanya · 0¢ · Official result: Kalshi paid 0¢ for KXUFCFIGHT-26DEC05ADEKOP-ADE". Adesanya lost, so the trade lost its whole stake plus fee. The model had him at 85.3% before the last round.
4. Each rewind or restart forks a new ledger file under `data/paper/` (names end `-r2`, `-r3`).

## 4. Contact labeler, with scratch labels (about 45 s)

```sh
UFC_CONTACT_LABELS=/tmp/demo-contact.jsonl python -m scripts.ufc_ringside --contact --open
```

- Header: "1 of 802 · today 0 · last hour 0", then "audit contacts 0/200 · 0/5 fights · clear control 0/100 · 0/4 fights", then Ready.
- Press **C** (clinch), **3** (control none), **Enter**. Seen: "Saved", counters go to "2 of 802 · today 1" and the next 3-second clip loads.
- Press **L**: saves the next window with the same position and control as the last one ("same as last"). Press **U**: undoes the last save ("Undone", counter goes back).
- Say: these labels are what the position model needs; the real file is untouched because of `UFC_CONTACT_LABELS`.

## 5. Label progress

```sh
python -m scripts.ufc_label_status                                   # real labels
python -m scripts.ufc_label_status --labels /tmp/demo-contact.jsonl  # what you just did
```

Real labels, as of this run: "Audit contacts 23/200 over 4/5 fights; clear control 21/100 over 4/4 fights (42/600 audit windows labeled)", then a per-fight table (labeled, remaining, contacts) and "Label next ... contacts 401766386". Pace line: median 8 s per save, "About 0.9 h of labeling left to both minimums".

## 6. Accuracy page, with the gates withheld

```sh
python -m scripts.ufc_proof --static
open data/proof/proof.html
```

Seen, top to bottom:

- **"The market beat our model"**: Brier 0.180 for Kalshi's midpoint vs 0.203 for ours over 532 comparisons; paper result **−$5.23 on $77.23**; "No edge demonstrated".
- **G1 to G4: "Not yet"**, each with the reason: pilot minimums not met (audit contacts 23 of 200, clear control 21 of 100), so no position, danger or video-versus-round-model verdict. Contact region containment is shown as measured, not gated (77 of 93, 0.828; 5 false regions of 107).
- **G5: "Inconclusive"**: the fight-state numbers reproduced exactly (0 of 236 fields differ); danger and position could not be rerun.
- **Unseen fights: 373 test fights**: round model Brier 0.189, accuracy 0.691, against Elo only 0.247 / 0.552.
- **"What this does not show"** closes the page. Read it out.

The point to make: gates are fixed in advance and withheld rather than faked.

## 7. End-to-end run

```sh
python -m scripts.ufc_e2e --fight 401436431 --out /tmp/e2e-demo.json   # decodes video, about 20 s per pass, needs 1 GB free
```

The command prints only the output path. Numbers (from the saved run, `data/e2e/401436431.json`, 149 frames, one per second, 640x360):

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

1. **Step 2, no skeletons right now.** `scripts/ufc_ringside.py:902` returns "pose not built for this tracker version" for all 8 indexed fights (cache keyed to `TRACKER_VERSION = 9`, `ufc_analyzer/vision/pipeline.py:23`). Fix: rebuild caches before any demo; reword the note to "Skeletons need a rebuild: run `ufc_fightvision.py cache <id>`" so a viewer is not left guessing.
2. **Step 2, replay clock and video disagree.** Header says "Round 1 of 5 · 5:00" while the score bug reads "R3 4:14" (`dashboard/ringside.js:179`, graphic line at `:399`). Fix: when the graphic reads a round and clock, show "video R3 4:14 vs replay R1 5:00" or offer a one-click align.
3. **Step 1/3, "Models not trained yet" next to working forecasts.** `dashboard/ringside.js:187` and the "Forecast · not trained yet" heading (`dashboard/ringside.html:86`, `ringside.js:205`) read as if the win chances were fake; they come from the trained round model, only the video models are untrained. Fix: "Video models not trained yet · win chances use the round model".
4. **Step 3, the ended screen never names the winner.** `dashboard/ringside.js:182` stops at "Ended" with the settled ledger row only. A viewer sees P&L −$7.64 with no result line. Fix: add "Result: Kopylov won" in the header at Ended.
5. **Step 3, "Buy best value" silently does nothing.** The key V shows no message when no pick clears the margin (the list says "No pick" lower on the page). Fix: toast "No value pick right now".
6. **Step 3, ledger names grow on every rewind** (`ufc_analyzer/paper.py:107-120`, `-r2`...). A re-run demo leaves several files in `data/paper/`. Fix: tell the viewer, or add a `--session demo` default for demos.
7. **Step 1, stale Kalshi age.** The header says "Kalshi 45s" from the start of a replay even though it is a recording. Fix: hide the freshness figures in replay or label them "replayed".
8. **Step 4, favicon 404.** The labeler logs one 404 in the browser console (`scripts/ufc_ringside.py:914`, no favicon route). Cosmetic; fix by answering `/favicon.ico` with 204.
9. **Step 5, pace line misleads on tiny samples.** With 3 saves it printed "median 3s per save ... About 0.2 h left" (`scripts/ufc_label_status.py:134-145`), and it counted an undone save. Fix: print "not enough saves" under, say, 20 saves and skip undone ones.
10. **Step 6, port clash.** `ufc_proof.py:3,443` serves on 8765, the same default as Ringside and the labeler. Fix: default to 8766. Also `--static` ignores `--data` for the output folder (`:445` always writes `data/proof/`); the help text says only "instead of serving".
11. **Step 6, "373 test fights" next to 706 rows.** The table counts forecasts (two per fight, or per round) under a "fights" heading. Fix: label the column "Forecasts".
12. **Step 7, the command prints only a path** (`scripts/ufc_e2e.py:321`) and the default output is the file README cites (`data/e2e/<fight>.json`, line 318). Running the demo overwrites the evidence. Fix: print the headline numbers and require `--out` or write to a timestamped file; the examples above pass `--out`.
13. **Docs.** INPLAY.md "Fight vision" says to start the labeler with `.venv/bin/python -m scripts.ufc_ringside --contact --open` but does not mention `UFC_CONTACT_LABELS`; anyone demoing it writes into the real label file.
