# UFC Fight Analyzer

Predicts UFC fight win probabilities with Elo fighter ratings and measures how good those
probabilities are with a walk-forward backtest that never uses future fights.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q          # offline tests, should print "7 passed"
```

## Run

```bash
python scripts/ufc_fetch.py      # downloads every UFC result into data/fights.csv
python scripts/ufc_backtest.py   # walk-forward Elo backtest, scored 2010 onward
```

Fight results come from [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats),
a public, daily-updated scrape of ufcstats.com. `ufc_fetch.py` needs internet access; everything else runs offline.

## How it works

- **Cleaning** (`ufc_analyzer/data.py`): one row per fight with its event date. No-contests are dropped,
  draws count as 0.5. The two fighters are put in alphabetical order, because the source usually lists the
  winner first and keeping that order would leak the result.
- **Elo** (`ufc_analyzer/elo.py`): every fighter starts at 1500 on debut, with no home advantage. All fights
  on one date are predicted before any of them updates ratings.
- **Walk-forward backtest** (`ufc_analyzer/backtest.py`): fights from 1993 to 2009 only warm up ratings.
  Each year from 2010 on is predicted with the K factor that scored best on fights *before* that year.
- **Scoring** (`ufc_analyzer/evaluate.py`): accuracy, Brier score, log loss and a calibration table,
  next to a coin-flip baseline (always 50%).

## Reading the backtest

- **Brier / log loss**: lower is better. A coin flip scores 0.25 / 0.693; beating it is the first bar.
- **Calibration**: in each bucket `predicted` should be close to `actual`.
- **Accuracy**: Elo alone lands in the mid-50s percent. MMA is noisy, and many fights involve a debutant
  the model knows nothing about.

## Known limits

- Fighters are matched by name, so two fighters with the same name share a rating.
- Elo uses only who won: no method of victory, rounds, fight stats, age, reach or weight-class moves.
- The best K is at the top of the search grid for several early years, so a wider grid may score slightly better.
- No comparison against betting odds yet.
