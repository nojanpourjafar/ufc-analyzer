"""Live picks: predict the next card with the backtested model, log each pick once, grade it later.

predictions/picks.csv is append-only: a fight's first prediction is never changed, fights that may
have started are skipped, and the commit that adds a row is the public proof it came first.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from ufc_analyzer.backtest import FIRST_YEAR, live_k
from ufc_analyzer.features import FEATURES, FighterHistory, build_features
from ufc_analyzer.market import american_to_decimal, name_key, no_vig_prob
from ufc_analyzer.model import LogisticModel, fit, predict

LOG_COLUMNS = ["fight_id", "event", "start", "weight_class", "bout_order", "fighter_1", "fighter_2", "p_1",
               "p_elo_1", "p_market_1", "ml_1", "ml_2", "known_1", "known_2", "edge_1", "edge_2",
               "predicted_at"]  # fmt: skip

# Reasons shown with a pick: (expected sign, wording for the fighter it favours). A feature is only
# quoted when the fitted weight has the expected sign; weights that only make sense jointly with Elo
# (e.g. recent form, which Elo already covers) still count in the probability but aren't quoted.
REASONS = {
    "elo_logit": (1, "higher Elo"), "age_diff": (-1, "younger"), "reach_in_diff": (1, "longer reach"),
    "height_in_diff": (1, "taller"), "sig_landed_pm_diff": (1, "lands more strikes"),
    "sig_absorbed_pm_diff": (-1, "absorbs fewer strikes"), "sig_defence_diff": (1, "better strike defence"),
    "sig_accuracy_diff": (1, "more accurate striking"), "td_per15_diff": (1, "more takedowns"),
    "td_accuracy_diff": (1, "more accurate takedowns"), "td_defence_diff": (1, "better takedown defence"),
    "ctrl_share_diff": (1, "more control time"), "sub_att_per15_diff": (1, "more submission attempts"),
    "finish_rate_diff": (1, "finishes more often"), "finished_rate_diff": (-1, "finished less often"),
    "win_rate_diff": (1, "better UFC record"), "ufc_fights_diff": (1, "more UFC experience"),
    "form_last3_diff": (1, "better recent form"), "kd_per15_diff": (1, "more knockdowns"),
    "days_since_last_diff": (-1, "more active"),
}  # fmt: skip


@dataclass
class LiveModel:
    hist: FighterHistory
    model: LogisticModel
    k: float
    trained_through: pd.Timestamp
    n_fights: int
    by_key: dict[str, str]  # name_key -> name as ufcstats spells it

    def resolve(self, name: str) -> str:
        """The ufcstats spelling of a name from another source (accents, spacing), or the name as given."""
        return self.by_key.get(name_key(name), name)

    def known(self, name: str) -> bool:
        return self.hist.record[name]["fights"] > 0 if name in self.hist.record else False

    def matchup(self, a: str, b: str, when: pd.Timestamp) -> tuple[float, float, pd.Series]:
        """(P(a wins), Elo's P(a wins), each feature's contribution to a's log-odds)."""
        if when.normalize() <= self.trained_through.normalize():
            raise ValueError("matchup date must be after the last training date")
        row = self.hist.features(a, b, when)
        x = np.array([[row[f] for f in FEATURES]], dtype=float)
        contrib = pd.Series(self.model.coef * np.nan_to_num(x[0]) / self.model.scale, index=FEATURES)
        return float(predict(self.model, x)[0]), self.hist.elo.win_prob(a, b), contrib


def train_live(tables: dict[str, pd.DataFrame], first_year: int = FIRST_YEAR) -> LiveModel:
    """The backtested model, refit on every fight so far."""
    fights = tables["fights"]
    k = live_k(fights, first_year)
    X, hist = build_features(fights, tables["fight_stats"], tables["fighters"], k)
    decisive = (fights["result"] != 0.5).to_numpy()
    model = fit(X[FEATURES].to_numpy(float)[decisive], fights["result"].to_numpy()[decisive])
    # profiles first, so a name with UFC fights wins any clash; debutants often only have a profile
    by_key = {name_key(n): n for n in tables["fighters"]["name"]}
    by_key.update({name_key(n): n for n in set(fights["fighter_a"]) | set(fights["fighter_b"])})
    return LiveModel(hist, model, k, fights["date"].max(), int(decisive.sum()), by_key)


def reasons(model: LogisticModel, contrib: pd.Series, n: int = 2) -> tuple[str, str]:
    """Up to n quoted reasons for each side, strongest first."""
    coef = pd.Series(model.coef, index=FEATURES)
    usable = [f for f, (sign, _) in REASONS.items() if np.sign(coef[f]) == sign]
    c = contrib[usable]
    side_1 = [REASONS[f][1] for f in c[c > 0.02].sort_values(ascending=False).index[:n]]
    side_2 = [REASONS[f][1] for f in c[c < -0.02].sort_values().index[:n]]
    return "; ".join(side_1), "; ".join(side_2)


def bout_day(start: pd.Timestamp) -> pd.Timestamp:
    return start.tz_convert("America/New_York").tz_localize(None).normalize()


def make_picks(card: pd.DataFrame, lm: LiveModel, now: pd.Timestamp) -> pd.DataFrame:
    """Predictions for the card's fights that haven't started (start more than 5 minutes away)."""
    rows = []
    for f in card.itertuples():
        if f.state != "pre" or f.start <= now + pd.Timedelta(minutes=5):
            continue
        a, b = lm.resolve(f.fighter_1), lm.resolve(f.fighter_2)
        p, p_elo, contrib = lm.matchup(a, b, bout_day(f.start))
        edge_1, edge_2 = reasons(lm.model, contrib)
        has_odds = pd.notna(f.ml_1) and pd.notna(f.ml_2) and f.ml_1 != 0 and f.ml_2 != 0
        p_market = (
            float(no_vig_prob(american_to_decimal([f.ml_1]), american_to_decimal([f.ml_2]))[0])
            if has_odds
            else np.nan
        )
        rows.append(
            {
                "fight_id": f.fight_id, "event": f.event, "start": f.start, "weight_class": f.weight_class,
                "bout_order": f.bout_order, "fighter_1": f.fighter_1, "fighter_2": f.fighter_2,
                "p_1": round(p, 4), "p_elo_1": round(p_elo, 4),
                "p_market_1": round(p_market, 4) if has_odds else np.nan, "ml_1": f.ml_1, "ml_2": f.ml_2,
                "known_1": lm.known(a), "known_2": lm.known(b), "edge_1": edge_1, "edge_2": edge_2,
                "predicted_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )  # fmt: skip
    return pd.DataFrame(rows, columns=LOG_COLUMNS)


def _bout_keys(log: pd.DataFrame) -> list[tuple]:
    """One key per bout that ignores which fighter ESPN listed first."""
    return [
        (i, frozenset((name_key(a), name_key(b))))
        for i, a, b in zip(log["fight_id"], log["fighter_1"], log["fighter_2"])
    ]


def read_log(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)
    text_columns = ["fight_id", "event", "fighter_1", "fighter_2"]
    log = pd.read_csv(path, dtype=dict.fromkeys(text_columns, str), on_bad_lines="warn")
    start = pd.to_datetime(log["start"], format="mixed", utc=True, errors="coerce")
    predicted_at = pd.to_datetime(
        log["predicted_at"], format="%Y-%m-%dT%H:%M:%S%z", utc=True, errors="coerce"
    )
    p_1 = pd.to_numeric(log["p_1"], errors="coerce")
    p_elo_1 = pd.to_numeric(log["p_elo_1"], errors="coerce")
    order = pd.to_numeric(log["bout_order"], errors="coerce")
    valid = (
        log[text_columns].apply(lambda col: col.str.strip().fillna("").ne("")).all(axis=1)
        & log[["known_1", "known_2"]].notna().all(axis=1)
        & start.notna()
        & predicted_at.notna()
        & p_1.between(0, 1)
        & p_elo_1.between(0, 1)
        & order.notna()
    )
    if not valid.all():
        # Keep the original bytes in the append-only log, and snapshot rejected rows once per sidecar.
        tmp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                tmp = Path(stream.name)
                log.loc[~valid].to_csv(stream, index=False)
            tmp.replace(path.with_suffix(".quarantine.csv"))
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    log = log.assign(start=start, p_1=p_1, p_elo_1=p_elo_1, bout_order=order).loc[valid]
    # a bout an old file holds twice (fighters flipped) counts once, the first pick; the file is untouched
    return log.loc[~pd.Series(_bout_keys(log), index=log.index).duplicated()]


def append_picks(path: Path, picks: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Add picks for fights not yet in the log; existing rows are never rewritten. Returns (log, added)."""
    log = read_log(path)
    # keyed on the fighters too: a late replacement keeps ESPN's fight id but is a new fight to predict
    seen = set(_bout_keys(log))
    keys = pd.Series(_bout_keys(picks), index=picks.index)
    new = picks.loc[~keys.isin(seen) & ~keys.duplicated()]
    if new.empty:
        return log, 0
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("a") as f:
            f.write("\n")  # a torn last row must not swallow the first new one
    new.to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)
    return read_log(path), len(new)


def grade(log: pd.DataFrame, fights: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Add result_1 (1 if fighter_1 won, 0 if lost, 0.5 draw) and status: won / lost / draw / pending / no result.

    Results come from the ufcstats data, matched on both names within two days of the scheduled start.
    A fight still unmatched three days later (cancelled, no contest, or a name the two sources spell
    differently) is marked "no result" and left out of the scores.
    """
    keyed = fights.assign(
        ka=fights["fighter_a"].map(name_key), kb=fights["fighter_b"].map(name_key), day=fights["date"]
    )
    results, status = [], []
    for p in log.itertuples():
        k1, k2 = name_key(p.fighter_1), name_key(p.fighter_2)
        day = p.start.tz_convert(None).normalize()
        near = keyed[(keyed["day"] - day).abs() <= pd.Timedelta(days=2)]
        hit = near[((near["ka"] == k1) & (near["kb"] == k2)) | ((near["ka"] == k2) & (near["kb"] == k1))]
        if len(hit):
            h = hit.iloc[0]
            r = h["result"] if h["ka"] == k1 else 1 - h["result"]
            results.append(r)
            status.append("draw" if r == 0.5 else ("won" if (r == 1) == (p.p_1 >= 0.5) else "lost"))
        else:
            results.append(np.nan)
            status.append("pending" if now - p.start < pd.Timedelta(days=3) else "no result")
    return log.assign(result_1=results, status=status)
