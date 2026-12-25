"""Pre-fight features for each fighter, built only from fights that already happened.

`FighterHistory` walks fights in date order. `features(a, b, date)` describes a matchup using only
what has been applied so far; `update(...)` then adds a finished fight. The backtest and live
predictions both go through these two calls, so they see the same features.
"""

from __future__ import annotations

from collections import defaultdict, deque
from itertools import groupby
from operator import attrgetter

import numpy as np
import pandas as pd

from ufc_analyzer.elo import EloModel, Glicko, method_weight

# Each is computed per fighter; the model sees fighter_a minus fighter_b.
SIDE_FEATURES = [
    "ufc_fights",
    "debut",
    "win_rate",
    "form_last3",
    "finish_rate",
    "finished_rate",
    "days_since_last",
    "age",
    "height_in",
    "reach_in",
    "sig_landed_pm",
    "sig_absorbed_pm",
    "sig_accuracy",
    "sig_defence",
    "td_per15",
    "td_accuracy",
    "td_defence",
    "sub_att_per15",
    "kd_per15",
    "ctrl_share",
]
# Time away, and what a fighter did beyond what the opponents usually allow.
LAYOFF_FEATURES = ["log_gap", "gap_year", "gap_two", "busy"]
ADJUSTED_FEATURES = ["adj_sig_off", "adj_sig_def", "adj_td_off", "adj_td_def", "adj_ctrl"]
DIFF_FEATURES = SIDE_FEATURES + LAYOFF_FEATURES + ADJUSTED_FEATURES
RATING_FEATURES = ["elo_glicko_fast", "elo_method"]
FEATURES = ["elo_logit"] + [f"{f}_diff" for f in DIFF_FEATURES] + RATING_FEATURES
GLICKO_FAST = {"start_rd": 350, "rd_per_day": 7}
METHOD_ELO = {"k": 96.0, "finish": 1.3, "split": 0.6}
LABELS = {
    "elo_logit": "Elo rating",
    "age_diff": "Age",
    "form_last3_diff": "Recent form (last 3)",
    "sig_absorbed_pm_diff": "Strikes absorbed / min",
    "td_per15_diff": "Takedowns / 15 min",
    "sig_landed_pm_diff": "Strikes landed / min",
    "sig_defence_diff": "Strike defence",
    "win_rate_diff": "UFC win rate",
    "ufc_fights_diff": "UFC experience",
    "debut_diff": "UFC debut",
    "reach_in_diff": "Reach",
    "td_defence_diff": "Takedown defence",
    "finished_rate_diff": "Times finished",
    "kd_per15_diff": "Knockdowns / 15 min",
    "finish_rate_diff": "Finish rate",
    "ctrl_share_diff": "Control time share",
    "td_accuracy_diff": "Takedown accuracy",
    "sig_accuracy_diff": "Strike accuracy",
    "sub_att_per15_diff": "Sub attempts / 15 min",
    "days_since_last_diff": "Days since last fight",
    "height_in_diff": "Height",
    "log_gap_diff": "Length of layoff",
    "gap_year_diff": "Over a year away",
    "gap_two_diff": "Over two years away",
    "busy_diff": "Fights in the past year",
    "adj_sig_off_diff": "Strikes vs opponent's usual",
    "adj_sig_def_diff": "Strikes held below usual",
    "adj_td_off_diff": "Takedowns vs opponent's usual",
    "adj_td_def_diff": "Takedowns held below usual",
    "adj_ctrl_diff": "Control, opponent-adjusted",
    "elo_glicko_fast": "Glicko rating",
    "elo_method": "Elo, finishes weighted",
}
FINISHES = ("KO", "TKO", "Submission")
RATE_STATS = ("sig_landed", "sig_absorbed", "td_landed", "sub_att", "kd", "ctrl_sec")
TOTALS = [
    *(f"{key}_minutes" for key in RATE_STATS),
    "minutes",
    "sig_landed",
    "sig_attempted",
    "sig_absorbed",
    "sig_faced",
    "td_landed",
    "td_attempted",
    "td_allowed",
    "td_faced",
    "sub_att",
    "kd",
    "ctrl_sec",
]


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else np.nan


def _rate(total: float, minutes: float, prior: float) -> float:
    """Blend the observed rate with 15 minutes at a fixed prior rate."""
    return (total + 15 * prior) / (minutes + 15)


def _accuracy(landed: float, attempted: float, prior_attempts: int, prior_accuracy: float) -> float:
    return (landed + prior_attempts * prior_accuracy) / (attempted + prior_attempts)


def keyed_fights(fights: pd.DataFrame) -> pd.DataFrame:
    """Use athlete IDs internally, leaving the source names available for stats and display."""
    keyed = fights.copy()
    for side in ("fighter_a", "fighter_b"):
        names = fights[side]
        ids = fights.get(side + "_id", pd.Series(index=fights.index, dtype=str)).astype("string")
        # The legacy results CSV omits athlete IDs. ESPN confirms these two distinct careers.
        if "weight_class" in fights:
            silva = names.eq("Bruno Silva") & ids.isna()
            ids.loc[silva] = fights.loc[silva, "weight_class"].map(
                {"Flyweight Bout": "3895544", "Middleweight Bout": "4333158"}
            )
        keyed[side] = ids.fillna(names)
    return keyed


class FighterHistory:
    def __init__(self, fighters: pd.DataFrame, k: float):
        self.elo = EloModel(k=k)
        keys = (
            fighters["fighter_id"].astype("string").fillna(fighters["name"])
            if "fighter_id" in fighters
            else fighters["name"]
        )
        profiles = fighters.set_index(keys)
        self.profile = profiles[~profiles.index.duplicated(keep=False)][
            ["height_in", "reach_in", "dob"]
        ].to_dict("index")
        self.names: dict[str, str] = {}
        self.totals: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(TOTALS, 0.0))
        self.record: dict[str, dict[str, float]] = defaultdict(
            lambda: {"fights": 0, "wins": 0.0, "finish_wins": 0, "finished": 0}
        )
        self.recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=3))
        self.last_date: dict[str, pd.Timestamp] = {}
        self.dates: dict[str, deque] = defaultdict(lambda: deque(maxlen=6))
        self.adjusted = defaultdict(lambda: dict.fromkeys([*ADJUSTED_FEATURES, "minutes"], 0.0))
        self.glicko = Glicko(**GLICKO_FAST)
        self.method_elo = EloModel(k=METHOD_ELO["k"])

    def side(self, f: str, date: pd.Timestamp) -> dict[str, float]:
        rec, tot, prof = self.record[f], self.totals[f], self.profile.get(f, {})
        n = rec["fights"]
        recent = self.recent[f]
        dob = prof.get("dob")
        gap = (date - self.last_date[f]).days if f in self.last_date else np.nan
        adjusted = self.adjusted[f]
        return {
            **{key: adjusted[key] / (adjusted["minutes"] + 15) for key in ADJUSTED_FEATURES},
            "log_gap": np.log1p(gap),
            "gap_year": float(gap > 365),
            "gap_two": float(gap > 730),
            "busy": sum((date - d).days <= 365 for d in self.dates[f]),
            "ufc_fights": n,
            "debut": int(n == 0),
            "win_rate": (rec["wins"] + 1) / (n + 2),  # shrunk toward 50% for short records
            "form_last3": sum(recent) / len(recent) if recent else np.nan,
            "finish_rate": _ratio(rec["finish_wins"], n),
            "finished_rate": _ratio(rec["finished"], n),
            "days_since_last": gap,
            "age": (date - dob).days / 365.25 if isinstance(dob, pd.Timestamp) else np.nan,
            "height_in": prof.get("height_in", np.nan),
            "reach_in": prof.get("reach_in", np.nan),
            "sig_landed_pm": _rate(tot["sig_landed"], tot["sig_landed_minutes"], 4),
            "sig_absorbed_pm": _rate(tot["sig_absorbed"], tot["sig_absorbed_minutes"], 4),
            "sig_accuracy": _accuracy(tot["sig_landed"], tot["sig_attempted"], 50, 0.45),
            "sig_defence": 1 - _accuracy(tot["sig_absorbed"], tot["sig_faced"], 50, 0.45),
            "td_per15": _rate(15 * tot["td_landed"], tot["td_landed_minutes"], 1.5),
            "td_accuracy": _accuracy(tot["td_landed"], tot["td_attempted"], 5, 0.40),
            "td_defence": 1 - _accuracy(tot["td_allowed"], tot["td_faced"], 5, 0.40),
            "sub_att_per15": _rate(15 * tot["sub_att"], tot["sub_att_minutes"], 0.5),
            "kd_per15": _rate(15 * tot["kd"], tot["kd_minutes"], 0.3),
            "ctrl_share": _rate(tot["ctrl_sec"] / 60, tot["ctrl_sec_minutes"], 0.2),
        }

    def features(self, a: str, b: str, date: pd.Timestamp) -> dict[str, float]:
        sa, sb = self.side(a, date), self.side(b, date)
        p = self.elo.win_prob(a, b)
        out = {"elo_logit": float(np.log(p / (1 - p)))}
        out.update({f"{f}_diff": sa[f] - sb[f] for f in DIFF_FEATURES})
        m = self.method_elo.win_prob(a, b)
        out["elo_glicko_fast"] = float(self.glicko.logit(a, b, date))
        out["elo_method"] = float(np.log(m / (1 - m)))
        return out

    def update(
        self,
        a: str,
        b: str,
        result: float,
        date: pd.Timestamp,
        method: str,
        minutes: float,
        stats_a: dict | None,
        stats_b: dict | None,
    ) -> None:
        both = stats_a is not None and stats_b is not None and minutes > 0
        # Each fighter's record before this bout: what the other is measured against.
        before = {f: self.side(f, date) for f in (a, b)} if both else {}
        self.elo.update(a, b, result)
        self.glicko.update(a, b, result, date)
        self.method_elo.k = METHOD_ELO["k"] * method_weight(method, METHOD_ELO["finish"], METHOD_ELO["split"])
        self.method_elo.update(a, b, result)
        if both:
            self._adjust(a, b, before, stats_a, stats_b, minutes)
        finish = isinstance(method, str) and method.startswith(FINISHES)
        for me, score, mine, theirs in ((a, result, stats_a, stats_b), (b, 1 - result, stats_b, stats_a)):
            rec = self.record[me]
            rec["fights"] += 1
            rec["wins"] += score
            rec["finish_wins"] += int(finish and score == 1)
            rec["finished"] += int(finish and score == 0)
            self.recent[me].append(score)
            tot = self.totals[me]
            if me in self.last_date:
                decay = 2 ** (-(date - self.last_date[me]).days / 730)
                for key in TOTALS:
                    tot[key] *= decay
            self.last_date[me] = date
            self.dates[me].append(date)
            if mine is None or theirs is None or not minutes > 0:
                continue
            tot["minutes"] += minutes
            for landed, attempted, source, kind in (
                ("sig_landed", "sig_attempted", mine, "sig"),
                ("sig_absorbed", "sig_faced", theirs, "sig"),
                ("td_landed", "td_attempted", mine, "td"),
                ("td_allowed", "td_faced", theirs, "td"),
            ):
                hits, tries = source[kind + "_landed"], source[kind + "_attempted"]
                if pd.notna(hits) and pd.notna(tries):
                    tot[landed] += hits
                    tot[attempted] += tries
                    if landed in RATE_STATS:
                        tot[landed + "_minutes"] += minutes
            for key in ("sub_att", "kd", "ctrl_sec"):
                if pd.notna(mine[key]):
                    tot[key] += mine[key]
                    tot[key + "_minutes"] += minutes

    def _adjust(self, a, b, before, stats_a, stats_b, minutes):
        """What each did minus what the opponent's earlier record said they usually allow (or do)."""
        for me, other, mine, theirs in ((a, b, stats_a, stats_b), (b, a, stats_b, stats_a)):
            opp, adjusted = before[other], self.adjusted[me]
            expected = {
                "adj_sig_off": (mine["sig_landed"], opp["sig_absorbed_pm"] * minutes),
                "adj_sig_def": (opp["sig_landed_pm"] * minutes, theirs["sig_landed"]),
                "adj_td_off": (mine["td_landed"], (1 - opp["td_defence"]) * mine["td_attempted"]),
                "adj_td_def": (opp["td_per15"] * minutes / 15, theirs["td_landed"]),
                "adj_ctrl": ((mine["ctrl_sec"] - theirs["ctrl_sec"]) / 60, 0.0),
            }
            for key, (hi, lo) in expected.items():
                if pd.notna(hi - lo):
                    adjusted[key] += hi - lo
            # Control counts more against an opponent who usually holds it.
            if pd.notna(mine["ctrl_sec"]):
                adjusted["adj_ctrl"] += opp["ctrl_share"] * minutes * 0.5
            adjusted["minutes"] += minutes


def build_features(
    fights: pd.DataFrame, fight_stats: pd.DataFrame, fighters: pd.DataFrame, k: float
) -> tuple[pd.DataFrame, FighterHistory]:
    """Return one row of pre-fight FEATURES per fight (same order as `fights`) and the final history.

    Fights must be sorted by date. All fights on a date get their features before any of them is
    applied, so nothing from a card leaks into the same card.
    """
    if not fights["date"].is_monotonic_increasing:
        raise ValueError("fights must be sorted by date")
    stats = fight_stats.set_index(["event", "bout", "fighter"]).to_dict("index")
    hist = FighterHistory(fighters, k)
    keyed = keyed_fights(fights)
    keyed["date"] = keyed["date"].dt.normalize()
    for side in ("fighter_a", "fighter_b"):
        hist.names.update(zip(keyed[side], fights[side]))
        keyed[side + "_name"] = fights[side]
    rows: list[dict] = []
    for date, group in groupby(keyed.itertuples(index=False), attrgetter("date")):
        day = list(group)
        rows.extend(hist.features(f.fighter_a, f.fighter_b, date) for f in day)
        for f in day:
            hist.update(
                f.fighter_a,
                f.fighter_b,
                f.result,
                f.date,
                f.method,
                f.minutes,
                stats.get((f.event, f.bout, f.fighter_a_name)),
                stats.get((f.event, f.bout, f.fighter_b_name)),
            )
    return pd.DataFrame(rows, index=fights.index, columns=FEATURES), hist
