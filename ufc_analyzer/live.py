"""Live picks: predict the next card with the backtested model, log each pick once, grade it later.

predictions/picks.csv is append-only: a fight's first prediction is never changed, fights that may
have started are skipped, and the commit that adds a row is the public proof it came first.
"""

from __future__ import annotations

import csv
import re
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from ufc_analyzer.backtest import FIRST_YEAR, live_k
from ufc_analyzer.features import FEATURES, FighterHistory, build_features
from ufc_analyzer.market import american_to_decimal, no_vig_prob
from ufc_analyzer.market import name_key as ascii_key
from ufc_analyzer.model import LogisticModel, fit, predict

LEGACY_COLUMNS = ["fight_id", "event", "start", "weight_class", "bout_order", "fighter_1", "fighter_2", "p_1",
               "p_elo_1", "p_market_1", "ml_1", "ml_2", "known_1", "known_2", "edge_1", "edge_2",
               "predicted_at"]  # fmt: skip
VERSION_COLUMNS = ["model_version", "train_cutoff", "inputs_sha", "logged_at"]
LOG_COLUMNS = LEGACY_COLUMNS + VERSION_COLUMNS
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
BOUT_COLUMNS = ["fight_id", "fighter_1", "fighter_2"]
SCHEDULE_COLUMNS = ["current_id", "current_start", "current_event", "id_1", "id_2"]
SCHEDULE_HEADER = BOUT_COLUMNS + SCHEDULE_COLUMNS
TORN_SCHEDULE_END = b"," * len(SCHEDULE_HEADER) + b"\n"
LINE_COLUMNS = ["later_ml_1", "later_ml_2", "later_p_market_1", "later_logged_at"]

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


# NFKD alone leaves these letters intact, so the ASCII conversion would drop them.
_EXTRA_LETTERS = str.maketrans(
    {"ł": "l", "ø": "o", "đ": "d", "ð": "d", "þ": "th", "æ": "ae", "œ": "oe", "ı": "i", "ħ": "h", "ŋ": "n"}
)


def name_key(name: str) -> str:
    return ascii_key(name.casefold().translate(_EXTRA_LETTERS))


@dataclass
class LiveModel:
    hist: FighterHistory
    model: LogisticModel
    k: float
    trained_through: pd.Timestamp
    n_fights: int
    by_key: dict[str, str]  # normalized name -> unambiguous history key

    def resolve(self, name: str, athlete_id: str | None = None) -> str:
        """Prefer a known athlete ID and never guess between namesakes."""
        key = self.by_key.get(name_key(name), name)
        if pd.notna(athlete_id):
            athlete_id = str(athlete_id)
            # A name match must never override a conflicting ID, even on a namesake's debut.
            if athlete_id in self.hist.names or self.hist.names.get(key, key) != key:
                return athlete_id
        return key

    def known(self, name: str) -> bool:
        return self.hist.record[name]["fights"] > 0 if name in self.hist.record else False

    def matchup(self, a: str, b: str, when: pd.Timestamp) -> tuple[float, float, pd.Series]:
        """(P(a wins), Elo's P(a wins), each feature's contribution to a's log-odds)."""
        if when.normalize() <= self.trained_through.normalize():
            raise ValueError("matchup date must be after the last training date")
        row = self.hist.features(a, b, when)
        x = np.array([[row[f] for f in FEATURES]], dtype=float)
        contrib = pd.Series(self.model.coef * np.nan_to_num(x[0]) / self.model.scale, index=FEATURES)
        # Hash the raw feature row in FEATURES order, before missing values are filled.
        contrib.attrs["inputs_sha"] = sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()
        contrib.attrs["train_cutoff"] = self.trained_through.date().isoformat()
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
    candidates = {}
    for key, name in hist.names.items():
        candidates.setdefault(name_key(name), set()).add(key)
    for name, keys in candidates.items():
        if len(keys) == 1:
            by_key[name] = next(iter(keys))
        else:
            by_key.pop(name, None)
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


def open_bouts(card: pd.DataFrame, now: pd.Timestamp) -> pd.Series:
    event = card["event_id"] if "event_id" in card else card["event"]
    eligible = card["state"].eq("pre") & (card["start"] > now + pd.Timedelta(minutes=5))
    return eligible.groupby(event).transform("all")


def _model_version() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        digest = sha256()
        for source in ("backtest", "data", "elo", "espn", "evaluate", "features", "live", "market", "model"):
            digest.update(source.encode())
            digest.update(sha256(Path(__file__).with_name(f"{source}.py").read_bytes()).digest())
        try:
            release = version("ufc-analyzer")
        except PackageNotFoundError:
            release = "unknown"
        return f"{release}+{digest.hexdigest()}"


def make_picks(card: pd.DataFrame, lm: LiveModel, now: pd.Timestamp) -> pd.DataFrame:
    """Only predict events still more than five minutes from their opening bout."""
    rows = []
    revision = _model_version()
    timestamp = now.tz_convert("UTC").strftime(UTC_FORMAT)
    for f in card.loc[open_bouts(card, now)].itertuples():
        if hasattr(f, "id_1"):
            a, b = lm.resolve(f.fighter_1, f.id_1), lm.resolve(f.fighter_2, f.id_2)
        else:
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
                "p_1": p, "p_elo_1": p_elo,
                "p_market_1": p_market, "ml_1": f.ml_1, "ml_2": f.ml_2,
                "known_1": lm.known(a), "known_2": lm.known(b), "edge_1": edge_1, "edge_2": edge_2,
                "predicted_at": timestamp, "logged_at": timestamp, "model_version": revision,
                **getattr(contrib, "attrs", {}),
            }
        )  # fmt: skip
    return pd.DataFrame(rows, columns=LOG_COLUMNS)


def _bout_keys(log: pd.DataFrame) -> list[tuple]:
    """One key per bout that ignores which fighter ESPN listed first."""
    return [
        (i, frozenset((name_key(a), name_key(b))))
        for i, a, b in zip(log["fight_id"], log["fighter_1"], log["fighter_2"])
    ]


def _person(name: str) -> str:
    """name_key without a quoted nickname or a Jr./Sr./II-IV suffix, which ESPN adds and drops between runs."""
    plain = re.sub(r"[\"“”][^\"“”]*[\"“”]", " ", name)
    return name_key(re.sub(r"[\s,]+(jr|sr|ii|iii|iv)\.?\s*$", "", plain.strip(), flags=re.IGNORECASE))


def _athletes(row) -> frozenset[str] | None:
    ids = (getattr(row, "id_1", None), getattr(row, "id_2", None))
    return frozenset(map(str, ids)) if all(pd.notna(i) for i in ids) else None


def _same_pair(a, b) -> bool:
    left, right = _athletes(a), _athletes(b)
    if left and right:
        return left == right
    return {_person(a.fighter_1), _person(a.fighter_2)} == {_person(b.fighter_1), _person(b.fighter_2)}


def _prior(pick, rows, *, batch=False):
    if pd.isna(pick.start):
        return None
    for row in rows:
        if pd.isna(row.start) or abs(pick.start - row.start) > pd.Timedelta(days=7):
            continue
        same_id = pick.fight_id == getattr(row, "current_id", row.fight_id)
        if pd.notna(getattr(row, "result_1", None)):
            continue
        # A different ID needs a changed start observed before the original bout could have begun.
        if (
            not batch
            and not same_id
            and (pick.start == row.start or not pd.Timestamp(pick.predicted_at) < row.start)
        ):
            continue
        if _same_pair(pick, row):
            return row
    return None


def _is_repeat(picks: pd.DataFrame, log: pd.DataFrame | None = None) -> pd.Series:
    """Collapse the incoming batch before removing bouts already in the archive."""
    seen, flags = [], []
    logged = list(log.itertuples()) if log is not None else []
    for pick in picks.assign(start=pd.to_datetime(picks["start"], utc=True)).itertuples():
        duplicate = _prior(pick, seen, batch=True) is not None
        flags.append(duplicate or _prior(pick, logged) is not None)
        if not duplicate:
            seen.append(pick)
    return pd.Series(flags, index=picks.index, dtype=bool)


def _replace_bytes(path: Path, data: bytes) -> None:
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(data)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _read_csv(path: Path, *, repair: bool) -> pd.DataFrame:
    raw = path.read_bytes()
    stream = BytesIO(raw)
    header = next(csv.reader([stream.readline().decode()], strict=True))
    lines = stream
    if header == SCHEDULE_HEADER:
        # Ignore torn bytes before decoding, including tails sealed by a subsequent append.
        lines = (line for line in stream if line.endswith(b"\n") and not line.endswith(TORN_SCHEDULE_END))
    records = csv.reader((line.decode() for line in lines), strict=True)
    rows = []
    # Track logical records, including quoted fields that span physical lines.
    while True:
        start = stream.tell()
        try:
            row = next(records, None)
            if row is None:
                break
            if row and len(row) <= len(header):
                rows.append(dict(zip(header, row)) | {"_width": len(row)})
        except (UnicodeDecodeError, csv.Error):
            if stream.tell() != len(raw):
                raise
            if not repair:
                break
            tail = raw[start:]
            _replace_bytes(path.with_suffix(f".quarantine-{sha256(tail).hexdigest()}.bin"), tail)
            _replace_bytes(path, raw[:start])
            break
    frame = pd.DataFrame(rows, columns=[*header, "_width"])
    return frame.mask(frame == "")


def _numbers(column: pd.Series) -> pd.Series:
    """Parse logged text with float(), which round-trips exactly; older pandas' to_numeric can be off by one ulp."""

    def parse(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    # pandas decides what counts as a number (it rejects "0.5_0"); float() only supplies the exact value.
    return column.map(parse).astype(float).where(pd.to_numeric(column, errors="coerce").notna())


def read_log(path: Path, *, repair: bool = True) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS + LINE_COLUMNS)
    text_columns = ["fight_id", "event", "fighter_1", "fighter_2"]
    log = _read_csv(path, repair=repair)
    # Old writers also emitted full-width rows with four empty version fields.
    complete = log.pop("_width").isin([len(LEGACY_COLUMNS), len(LOG_COLUMNS)])
    log = log.reindex(columns=LOG_COLUMNS)
    for column in ("ml_1", "ml_2", "p_market_1"):
        log[column] = _numbers(log[column])
    start = pd.to_datetime(log["start"], format="mixed", utc=True, errors="coerce")
    predicted_at = pd.to_datetime(
        log["predicted_at"], format="%Y-%m-%dT%H:%M:%S%z", utc=True, errors="coerce"
    )
    p_1 = _numbers(log["p_1"])
    p_elo_1 = _numbers(log["p_elo_1"])
    order = pd.to_numeric(log["bout_order"], errors="coerce")
    flags = {"True": True, "False": False}
    valid = (
        complete
        & log[text_columns].apply(lambda col: col.astype("string").str.strip().fillna("").ne("")).all(axis=1)
        & log[["known_1", "known_2"]].isin(flags.keys()).all(axis=1)
        & start.notna()
        & predicted_at.notna()
        & p_1.between(0, 1)
        & p_elo_1.between(0, 1)
        & order.notna()
    )
    # A legacy row has no version fields. A partially written forecast must not claim the bout.
    valid &= log[VERSION_COLUMNS].isna().all(axis=1) | (
        log["model_version"].notna()
        & pd.to_datetime(log["train_cutoff"], format="%Y-%m-%d", errors="coerce").notna()
        & log["inputs_sha"].astype("string").str.fullmatch("[0-9a-f]{64}", na=False)
        & pd.to_datetime(log["logged_at"], format=UTC_FORMAT, errors="coerce").notna()
    )
    if repair and not valid.all():
        # Keep the original bytes in the append-only log, and snapshot rejected rows once per sidecar.
        _replace_bytes(path.with_suffix(".quarantine.csv"), log.loc[~valid].to_csv(index=False).encode())
    log = log.assign(start=start, p_1=p_1, p_elo_1=p_elo_1, bout_order=order).loc[valid]
    for column in ("known_1", "known_2"):
        log[column] = log[column].map(flags)
    # a bout an old file holds twice (fighters flipped) counts once, the first pick; the file is untouched
    log = log.loc[~pd.Series(_bout_keys(log), index=log.index).duplicated()]
    schedule = path.with_suffix(".schedule.csv")
    if schedule.exists() and schedule.stat().st_size:
        moves = _read_csv(schedule, repair=False)
        moves["current_start"] = pd.to_datetime(
            moves["current_start"], format="ISO8601", utc=True, errors="coerce"
        )
        ids = moves[["id_1", "id_2"]]
        valid = (
            moves["_width"].eq(len(SCHEDULE_HEADER))
            & moves["current_start"].notna()
            & moves["current_id"].astype("string").str.strip().fillna("").ne("")
            & moves["current_event"].astype("string").str.strip().fillna("").ne("")
            & (
                ids.isna().all(axis=1)
                | ids.apply(lambda c: c.astype("string").str.isdecimal().fillna(False)).all(axis=1)
            )
        )
        moves = moves.loc[valid].drop_duplicates(BOUT_COLUMNS, keep="last")
        log = log.merge(moves[SCHEDULE_HEADER], how="left", on=BOUT_COLUMNS)
        log["start"] = log.pop("current_start").fillna(log["start"])
        log["event"] = log.pop("current_event").fillna(log["event"])
        log["current_id"] = log["current_id"].fillna(log["fight_id"])
    lines_path = path.with_suffix(".lines.csv")
    if not lines_path.exists() or not lines_path.stat().st_size:
        return log.reindex(columns=[*log.columns, *LINE_COLUMNS])
    lines = _read_csv(lines_path, repair=repair).drop(columns="_width")
    for column in LINE_COLUMNS[:3]:
        lines[column] = _numbers(lines[column])
    lines = lines.dropna()
    timestamps = pd.to_datetime(lines["later_logged_at"], format=UTC_FORMAT, errors="coerce")
    lines = lines[timestamps.notna()].drop_duplicates(BOUT_COLUMNS)
    return log.merge(lines, how="left", on=BOUT_COLUMNS)


def _append_csv(path: Path, batch: pd.DataFrame) -> None:
    original = path.read_bytes() if path.exists() else b""
    if original:
        header, _, rows = original.partition(b"\n")
        columns = header.rstrip(b"\r").decode().split(",")
        if columns == LEGACY_COLUMNS and list(batch.columns) == LOG_COLUMNS:
            # Extend only the header. Short legacy records read as missing trailing fields.
            original = ",".join(LOG_COLUMNS).encode() + b"\n" + rows
        elif columns != list(batch.columns):
            raise ValueError(f"Unexpected CSV header in {path}")
        if not original.endswith(b"\n"):
            # Keep a torn move over-width so the new newline cannot make it valid.
            original += TORN_SCHEDULE_END if columns == SCHEDULE_HEADER and rows else b"\n"
    _replace_bytes(path, original + batch.to_csv(header=not original, index=False).encode())


def _append_lines(path: Path, waiting: dict, picks: pd.DataFrame) -> bool:
    rows = []
    priced = picks[pd.to_numeric(picks["p_market_1"], errors="coerce").between(0, 1)]
    for key, pick in zip(_bout_keys(priced), priced.itertuples()):
        if key not in waiting:
            continue
        first, start = waiting[key]
        observed = getattr(pick, "logged_at", pick.predicted_at)
        if not pd.Timestamp(first.predicted_at) < pd.Timestamp(observed) < start:
            continue
        # Save the first complete line in the original pick's orientation.
        ml1, ml2, market = pick.ml_1, pick.ml_2, float(pick.p_market_1)
        if _person(first.fighter_1) != _person(pick.fighter_1):
            ml1, ml2, market = ml2, ml1, 1 - market
        rows.append((first.fight_id, first.fighter_1, first.fighter_2, ml1, ml2, market, observed))
        del waiting[key]
    if rows:
        _append_csv(path.with_suffix(".lines.csv"), pd.DataFrame(rows, columns=BOUT_COLUMNS + LINE_COLUMNS))
    return bool(rows)


def append_picks(
    path: Path, picks: pd.DataFrame, fights: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, int]:
    """Append first forecasts only. Schedule changes stay keyed to the original forecast."""
    log = read_log(path)
    if picks.empty:
        return log, 0
    picks = picks.assign(start=pd.to_datetime(picks["start"], utc=True)).dropna(subset=["start"])
    exact = dict(zip(_bout_keys(log), log.itertuples()))
    if "current_id" in log:
        exact.update(zip(_bout_keys(log.assign(fight_id=log.current_id)), log.itertuples()))
    # Let a logged member represent its duplicate group even if the feed changes order.
    known = np.array([key in exact for key in _bout_keys(picks)], dtype=bool)
    ordered = pd.concat([picks[known], picks[~known]])
    batch = ordered.loc[~_is_repeat(ordered)]
    prior = with_settlements(path, log)
    if fights is not None and len(prior):
        # Only recent bouts can be mistaken for a rematch before this run writes settlements.
        recent = prior["start"] >= batch["start"].min() - pd.Timedelta(days=7)
        if recent.any():
            graded = grade(prior.loc[recent], fights, pd.Timestamp.now(tz="UTC"))
            prior = prior.assign(result_1=graded["result_1"])
    rows = list(prior.itertuples())
    additions, updates, waiting = [], [], {}
    for key, pick in zip(_bout_keys(batch), batch.itertuples()):
        first = exact.get(key) or _prior(pick, rows)
        additions.append(first is None)
        if first and pd.isna(first.p_market_1) and pd.isna(first.later_logged_at):
            waiting[key] = first, pick.start
        original = first or pick
        old = (getattr(original, "current_id", original.fight_id), original.start, original.event)
        current = (pick.fight_id, pick.start, pick.event)
        if old != current or (_athletes(pick) and not _athletes(first)):
            source = pick if _athletes(pick) else original
            ids = (getattr(source, "id_1", None), getattr(source, "id_2", None))
            updates.append((original.fight_id, original.fighter_1, original.fighter_2, *current, *ids))
    new = batch.loc[additions]
    updated = _append_lines(path, waiting, picks)
    if len(new):
        path.parent.mkdir(parents=True, exist_ok=True)
        _append_csv(path, new.reindex(columns=LOG_COLUMNS))
    if updates:
        _append_csv(path.with_suffix(".schedule.csv"), pd.DataFrame(updates, columns=SCHEDULE_HEADER))
    return (read_log(path) if updated or updates or len(new) else log), len(new)


def grade(log: pd.DataFrame, fights: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Add result_1 (1 if fighter_1 won, 0 if lost, 0.5 draw) and status: won / lost / draw / pending / no result.

    Results come from the ufcstats data, matched on both names within two days of the scheduled start.
    An unmatched bout needs both three days of grace and source coverage through its New York date
    before it can be marked "no result".
    """
    keyed = fights.assign(
        ka=fights["fighter_a"].map(name_key),
        kb=fights["fighter_b"].map(name_key),
        day=pd.to_datetime(fights["date"]),
    )
    latest = keyed["day"].max()
    results, status = [], []
    graded = set()
    for p in log.itertuples():
        k1, k2 = name_key(p.fighter_1), name_key(p.fighter_2)
        day = p.start.tz_convert(None).normalize()
        near = keyed[(keyed["day"] - day).abs() <= pd.Timedelta(days=2)]
        hit = near[((near["ka"] == k1) & (near["kb"] == k2)) | ((near["ka"] == k2) & (near["kb"] == k1))]
        if len(hit) and hit.index[0] in graded:
            results.append(np.nan)
            status.append("no result")
        elif len(hit):
            graded.add(hit.index[0])
            h = hit.iloc[0]
            r = h["result"] if h["ka"] == k1 else 1 - h["result"]
            results.append(r)
            status.append("draw" if r == 0.5 else ("won" if (r == 1) == (p.p_1 >= 0.5) else "lost"))
        else:
            stale = pd.isna(latest) or latest < bout_day(p.start)
            if stale and getattr(p, "status", None) in ("won", "lost", "draw"):
                results.append(p.result_1)
                status.append(p.status)
                continue
            results.append(np.nan)
            pending = stale or now - p.start < pd.Timedelta(days=3)
            status.append("pending" if pending else "no result")
    return log.assign(result_1=results, status=status)


def with_settlements(path: Path, log: pd.DataFrame) -> pd.DataFrame:
    settlements = path.with_suffix(".settlements.csv")
    if not settlements.exists() or not settlements.stat().st_size:
        return log
    prior = pd.read_csv(settlements, dtype=dict.fromkeys(BOUT_COLUMNS, str))
    return log.merge(prior, how="left", on=BOUT_COLUMNS, validate="one_to_one")


def grade_log(path: Path, log: pd.DataFrame, fights: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Carry settlements between builds without rewriting the original forecasts."""
    settlements = path.with_suffix(".settlements.csv")
    graded = grade(with_settlements(path, log), fights, now)
    settled = graded.loc[graded.status.isin(["won", "lost", "draw"]), BOUT_COLUMNS + ["status", "result_1"]]
    if not settled.empty or settlements.exists():
        _replace_bytes(settlements, settled.to_csv(index=False).encode())
    return graded
