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
from ufc_analyzer.model import LogisticModel, fit_prefight
from ufc_analyzer.model import matchup as model_matchup

LEGACY_COLUMNS = ["fight_id", "event", "start", "weight_class", "bout_order", "fighter_1", "fighter_2", "p_1",
               "p_elo_1", "p_market_1", "ml_1", "ml_2", "known_1", "known_2", "edge_1", "edge_2",
               "predicted_at"]  # fmt: skip
VERSION_COLUMNS = ["model_version", "train_cutoff", "inputs_sha", "logged_at"]
LOG_COLUMNS = LEGACY_COLUMNS + VERSION_COLUMNS
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
BOUT_COLUMNS = ["fight_id", "fighter_1", "fighter_2"]
SCHEDULE_COLUMNS = ["current_id", "current_start", "current_event", "id_1", "id_2"]
OLD_SCHEDULE = BOUT_COLUMNS + SCHEDULE_COLUMNS
SCHEDULE_HEADER = OLD_SCHEDULE[:-2] + ["name_1", "name_2", "id_1", "id_2"]
TORN_SCHEDULE_END = b"," * len(OLD_SCHEDULE) + b"\n"
TORN_PICK_END = b"," * len(LOG_COLUMNS) + b"\n"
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
    "elo_glicko_fast": (1, "higher Elo"), "elo_method": (1, "higher Elo"),
    "log_gap_diff": (-1, "more active"), "gap_year_diff": (-1, "more active"),
    "gap_two_diff": (-1, "more active"), "busy_diff": (1, "more active"),
    "adj_sig_off_diff": (1, "outstrikes what opponents usually allow"),
    "adj_sig_def_diff": (1, "holds opponents below their usual striking"),
    "adj_td_off_diff": (1, "beats opponents' usual takedown defence"),
    "adj_td_def_diff": (1, "holds opponents below their usual takedowns"),
    "adj_ctrl_diff": (1, "more control against strong opposition"),
}  # fmt: skip


# NFKD alone leaves these letters intact, so the ASCII conversion would drop them.
_EXTRA_LETTERS = str.maketrans(
    {"ł": "l", "ø": "o", "đ": "d", "ð": "d", "þ": "th", "æ": "ae", "œ": "oe", "ı": "i", "ħ": "h", "ŋ": "n"}
)

_ID_LETTERS = str.maketrans("0123456789", "abcdefghij")  # name_key drops digits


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
        p, x, swapped = model_matchup(self.model, self.hist, a, b, when)
        if swapped:
            p, x = 1 - p, -x
        contrib = pd.Series(self.model.coef * np.nan_to_num(x[0]) / self.model.scale, index=FEATURES)
        # Hash the raw feature row in FEATURES order, before missing values are filled.
        contrib.attrs["inputs_sha"] = sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()
        contrib.attrs["train_cutoff"] = self.trained_through.date().isoformat()
        return p, self.hist.elo.win_prob(a, b), contrib


def train_live(tables: dict[str, pd.DataFrame], first_year: int = FIRST_YEAR) -> LiveModel:
    """The backtested model, refit on every fight so far."""
    fights = tables["fights"]
    k = live_k(fights, first_year)
    X, hist = build_features(fights, tables["fight_stats"], tables["fighters"], k)
    decisive = (fights["result"] != 0.5).to_numpy()
    model = fit_prefight(X, fights["result"])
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
    """Up to n quoted reasons for each side, strongest first.

    Inputs sharing a wording are added together. The first of them in REASONS must itself favour the
    fighter in the way the wording says.
    """
    coef = pd.Series(model.coef, index=FEATURES)
    total, favours = {}, {}
    for f, (sign, text) in REASONS.items():
        total[text] = total.get(text, 0.0) + contrib[f]
        # contrib = coef * value / scale, so this is the value's sign: +1 means fighter 1 has more of it.
        favours.setdefault(text, np.sign(contrib[f]) * np.sign(coef[f]) * sign)
    ranked = sorted(total, key=lambda t: -abs(total[t]))
    side_1 = [t for t in ranked if total[t] > 0.02 and favours[t] > 0][:n]
    side_2 = [t for t in ranked if total[t] < -0.02 and favours[t] < 0][:n]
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


def _bout_key(row) -> tuple:
    """The first forecast fixes the archive key, fighter pair, known athlete IDs and orientation.

    Later listings only attach through the union of compatible archive keys, fight IDs,
    known athlete IDs with unchanged opponents, or pairs within the delay window.
    Links never replace known IDs. Grade all connected archive rows together and
    withhold the result on conflict.
    """
    return row.fight_id, frozenset(map(name_key, _names(row)))


def _person(name: str) -> str:
    """name_key without a quoted nickname or a Jr./Sr./II-IV suffix, which ESPN adds and drops between runs."""
    plain = re.sub(r"[\"“”][^\"“”]*[\"“”]", " ", name)
    return name_key(re.sub(r"[\s,]+(jr|sr|ii|iii|iv)\.?\s*$", "", plain.strip(), flags=re.IGNORECASE))


def _athletes(row) -> tuple[str | None, str | None]:
    ids = (getattr(row, "id_1", None), getattr(row, "id_2", None))
    return tuple(str(i).strip() or None if pd.notna(i) else None for i in ids)


def _names(row):
    return row.fighter_1, row.fighter_2


def _pairs(row):
    yield _names(row)
    # Athlete IDs a listing carried are kept as non-binding aliases, so a conflict never fixes the identity.
    ids = _athletes(row)
    if all(ids):
        yield tuple(f"id {i}".translate(_ID_LETTERS) for i in ids)
    aliases = getattr(row, "aliases", None)
    if isinstance(aliases, tuple):
        yield from aliases


def _aligned(pair, reverse):
    return pair[::-1] if reverse else pair


def _orientation(a, b) -> bool | None:
    """Return whether b reverses a's corners, or None for a different pair."""
    left, right = _athletes(a), _athletes(b)
    if all(left) and all(right):
        if left == right or left == right[::-1]:
            return left == right[::-1]
        # Corrected IDs can still match unchanged names, but keep Jr./Sr. distinct.
        key = name_key
    else:
        key = _person
    for x in _pairs(a):
        for y in _pairs(b):
            for flipped in (False, True):
                ids = _aligned(right, flipped)
                if (x != _names(a) or y != _names(b)) and any(
                    one and two and one != two for one, two in zip(left, ids)
                ):
                    continue
                names = _aligned(y, flipped)
                if all((left[i] and left[i] == ids[i]) or key(x[i]) == key(names[i]) for i in (0, 1)):
                    return flipped
    return None


def _same_pair(a, b) -> bool:
    return _orientation(a, b) is not None


def _link(new, old):
    if pd.isna(new.start) or pd.isna(old.start):
        return None
    gap = abs(new.start - old.start)
    if gap >= pd.Timedelta(days=1):
        # Beyond a short delay, the two forecasts must overlap before either bout starts.
        if (
            pd.notna(getattr(old, "result_1", None))
            or pd.Timestamp(getattr(new, "predicted_at", new.start)) >= old.start
        ):
            return None
    elif (
        not gap
        and not hasattr(new, "id_1")
        and getattr(new, "fight_id", None)
        not in (getattr(old, "fight_id", None), getattr(old, "current_id", None))
    ):
        # Legacy simultaneous listings use competition IDs to distinguish bouts.
        return None
    # A reused competition can have a replacement opponent.
    return _orientation(new, old)


def _groups(log, picks=None):
    """Walk each connected component in first-forecast order, tracking corner reversals."""
    rows = list(log.itertuples()) if log is not None else []
    boundary = len(rows)
    if picks is not None:
        rows.extend(picks.reset_index(drop=True).itertuples())
    # Every compatible edge shares at least one name or athlete ID. Avoid scanning the entire archive per row.
    index = {}
    links = []
    for i, row in enumerate(rows):
        keys = {key(name) for pair in _pairs(row) for name in pair for key in (name_key, _person)}
        keys.update(athlete for athlete in _athletes(row) if athlete)
        links.append([index.setdefault(key, set()) for key in keys])
        for bucket in links[-1]:
            bucket.add(i)
    unseen = set(range(len(rows)))
    for first in range(len(rows)):
        if first not in unseen:
            continue
        unseen.remove(first)
        queue = [(first, False)]
        archived, listed = [], []
        for i, reverse in queue:
            (archived if i < boundary else listed).append((rows[i], reverse))
            for j in sorted(unseen.intersection(set().union(*links[i]))):
                flip = _link(rows[max(i, j)], rows[min(i, j)])
                if flip is not None:
                    queue.append((j, reverse ^ flip))
                    unseen.remove(j)
        if picks is None:
            yield archived, listed
        elif listed:
            known = {fid for r, _ in archived for fid in (r.fight_id, getattr(r, "current_id", None))}
            listed.sort(key=lambda item: str(item[0].fight_id))
            listed.sort(key=lambda item: (item[0].start, item[0].fight_id in known), reverse=True)
            yield archived, listed


def _is_repeat(picks: pd.DataFrame, log: pd.DataFrame | None = None) -> pd.Series:
    flags = pd.Series(True, index=picks.index, dtype=bool)
    for archived, members in _groups(log, picks.assign(start=pd.to_datetime(picks["start"], utc=True))):
        if not archived:
            flags.iloc[members[0][0].Index] = False
    return flags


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


def _undecodable(line: bytes) -> bool:
    try:
        line.decode()
    except UnicodeDecodeError:
        return True
    return False


def _record_lines(stream: BytesIO, schedule: bool):
    # A torn quoted event can span lines. Discard the entire record at its seal.
    seal = TORN_SCHEDULE_END if schedule else TORN_PICK_END
    pending = []
    quoted = False
    for line in stream:
        if line.endswith(seal):
            pending.clear()
            quoted = False
        elif not schedule or line.endswith(b"\n"):
            if stream.getvalue().startswith(seal, stream.tell()) and _undecodable(line):
                # The seal on its own line closes the damaged record before it.
                pending.clear()
                quoted = False
                continue
            pending.append(line)
            # Escaped quotes are doubled, so only an odd count changes state.
            if line.count(b'"') % 2:
                quoted = not quoted
            if not quoted:
                yield from pending
                pending.clear()

    if not schedule:
        yield from pending


def _read_csv(path: Path, header: list[str], *, repair: bool) -> pd.DataFrame:
    raw = path.read_bytes()
    stream = BytesIO(raw)
    legacy = stream.readline().rstrip(b"\r\n") == ",".join(LEGACY_COLUMNS).encode()
    # Where the committed legacy rows end, recorded before the first versioned row was appended.
    boundary = stream.tell() if legacy else 0
    marker = path.with_suffix(".legacy")
    offset = None
    if header == LOG_COLUMNS and marker.exists():
        try:
            value = marker.read_bytes().strip()
            offset = int(value) if value.isdigit() else -1
        except (OSError, ValueError):
            offset = -1

    def at_marker():
        # Appending to a legacy file without a final LF inserts one just after the marker.
        return boundary > 0 and (
            offset == boundary or (offset == boundary - 1 and raw[boundary - 1 : boundary] == b"\n")
        )

    schedule = header == SCHEDULE_HEADER
    lines = _record_lines(stream, schedule)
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
                fields = OLD_SCHEDULE if schedule and len(row) == len(OLD_SCHEDULE) else header
                # A versioned record cut after predicted_at looks like a complete legacy pick.
                if len(row) == len(LOG_COLUMNS):
                    legacy = False
                torn = (
                    header == LOG_COLUMNS
                    and len(row) == len(LEGACY_COLUMNS)
                    and stream.tell() == len(raw)
                    and not raw.endswith(b"\n")
                )
                if torn and legacy and not at_marker():
                    # A genuine legacy tail can also lack LF. Require independent evidence before sealing it.
                    digest = marker.with_suffix(".legacy.sha256")
                    torn = digest.exists() and digest.read_bytes() == sha256(raw[:start]).digest()
                    if not torn and offset is not None:
                        print(f"Ambiguous final row at byte {start}. Verify {marker.name} before grading.")
                if legacy and not torn and len(row) == len(LEGACY_COLUMNS):
                    boundary = stream.tell()
                if torn and repair:
                    _replace_bytes(path, raw + TORN_PICK_END)
                rows.append(dict(zip(fields, row)) | {"_width": 0 if torn else len(row)})
        except (UnicodeDecodeError, csv.Error):
            if stream.tell() != len(raw):
                raise
            if not repair:
                break
            tail = raw[start:]
            _replace_bytes(path.with_suffix(f".quarantine-{sha256(tail).hexdigest()}.bin"), tail)
            _replace_bytes(path, raw + TORN_PICK_END if header == LOG_COLUMNS else raw[:start])
            break
    if offset is not None and not at_marker():
        print(f"Invalid {marker.name}, inferred legacy boundary at byte {boundary}.")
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
        return pd.DataFrame(columns=LOG_COLUMNS + LINE_COLUMNS + ["archive_id"]).astype(
            {"start": "datetime64[ns, UTC]"}
        )
    text_columns = ["fight_id", "event", "fighter_1", "fighter_2"]
    log = _read_csv(path, LOG_COLUMNS, repair=repair)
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
    keys = [(_bout_key(row), row.start) for row in log.itertuples()]
    log = log.loc[~pd.Series(keys, index=log.index).duplicated()].copy()
    # Only a reused competition ID with the same names needs a distinct sidecar key.
    log["archive_id"] = log["fight_id"].where(
        ~log.duplicated(BOUT_COLUMNS), log["fight_id"] + "@" + log["predicted_at"]
    )
    schedule = path.with_suffix(".schedule.csv")
    if schedule.exists() and schedule.stat().st_size:
        moves = _read_csv(schedule, SCHEDULE_HEADER, repair=False)
        moves["current_start"] = pd.to_datetime(
            moves["current_start"], format="ISO8601", utc=True, errors="coerce"
        )
        ids = moves[["id_1", "id_2"]]
        valid = (
            moves["_width"].isin([len(OLD_SCHEDULE), len(SCHEDULE_HEADER)])
            & moves["current_start"].notna()
            & moves["current_id"].astype("string").str.strip().fillna("").ne("")
            & moves["current_event"].astype("string").str.strip().fillna("").ne("")
            & ids.apply(lambda c: c.astype("string").str.isdecimal().fillna(True)).all(axis=1)
        )
        moves = moves.loc[valid].copy()
        aliases = {}
        for row in moves.itertuples():
            if pd.notna(row.name_1) and pd.notna(row.name_2):
                aliases.setdefault((row.fight_id, *_names(row)), {})[(row.name_1, row.name_2)] = None
        log["aliases"] = [tuple(aliases.get((row.archive_id, *_names(row)), ())) for row in log.itertuples()]
        # Schedules move, but the first known ID for each corner is permanent.
        moves[["id_1", "id_2"]] = moves.groupby(BOUT_COLUMNS)[["id_1", "id_2"]].transform("first")
        moves = moves.drop_duplicates(BOUT_COLUMNS, keep="last")
        log = _join(log, moves[OLD_SCHEDULE])
        log["start"] = log.pop("current_start").fillna(log["start"])
        log["event"] = log.pop("current_event").fillna(log["event"])
        log["current_id"] = log["current_id"].fillna(log["fight_id"])
    lines_path = path.with_suffix(".lines.csv")
    if not lines_path.exists() or not lines_path.stat().st_size:
        return log.reindex(columns=[*log.columns, *LINE_COLUMNS])
    lines = _read_csv(lines_path, BOUT_COLUMNS + LINE_COLUMNS, repair=repair).drop(columns="_width")
    for column in LINE_COLUMNS[:3]:
        lines[column] = _numbers(lines[column])
    lines = lines.dropna()
    timestamps = pd.to_datetime(lines["later_logged_at"], format=UTC_FORMAT, errors="coerce")
    lines = lines[timestamps.notna()].drop_duplicates(BOUT_COLUMNS)
    return _join(log, lines)


def _join(log, sidecar):
    return log.merge(
        sidecar.rename(columns={"fight_id": "archive_id"}),
        how="left",
        on=["archive_id", "fighter_1", "fighter_2"],
        validate="one_to_one",
    )


def _append_csv(path: Path, batch: pd.DataFrame) -> None:
    original = path.read_bytes() if path.exists() else b""
    if original:
        header, newline, rows = original.partition(b"\n")
        columns = list(batch.columns)
        headers = [",".join(columns).encode()]
        if columns == SCHEDULE_HEADER:
            headers.append(",".join(OLD_SCHEDULE).encode())
        elif columns == LOG_COLUMNS:
            headers.append(",".join(LEGACY_COLUMNS).encode())
        if not newline:
            original = next((h + b"\n" for h in headers if h.startswith(header)), original)
        if original.partition(b"\n")[0].rstrip(b"\r") not in headers:
            raise ValueError(f"Unexpected CSV header in {path}")
        boundary = len(original)
        if columns == SCHEDULE_HEADER and rows:
            tail = rows.rpartition(TORN_SCHEDULE_END)[2]
            if tail and (not tail.endswith(b"\n") or tail.count(b'"') % 2):
                original += TORN_SCHEDULE_END
        elif not original.endswith(b"\n"):
            original += b"\n"
        if columns == LOG_COLUMNS and header.rstrip(b"\r") == ",".join(LEGACY_COLUMNS).encode():
            marker = path.with_suffix(".legacy")
            digest = marker.with_suffix(".legacy.sha256")
            if not digest.exists():
                _replace_bytes(digest, sha256(original).digest())
            if not marker.exists():
                _replace_bytes(marker, str(boundary).encode())
    _replace_bytes(path, original + batch.to_csv(header=not original, index=False).encode())


def append_picks(
    path: Path, picks: pd.DataFrame, fights: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, int]:
    """Resolve each snapshot once, keeping sidecars in the first forecast's orientation."""
    log = read_log(path)
    if picks.empty:
        return log, 0
    picks = picks.assign(start=pd.to_datetime(picks["start"], utc=True)).dropna(subset=["start"])
    picks = picks.assign(p_market_1=pd.to_numeric(picks["p_market_1"], errors="coerce"))
    prior = with_settlements(path, log)
    if fights is not None and len(prior):
        prior = grade(prior, fights, pd.Timestamp.now(tz="UTC"))
    existing = {(r.fight_id, *_names(r)) for r in prior.itertuples()}
    additions, updates, lines = [], [], []
    for archived, members in _groups(prior, picks):
        pick, flipped = members[0]
        if not archived:
            additions.append(pick.Index)
        aliases = {_aligned(pair, reverse) for row, reverse in archived + members for pair in _pairs(row)}
        seen = ([], [])
        for row, reverse in archived + members:
            for corner, athlete in zip(seen, _aligned(_athletes(row), reverse)):
                if athlete and athlete not in corner:
                    corner.append(athlete)
        # Listings that disagree on a corner's athlete leave it unset rather than let either fix it.
        ids = tuple(corner[0] if len(corner) == 1 else None for corner in seen)
        for original, reverse in archived or [(pick, flipped)]:
            archive = getattr(original, "archive_id", pick.fight_id)
            if not archived and (pick.fight_id, *_names(pick)) in existing:
                archive += "@" + pick.predicted_at
            key = (archive, *_names(original))
            old = (getattr(original, "current_id", original.fight_id), original.start, original.event)
            settled = pd.notna(getattr(original, "result_1", None))
            current = old if settled else (pick.fight_id, pick.start, pick.event)
            known = _athletes(original) if archived else (None, None)
            incoming = tuple(a or b for a, b in zip(known, _aligned(ids, reverse)))
            # A new pick stores only names. Disputed IDs won't be recoverable from the fixed columns.
            saved = _pairs(original) if archived or incoming == _athletes(original) else [_names(original)]
            missing = {_aligned(pair, reverse) for pair in aliases}.difference(saved)
            if not missing and (old != current or incoming != known):
                missing.add(_names(original))
            updates.extend((*key, *current, *names, *incoming) for names in sorted(missing))
        first = archived[0][0] if archived else None
        if (
            first
            and pd.isna(getattr(first, "result_1", None))
            and pd.isna(first.p_market_1)
            and pd.isna(first.later_logged_at)
            and pd.notna(pick.p_market_1)
        ):
            observed = getattr(pick, "logged_at", pick.predicted_at)
            market = float(pick.p_market_1)
            if 0 <= market <= 1 and pd.Timestamp(first.predicted_at) < pd.Timestamp(observed) < pick.start:
                odds = (pick.ml_2, pick.ml_1, 1 - market) if flipped else (pick.ml_1, pick.ml_2, market)
                lines.append((first.archive_id, *_names(first), *odds, observed))
    new = picks.iloc[additions]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Athlete IDs live only in the schedule sidecar, so it lands before the forecast it identifies.
    if updates:
        _append_csv(path.with_suffix(".schedule.csv"), pd.DataFrame(updates, columns=SCHEDULE_HEADER))
    if len(new):
        _append_csv(path, new.reindex(columns=LOG_COLUMNS))
    if lines:
        _append_csv(path.with_suffix(".lines.csv"), pd.DataFrame(lines, columns=BOUT_COLUMNS + LINE_COLUMNS))
    return (read_log(path) if lines or updates or len(new) else log), len(new)


def grade(log: pd.DataFrame, fights: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Add result_1 (1 if fighter_1 won, 0 if lost, 0.5 draw) and status.

    Status is won, lost, draw, pending, no result or duplicate for a linked copy.

    Results come from the ufcstats data, matched on both names within two days of the scheduled start.
    An unmatched bout needs both three days of grace and source coverage through its New York date
    before it can be marked "no result".
    """
    days = pd.to_datetime(fights["date"]).dt.normalize()
    latest = days.max()
    available = {}
    for day, fight in zip(days, fights.itertuples()):
        a, b = name_key(fight.fighter_a), name_key(fight.fighter_b)
        key = day, frozenset((a, b))
        available.setdefault(key, set()).add(fight.result if a <= b else 1 - fight.result)

    results = [np.nan] * len(log)
    result_days = [pd.NaT] * len(log)
    status = [
        "pending"
        if pd.isna(latest) or latest < bout_day(start) or now - start < pd.Timedelta(days=3)
        else "no result"
        for start in log.start
    ]
    # Reserve settled and exact dates across all identities before trying neighbours.
    waiting = {}
    for group, _ in _groups(log.reset_index(drop=True)):
        first = group[0][0]
        for copy, _ in group[1:]:
            status[copy.Index] = "duplicate"
        if first.start > now:
            continue
        names, prior = set(), set()
        day = bout_day(first.start)
        for row, reverse in group:
            for pair in _pairs(row):
                names.add(tuple(map(name_key, _aligned(pair, reverse))))
            if getattr(row, "status", None) in ("won", "lost", "draw"):
                source = getattr(row, "result_day", pd.NaT)
                prior.add(
                    (
                        pd.Timestamp(source) if pd.notna(source) else bout_day(row.start),
                        1 - row.result_1 if reverse else row.result_1,
                    )
                )
        if any((day, frozenset(pair)) in available for pair in names):
            prior.clear()
        waiting[first.Index] = first, day, names, prior, set()

    # An exact date beats a neighbour. Both sides of one distance are read together: opposite results withhold.
    for offsets in ((0,), None, (-1, 1), (-2, 2)):
        for pick, day, names, prior, outcomes in waiting.values():
            if outcomes:
                continue
            if offsets is None:
                # Reserve exact dates before rechecking both sides of a settled neighbour.
                if not prior:
                    continue
                sources = {source for source, _ in prior}
                sources |= {day + (day - source) for source in sources if abs((day - source).days) in (1, 2)}
            elif prior or (offsets[0] and now - pick.start < pd.Timedelta(days=3)):
                continue
            else:
                sources = {day + pd.Timedelta(days=o) for o in offsets}
            forecast = pd.Timestamp(getattr(pick, "predicted_at", pd.NaT))
            for source in sources:
                if pd.notna(forecast) and source < bout_day(forecast):
                    continue
                for a, b in names:
                    for value in available.get((source, frozenset((a, b))), ()):
                        outcomes.add((source, value if a <= b else 1 - value))
                for pair in names:
                    available.pop((source, frozenset(pair)), None)
    for pick, _, _, prior, outcomes in waiting.values():
        # A partial feed cannot move a settlement to the opposite neighbour.
        if prior:
            observed = {source for source, _ in outcomes}
            outcomes.update(result for result in prior if result[0] not in observed)
        if len(outcomes) != 1:
            continue
        day, r = next(iter(outcomes))
        i = pick.Index
        results[i] = r
        result_days[i] = day
        status[i] = "draw" if r == 0.5 else ("won" if (r == 1) == (pick.p_1 >= 0.5) else "lost")
    return log.assign(result_1=results, status=status, result_day=result_days)


def with_settlements(path: Path, log: pd.DataFrame) -> pd.DataFrame:
    if "archive_id" not in log:
        log = log.assign(archive_id=log["fight_id"])
    settlements = path.with_suffix(".settlements.csv")
    if not settlements.exists() or not settlements.stat().st_size:
        return log
    columns = BOUT_COLUMNS + ["status", "result_1", "result_day"]
    try:
        prior = pd.read_csv(settlements, dtype=dict.fromkeys([*BOUT_COLUMNS, "result_day"], str))
    except ValueError:
        return log
    if not set(columns) <= set(prior.columns):
        return log  # a torn header; grading rebuilds the file
    prior = prior[columns].dropna()
    ok = (
        prior["status"].isin(["won", "lost", "draw"])
        & prior["result_1"].isin([0, 0.5, 1])
        & prior["result_day"].str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
        & pd.to_datetime(prior["result_day"], format="%Y-%m-%d", errors="coerce").notna()
    )
    prior = prior[ok].drop_duplicates().drop_duplicates(BOUT_COLUMNS, keep=False)
    return _join(log.drop(columns=["result_1", "status", "result_day"], errors="ignore"), prior)


def grade_log(path: Path, log: pd.DataFrame, fights: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Carry settlements between builds without rewriting the original forecasts."""
    settlements = path.with_suffix(".settlements.csv")
    graded = grade(with_settlements(path, log), fights, now)
    settled = graded.assign(fight_id=graded["archive_id"]).loc[
        graded.status.isin(["won", "lost", "draw"]), BOUT_COLUMNS + ["status", "result_1", "result_day"]
    ]
    if not settled.empty or settlements.exists():
        _replace_bytes(settlements, settled.to_csv(index=False).encode())
    return graded
