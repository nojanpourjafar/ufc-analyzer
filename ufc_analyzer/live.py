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


def _bout_key(row) -> tuple:
    return row.fight_id, frozenset((name_key(row.fighter_1), name_key(row.fighter_2)))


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
    aliases = getattr(row, "aliases", None)
    if isinstance(aliases, tuple):
        yield from aliases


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
                ids = right[::-1] if flipped else right
                names = y[::-1] if flipped else y
                if all((left[i] and left[i] == ids[i]) or key(x[i]) == key(names[i]) for i in (0, 1)):
                    return flipped
    return None


def _same_pair(a, b) -> bool:
    return _orientation(a, b) is not None


def _archive_orientation(pick, row):
    if pd.isna(pick.start) or pd.isna(row.start):
        return None
    gap = abs(pick.start - row.start)
    if gap >= pd.Timedelta(days=1):
        # A later observation after the original start is a rematch, even on a reused ID.
        if pd.notna(getattr(row, "result_1", None)) or pd.Timestamp(pick.predicted_at) >= row.start:
            return None
    # Legacy callers identify simultaneous bouts only by competition ID.
    elif (
        not gap
        and not hasattr(pick, "id_1")
        and pick.fight_id not in (row.fight_id, getattr(row, "current_id", None))
    ):
        return None
    return _orientation(pick, row)


def _pick_groups(picks, log):
    """Join every matching pair before selecting a schedule. Each parent link tracks corner reversal."""
    listed = list(picks.reset_index(drop=True).itertuples())
    logged = list(log.itertuples())[::-1] if log is not None else []
    parent = list(range(len(listed) + len(logged)))
    reversed_to_parent = [False] * len(parent)

    def find(i):
        flipped = False
        while parent[i] != i:
            flipped ^= reversed_to_parent[i]
            i = parent[i]
        return i, flipped

    def union(i, j, flipped):
        if flipped is None:
            return
        left, a = find(i)
        right, b = find(j)
        if left != right:
            parent[right] = left
            reversed_to_parent[right] = a ^ flipped ^ b

    for i, pick in enumerate(listed):
        if pd.isna(pick.start):
            continue
        for j, other in enumerate(listed[:i]):
            if pd.notna(other.start):
                union(i, j, _orientation(pick, other))
        for j, row in enumerate(logged, len(listed)):
            union(i, j, _archive_orientation(pick, row))

    groups = {}
    for i, pick in enumerate(listed):
        root, flipped = find(i)
        groups.setdefault(root, []).append((pick, flipped))
    archived = {}
    for j, row in enumerate(logged, len(listed)):
        root, flipped = find(j)
        archived.setdefault(root, (row, flipped))
    for root, members in groups.items():
        first, base = archived.get(root, (None, False))
        known = (first.fight_id, getattr(first, "current_id", None)) if first else ()
        # Prefer the latest replacement, then an already logged competition on a tie.
        members.sort(key=lambda item: str(item[0].fight_id))
        members.sort(key=lambda item: (item[0].start, item[0].fight_id in known), reverse=True)
        if first is None:
            base = members[0][1]
        yield first, [(pick, flipped ^ base) for pick, flipped in members]


def _is_repeat(picks: pd.DataFrame, log: pd.DataFrame | None = None) -> pd.Series:
    flags = pd.Series(True, index=picks.index, dtype=bool)
    for first, members in _pick_groups(picks.assign(start=pd.to_datetime(picks["start"], utc=True)), log):
        if first is None:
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
    marker = _boundary_path(path)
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
                    and (not legacy or at_marker())
                    and len(row) == len(LEGACY_COLUMNS)
                    and stream.tell() == len(raw)
                    and not raw.endswith(b"\n")
                )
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


def _boundary_path(path: Path) -> Path:
    return path.with_suffix(".legacy")


def _append_csv(path: Path, batch: pd.DataFrame) -> None:
    original = path.read_bytes() if path.exists() else b""
    if (
        list(batch.columns) == LOG_COLUMNS
        and original.partition(b"\n")[0].rstrip(b"\r") == ",".join(LEGACY_COLUMNS).encode()
        and not _boundary_path(path).exists()
    ):
        _replace_bytes(_boundary_path(path), str(len(original)).encode())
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
        if columns == SCHEDULE_HEADER and rows:
            tail = rows.rpartition(TORN_SCHEDULE_END)[2]
            if tail and (not tail.endswith(b"\n") or tail.count(b'"') % 2):
                original += TORN_SCHEDULE_END
        elif not original.endswith(b"\n"):
            original += b"\n"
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
    for first, members in _pick_groups(picks, prior):
        if first and pd.notna(getattr(first, "result_1", None)):
            continue
        pick, flipped = members[0]
        original = first or pick
        archive = getattr(original, "archive_id", pick.fight_id)
        if first is None:
            additions.append(pick.Index)
            if (pick.fight_id, *_names(pick)) in existing:
                archive += "@" + pick.predicted_at
        key = (archive, *_names(original))
        ids = _athletes(first)
        incoming = (None, None)
        aliases = {}
        for other, reverse in members:
            names, athletes = _names(other), _athletes(other)
            if reverse:
                names, athletes = names[::-1], athletes[::-1]
            aliases[names] = None
            incoming = tuple(old or new for old, new in zip(incoming, athletes))
        incoming = tuple(new or old for new, old in zip(incoming, ids))
        old = (getattr(original, "current_id", original.fight_id), original.start, original.event)
        current = (pick.fight_id, pick.start, pick.event)
        missing = [names for names in aliases if names not in _pairs(original)]
        if not missing and (old != current or incoming != ids):
            missing.append(next(iter(aliases)))
        for names in missing:
            updates.append((*key, *current, *names, *incoming))
        if (
            first
            and pd.isna(first.p_market_1)
            and pd.isna(first.later_logged_at)
            and pd.notna(pick.p_market_1)
        ):
            observed = getattr(pick, "logged_at", pick.predicted_at)
            market = float(pick.p_market_1)
            if 0 <= market <= 1 and pd.Timestamp(first.predicted_at) < pd.Timestamp(observed) < pick.start:
                odds = (pick.ml_2, pick.ml_1, 1 - market) if flipped else (pick.ml_1, pick.ml_2, market)
                lines.append((*key, *odds, observed))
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
    """Add result_1 (1 if fighter_1 won, 0 if lost, 0.5 draw) and status: won / lost / draw / pending / no result.

    Results come from the ufcstats data, matched on both names within two days of the scheduled start.
    An unmatched bout needs both three days of grace and source coverage through its New York date
    before it can be marked "no result".
    """
    days = pd.to_datetime(fights["date"]).dt.normalize()
    latest = days.max()
    available = {}
    for day, fight in zip(days, fights.itertuples()):
        a, b, result = name_key(fight.fighter_a), name_key(fight.fighter_b), fight.result
        if a > b:
            a, b, result = b, a, 1 - result
        entry = (a, result)
        # A bout reported two ways is withheld (None) rather than guessed.
        key = (day, frozenset((a, b)))
        available[key] = entry if available.get(key, entry) == entry else None

    # Reserve every exact match before either neighbour can claim it.
    picks = list(log.itertuples())
    keys = []
    result_days = []
    for p in picks:
        names = [(name_key(a), name_key(b)) for a, b in _pairs(p)]
        settled = getattr(p, "status", None) in ("won", "lost", "draw")
        day = bout_day(p.start)
        source = getattr(p, "result_day", pd.NaT)
        result_days.append(pd.Timestamp(source) if pd.notna(source) else day if settled else pd.NaT)
        keys.append((day, names))
    matched = {}
    # A neighbouring-day settlement stands only until the bout's own day reports anything about the pair.
    withdrawn = {
        i
        for i, (day, names) in enumerate(keys)
        if pd.notna(result_days[i])
        and result_days[i] != day
        and any((day, frozenset(n)) in available for n in names)
    }
    for i in withdrawn:
        result_days[i] = pd.NaT
    # Reserve a settled source even if its date differed from the listed start.
    for offset in (None, 0, -1, 1, -2, 2):
        for i, (day, names) in enumerate(keys):
            if i in matched or (offset is None) != pd.notna(result_days[i]):
                continue
            # A result only settles a bout that has started, from a day the forecast preceded; a
            # neighbouring day waits out the grace period so the exact day's result can arrive first.
            late = now - picks[i].start >= pd.Timedelta(days=3)
            if picks[i].start > now or (offset not in (None, 0) and not late):
                continue
            source = result_days[i] if offset is None else day + pd.Timedelta(days=offset)
            forecast = pd.Timestamp(getattr(picks[i], "predicted_at", pd.NaT))
            if pd.notna(forecast) and source < bout_day(forecast):
                continue
            # Reserve all aliases together. An explicit conflict blocks every fallback.
            outcomes = set()
            for first, second in names:
                key = (source, frozenset((first, second)))
                if key not in available:
                    continue
                hit = available.pop(key)
                if hit is None:
                    outcomes.add(None)
                else:
                    a, result = hit
                    outcomes.add(result if first == a else 1 - result)
            if outcomes:
                matched[i] = outcomes.pop() if len(outcomes) == 1 else None
                result_days[i] = source if matched[i] is not None else pd.NaT

    results, status = [], []
    for i, p in enumerate(picks):
        if matched.get(i) is not None:
            r = matched[i]
            results.append(r)
            status.append("draw" if r == 0.5 else ("won" if (r == 1) == (p.p_1 >= 0.5) else "lost"))
        else:
            stale = pd.isna(latest) or latest < bout_day(p.start)
            if (
                i not in matched
                and i not in withdrawn
                and getattr(p, "status", None) in ("won", "lost", "draw")
            ):
                results.append(p.result_1)
                status.append(p.status)
                continue
            results.append(np.nan)
            pending = stale or now - p.start < pd.Timedelta(days=3)
            status.append("pending" if pending else "no result")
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
