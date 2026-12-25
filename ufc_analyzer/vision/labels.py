"""The one reader of the founder's contact label log (labels/contact.jsonl).

Rows are append-only JSON lines: a label (id, key, position, source, ...) or an undo
({"id", "undo": <target id>}). An undo removes exactly its target, so undoing a relabel
brings the earlier label for that key back. Blind repeats stay in the rows, told apart by
`is_blind`; callers decide whether to keep them.
"""

import json
import logging
import math
from pathlib import Path

POSITIONS = ("apart", "clinch", "ground", "back", "scramble")
CONTROLS = ("A", "B", "none", "unclear")


def _valid(row, require_window):
    if not isinstance(row, dict) or not isinstance(row["id"], str):
        return False
    if "undo" in row:
        return isinstance(row["undo"], str)
    if not isinstance(row["key"], str) or row["position"] not in POSITIONS or not row["source"]:
        return False
    if "received" in row and (
        type(row["received"]) not in (int, float) or not math.isfinite(row["received"])
    ):
        return False
    if row["source"] != "person":
        return True
    # Older agreement logs have no window metadata, and some status logs omit both times.
    if not require_window and not row.keys() & {"fight", "origin", "window", "t0", "t1", "sha256"}:
        return True
    if (require_window or "t0" in row or "t1" in row or "sha256" in row) and (
        type(row["t0"]) not in (int, float)
        or type(row["t1"]) not in (int, float)
        or not 0 <= row["t0"] < row["t1"] < math.inf
    ):
        return False
    # Legacy submission marks have times but no contact window or control field.
    submission_mark = not require_window and "window" not in row and "submission" in row and "t1" in row
    return (
        isinstance(row["fight"], str)
        and bool(row["fight"])
        and row["origin"] in ("audit", "proposal")
        and (row.get("control") in CONTROLS or (submission_mark and "control" not in row))
    )


def parse(lines, *, require_window=False):
    """Valid rows in file order; a corrupt line is skipped with a warning."""
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            if not _valid(row, require_window):
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
            logging.getLogger(__name__).warning("Skipping corrupt contact label at line %d", number)
            continue
        yield row


def events(path, *, require_window=False):
    """Every valid row (labels and undos) in order; [] when the file does not exist."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open("rb") as stream:
        return list(parse(stream, require_window=require_window))


def survivors(rows):
    """Label rows in order with every undone one removed."""
    live = {}
    for row in rows:
        if "undo" in row:
            if isinstance(row["undo"], str):
                live.pop(row["undo"], None)
        elif isinstance(row["id"], str):
            live[row["id"]] = row
    return list(live.values())


def latest(rows):
    """key -> the last of its rows."""
    return {r["key"]: r for r in rows}


def live(path, *, require_window=False):
    return survivors(events(path, require_window=require_window))


def active(path):
    return latest(live(path))


def is_blind(row):
    return bool(row.get("blind")) or str(row["key"]).startswith("r:")


def filter_frozen_audit(rows, windows):
    """Keep proposals and only audit answers matching a frozen window."""
    frozen = {(w["id"], w["fight"], w["t0"], w["t1"]) for w in windows}
    return [r for r in rows if r["origin"] != "audit" or (r["key"], r["fight"], r["t0"], r["t1"]) in frozen]
