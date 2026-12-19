"""The one reader of the founder's contact label log (labels/contact.jsonl).

Rows are append-only JSON lines: a label (id, key, position, source, ...) or an undo
({"id", "undo": <target id>}). An undo removes exactly its target, so undoing a relabel
brings the earlier label for that key back. Blind repeats stay in the rows, told apart by
`is_blind`; callers decide whether to keep them.
"""

import json
import logging
from pathlib import Path

POSITIONS = ("apart", "clinch", "ground", "back", "scramble")


def _valid(row):
    if not isinstance(row, dict) or not isinstance(row["id"], str):
        return False
    if "undo" in row:
        return isinstance(row["undo"], str)
    return isinstance(row["key"], str) and row["position"] in POSITIONS and bool(row["source"])


def parse(lines):
    """Valid rows in file order; a corrupt line is skipped with a warning."""
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            if not _valid(row):
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            logging.getLogger(__name__).warning("Skipping corrupt contact label at line %d", number)
            continue
        yield row


def events(path):
    """Every valid row (labels and undos) in order; [] when the file does not exist."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open("rb") as stream:
        return list(parse(stream))


def survivors(rows):
    """Label rows in order with every undone one removed."""
    live = []
    for row in rows:
        if "undo" in row:
            live = [r for r in live if r["id"] != row["undo"]]
        else:
            live.append(row)
    return live


def latest(rows):
    """key -> the last of its rows."""
    return {r["key"]: r for r in rows}


def live(path):
    return survivors(events(path))


def active(path):
    return latest(live(path))


def is_blind(row):
    return bool(row.get("blind")) or str(row["key"]).startswith("r:")
