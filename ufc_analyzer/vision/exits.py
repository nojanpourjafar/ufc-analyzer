"""Contact exit frames and human checks bound to the footage and tracked slots shown."""

import hashlib
import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

from . import pipeline
from .contact_features import SAMPLE_SECONDS

OUTCOMES = ("ok", "swap", "lost")
FIELDS = ("key", "fight", "exit_id", "sha256", "tracker_version")


def candidates(fight, sha256, tracks):
    """Cuts and gaps in sampled live footage reset contact without showing a separation."""
    for before, after in pairwise(tracks or []):
        if before.contact is None or after.contact is not None or after.cut:
            continue
        if not 0 < after.t - before.t <= SAMPLE_SECONDS + 1e-6:
            continue
        item = {
            "fight": fight,
            "exit_id": str(after.t),
            "sha256": sha256,
            "tracker_version": pipeline.TRACKER_VERSION,
            "t": after.t,
            "boxes": [body.box for body in after.bodies],
        }
        # The same time can show a different assignment after a seed box change.
        key = hashlib.sha256(json.dumps(item, allow_nan=False).encode()).hexdigest()
        yield key, dict(item, key=key)


def exit_plan(tracks):
    return {
        key: item
        for fight, rows in tracks.items()
        for key, item in candidates(fight, tracks.shas[fight], rows)
    }


def snapshot(path, plan):
    """Return the complete file and its current answers. Never choose between conflicting labels."""
    path = Path(path)
    rows = json.loads(path.read_text()) if path.exists() else []
    if not isinstance(rows, list):
        raise TypeError("Expected an array in exits.json")
    current = []
    for row in rows:
        if not isinstance(row, dict) or row.get("outcome") not in OUTCOMES:
            continue
        if not isinstance(row.get("id"), str) or not re.fullmatch("[a-f0-9]{32}", row["id"]):
            continue
        item = plan.get(row["key"]) if isinstance(row.get("key"), str) else None
        if item and all(row.get(k) == item[k] for k in FIELDS):
            current.append(row)
    keys = Counter(r["key"] for r in current)
    ids = Counter(r["id"] for r in current)
    return rows, [r for r in current if keys[r["key"]] == ids[r["id"]] == 1]


def read_exits(path, tracks):
    """Validated G1 inputs for the same load_all() snapshot used for training."""
    return snapshot(path, exit_plan(tracks))[1]
