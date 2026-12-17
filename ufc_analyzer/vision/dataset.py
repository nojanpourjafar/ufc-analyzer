"""Local footage index and immutable chronological split.

INDEX is a JSON array of {path, fight_id, date, athlete_ids, start_offset, source, license}.
Paths are relative to INDEX, IDs are strings, dates are YYYY-MM-DD and offsets are seconds.
"""

import hashlib
import json
import math
from datetime import date
from pathlib import Path


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def load_index(index, *, unseal=False):
    index = Path(index)
    entries = json.loads(index.read_text())
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty array of fights")
    fights, hashes = set(), set()
    for i, item in enumerate(entries):
        fields = ("path", "fight_id", "date", "source", "license")
        if not isinstance(item, dict) or not all(_text(item.get(k)) for k in fields):
            raise ValueError(f"Invalid footage metadata at entry {i}")
        fight = item["fight_id"]
        if fight in fights:
            raise ValueError(f"Duplicate fight: {fight}")
        fights.add(fight)
        day = date.fromisoformat(item["date"])
        if day.isoformat() != item["date"] or day.year < 1993:
            raise ValueError(f"Invalid fight date: {fight}")
        if day.year >= 2027 and not unseal:
            raise ValueError(f"2027 and later fights are sealed: {fight}")
        ids = item.get("athlete_ids")
        if not isinstance(ids, list) or len(ids) != 2 or not all(map(_text, ids)) or ids[0] == ids[1]:
            raise ValueError(f"Expected two distinct athlete IDs: {fight}")
        offset = item.get("start_offset")
        if type(offset) not in (int, float) or not 0 <= offset < math.inf:
            raise ValueError(f"Invalid start offset: {fight}")
        path = index.parent / item["path"]
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty video: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as video:
            for block in iter(lambda: video.read(1024 * 1024), b""):
                digest.update(block)
        if digest.digest() in hashes:
            raise ValueError(f"Duplicate video: {fight}")
        hashes.add(digest.digest())
        item["sha256"] = digest.hexdigest()
    return sorted(entries, key=lambda item: (item["date"], item["fight_id"]))


def split(index, *, unseal=False):
    """Train through 2024, validate on 2025, test retrospectively on 2026 and lock later dates."""
    entries = load_index(index, unseal=unseal)
    groups = {"train": [], "validation": [], "test": []}
    athletes = {key: set() for key in groups}
    for item in entries:
        year = int(item["date"][:4])
        key = "train" if year < 2025 else "validation" if year == 2025 else "test"
        groups[key].append(item["fight_id"])
        athletes[key].update(item["athlete_ids"])
    content = json.dumps([entries, groups], sort_keys=True, allow_nan=False)
    result = {
        **groups,
        "unseen_test_fighters": sorted(athletes["test"] - athletes["train"]),
        "sha256": hashlib.sha256(content.encode()).hexdigest(),
    }
    lock = Path(index).with_suffix(".split.json")
    try:
        with lock.open("x") as stream:
            json.dump(result, stream, indent=2)
    except FileExistsError:
        if json.loads(lock.read_text()) != result:
            raise ValueError(f"Footage or locked split changed: {lock}")
    return result
