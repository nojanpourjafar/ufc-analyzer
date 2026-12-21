"""Local footage index and freezable chronological split.

INDEX is a JSON array of {path, fight_id, date, athlete_ids, start_offset, source, license}.
Paths are relative to INDEX, IDs are strings, dates are YYYY-MM-DD and offsets are seconds.
"""

import hashlib
import json
import math
import os
import shutil
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


INDEX = Path("data/videos/index.json")
FIELDS = ("path", "fight_id", "date", "source", "license")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_index(index, *, unseal=False):
    index = Path(index)
    return _validate(index, json.loads(index.read_text()), unseal)


def _validate(index, entries, unseal):
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty array of fights")
    fights, hashes = set(), set()
    entries = [item.copy() if isinstance(item, dict) else item for item in entries]
    for i, item in enumerate(entries):
        if not isinstance(item, dict) or not all(_text(item.get(k)) for k in FIELDS):
            raise ValueError(f"Invalid footage metadata at entry {i}")
        fight = item["fight_id"]
        if "/" in fight or "\\" in fight or fight.startswith("."):
            raise ValueError(f"Fight id must be a plain name, not a path: {fight!r}")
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
        digest = file_hash(path)
        if digest in hashes:
            raise ValueError(f"Duplicate video: {fight}")
        hashes.add(digest)
        item["sha256"] = digest
    return sorted(entries, key=lambda item: (item["date"], item["fight_id"]))


def _snapshot(entries, frozen):
    groups = {"train": [], "validation": [], "test": []}
    athletes = {key: set() for key in groups}
    for item in entries:
        year = int(item["date"][:4])
        key = "train" if year < 2025 else "validation" if year == 2025 else "test"
        groups[key].append(item["fight_id"])
        athletes[key].update(item["athlete_ids"])
    payload = [entries, groups]
    if frozen is not None:
        payload.append(frozen)
    content = json.dumps(payload, sort_keys=True, allow_nan=False)
    result = {
        **groups,
        "unseen_test_fighters": sorted(athletes["test"] - athletes["train"]),
        "sha256": hashlib.sha256(content.encode()).hexdigest(),
    }
    if frozen is not None:
        result["frozen"] = frozen
    return result


def _verify(lock, entries):
    if not lock.exists():
        return False
    old = json.loads(lock.read_text())
    try:
        ids = {fight for key in ("train", "validation", "test") for fight in old[key]}
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Locked split changed: {lock}") from exc
    previous = [item for item in entries if item["fight_id"] in ids]
    if old != _snapshot(previous, old.get("frozen")):
        raise ValueError(f"Footage or locked split changed: {lock}")
    # Legacy split files were immutable.
    frozen = old.get("frozen", True)
    if frozen and len(previous) != len(entries):
        raise ValueError(f"Cannot add fights to frozen split: {lock}")
    return frozen


def _write(path, value):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def split(index, *, unseal=False, freeze=False):
    entries = load_index(index, unseal=unseal)
    lock = Path(index).with_suffix(".split.json")
    result = _snapshot(entries, _verify(lock, entries) or freeze)
    _write(lock, result)
    return result


def _entries():
    entries = json.loads(INDEX.read_text()) if INDEX.exists() else []
    if not isinstance(entries, list):
        raise TypeError("Expected an array of fights")
    return entries


def add(video, fight, date, athletes, source, license, offset=0):
    entries = _entries()
    entries.append(
        {
            "path": os.path.relpath(video, INDEX.parent),
            "fight_id": fight,
            "date": date,
            "athlete_ids": athletes,
            "source": source,
            "license": license,
            "start_offset": offset,
        }
    )
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    validated = _validate(INDEX, entries, False)
    _verify(INDEX.with_suffix(".split.json"), validated)
    _write(INDEX, entries)


def check():
    import cv2

    print(
        f"Free disk space: {shutil.disk_usage(INDEX.parent if INDEX.parent.exists() else '.').free / 2**30:.2f} GiB"
    )
    for i, item in enumerate(_entries()):
        if not isinstance(item, dict):
            item = {}
        missing = [k for k in FIELDS if not _text(item.get(k))]
        if not item.get("athlete_ids"):
            missing.append("athlete_ids")
        if item.get("start_offset") is None:
            missing.append("start_offset")
        duration = fps = resolution = "?"
        readable = False
        if "path" not in missing and (INDEX.parent / item["path"]).is_file():
            cap = cv2.VideoCapture(str(INDEX.parent / item["path"]))
            try:
                readable, image = cap.read()
                if readable:
                    resolution = f"{image.shape[1]}x{image.shape[0]}"
                    rate = cap.get(cv2.CAP_PROP_FPS)
                    if rate > 0:
                        fps = f"{rate:g}"
                        duration = f"{cap.get(cv2.CAP_PROP_FRAME_COUNT) / rate:.2f}s"
            finally:
                cap.release()
        print(
            item.get("fight_id") or f"entry {i}",
            f"duration={duration} fps={fps} resolution={resolution}",
            "readable=" + ("yes" if readable else "no"),
            "missing=" + (",".join(missing) or "none"),
        )


def training_entry(index, fight):
    """Require explicit membership in the saved split, even while enrollment is open."""
    entries = load_index(index)
    lock = Path(index).with_suffix(".split.json")
    if not lock.exists():
        raise ValueError("Create the split before exporting")
    _verify(lock, entries)
    if fight not in json.loads(lock.read_text())["train"]:
        raise ValueError("Fight outside the training split")
    return next(item for item in entries if item["fight_id"] == fight)
