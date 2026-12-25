"""Private submission review: founder marks, undo, queue and contact-window labels."""

import argparse
import fcntl
import json
import logging
import math
import os
import random
import re
import time
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4

from ufc_analyzer.vision import gates
from ufc_analyzer.vision import labels as label_log
from ufc_analyzer.vision.dataset import _write as save

ROOT = (
    Path(__file__).resolve().parents[1] / "data"
)  # not cwd-relative: every run reads and writes the same files

ATTEMPTS = dict(zip("12345", ("rear naked choke", "guillotine", "armbar", "triangle", "other")))
POSITIONS = dict(zip("gmhdke", ("guard", "mount", "half guard", "side control", "back control", "standing")))
KEYS = {
    "p": "possible",
    "f": "false alarm",
    "s": "strike",
    "c": "control",
    "w": "leader",
    **dict.fromkeys(ATTEMPTS, "attempt"),
    **dict.fromkeys(POSITIONS, "position"),
}
INDEX_KEYS = {**KEYS, "M": "moment", "E": "finish"}
LOCK = Lock()
LEGACY_FEEDBACK = "feedback.json"
LEGACY_LOCK = "feedback.json.lock"


def read(name, default):
    path = ROOT / name
    return json.loads(path.read_text()) if path.exists() else default


@contextmanager
def locked_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield stream


def _legacy_marks():
    """Load a snapshot while the caller holds the legacy sidecar lock."""
    path = ROOT / LEGACY_FEEDBACK
    try:
        rows = read(LEGACY_FEEDBACK, [])
        if not isinstance(rows, list) or not all(
            isinstance(row, dict)
            and all(isinstance(row.get(key), str) for key in ("fight", "video", "label"))
            and type(row.get("t")) in (int, float)
            and -math.inf < row["t"] < math.inf
            for row in rows
        ):
            raise ValueError("Invalid feedback snapshot")
        return rows
    except (OSError, ValueError, RecursionError) as exc:
        backup = path.with_name(f"{path.name}.corrupt-{time.time_ns()}")
        path.rename(backup)
        logging.getLogger(__name__).warning("Moved unreadable feedback to %s: %s", backup, exc)
        return []


def mark(
    fight,
    video,
    t,
    key,
    *,
    sha256=None,
    fighter=None,
    repeat=None,
    source="person",
    request_id=None,
    target=None,
    expect=None,
):
    """Indexed marks include a slot. Legacy side keys attach to the last mark."""
    if (
        not isinstance(fight, str)
        or not fight.strip()
        or len(fight) > 150
        or not isinstance(video, str)
        or not video
        or Path(video).name != video
        or len(video) > 255
        or type(t) not in (int, float)
        or not 0 <= t < 86400
        or not isinstance(key, str)
        or key not in ((*KEYS, "a", "b", "n", "u") if sha256 is None else (*INDEX_KEYS, "u"))
        or not (target is None or isinstance(target, str) and target)
        or not (expect is None or type(expect) is int and expect >= 0)
        or (sha256 is None and key == "u" and target is None)
    ):
        raise ValueError("invalid feedback")
    path = ROOT / (LEGACY_LOCK if sha256 is None else "index_feedback.jsonl")
    with LOCK, locked_file(path) as stream:
        if sha256 is not None:
            return _record(stream, fight, video, t, key, sha256, fighter, repeat, source, request_id)
        labels = _legacy_marks()
        if key in "abnu":
            i = next(
                (
                    i
                    for i in reversed(range(len(labels)))
                    if (labels[i]["fight"], labels[i]["video"]) == (fight, video)
                    and (target is None or labels[i].get("id") == target)
                ),
                None,
            )
            if i is None:
                raise ValueError(
                    "mark a moment first" if target is None else "That mark is gone or not yours"
                )
            item = labels[i]
            if expect is not None and item.get("rev", 0) != expect:
                raise ValueError("That mark was changed since; undo refused")
            before = item.get("fighter")
            if key == "u":
                item = {**labels.pop(i), "label": "undo"}
            else:  # "n" puts a label back to no fighter
                item.setdefault("id", uuid4().hex)  # an old row without an id gets one before it is edited
                item["fighter"] = None if key == "n" else key.upper()
                item["rev"] = item.get("rev", 0) + 1
                item = {**item, "prev": before}
        else:
            item = {
                "id": uuid4().hex,
                "fight": fight,
                "video": video,
                "t": t,
                "received": time.time(),
                "label": KEYS[key],
                "fighter": None,
            }
            if key in ATTEMPTS or key in POSITIONS:
                item["type"] = ATTEMPTS.get(key) or POSITIONS[key]
            labels.append(item)
        save(ROOT / LEGACY_FEEDBACK, labels)
        return item


def marks(fight, video):
    with LOCK, locked_file(ROOT / LEGACY_LOCK):
        return [r for r in _legacy_marks() if (r["fight"], r["video"]) == (fight, video)]


def backup_marks():
    path = ROOT / "index_feedback.jsonl"
    if path.exists():
        with LOCK, path.open("rb") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH)
            with NamedTemporaryFile(dir=ROOT, prefix="index_feedback.", suffix=".bak", delete=False) as copy:
                copy.write(stream.read())


def _events(stream, fight, video, sha256):
    stream.seek(0)
    for number, line in enumerate(stream, 1):
        try:
            row = json.loads(line)
            if (
                not all(
                    isinstance(row[k], str) for k in ("fight", "video", "sha256", "label", "id", "source")
                )
                or row["label"] not in (*INDEX_KEYS.values(), "undo")
                or row["fighter"] not in ("A", "B")
                or type(row["t"]) not in (int, float)
                or not 0 <= row["t"] < 86400
                or (row["repeat"] is not None and not isinstance(row["repeat"], str))
                or (row["label"] == "undo" and not isinstance(row["target"], str))
            ):
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            logging.getLogger(__name__).warning("Skipping corrupt mark at %s:%d", stream.name, number)
            continue
        if (row["fight"], row["video"], row["sha256"]) == (fight, video, sha256):
            yield row


def active_marks(fight, video, sha256):
    """Replay the indexed event log without changing the original marks."""
    path = ROOT / "index_feedback.jsonl"
    if not path.exists():
        return []
    with LOCK, path.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        return _active(_events(stream, fight, video, sha256))


def _active(events):
    active = {}
    for row in events:
        if row["label"] == "undo":
            active.pop(row["target"], None)
        else:
            active[row["id"]] = row
    return [r for r in active.values() if r["repeat"] is None or r["repeat"] in active]


def _record(stream, fight, video, t, key, sha256, fighter, repeat, source, request_id):
    if (
        not isinstance(sha256, str)
        or not re.fullmatch("[a-f0-9]{64}", sha256)
        or source not in ("person", "play-by-play", "model")
        or (key != "u" and fighter not in ("A", "B"))
    ):
        raise ValueError("Invalid hash, source or fighter")
    events = list(_events(stream, fight, video, sha256))
    if request_id is not None:
        if not isinstance(request_id, str) or not re.fullmatch("[a-f0-9]{32}", request_id):
            raise ValueError("Invalid request ID")
        for row in events:
            if row["id"] == request_id:
                if key == "u":
                    same = row["label"] == "undo" and (row["repeat"] is None) == (repeat is None)
                else:
                    same = (
                        row["label"] == INDEX_KEYS[key]
                        and row.get("type") == (ATTEMPTS.get(key) or POSITIONS.get(key))
                        and (row["t"], row["fighter"], row["repeat"]) == (t, fighter, repeat)
                    )
                if row["source"] != source or not same:
                    raise ValueError("Request ID already used for another action")
                return row
    if key == "u":
        if repeat is not None and repeat is not True and not isinstance(repeat, str):
            raise ValueError("Invalid undo mode")
        rows = _active(events)
        last = next(
            (
                r
                for r in reversed(rows)
                if r["source"] == source and (r["repeat"] is None) == (repeat is None)
            ),
            None,
        )
        if last is None:
            raise ValueError("mark a moment first")
        item = {**last, "label": "undo", "target": last["id"]}
    else:
        if repeat is not None:
            pending = _repeats([r for r in _active(events) if r["source"] == "person"])["moments"]
            if source != "person" or not any((r["id"], r["t"]) == (repeat, t) for r in pending):
                raise ValueError("Invalid or already answered repeat")
        item = {
            "fight": fight,
            "video": video,
            "sha256": sha256,
            "t": t,
            "label": INDEX_KEYS[key],
            "fighter": fighter,
            "source": source,
            "repeat": repeat,
        }
        if key in ATTEMPTS or key in POSITIONS:
            item["type"] = ATTEMPTS.get(key) or POSITIONS[key]
    item.update(id=request_id or uuid4().hex, received=time.time())
    append_event(stream, item)
    return item


def append_event(stream, row):
    """Append to an exclusively locked JSONL stream, isolating any incomplete tail."""
    line = json.dumps(row, allow_nan=False).encode() + b"\n"
    if stream.seek(0, os.SEEK_END):
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) != b"\n":
            line = b"\n" + line
    stream.write(line)
    stream.flush()
    os.fsync(stream.fileno())


def _repeats(rows):
    originals = [r for r in rows if r["repeat"] is None]
    answers = {r["repeat"]: r for r in rows if r["repeat"] is not None}
    moments = []
    agreed = checked = 0
    # Random IDs give a stable blind draw for each completed group of ten.
    for i in range(0, len(originals) - 9, 10):
        original = min(originals[i : i + 10], key=lambda r: r["id"])
        answer = answers.get(original["id"])
        if answer is None:
            moments.append({"id": original["id"], "t": original["t"]})
        else:
            checked += 1
            agreed += all(original.get(k) == answer.get(k) for k in ("label", "type", "fighter"))
    return {"moments": moments, "agreed": agreed, "checked": checked}


def queue(fight, video, *, sha256=None, repeat=False):
    if sha256 is None:
        reviewed = marks(fight, video)
    else:
        reviewed = [r for r in active_marks(fight, video, sha256) if r["source"] == "person"]
        if repeat:
            return _repeats(reviewed)
        reviewed = [r for r in reviewed if r["repeat"] is None]
    pending = [
        q
        for q in read("review_queue.json", [])
        if (q["fight"], q["video"]) == (fight, video)
        and (sha256 is None or q.get("sha256", sha256) == sha256)
        and all(
            abs(q["t"] - m["t"]) > 4 for m in reviewed if m["label"] in ("possible", "attempt", "false alarm")
        )
    ]

    if sha256 is None:
        return pending
    return {"moments": [{"id": q.get("id"), "t": q["t"]} for q in pending], "agreed": 0, "checked": 0}


WINDOW = 3.0
SEED = 20261218
CONTACT_POSITIONS = label_log.POSITIONS
CONTACT_CONTROLS = label_log.CONTROLS
CONTACT_FIELDS = ("fight", "sha256", "t0", "t1", "origin")
BLIND_GAP = 40  # answers between a window and its blind repeat
SUBMISSION_TYPES = ("choke", "arm lock", "leg lock", "other")


def grid(entries):
    """Non-overlapping 3 s windows inside the live intervals, as plain dicts."""
    return [
        {"id": f"{e['fight_id']}:{a + WINDOW * k:g}", "fight": e["fight_id"], "sha256": e["sha256"]}
        | {"t0": a + WINDOW * k, "t1": a + WINDOW * (k + 1)}
        for e in sorted(entries, key=lambda e: e["fight_id"])
        for a, b in e["live"]
        for k in range(int((b - a) // WINDOW))
    ]


def audit_windows(entries, share=0.3, bins=10):
    """Random share of windows, stratified by fight and time bin. Frozen: never rebuilt once written."""
    path = ROOT / "labels" / "audit.json"
    if path.exists():
        frozen = json.loads(path.read_text())
        shas = {e["fight_id"]: e["sha256"] for e in entries}
        stale = sorted(
            {
                w["fight"]
                for w in frozen["windows"]
                if w.get("sha256", shas.get(w["fight"])) != shas.get(w["fight"]) and w["fight"] in shas
            }
        )
        if stale:  # the file stays frozen; serving it would collect answers no gate can use
            raise ValueError(
                "frozen audit windows were made on other footage than the index holds: " + ", ".join(stale)
            )
        return frozen
    rng = random.Random(SEED)
    chosen = []
    for fight in sorted({w["fight"] for w in grid(entries)}):
        rows = sorted((w for w in grid(entries) if w["fight"] == fight), key=lambda w: w["t0"])
        for b in range(bins):
            part = [w for i, w in enumerate(rows) if i * bins // len(rows) == b]
            chosen += rng.sample(part, round(share * len(part)))
    repeats = sorted(w["id"] for w in rng.sample(chosen, round(0.1 * len(chosen))))
    result = {"seed": SEED, "share": share, "windows": chosen, "repeats": repeats}
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, result)
    return result


def pose_contact_starts(entries):
    """(fight, t) where the cached tracker saw two apart fighters, then lost one or saw their boxes touch."""
    from ufc_analyzer.vision import pipeline
    from ufc_analyzer.vision.pose import DEFAULT_MODEL

    found = []
    for e in entries:
        live = e.get("live")
        if not live or "boxes" not in e:
            continue
        try:
            _, _, rows = pipeline._cache(
                e["sha256"],
                DEFAULT_MODEL,
                None,
                e["boxes"],
                live=live,
                boxes_at=e.get("boxes_at", live[0][0] + 3),
            )
        except (OSError, ValueError, KeyError):
            continue
        if rows is None:
            continue
        seen = (rows["confidence"] > 0).all(axis=1)
        touch = [bool(ok and _touching(b)) for ok, b in zip(seen, rows["boxes"])]
        for i in range(1, len(rows)):
            near = not rows["cut"][i] and rows["t"][i] - rows["t"][i - 1] < 10
            if near and seen[i - 1] and not touch[i - 1] and (not seen[i] or touch[i]):
                found.append((e["fight_id"], float(rows["t"][i])))
    return found


def _touching(boxes):
    (ax, ay, aw, ah), (bx, by, bw, bh) = boxes
    return min(ax + aw, bx + bw) > max(ax, bx) and min(ay + ah, by + bh) > max(ay, by)


def contact_plan(entries, scores=None):
    """Fixed serving order mixing audit and proposal windows. The page never learns which is which.

    scores maps window id -> cached contact share (never a founder answer); likelier contacts come first and
    fights take turns. Only the order changes: the set of audit windows is the frozen file's.
    """
    audit = audit_windows(entries)
    missing = {w["fight"] for w in audit["windows"]} - {e["fight_id"] for e in entries}
    if missing:
        raise ValueError("frozen audit fights missing from the index: " + ", ".join(sorted(missing)))
    taken = {w["id"] for w in audit["windows"]}
    items = [{**w, "origin": "audit"} for w in audit["windows"]]
    live = grid(entries)
    found = [(q["fight"], q["t"]) for q in read("review_queue.json", [])] + pose_contact_starts(entries)
    extra = []
    for fight, t in found:
        i = next((i for i, w in enumerate(live) if w["fight"] == fight and w["t0"] <= t < w["t1"]), None)
        # the window holding the moment and the one after it
        for w in live[i : i + 2] if i is not None else []:
            if w["fight"] == fight and w["id"] not in taken:
                taken.add(w["id"])
                extra.append({**w, "origin": "proposal"})
    # proposals stay at most a quarter of what is served; a fixed seed keeps the pick stable
    cap = len(items) // 3
    if len(extra) > cap:
        extra = sorted(random.Random(SEED + 2).sample(extra, cap), key=lambda w: w["id"])
    items += extra
    rng = random.Random(SEED + 1)
    if scores is None:
        blocks = []
        for fight in sorted({i["fight"] for i in items}):
            rows = sorted((i for i in items if i["fight"] == fight), key=lambda i: i["t0"])
            blocks += [rows[i : i + 12] for i in range(0, len(rows), 12)]
        rng.shuffle(blocks)
        order = [{**w, "key": w["id"], "blind": False} for block in blocks for w in block]
    else:
        order = _by_contact(items, scores)
    # Move only late originals ahead of the last 39 other windows.
    repeats = set(audit["repeats"])
    gap = BLIND_GAP
    if len(order) < gap:
        return order
    tail = [w for w in order if w["id"] not in repeats][1 - gap :]
    reserved = {w["id"] for w in tail}
    order = [w for w in order if w["id"] not in reserved] + tail
    spots = []
    for i, w in enumerate(order):
        if w["id"] in repeats:
            at = min(len(order), i + gap + rng.randrange(20))
            spots.append((at, {**w, "key": "r:" + w["id"], "blind": True}))
    spots.sort(key=lambda s: s[0])
    for at, item in reversed(spots):  # insert tied repeats in reverse to keep their original order
        order.insert(at, item)
    return order


def _by_contact(items, scores):
    """Audit windows by falling contact score with fights in turn; a proposal after every fourth audit."""
    rng = random.Random(SEED + 3)
    tie = {w["id"]: rng.random() for w in sorted(items, key=lambda w: w["id"])}
    lanes = {}
    for w in items:
        lanes.setdefault((w["origin"], w["fight"]), []).append(w)
    for lane in lanes.values():  # a window with no cached score counts as 0.5: neither first nor last
        lane.sort(key=lambda w: (-scores.get(w["id"], 0.5), tie[w["id"]]))

    def turns(origin):
        queues = [lanes[k] for k in sorted(lanes) if k[0] == origin]
        return [w for rank in zip_longest(*queues) for w in rank if w]

    audit, proposals = turns("audit"), turns("proposal")
    out = []
    for i, w in enumerate(audit):
        out.append(w)
        if i % 4 == 3 and proposals:
            out.append(proposals.pop(0))
    return [{**w, "key": w["id"], "blind": False} for w in out + proposals]


def contact_path():
    """The founder's label file; UFC_CONTACT_LABELS points a scratch run at another file."""
    return Path(os.environ.get("UFC_CONTACT_LABELS") or ROOT / "labels" / "contact.jsonl")


def contact_events():
    path = contact_path()
    if not path.exists():
        return []
    with LOCK, path.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        return list(_contact_events(stream))


def _contact_events(stream):
    stream.seek(0)
    return label_log.parse(stream, require_window=True)


def contact_live():
    """Label events in order with every undone one removed (an undo removes exactly its target)."""
    return label_log.survivors(contact_events())


def contact_active():
    """key -> its latest surviving label, so undoing a relabel restores the earlier one."""
    return label_log.latest(contact_live())


def contact_next(plan):
    """Next unlabeled window in plan order; a blind repeat waits until its original is labeled."""
    rows = contact_live()
    done = label_log.latest(rows)
    saved = {r["key"]: n for n, r in enumerate(rows)}  # a repeat is spaced against what was actually answered

    def ready(w):
        return w["id"] in saved and len(rows) - saved[w["id"]] >= BLIND_GAP if w["blind"] else True

    pending = [w for w in plan if w["key"] not in done]
    todo = (w for w in pending if ready(w))
    item, after = next(todo, None), next(todo, None)

    def view(w):
        return w and {k: w[k] for k in ("key", "fight", "t0", "t1")}

    shown = view(item)
    return {
        "item": shown,
        "upcoming": view(after),
        "done": len(plan) - len(pending),
        "total": len(plan),
        "deferred": 0 if item else len(pending),
        "pace": contact_pace(done.values()),
        "progress": contact_progress(rows),
    }


def contact_progress(rows):
    """Pilot-minimum counts from the same code the training script uses, plus the minimums themselves."""
    active = label_log.latest(r for r in rows if r["source"] == "person")
    counts = gates.pilot_progress([r for r in active.values() if not label_log.is_blind(r)])
    return {**{k: v for k, v in counts.items() if k != "audit"}, **gates.MINIMUMS}


def contact_pace(rows):
    """Windows labeled today (local time) and in the last hour."""
    now = time.time()
    midnight = time.mktime(time.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))
    received = [r.get("received", 0) for r in rows]
    return {"today": sum(t >= midnight for t in received), "hour": sum(t >= now - 3600 for t in received)}


def contact_save(
    plan,
    key,
    position,
    control,
    *,
    submission=False,
    false_alarm=False,
    attacker=None,
    sub_type=None,
    request_id=None,
):
    """Append one founder label. Idempotent on request_id; a saved mark is fsynced before replying."""
    window = next((w for w in plan if w["key"] == key), None)
    if window is None or position not in CONTACT_POSITIONS or control not in CONTACT_CONTROLS:
        raise ValueError("invalid contact label")
    if type(submission) is not bool or type(false_alarm) is not bool:
        raise ValueError("submission and false_alarm must be booleans")
    if attacker not in (None, "A", "B") or sub_type not in (None, *SUBMISSION_TYPES):
        raise ValueError("invalid contact label")
    if not isinstance(request_id, str) or not re.fullmatch("[a-f0-9]{32}", request_id):
        raise ValueError("Invalid request ID")
    row = {
        "id": request_id,
        "key": key,
        "window": window["id"],
        **{k: window[k] for k in CONTACT_FIELDS},
        "blind": window["blind"],
        "position": position,
        "control": "none" if position == "apart" else control,
        "submission": submission,
        "false_alarm": false_alarm,
        "attacker": attacker if submission else None,
        "sub_type": sub_type if submission else None,
        "source": "person",
        "received": time.time(),
    }
    return _contact_append(row, request_id)


def contact_undo(request_id):
    return _contact_append(None, request_id)


def _contact_append(row, request_id):
    if not isinstance(request_id, str) or not re.fullmatch("[a-f0-9]{32}", request_id):
        raise ValueError("Invalid request ID")
    with LOCK, locked_file(contact_path()) as stream:
        events = list(_contact_events(stream))
        old = next((event for event in events if event["id"] == request_id), None)
        if old is not None:
            if row is None:
                # Undo has an implicit target, so a retry is safe only while the log is unchanged.
                same = "undo" in old and old is events[-1]
            else:
                same = {**old, "received": 0} == {**row, "received": 0}
            if not same:
                raise ValueError("request ID already used for a different label")
            return {"saved": True}
        if row is None:
            live = label_log.survivors(events)
            if not live:
                raise ValueError("nothing to undo")
            row = {"id": request_id, "undo": live[-1]["id"], "received": time.time()}
        append_event(stream, row)
    return {"saved": True}


def exit_review(plan, action, args):
    """Store a current JSON array for G1. Lock a sidecar because save replaces the inode."""
    from ufc_analyzer.vision import exits

    path = ROOT / "labels" / "exits.json"
    if action == "/next":
        _, current = exits.snapshot(path, plan)
    else:
        with LOCK, locked_file(path.with_suffix(".json.lock")):
            rows, current = exits.snapshot(path, plan)
            previous = len(current)
            # Answers for a fight without a current cache may only be waiting for its rebuild.
            fights = [item["fight"] for item in plan.values()]
            kept = [
                r for r in rows if isinstance(r, dict) and r not in current and r.get("fight") not in fights
            ]
            if action == "/save":
                rid = args["request_id"]
                if not isinstance(rid, str) or not re.fullmatch("[a-f0-9]{32}", rid):
                    raise ValueError("Invalid request ID")
                item = plan.get(args["key"])
                if item is None or args["outcome"] not in exits.OUTCOMES:
                    raise ValueError("Invalid exit check")
                row = {k: item[k] for k in exits.FIELDS} | {"id": rid, "outcome": args["outcome"]}
                if row not in current:
                    if any(r["id"] == rid or r["key"] == item["key"] for r in current):
                        raise ValueError("Exit already checked or request ID reused. Reload to resume.")
                    current.append(row)
            elif action == "/undo":
                target = args["target"]
                if not isinstance(target, str) or not re.fullmatch("[a-f0-9]{32}", target):
                    raise ValueError("Invalid undo target")
                if current and current[-1]["id"] == target:
                    current.pop()
                elif any(r["id"] == target for r in current):
                    raise ValueError("Another exit was saved. Reload to resume.")
            if previous != len(current):
                if previous + len(kept) != len(rows):
                    save(path.with_name(f"exits-{uuid4().hex}.bak"), rows)
                save(path, kept + current)
    done = {row["key"] for row in current}
    item = next((item for key, item in plan.items() if key not in done), None)
    return {
        "item": item,
        "total": len(plan),
        "done": len(done),
        "undo": current[-1]["id"] if current else None,
    }


class Signal:
    """Live-monitor placeholder: reads no frames and loads no model."""

    def __call__(self, frame, t):
        return {"status": "experimental · untrained"}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()  # library module: --help only
