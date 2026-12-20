"""Private submission review and experimental whole-fight evaluation.

Run python -m scripts.ufc_feedback scan|train from the project root.
"""

import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import random
import re
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4

import numpy as np

from scripts.ufc_clip import normalized
from scripts.ufc_vision import mobilenet_features
from ufc_analyzer.inplay_data import timeline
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
CONTACT_CONTROLS = ("A", "B", "none", "unclear")
CONTACT_FIELDS = ("fight", "sha256", "t0", "t1", "origin")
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
        return json.loads(path.read_text())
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
    found = []
    for e in entries:
        path = ROOT / "pose" / f"{e['fight_id']}.npz"
        if not path.exists():
            continue
        try:
            with np.load(path) as z:
                if str(z["sha256"]) != e["sha256"]:
                    continue
                rows = z["rows"]
        except (OSError, ValueError, KeyError):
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
    spots = []
    for r in audit["repeats"]:  # a blind repeat comes at least 40 windows after its original
        i = next(i for i, w in enumerate(order) if w["id"] == r)
        spots.append(
            (min(len(order), i + 40 + rng.randrange(20)), {**order[i], "key": "r:" + r, "blind": True})
        )
    for at, item in sorted(spots, key=lambda s: -s[0]):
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
    return label_log.parse(stream)


def contact_live():
    """Label events in order with every undone one removed (an undo removes exactly its target)."""
    return label_log.survivors(contact_events())


def contact_active():
    """key -> its latest surviving label, so undoing a relabel restores the earlier one."""
    return label_log.latest(contact_live())


def contact_next(plan):
    """Next unlabeled window in plan order; a blind repeat waits until its original is labeled."""
    done = contact_active()
    todo = (w for w in plan if w["key"] not in done and (not w["blind"] or w["id"] in done))
    item, after = next(todo, None), next(todo, None)

    def view(w):
        return w and {k: w[k] for k in ("key", "fight", "t0", "t1")}

    shown = view(item)
    return {
        "item": shown,
        "upcoming": view(after),
        "done": len(done),
        "total": len(plan),
        "pace": contact_pace(done.values()),
        "progress": contact_progress(),
    }


def contact_progress():
    """Pilot-minimum counts from the same code the training script uses, plus the minimums themselves."""
    active = {r["key"]: r for r in contact_live() if r["source"] == "person"}
    counts = gates.pilot_progress(
        [r for r in active.values() if not r.get("blind") and not r["key"].startswith("r:")]
    )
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
            same = "undo" in old if row is None else {**old, "received": 0} == {**row, "received": 0}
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


def swap_ab(row):
    """The same label with fighters A and B exchanged (for symmetric training pairs)."""
    flip = {"A": "B", "B": "A"}
    return {**row, "control": flip.get(row["control"], row["control"])}


class Signal:
    """Three causal one-second samples. Never supplied to market scoring."""

    def __init__(self):
        self.model = read("vision_model.json", {}).get("centers", {})
        self.history = deque(maxlen=3)
        self.net = None

    def features(self, frame, t):
        import cv2

        if self.net is None:
            if not (ROOT / "mobilenet.onnx").is_file():
                raise ValueError("Missing ONNX Model Zoo mobilenetv2-7 at data/mobilenet.onnx")
            self.net = cv2.dnn.readNetFromONNX(str(ROOT / "mobilenet.onnx"))
        v = normalized(mobilenet_features(self.net, frame))
        if self.history and not 0 < t - self.history[-1][0] <= 1.75:
            self.history.clear()
        self.history.append((t, v))
        return normalized(np.r_[np.mean([x for _, x in self.history], axis=0), v - self.history[0][1]])

    def predict(self, x):
        result = {"status": "experimental"}
        for target, classes in self.model.items():
            scores = np.array(list(classes.values())) @ x
            probs = np.exp(10 * (scores - scores.max()))
            probs /= probs.sum()
            if target in ("possible", "attempt"):
                result[target] = float(probs[list(classes).index("yes")])
            else:
                result[target] = list(classes)[probs.argmax()] if probs.max() >= 0.65 else "unknown"
        if result.get("attempt", 0) < 0.5:
            result.pop("attempt_type", None)
            if result.get("possible", 0) < 0.5:
                result.pop("threat_side", None)
        return result

    def __call__(self, frame, t):
        if not self.model:
            return {"status": "experimental · untrained"}
        return self.predict(self.features(frame, t))


def manifest():
    entries = read("videos/index.json", [])
    if not entries:
        raise ValueError("Add authorized fights to data/videos/index.json")
    ids = set()
    hashes = set()
    videos = (ROOT / "videos").resolve()
    for item in entries:
        fight, video, year = item["fight"], item["video"], item["year"]
        path = videos / video
        if (
            not isinstance(fight, str)
            or not fight.strip()
            or fight != fight.strip()
            or fight in ids
            or Path(video).name != video
            or path.resolve().parent != videos
            or type(year) != int
            or not 1993 <= year <= 2026
            or not 1 <= len(item["rounds"]) <= 5
        ):
            raise ValueError("require one local video per unique fight through 2026")
        ids.add(fight)
        last = 0
        for start, stop in item["rounds"]:
            if not last <= start < stop < 86400:
                raise ValueError("invalid round boundaries")
            last = stop
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        if digest.digest() in hashes:
            raise ValueError("duplicate video across fights")
        hashes.add(digest.digest())
    return entries


def windows(signal, item):
    """Decode one CFR fight serially, presenting only the current frame to the encoder."""
    import cv2

    cap = cv2.VideoCapture(str(ROOT / "videos" / item["video"]))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 1 <= fps <= 240:
            raise ValueError("unreadable CFR footage")
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if frames and item["rounds"][-1][1] * fps > frames + 0.01:
            raise ValueError("round ends after video")
        for n, (start, end) in enumerate(item["rounds"], 1):
            signal.history.clear()
            offset = math.ceil(start * fps)
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, offset):
                raise ValueError("video seek failed")
            cursor = offset
            for step in range(math.ceil(end - start)):
                i = offset + round(step * fps)
                if i / fps >= end:
                    break
                while cursor <= i:
                    if not cap.grab():
                        raise ValueError("video truncated before round end")
                    cursor += 1
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("frame unavailable")
                # Fractional fps produces unequal intervals between neighboring samples.
                stop = end if step + 1 >= end - start else min(end, (offset + round((step + 1) * fps)) / fps)
                yield n, i / fps, stop, signal.features(frame, i / fps)
    finally:
        cap.release()


def weak_attempts(item):
    """Only unedited rounds can use ESPN wall-time differences as approximate seek offsets."""
    import sqlite3
    from contextlib import closing

    path = ROOT / "archive.sqlite"
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as c:
        row = c.execute("select day,plays from fights where id=?", (item["fight"],)).fetchone()
    if not row:
        return []
    if int(row[0][:4]) != item["year"]:
        raise ValueError("year differs from ESPN")
    if item.get("continuous") is not True:
        return []
    starts = {}
    weak = []
    for ts, kind, n in timeline(json.loads(row[1])):
        if not 1 <= n <= len(item["rounds"]):
            continue
        start, end = item["rounds"][n - 1]
        if kind == "round start":
            starts[n] = ts
        if kind == "submission attempt" and n in starts:
            t = start + ts - starts[n]
            if start <= t < end:
                weak.append(t)
    return weak


def scan(signal, items):
    pending = []
    for item in items:
        if item["year"] >= 2026:
            continue
        fight, video = item["fight"], item["video"]
        weak = weak_attempts(item)
        labels = marks(fight, video)
        candidates = []
        for _, t, _, x in windows(signal, item):
            pred = signal.predict(x)
            near = any(abs(t - s) <= 1 for s in weak)
            p = pred.get("possible")
            a = pred.get("attempt")
            if near or max(p or 0, a or 0) >= 0.25:
                candidates.append(
                    {"fight": fight, "video": video, "t": t, "possible": p, "attempt": a, "weak": near}
                )

        def priority(q):
            uncertainty = min(
                (abs(q[k] - 0.5) for k in ("possible", "attempt") if q[k] is not None), default=0.5
            )
            return uncertainty, not q["weak"]

        seen = [r["t"] for r in labels if r["label"] in ("possible", "attempt", "false alarm")]
        for q in sorted(candidates, key=priority):
            if all(abs(q["t"] - s) > 4 for s in seen):
                pending.append(q)
                seen.append(q["t"])
    proposals = [q for q in read("review_queue.json", []) if q.get("source") == "play-by-play"]
    save(ROOT / "review_queue.json", pending + proposals)
    return {"queued": len(pending)}


def train(signal, items):
    samples = defaultdict(lambda: defaultdict(list))
    train_ids = []
    for item in items:
        if item["year"] >= 2026:
            continue
        weak = weak_attempts(item)
        labels = marks(item["fight"], item["video"])
        train_ids.append(item["fight"])
        for _, t, stop, x in windows(signal, item):
            local = [m for m in labels if t <= m["t"] < stop]
            for m in local:
                k = m["label"]
                if k == "false alarm":
                    for target in ("possible", "attempt"):
                        samples[target]["no"].append(x)
                elif k in ("possible", "attempt"):
                    samples[k]["yes"].append(x)
                    if m["fighter"]:
                        samples["threat_side"][m["fighter"]].append(x)
                    if k == "attempt":
                        samples["attempt_type"][m["type"]].append(x)
                elif k == "position":
                    samples[k][m["type"]].append(x)
                elif m["fighter"]:
                    samples[k][m["fighter"]].append(x)
            if any(t <= s < stop for s in weak) and not any(abs(t - m["t"]) <= 4 for m in labels):
                samples["weak"]["yes"].append(x)
    centers = {}
    for target, groups in samples.items():
        if len(groups) < 2:
            continue
        centers[target] = {}
        for key, rows in groups.items():
            center = np.mean(rows, axis=0)
            if target == "attempt" and key == "yes" and "weak" in samples:
                center = 0.9 * center + 0.1 * np.mean(samples["weak"]["yes"], axis=0)
            centers[target][key] = normalized(center).tolist()
    if not {"possible", "attempt"} <= centers.keys():
        raise ValueError("Need possible, typed attempt and false alarm marks on pre-2026 video")
    model = {
        "train_fights": train_ids,
        "centers": centers,
        "support": {k: {label: len(v) for label, v in group.items()} for k, group in samples.items()},
    }
    signal.model = centers
    save(ROOT / "vision_model.json", model)
    return {"train_fights": train_ids, "support": model["support"], "held_out": evaluate(signal, items)}


def metrics(rounds):
    """Match a single warning in the preceding ten seconds to each onset, inclusive."""
    leads = []
    alerts = events = 0
    for alarms, truth in rounds:
        pending = sorted(truth)
        alerts += len(alarms)
        events += len(pending)
        for t in alarms:
            hit = next((s for s in pending if 0 <= s - t <= 10), None)
            if hit is not None:
                leads.append(hit - t)
                pending.remove(hit)
    return {
        "rounds": len(rounds),
        "events": events,
        "alerts": alerts,
        "precision": len(leads) / alerts if alerts else None,
        "recall": len(leads) / events if events else None,
        "false_alarms_per_round": (alerts - len(leads)) / len(rounds) if rounds else None,
        "median_warning_seconds": float(np.median(leads)) if leads else None,
    }


def evaluate(signal, items):
    rounds = defaultdict(list)
    ids = []
    for item in items:
        if item["year"] != 2026 or item.get("reviewed") is not True:
            continue
        ids.append(item["fight"])
        labels = marks(item["fight"], item["video"])
        warnings = defaultdict(list)
        for n, t, _, x in windows(signal, item):
            pred = signal.predict(x)
            for key in ("possible", "attempt"):
                alarms = warnings[n, key]
                if pred[key] >= 0.5 and (not alarms or t - alarms[-1] >= 10):
                    alarms.append(t)
        for n, (start, end) in enumerate(item["rounds"], 1):
            for key in ("possible", "attempt"):
                truth = [m["t"] for m in labels if m["label"] == key and start <= m["t"] < end]
                rounds[key].append((warnings[n, key], truth))
                rounds[key + "_baseline"].append((list(np.arange(start, end, 30)), truth))
                if key == "attempt":
                    rounds["possible_before_attempt"].append((warnings[n, "possible"], truth))
    return {"fights": ids, **{key: metrics(v) for key, v in rounds.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "scan"])
    action = parser.parse_args().action
    try:
        result = (train if action == "train" else scan)(Signal(), manifest())
        if action == "train":
            save(ROOT / "vision_report.json", result)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError) as e:
        parser.error(str(e))
