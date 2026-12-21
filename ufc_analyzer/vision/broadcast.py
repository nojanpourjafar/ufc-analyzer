"""Filter recorded broadcasts before updating fighter identities, and read the on-screen score bug.

The bug is read with fixed-graphic template matching (no OCR package): the logo finds it, glyph
templates read the clock and round, and the two name strips are compared with the fighters' names
for this fight only. Names are display and identity only: nothing here returns a model feature.
"""

import re
import struct
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from os import fspath
from pathlib import Path
from threading import Lock

import numpy as np

try:
    import cv2
except ImportError:  # base install: video reading is unavailable
    cv2 = None

_DECODE_LOCK = Lock()

# Cut from local broadcast frames, so they stay with the footage in ignored data/, never in git.
TEMPLATES = Path(__file__).resolve().parents[2] / "data" / "models" / "broadcast_templates.npz"
WIDTH = 1280  # frames are rescaled to this width, the size the templates were cut at
LOGO_MIN = 0.8
# Per logo: clock box and round-badge search box as (dx, dy, w, h) from the logo's top-left corner.
LAYOUTS = {
    "ufc": {"clock": (70, -2, 66, 28), "badge": (130, -6, 95, 34)},
    "300": {"clock": (64, 3, 66, 28), "badge": (124, -1, 95, 34)},
    "ufcp": {"clock": (70, -3, 66, 28), "badge": None},  # older style: round shown as lit pips
}
NAME_DY = {"ufc": 13, "300": 18, "ufcp": 12}  # text centre below the logo's top edge
NAME_SPAN = {  # left and right name strips as (from, to) pixels relative to the logo's left edge
    "ufc": ((-215, -22), (212, 440)),
    "300": ((-215, -22), (212, 440)),
    "ufcp": ((-132, -30), (192, 330)),
}
NAME_MIN = 0.75
GLYPH = (8, 14)
GLYPH_MAX = 0.35  # mean squared distance above this is "not a digit"


def live_shot(t, live, image, people) -> bool:
    """Use reviewed round intervals in video seconds and RTMO detections."""
    # shortcut: replays must be outside live intervals, add clock continuity for unreviewed feeds.
    if not any(start <= t < end for start, end in live):
        return False

    height, width = image.shape[:2]
    for (_, _, w, h), joints, _ in people:
        # A cropped upper body can fill the shot even with spectators in the background.
        if h >= 0.85 * height and w >= 0.35 * width and not (joints[13:17, 2] > 0.3).any():
            return False
    # Two cropped fighters can each occupy less than half the screen.
    return any((joints[13:17, 2] > 0.3).any() for _, joints, _ in people)


@lru_cache(maxsize=1)
def _templates():
    return dict(np.load(TEMPLATES)) if TEMPLATES.exists() else {}


def _gray(image):
    if image.shape[1] != WIDTH:
        image = cv2.resize(image, (WIDTH, round(image.shape[0] * WIDTH / image.shape[1])))
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), image


def find_bug(gray, templates=None):
    """Return (layout, x, y, score) of the best logo match in the lower half, else None."""
    templates = templates or _templates()
    if not templates:  # no local templates: the bug is "not read", never guessed
        return None
    top = gray.shape[0] // 2
    best = None
    for name in LAYOUTS:
        res = cv2.matchTemplate(gray[top:], templates["logo_" + name], cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score >= LOGO_MIN and (best is None or score > best[3]):
            best = (name, x, y + top, float(score))
    return best


def glyph_vec(mask):
    """Fixed-size vector for one glyph: its bounding-box crop plus the aspect ratio."""
    h, w = mask.shape
    crop = cv2.resize(mask.astype(np.float32), GLYPH, interpolation=cv2.INTER_AREA)
    return np.append(crop.ravel(), 1.5 * w / h)


def segment(mask, min_h, max_h=40):
    """Connected glyphs of a binary mask, left to right, as (x, vector)."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    found = []
    for x, y, w, h, area in stats[1:]:
        if min_h <= h <= max_h and w >= 2 and area >= 0.2 * w * h:
            found.append((int(x), glyph_vec(mask[y : y + h, x : x + w])))
    return sorted(found, key=lambda g: g[0])


def classify(vec, templates, prefix):
    """Nearest labelled glyph among keys named prefix + label + index; (label, distance)."""
    best = ("", 9.0)
    for key, tpl in templates.items():
        if key.startswith(prefix):
            d = float(np.mean((tpl - vec) ** 2))
            if d < best[1]:
                best = (key[len(prefix)], d)
    return best


def _box(img, x, y, dx, dy, w, h):
    x0, y0 = max(x + dx, 0), max(y + dy, 0)
    return img[y0 : y + dy + h, x0 : x + dx + w], x0, y0


def clock_glyphs(gray, bug):
    layout, x, y, _ = bug
    box, _, _ = _box(gray, x, y, *LAYOUTS[layout]["clock"])
    return segment(box > 140, 13, 26)


def read_clock(gray, bug, templates=None):
    """Seconds left in the round, or None when the clock is invalid or unreadable."""
    templates = templates or _templates()
    glyphs = clock_glyphs(gray, bug)
    if len(glyphs) != 3:
        return None
    digits = []
    for _, vec in glyphs:
        label, dist = classify(vec, templates, "c")
        if dist > GLYPH_MAX:
            return None
        digits.append(int(label))
    minutes, tens, ones = digits
    seconds = minutes * 60 + tens * 10 + ones
    return float(seconds) if tens <= 5 and seconds <= 300 else None


def badge(gray, bug):
    """The round badge: (patch, box, bars_left) where bars_left counts finished-round pips, or None."""
    layout, x, y, _ = bug
    spec = LAYOUTS[layout]["badge"]
    if spec is None:
        return None
    patch = _box(gray, x, y, *spec)[0]
    # The badge is a light box (gold, or grey in late rounds) holding dark "R" and digit.
    _, _, stats, _ = cv2.connectedComponentsWithStats((patch > 130).astype(np.uint8))
    boxes = [s for s in stats[1:] if 20 <= s[2] <= 40 and 14 <= s[3] <= 26 and s[4] > 0.5 * s[2] * s[3]]
    if not boxes:
        return None
    box = max(boxes, key=lambda s: s[4])
    bars = sum(1 for s in stats[1:] if s[2] <= 7 and s[3] >= 12 and 6 <= s[0] and s[0] + s[2] <= box[0])
    return patch, box, bars


def badge_glyph(gray, bug):
    """Vector of the round digit inside the badge, or None."""
    found = badge(gray, bug)
    if found is None:
        return None
    patch, (bx, by, bw, bh, _), _ = found
    sub = patch[by : by + bh, bx : bx + bw]
    thr, _ = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    glyphs = segment(sub < thr, 8, 24)
    return glyphs[-1][1] if len(glyphs) >= 2 else None


def pip_round(gray, bug):
    """Older bug style: the round is the count of lit pips under the panel (1 to 5)."""
    layout, x, y, _ = bug
    if layout != "ufcp":
        return None
    lit = 0
    for i in range(5):
        pip = gray[y + 38 : y + 42, max(x - 17 + 35 * i, 0) : x + 10 + 35 * i]
        if pip.size and pip.mean() > 160:
            lit += 1
        else:
            break
    return lit or None


def read_round(gray, bug, templates=None):
    """Round from the badge digit; the pips left of the badge must agree, else not read."""
    templates = templates or _templates()
    found = badge(gray, bug)
    if found is None:
        return pip_round(gray, bug)
    vec = badge_glyph(gray, bug)
    by_pips = found[2] + 1
    if vec is None:
        return by_pips if by_pips < 6 else None  # blank badge at a round start: pips still count
    label, dist = classify(vec, templates, "r")
    return by_pips if dist <= GLYPH_MAX and int(label) == by_pips else None


@dataclass(frozen=True)
class Bug:
    seen: bool
    round: int | None = None
    clock_left: float | None = None  # seconds LEFT in the round
    names: tuple[str | None, str | None] = (None, None)  # matched display names, left and right

    def elapsed(self, round_seconds=300):
        """Seconds elapsed in the round (what Frame.clock holds), or None when the clock is unread."""
        return None if self.clock_left is None else round_seconds - self.clock_left


def read_bug(image, fighters=(), templates=None):
    """Read the score bug in a BGR frame. fighters are this fight's two display names, if known."""
    if cv2 is None or not (templates or _templates()):
        return Bug(False)
    gray, image = _gray(image)
    bug = find_bug(gray, templates)
    if bug is None:
        return Bug(False)
    names = match_names(gray, bug, tuple(fighters), templates) if fighters else (None, None)
    return Bug(True, read_round(gray, bug, templates), read_clock(gray, bug, templates), names)


def name_glyphs(gray, bug, side):
    """Letter vectors of the left (0) or right (1) name on the bug, left to right."""
    layout, x, y, _ = bug
    lo, hi = NAME_SPAN[layout][side]
    cy = y + NAME_DY[layout]
    band = gray[cy - 10 : cy + 10, max(x + lo, 0) : x + hi]
    _, labels, stats, _ = cv2.connectedComponentsWithStats((band > 150).astype(np.uint8))
    found = []
    for i, (sx, sy, w, h, area) in enumerate(stats[1:], 1):
        # Letters are 8-15 px tall strokes; the numbered rank square is a squat, mostly filled box.
        if 8 <= h <= 15 and w <= 16 and not (0.8 <= w / h <= 1.3 and area > 0.62 * w * h):
            found.append((int(sx), glyph_vec(labels[sy : sy + h, sx : sx + w] == i)))
    return sorted(found, key=lambda g: g[0])


def read_name(gray, bug, side, templates=None):
    """The letters on one name strip as text (unknown letters become "?"), spaces not recovered."""
    templates = templates or _templates()
    out = ""
    for _, vec in name_glyphs(gray, bug, side):
        label, dist = classify(vec, templates, "n")
        out += label if dist <= GLYPH_MAX else "?"
    return out


def _forms(name):
    words = [w for w in "".join(c if c.isalnum() else " " for c in name.upper()).split() if w]
    return {"".join(words), words[-1]} if words else set()


def match_names(gray, bug, fighters, templates=None):
    """Left and right display names when the strips read as this fight's two fighters, else None.

    Compares the read text with each fighter's full and last name; both pairings are scored and
    the winner needs a clear lead.
    """
    read = [read_name(gray, bug, side, templates) for side in (0, 1)]

    def sim(text, name):
        return max((SequenceMatcher(None, text, f).ratio() for f in _forms(name)), default=0.0)

    straight = sim(read[0], fighters[0]) + sim(read[1], fighters[1])
    swapped = sim(read[0], fighters[1]) + sim(read[1], fighters[0])
    best, pair = max((straight, (0, 1)), (swapped, (1, 0)))
    if best < 2 * NAME_MIN or abs(straight - swapped) < 0.3:
        return (None, None)
    return fighters[pair[0]], fighters[pair[1]]


def audio_present(path):
    """True/False from the MP4 track list (a sound track exists), None when it cannot be told.

    Reads container metadata only: the sound itself is never decoded or analysed.
    """
    return _audio_present(fspath(path))


@lru_cache(maxsize=128)
def _audio_present(path):
    try:
        with open(path, "rb") as f:
            while head := f.read(8):
                if len(head) < 8:
                    return None
                size, kind = struct.unpack(">I4s", head)
                skip = 8
                if size == 1:
                    size = struct.unpack(">Q", f.read(8))[0]
                    skip = 16
                if kind == b"moov":
                    return re.search(rb"hdlr.{8}soun", f.read(size - skip), re.DOTALL) is not None
                if size < skip:
                    return None
                f.seek(size - skip, 1)
    except (OSError, struct.error):
        return None
    return None


def read_file_bug(path, t, fighters=()):
    """Decode the single frame at t seconds of a video file and read its bug; None if unreadable."""
    if cv2 is None:
        return None
    with _DECODE_LOCK:
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, image = cap.read()
        finally:
            cap.release()
    return read_bug(image, fighters) if ok else None
