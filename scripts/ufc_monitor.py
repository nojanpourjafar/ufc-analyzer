"""Local live overlay for authorized camera/capture-card or recorded fight video."""

import argparse
import json
import sys
import time
import unicodedata
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ufc_feedback import KEYS, mark
from scripts.ufc_vision import inside, overlap, track

COLORS = ((81, 159, 255), (226, 203, 89))
INK = (227, 237, 242)
MUTED = (172, 170, 158)
TITLE = "Ringside | local review"


class Source:
    """Expose exactly the frame examined by the existing streaming tracker."""

    def __init__(self, cap):
        self.cap = cap
        self.frame = None
        self.repeat = False

    def read(self):
        if self.repeat:
            self.repeat = False
            return True, self.frame
        ok, self.frame = self.cap.read()
        return ok, self.frame


class Memory:
    """Rolling measurements expire on a cut, occlusion or new identity assignment."""

    def __init__(self):
        self.samples = deque()
        self.labels = deque()

    def push(self, ts, row):
        if any(box is None for box in row["boxes"]):
            self.samples.clear()
            self.labels.clear()
            return
        if not self.labels or self.labels[-1][1] != row["label"]:
            self.labels.append((ts, row["label"]))
        self.samples.append((ts, row["activity"]))
        for queue in (self.samples, self.labels):
            while queue and ts - queue[0][0] > 15:
                queue.popleft()

    def trend(self):
        if not self.samples:
            return None
        now = self.samples[-1][0]
        if now - self.samples[0][0] < 5:
            return None
        recent = [v for t, v in self.samples if now - t < 2]
        earlier = [v for t, v in self.samples if now - t >= 2]
        if not earlier:
            return None
        return np.mean(recent, axis=0) - np.mean(earlier, axis=0)


def risk_at(ctx, elapsed):
    if not ctx or elapsed is None or not 0 <= elapsed < 300 * ctx["total"]:
        return None
    return ctx["clock"][int(elapsed // ctx["step_seconds"])]


def overlay(frame, row, memory, ctx, elapsed, paused, ts):
    import cv2

    image = frame.copy()
    h, w = image.shape[:2]
    for i, box in enumerate(row["boxes"]):
        if box is None:
            continue
        x, y, bw, bh = np.rint(box).astype(int)
        cv2.rectangle(image, (x, y), (x + bw, y + bh), COLORS[i], 2)
        cv2.putText(
            image, "AB"[i], (x + 6, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLORS[i], 2, cv2.LINE_AA
        )
        for pt in row["pose"][i] or []:
            if pt:
                cv2.circle(image, tuple(np.rint(pt[:2]).astype(int)), 3, COLORS[i], -1)
    scale = min(920 / w, 600 / h)
    fitted = cv2.resize(image, (round(w * scale), round(h * scale)))
    canvas = np.full((668, 1280, 3), (22, 20, 18), np.uint8)
    fh, fw = fitted.shape[:2]
    x0, y0 = (920 - fw) // 2, (600 - fh) // 2
    canvas[y0 : y0 + fh, x0 : x0 + fw] = fitted
    canvas[:600, 920:] = (39, 34, 30)

    def text(label, x, y, color=INK, size=0.52):
        label = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode()
        cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    text("RINGSIDE   /   VIDEO REVIEW", 946, 35, INK, 0.62)
    text(f"Source {ts:.1f}s  |  No orders", 946, 62, MUTED)
    delta = memory.trend()
    for i, k in enumerate("ab"):
        y = 109 + i * 96
        text(k.upper() + "   " + (ctx[k][:23] if ctx else "Corner " + k.upper()), 946, y, COLORS[i], 0.65)
        box = row["boxes"][i]
        label = (
            "Track lost - press R"
            if box is None
            else f"Feature retention {row['tracking_confidence'][i]:.0%}"
        )
        text(label, 946, y + 26)
        change = "Collecting history" if delta is None else f"Motion change {delta[i]:+.2f} heights/s"
        text(change if box is not None else "No motion estimate", 946, y + 49, MUTED)
    text("REGION MOTION   /   LAST 15 S", 946, 302, MUTED)
    for i in range(2):
        line = [(int(1246 - (ts - t) * 20), 373 - int(min(3, v[i]) * 20)) for t, v in memory.samples]
        if len(line) > 1:
            cv2.polylines(canvas, [np.array(line, np.int32)], False, COLORS[i], 2, cv2.LINE_AA)
    text("Experimental label  /  " + row["label"], 946, 401, INK, 0.48)
    text("HISTORY + CLOCK ONLY", 946, 449, MUTED)
    if ctx:
        text(f"Pre-fight Elo   A {ctx['elo_win_a']:.0%}    B {ctx['elo_win_b']:.0%}", 946, 476)
    risk = risk_at(ctx, elapsed)
    if risk:
        n, seconds = divmod(int(elapsed), 300)
        m, s = divmod(300 - seconds, 60)
        text(f"Round {n + 1}    {m}:{s:02d}   " + ("Clock paused" if paused else "Manual sync"), 946, 504)
        text(f"Submission by fight end   {risk['submission']:.1%}", 946, 536)
        text(f"Finish in 30 active sec    {risk['finish30']:.1%}", 946, 563)
    else:
        text("Clock unavailable or ended", 946, 520)
    text("R   Redraw boxes      Space   Pause / resume clock      N   Next round      Q   Exit", 26, 628)
    text(
        "Image motion includes camera movement. No technique prediction or vision-based probability updates.",
        26,
        653,
        MUTED,
        0.48,
    )
    return canvas


def monitor(
    source, boxes=None, context=None, seconds=None, pose=None, model=None, output=None, limit=None, fight=None
):
    if not source.startswith("camera:") and not Path(source).is_file():
        raise ValueError("expected authorized local file or camera:N")  # checked before cv2 loads
    import cv2

    camera = source.startswith("camera:")
    video = f"camera-{time.time_ns()}.mp4" if camera else Path(source).name
    if output and (Path(output).exists() or Path(output).suffix.lower() != ".avi"):
        raise ValueError("choose a new .avi file")
    ctx = json.loads(Path(context).read_text()) if context else None
    if seconds is not None and not risk_at(ctx, seconds):
        raise ValueError("set a valid active start time and context")
    if output and (not boxes or (camera and not limit)):
        raise ValueError("export needs boxes and bounded camera input")
    nets = [cv2.dnn.readNetFromONNX(str(p)) if p else None for p in (pose, model)]
    cap = cv2.VideoCapture(int(source.split(":")[1]) if camera else source)
    reader = Source(cap)
    writer = None
    last_mark = None
    count = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps < 1000:
            raise ValueError("no valid capture frame rate")
        if camera:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if output:
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"MJPG"), fps, (1280, 668))
            if not writer.isOpened():
                raise ValueError("cannot open output")
        paused = False
        start = previous = time.monotonic()
        while True:
            if reader.frame is None and not reader.read()[0]:
                raise ValueError("no first frame")
            h, w = reader.frame.shape[:2]
            if boxes is None:
                boxes = [cv2.selectROI(TITLE, reader.frame, False, False) for _ in range(2)]
                previous = time.monotonic()
            pair = np.array(boxes, float).reshape(2, 4)
            if not all(inside(b, w, h) for b in pair) or overlap(*pair) > 0.65:
                raise ValueError("select two distinct regions")
            reader.repeat = True
            history = Memory()
            for row in track(reader, pair, fps, w, h, *nets, 0.75, None):
                now = time.monotonic()
                ts = now - start if camera else count / fps
                if seconds is not None and count and not paused:
                    seconds += now - previous if camera else 1 / fps
                previous = now
                history.push(ts, row)
                canvas = overlay(reader.frame, row, history, ctx, seconds, paused, ts)
                count += 1
                if writer:
                    writer.write(canvas)
                if limit and count >= limit:
                    return count
                if writer:
                    continue
                cv2.imshow(TITLE, canvas)
                delay = 1 if camera else max(1, round(1000 * (1 / fps - (time.monotonic() - now))))
                key = cv2.waitKey(delay) & 255
                if key in (27, ord("q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    return count
                label_key = chr(key)
                if fight and label_key in (*KEYS, "a", "b", "u"):
                    try:
                        if label_key in "abu":  # side keys and undo act on this session's own last mark only
                            if last_mark is None:
                                raise ValueError("mark a moment first")
                            saved = mark(
                                fight,
                                video,
                                ts,
                                label_key,
                                target=last_mark["id"],
                                expect=last_mark.get("rev", 0),
                            )
                            last_mark = None if label_key == "u" else saved
                        else:
                            saved = last_mark = mark(fight, video, ts, label_key)
                        print(saved, flush=True)
                    except ValueError as exc:
                        print(exc, file=sys.stderr)
                if key == ord(" "):
                    paused = not paused
                if key == ord("n") and seconds is not None:
                    seconds = 300 * (1 + int(seconds // 300))
                    paused = False
                if key == ord("r"):
                    boxes = None
                    count -= 1  # The repeated redraw frame keeps the same media timestamp.
                    break
            else:
                return count
    finally:
        cap.release()
        if writer:
            writer.release()
        if not output:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors, new_output

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--boxes", nargs=8, type=int)
    parser.add_argument("--context")
    parser.add_argument("--fight", help="enable feedback keys for this fight ID")
    parser.add_argument("--seconds", type=float, help="active time elapsed at first frame, excluding breaks")
    for arg in ("pose", "model", "output"):
        parser.add_argument("--" + arg)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    with cli_errors(), new_output(args.output) as args.output:
        print(monitor(**vars(args)), "frames processed")
