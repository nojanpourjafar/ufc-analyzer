"""Render a local Ringside replay from registered video seconds."""

import argparse
import sys
from bisect import bisect_right
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import itertools

from scripts.ufc_ringside import data, name_key, replay_fight
from ufc_analyzer.vision.dataset import INDEX, load_index
from ufc_analyzer.vision.pose import DEFAULT_MODEL, PoseTracker
from ufc_analyzer.vision.types import Frame

OUT = Path("data/demo")
FPS = 15


def track(item, start, end, model=DEFAULT_MODEL):
    cap = cv2.VideoCapture(str(INDEX.parent / item["path"]))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        cache = Path("data/pose") / (item["fight_id"] + ".npz")
        if cache.exists():
            with np.load(cache) as archive:
                rows = archive["rows"]
                pair = rows[
                    ((rows["t"] <= start) & (rows["t"] > start - 1)) & (rows["confidence"].min(axis=1) > 0)
                ]
                if len(pair) and archive["sha256"].item() == item["sha256"]:
                    item = dict(item, boxes=pair[0]["boxes"], boxes_at=float(pair[0]["t"]))
        tracker = PoseTracker(item["boxes"], model)

        def read():
            ok, image = cap.read()
            if not ok:
                raise ValueError("Frame decode failed")
            return cv2.resize(image, (640, 360))

        seed = item.get("boxes_at", item["live"][0][0] + 3)
        if not rate >= FPS or start < seed:
            raise ValueError("Need usable frame rate and earlier identity seed")
        if start - seed < 1:
            start = seed
        if seed < start and not cap.set(0, seed * 1000):
            raise ValueError("Seed seek failed")
        if seed < start:
            tracker.update(Frame(seed, read()), live=item["live"])
        first = round(start * rate)
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError("Seek failed")
        pos = first
        for i in range(round((end - start) * FPS)):
            target = round((start + i / FPS) * rate)
            while pos < target:
                if not cap.grab():
                    raise ValueError("Missing frame")
                pos += 1
            frame = Frame(target / rate, read())
            pos += 1
            before = perf_counter()
            tracks = tracker.update(frame, live=item["live"])
            yield frame, tracks, perf_counter() - before
    finally:
        cap.release()


INK = "#101119"
WHITE = "#fafafa"
DIM = "#b1b6c7"
RULE = "#343644"
COLORS = ("#65ffcb", "#ff81be")
EDGES = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


def forecast(item, n):
    if not item["date"].startswith("2026-"):
        return None
    db = data.db()
    try:
        keys = db.execute(
            "select id from fights where id like ?", ("%/competitions/" + item["fight_id"],)
        ).fetchall()
    finally:
        db.close()
    if len(keys) != 1:
        return None
    fight = replay_fight(keys[0][0])
    if list(map(name_key, fight.names)) != list(map(name_key, item["names"])):
        raise ValueError("Fighter order mismatch")
    origin = next(t for t, k, r in fight.plays if k == "round start" and r == n)
    return lambda elapsed: fight.state(origin + elapsed)


def skeleton(image, body, color, previous):
    j = body.joints.copy()
    if previous is not None:
        # Dampen detector noise without dragging fast strikes behind the footage.
        stable = (previous[:, 2] >= 0.45) & (np.linalg.norm(previous[:, :2] - j[:, :2], axis=1) < 8)
        j[stable, :2] += 0.25 * (previous[stable, :2] - j[stable, :2])
    points = np.rint(j[:, :2] * 4).astype(int)
    rgb = tuple(bytes.fromhex(color[1:]))
    for width, tint in [(2, (36, 20, 40)), (1, rgb)]:
        for a, b in EDGES:
            if min(j[a, 2], j[b, 2]) >= 0.45:
                cv2.line(image, points[a], points[b], tint, width, cv2.LINE_AA, 2)
    for xy, score in zip(points[5:], j[5:, 2]):
        if score >= 0.45:
            cv2.circle(image, xy, 11, rgb, -1, cv2.LINE_AA, 2)
            cv2.circle(image, xy, 5, (255, 255, 255), -1, cv2.LINE_AA, 2)


def speed(rows, i, k):
    if i < 3:
        return None
    window = rows[i - 3 : i + 1]
    if any(not t or t.cut or not t.bodies[k].confidence for _, t, _ in window):
        return None
    bodies = [t.bodies[k] for _, t, _ in window]
    hips = np.array([b.joints[11:13] for b in bodies])
    if hips[:, :, 2].min() < 0.45:
        return None
    delta = hips[-1, :, :2].mean(0) - hips[0, :, :2].mean(0)
    return np.linalg.norm(delta) / np.mean([b.box[3] for b in bodies]) / (rows[i][0].t - rows[i - 3][0].t)


def render(rows, item, n, offset, skip=0):
    get_state = forecast(item, n)
    fonts = {}
    signals = [[], []]
    last_tags = {}
    names = [s.split()[-1].upper() for s in item["names"]]
    for i, (frame, tracks, _) in enumerate(rows):
        if i < skip:
            continue
        elapsed = frame.t - offset
        remain = round(300 - elapsed)
        # Reviewed scorebug rollovers in source seconds. Graphics lag the active clock.
        if item["fight_id"] == "401867610" and 1207 <= frame.t < 1216:
            rollovers = (1207.07, 1208.07, 1209.07, 1210.20, 1211.07, 1212.07, 1213.07, 1214.21, 1215.08)
            remain = 64 - bisect_right(rollovers, frame.t)
        state = get_state(elapsed) if get_state else None
        canvas = Image.new("RGB", (880, 520), INK)
        d = ImageDraw.Draw(canvas)

        def label(x, y, value, size=13, color=WHITE, anchor="lm", d=d):
            if size not in fonts:
                path = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
                fonts[size] = (
                    ImageFont.truetype(str(path), size)
                    if path.exists()
                    else ImageFont.load_default(size=size)
                )
            d.text((x, y), value, font=fonts[size], fill=color, anchor=anchor)

        d.rectangle((640, 0, 879, 519), "#191b26")
        for x in [18, 25, 32]:
            d.polygon([(x, 32), (x + 6, 13), (x + 10, 13), (x + 4, 32)], COLORS[0])
        label(51, 23, "RINGSIDE", 21)
        label(172, 23, "FIGHT VISION", 13, DIM)
        label(621, 23, "REPLAY", 12, DIM, "rm")
        label(658, 23, f"ROUND  {n}", 15)
        label(862, 23, f"{remain // 60}:{remain % 60:02}", 23, WHITE, "rm")
        image = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        tags = []
        for k, c in enumerate(COLORS):
            body = tracks.bodies[k] if tracks else None
            y = 79 + 54 * k
            label(658, y, names[k], 16, c)
            active = body and body.confidence
            label(784, y, "TRACKED" if active else "LOST", 11, DIM, "mm")
            label(862, y, f"{body.confidence:.0%}" if active else "—", 16, WHITE, "rm")
            d.rectangle((658, y + 16, 862, y + 19), RULE)
            if active:
                d.rectangle((658, y + 16, 658 + 204 * body.confidence, y + 19), c)
                previous = rows[i - 1][1] if i and not tracks.cut else None
                skeleton(image, body, c, previous.bodies[k].joints if previous else None)
                head = body.joints[:5]
                visible = head[head[:, 2] >= 0.45]
                bx, by, bw, _ = body.box
                x = visible[:, 0].mean() if len(visible) else bx + bw / 2
                top = by - 14
                if k in last_tags and not tracks.cut:
                    px, py = last_tags[k]
                    x += np.clip(0.35 * (px - x), -6, 6)
                    top += np.clip(0.35 * (py - top), -4, 4)
                last_tags[k] = (x, top)
                tags.append([int(np.clip(x, 53, 587)), max(12, int(top)), names[k], c])
            else:
                last_tags.pop(k, None)
            signals[k].append(speed(rows, i, k))
        canvas.paste(Image.fromarray(image), (0, 46))
        if len(tags) == 2 and abs(tags[0][0] - tags[1][0]) < 86 and abs(tags[0][1] - tags[1][1]) < 25:
            left, right = sorted(tags, key=lambda tag: tag[0])
            mid = (left[0] + right[0]) // 2
            left[0], right[0] = mid - 43, mid + 43
        for x, y, name, c in tags:
            y += 46
            w = d.textlength(name, font=fonts[13]) + 20
            d.rounded_rectangle((x - w / 2, y - 11, x + w / 2, y + 10), 6, c)
            label(x, y, name, 13, INK, "mm")
        for y in (46, 170, 386, 467):
            d.line((658, y, 862, y), RULE)
        if state and state["through"]:
            p = state["p"]
            label(658, 193, "WIN PROBABILITY", 13, DIM)
            label(862, 193, f"POST R{state['through']}", 11, DIM, "rm")
            for k, side in enumerate("ab"):
                label(658 + 204 * k, 227, f"{p[side]:.1%}", 28, COLORS[k], "rm" if k else "lm")
            d.rectangle((658, 250, 862, 257), COLORS[1])
            d.rectangle((658, 250, 658 + 204 * p["a"], 257), COLORS[0])
            for j, (title, key) in enumerate(
                [("KO / TKO", "ko"), ("Submission", "sub"), ("Decision", "decision")]
            ):
                y = 284 + 36 * j
                label(760, y, title, 13, WHITE, "mm")
                for k, side in enumerate("ab"):
                    label(658 + 204 * k, y, f"{p[side + '_' + key]:.1%}", 14, COLORS[k], "rm" if k else "lm")
        else:
            label(658, 200, "Round forecast unavailable", 14, DIM)
        if state and "submission60" in state["risk"]:
            label(658, 410, "NEXT 60 SECONDS", 12, DIM)
            for j, key in enumerate(["submission60", "finish60"]):
                label(658 + 108 * j, 443, ("Sub" if not j else "Finish") + f"  {state['risk'][key]:.2%}", 13)
        label(658, 494, "POSE ENGINE", 12, DIM)
        times = [r[2] for r in rows[max(0, i - 14) : i + 1]]
        label(862, 494, f"{1 / np.mean(times):.1f} fps", 16, WHITE, "rm")
        label(18, 430, "HIP SPEED", 14)
        label(114, 430, "body lengths / s", 13, DIM)
        chart = Image.new("RGB", (1280, 128), INK)
        pen = ImageDraw.Draw(chart)
        for j in range(3):
            pen.line((36, 18 + j * 44, 1240, 18 + j * 44), RULE, 2)
        scale = max(1, max((v for s in signals for v in s if v is not None), default=0))
        for k, s in enumerate(signals):
            v = s[-1]
            label(350 + 144 * k, 430, names[k], 13, COLORS[k])
            label(476 + 144 * k, 430, f"{v:.2f}" if v is not None else "—", 18, COLORS[k], "rm")
            prev = None
            for j, value in enumerate(s):
                if value is None:
                    prev = None
                    continue
                pt = (36 + 1204 * j / (len(rows) - skip - 1), 106 - 88 * value / scale)
                if prev:
                    pen.line((prev, pt), COLORS[k], 4)
                prev = pt
            if prev:
                x, y = prev
                pen.ellipse((x - 6, y - 6, x + 6, y + 6), COLORS[k])
        canvas.paste(chart.resize((640, 64), Image.Resampling.LANCZOS), (0, 448))
        yield canvas


def save(frames):
    size = frames[0].size
    path = OUT / "fight-vision.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    try:
        if not writer.isOpened():
            raise OSError("MP4 encoder unavailable")
        for frame in frames:
            writer.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    sheet = Image.new("RGB", (size[0] * 2, size[1] * 3))
    for i, j in enumerate(np.linspace(0, len(frames) - 1, 6, dtype=int)):
        sheet.paste(frames[j], (i % 2 * size[0], i // 2 * size[1]))
    sheet.save(OUT / "sheet.png")
    gif = OUT / "fight-vision.gif"
    for stride, colors in [(2, 128), (2, 64), (3, 64), (3, 32), (4, 32)]:
        palette = sheet.resize((880, 780)).quantize(colors)
        images = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames[::stride]]
        ticks = [round(i * 100 / FPS) for i in range(0, len(frames), stride)] + [
            round(len(frames) * 100 / FPS)
        ]
        durations = [10 * (b - a) for a, b in itertools.pairwise(ticks)]
        images[0].save(
            gif, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=False
        )
        if gif.stat().st_size < 4000000:
            break
    if gif.stat().st_size >= 4000000:
        raise ValueError("GIF exceeds 4 MB, choose a shorter interval")
    print(gif.stat().st_size, len(images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fight")
    parser.add_argument("start", type=float)
    parser.add_argument("end", type=float)
    parser.add_argument("--pose", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    item = next((x for x in load_index(INDEX) if x["fight_id"] == args.fight), None)
    if not item or not all(k in item for k in ("live", "boxes", "names")):
        parser.error("Need registered fight with reviewed intervals, names and boxes")
    elapsed = 0
    for a, b in item["live"]:
        if a <= args.start < args.end <= b:
            break
        elapsed += b - a
    else:
        parser.error("Choose a single reviewed live interval")
    n, prior = divmod(elapsed, 300)
    if not 1 <= args.end - args.start <= 10 or prior + args.end - a > 300:
        parser.error("Choose 1–10 seconds within one round")
    OUT.mkdir(exist_ok=True, parents=True)
    rows = list(track(item, args.start, args.end, args.pose))
    skip = len(rows) - round((args.end - args.start) * FPS)
    both = sum(1 for _, t, _ in rows[skip:] if t and all(b.status == "tracked" for b in t.bodies))
    print(f"Both tracked {both}/{len(rows) - skip}")
    save(list(render(rows, item, int(n) + 1, a - prior, skip)))


if __name__ == "__main__":
    main()
