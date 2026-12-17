"""Render the illustrated Ringside concept with .venv/bin/python scripts/ufc_visual.py."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

INK, PINK, WHITE, GREY = "#101317", "#ff6684", "#ffffff", "#bec1be"
OUT = Path(__file__).resolve().parents[1] / "docs/figures"


def xy(*points):
    return [tuple(round(2 * n) for n in point) for point in points]


@lru_cache
def font(size, style):
    for name in (
        f"/System/Library/Fonts/Supplemental/Arial{style}.ttf",
        "LiberationSans-" + (style.strip().replace(" ", "") or "Regular") + ".ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(name, size * 2)
        except OSError:
            continue
    raise OSError("Install Arial or Liberation Sans to render the concept")


def label(d, x, y, value, size, color=WHITE, anchor="lm", style=" Bold"):
    d.text((x * 2, y * 2), value, font=font(size, style), anchor=anchor, fill=color)


@lru_cache
def arena():
    rng = np.random.default_rng(17)
    y, x = np.mgrid[0:1232, 0:1760] / 2
    edge = ((x - 440) / 440) ** 2
    light = 20 + 40 * np.exp(-(((y - 220) / 110) ** 2)) * (1 - edge)
    for source in (108, 772):
        beam = x - source - (440 - source) * 0.002 * (y - 100)
        light += 78 * np.exp(-(((x - source) / 85) ** 2) - ((y - 110) / 46) ** 2)
        light += 16 * (abs(beam) < 30 + (y - 100) * 0.52) * np.clip((350 - y) / 250, 0, 1)
    mat = y >= 357 + np.maximum(0, abs(x - 440) - 289) * 0.39
    light[mat] = (169 - 68 * edge - 0.26 * (y - 357))[mat]
    im = Image.fromarray(np.stack([light, light + 5, light + 10], axis=-1).astype("uint8"))
    d = ImageDraw.Draw(im)
    for source in (108, 772):
        for i in range(-3, 4):
            a = source + i * 19
            b = 110 + abs(a - 440) * 0.039
            d.polygon(xy((a - 7, b), (a + 6, b), (a + 4, b + 5), (a - 9, b + 5)), WHITE)
    for row in range(5):
        for a in range(0, 890, 13):
            b = 234 + row * 22 + int(rng.integers(-9, 9))
            c = rng.choice(["#16191e", "#252931", "#363b43", "#474c53"])
            d.ellipse(xy((a - 4, b - 6), (a + 4, b + 5)), c)
            d.ellipse(xy((a - 9, b + 4), (a + 9, b + 25)), c)
    for a in range(-300, 1180, 26):
        for sign in (-1, 1):
            d.line(xy((a, 194), (a + sign * 126, 358)), "#20242b", 2)
    for side in (-1, 1):
        a = 440 + side * 289
        for h in (194, 355):
            d.line(xy((440, h), (a, h), (440 + side * 445, h + (60 if h > 200 else -29))), INK, 20)
        d.rectangle(xy((a - 12, 186), (a + 12, 359)), INK)
        d.rectangle(xy((a - 8, 192), (a - 5, 345)), "#42474f")
        for offset, width in ((0, 5), (9, 1)):
            d.line(
                xy((440, 386 + offset), (440 + side * 240, 386 + offset), (440 + side * 452, 482 + offset)),
                "#646a71",
                width * 2,
            )
    return im


# Time, pelvis, spine tilt from vertical, far/near glove targets, far/near ankles.
_LEFT = np.array(
    [
        [0, 284, 294, 9, 385, 164, 359, 148, 207, 465, 362, 465],
        [0.55, 301, 298, 14, 422, 177, 373, 154, 207, 465, 362, 465],
        [1.15, 280, 296, 6, 380, 160, 349, 145, 207, 465, 362, 465],
        [1.58, 289, 304, 11, 381, 179, 340, 162, 207, 465, 407, 444],
        [1.79, 316, 305, 16, 412, 162, 367, 165, 207, 465, 432, 465],
        [2, 335, 302, 21, 420, 159, 501, 151, 219, 447, 432, 465],
        [2.14, 339, 303, 22, 430, 166, 486, 161, 231, 448, 432, 465],
        [2.48, 323, 296, 10, 407, 168, 366, 147, 242, 465, 432, 465],
        [3, 335, 299, 16, 446, 180, 402, 157, 242, 465, 432, 465],
        [3.5, 315, 310, 24, 465, 242, 425, 274, 242, 465, 432, 465],
        [3.95, 311, 304, 10, 433, 257, 391, 295, 200, 454, 462, 388],
        [4.34, 355, 337, -33, 404, 267, 245, 351, 288, 465, 504, 326],
        [4.52, 392, 372, -57, 409, 300, 212, 401, 433, 465, 544, 340],
        [4.7, 431, 432, -81, 413, 332, 199, 459, 515, 335, 582, 372],
        [4.88, 443, 457, -90, 399, 340, 211, 466, 556, 314, 600, 402],
        [5.3, 443, 451, -86, 408, 338, 358, 323, 601, 362, 572, 307],
        [5.85, 438, 453, -88, 404, 352, 354, 334, 586, 344, 575, 321],
        [6.25, 440, 451, -84, 385, 335, 329, 325, 614, 408, 599, 390],
        [6.8, 443, 455, -90, 355, 340, 402, 357, 622, 465, 575, 465],
        [7.55, 440, 446, -84, 346, 312, 412, 353, 622, 465, 575, 465],
        [8.25, 431, 455, -90, 309, 335, 387, 351, 608, 465, 575, 465],
        [9, 431, 455, -90, 247, 370, 338, 333, 608, 465, 575, 465],
        [10.5, 431, 455, -90, 271, 371, 291, 394, 608, 465, 586, 465],
        [11, 431, 455, -90, 272, 372, 292, 395, 608, 465, 586, 465],
    ]
)
_RIGHT = np.array(
    [
        [0, 594, 294, -11, 502, 170, 517, 147, 521, 465, 675, 465],
        [0.55, 608, 296, -6, 522, 166, 541, 151, 521, 465, 675, 465],
        [1.15, 577, 301, -16, 452, 183, 498, 161, 488, 465, 675, 465],
        [1.79, 559, 298, -14, 452, 203, 516, 186, 488, 465, 641, 465],
        [2, 553, 300, -8, 454, 211, 528, 209, 488, 465, 641, 465],
        [2.14, 566, 298, 6, 490, 195, 570, 193, 488, 465, 641, 465],
        [2.48, 587, 301, -5, 492, 158, 544, 148, 488, 465, 675, 465],
        [3, 571, 301, -15, 470, 177, 513, 162, 488, 465, 675, 465],
        [3.5, 528, 362, -58, 331, 350, 384, 389, 407, 465, 675, 465],
        [3.95, 491, 350, -68, 311, 345, 364, 372, 407, 465, 632, 453],
        [4.34, 521, 345, -63, 359, 373, 429, 363, 509, 465, 668, 465],
        [4.7, 548, 390, -65, 428, 444, 372, 440, 722, 465, 706, 465],
        [4.88, 557, 393, -69, 412, 451, 360, 448, 722, 465, 706, 465],
        [5.3, 547, 394, -52, 385, 392, 392, 425, 722, 465, 706, 465],
        [5.85, 550, 384, -55, 376, 393, 402, 429, 722, 465, 706, 465],
        [6.25, 516, 352, -66, 304, 408, 359, 430, 662, 465, 630, 401],
        [6.8, 456, 365, -38, 286, 378, 353, 407, 559, 465, 524, 465],
        [7.55, 447, 364, -24, 309, 356, 374, 384, 559, 465, 524, 465],
        [8.25, 450, 363, -55, 257, 395, 305, 386, 559, 465, 524, 465],
        [9, 449, 363, -88, 277, 456, 268, 403, 559, 465, 524, 465],
        [10.5, 448, 364, -105, 298, 456, 275, 402, 559, 465, 524, 465],
        [11, 448, 367, -104, 298, 456, 276, 403, 559, 465, 524, 465],
    ]
)


def _limb(root, target, a, b, bend):
    delta = target - root
    distance = np.linalg.norm(delta)
    axis = delta / distance
    # Keep at least 36 degrees between folded segments.
    reach = np.clip(distance, 0.31 * (a + b), a + b)
    along = (reach**2 + a**2 - b**2) / (2 * reach)
    normal = np.array([-axis[1], axis[0]])
    joint = root + along * axis + bend * np.sqrt(max(0, a**2 - along**2)) * normal
    return joint, root + reach * axis


def _pose(keys, t, facing):
    i = min(keys[:, 0].searchsorted(t, side="right"), len(keys) - 1)
    start, end = keys[i - 1 : i + 1]
    u = min(1, (t - start[0]) / (end[0] - start[0]))
    frame = start + u * u * (3 - 2 * u) * (end - start)
    angle = np.deg2rad(frame[3])
    up = np.array([np.sin(angle), -np.cos(angle)])
    forward = facing * np.array([-up[1], up[0]])
    p = np.empty((15, 2))
    p[0] = frame[1:3]
    p[1] = p[0] + 120 * up
    p[2] = p[1] + 46 * up + 12 * forward
    for side, arm, leg, target in ((1, 3, 9, 4), (-1, 6, 12, 6)):
        p[arm] = p[1] + side * 15 * forward
        p[leg] = p[0] + side * 10 * forward
        p[arm + 1 : arm + 3] = _limb(p[arm], frame[target : target + 2], 75, 74, facing)
        p[leg + 1 : leg + 3] = _limb(p[leg], frame[target + 4 : target + 6], 97, 95, -facing)
    return p


def poses(t):
    return _pose(_LEFT, t % 12, 1), _pose(_RIGHT, t % 12, -1)


SKIN = (
    ("#361c2a", "#682e2b", "#a85035", "#dc8354", "#ffbd81"),
    ("#663438", "#a65339", "#e49159", "#ffc58b", "#ffe3bf"),
)


def fighter(d, p, side):
    """Paint a profile in local bone coordinates, far limbs first."""
    sign = 1 - 2 * side
    ink, steel = "#101017", "#434553"
    deep, shade, skin, light, rim = SKIN[side]
    if side:
        fold, kit, trim = "#8490a4", "#eaeef6", "#ffffff"
    else:
        fold, kit, trim = "#a1204d", "#ff6684", "#ffb3b7"

    def frame(origin, delta, stretch=True):
        # Local y spans 0..100 on a bone, or actual pixels on a rigid part.
        length = max(0.01, float(np.linalg.norm(delta)))
        u, v = map(float, delta / length)
        x, y = map(float, origin * 2)
        sx = sign * 2
        sy = length / 50 if stretch else 2

        def paint(color, *path, edge=False):
            pairs = iter(path)
            pts = [(x + sx * v * a + sy * u * b, y - sx * u * a + sy * v * b) for a, b in zip(pairs, pairs)]
            d.polygon(pts, color, ink if edge else None, width=3)

        return paint

    def arm(i):
        a, b, c = p[i : i + 3]
        base, lit = (skin, light) if i == 6 else (shade, skin)
        upper = frame(a, b - a)
        upper(
            deep,
            -16,
            0,
            -10,
            -20,
            4,
            -23,
            15,
            -8,
            16,
            25,
            13,
            45,
            14,
            63,
            10,
            103,
            2,
            114,
            -9,
            108,
            -15,
            55,
            edge=True,
        )
        upper(base, -14, -2, -8, -16, 4, -19, 13, -6, 13, 20, 4, 43, -8, 54, -14, 27)
        upper(lit, -13, 13, -10, -8, 0, -15, 10, -8, 1, -4, -6, 8)
        upper(base, -7, 62, 5, 48, 12, 28, 11, 67, 5, 87, -6, 95, 0, 71)
        upper(lit, 3, 63, 11, 44, 8, 68, 1, 80)
        fore = frame(b, c - b)
        fore(deep, -10, 2, -5, -12, 6, -14, 12, 8, 13, 28, 8, 72, 8, 100, -7, 100, -9, 61, -12, 34, edge=True)
        fore(base, -9, 3, 2, -11, 9, 6, 8, 30, 2, 70, 4, 92, -5, 92, -6, 50)
        fore(lit, -8, 11, 1, -6, 4, 13, -4, 58)
        glove = frame(c, c - b, False)
        glove(ink, -10, -12, 9, -12, 10, 1, 14, 8, 13, 19, 8, 25, -7, 24, -13, 18, -13, 8, -9, 3)
        glove(kit, -9, -10, 8, -10, 8, -2, -9, -2)
        glove(trim, -9, -10, 1, -10, -3, -8, -9, -6)
        glove(steel, -11, 10, -6, 3, 5, 3, 11, 10, 10, 17, 4, 12, -6, 13, -11, 17)
        glove("#8e96a9", -10, 10, -6, 5, 2, 5, -5, 7)
        glove(shade, -10, 17, -6, 15, 3, 15, 6, 20, -6, 21)
        for j in (-7, -3, 1):
            glove(base, j, 16, j + 2, 16, j + 3, 19, j, 20)

    def leg(i):
        a, b, c = p[i : i + 3]
        base, lit = (skin, light) if i == 12 else (shade, skin)
        shin = frame(b, c - b)
        shin(deep, -12, 0, -16, 22, -15, 40, -9, 63, -7, 100, 7, 102, 8, 56, 12, 18, 13, 0, 4, -10, edge=True)
        shin(base, -13, 24, -9, 5, 8, 2, 5, 37, 4, 94, -3, 99, -2, 65, -3, 39, -10, 52)
        shin(lit, -12, 31, -9, 14, -3, 12, -5, 32, -10, 42)
        shin(lit, 7, 9, 10, 14, 5, 65, 3, 30)
        # Blend from planted to pointed as the foot leaves the mat.
        lift = min(1, max(0, (462 - c[1]) / 60))
        foot = frame(c, (c - b) * lift + np.array([0, 90 * (1 - lift)]), False)
        foot(
            deep,
            -7,
            -5,
            6,
            -5,
            13,
            2,
            24,
            6,
            31,
            7,
            33,
            12,
            29,
            14,
            14,
            14,
            6,
            12,
            -6,
            14,
            -10,
            10,
            edge=True,
        )
        foot(base, -6, -6, 5, -6, 12, 3, 26, 8, 30, 12, 16, 11, 3, 7, -8, 10)
        foot(lit, -3, -2, 3, -3, 8, 2, 0, 1)
        thigh = frame(a, b - a)
        thigh(
            deep,
            -21,
            0,
            16,
            -6,
            21,
            28,
            20,
            55,
            14,
            91,
            13,
            100,
            7,
            110,
            -6,
            109,
            -12,
            97,
            -19,
            65,
            -22,
            39,
            edge=True,
        )
        thigh(
            base, -17, 39, 15, 31, 18, 59, 10, 88, 11, 99, 5, 105, -6, 102, -8, 90, -1, 81, -10, 83, -17, 61
        )
        thigh(lit, 3, 43, 17, 47, 13, 68, 1, 83, -4, 71)
        thigh(lit, 2, 92, 10, 89, 8, 98, 3, 99)
        thigh(fold, -24, 0, -14, -15, 17, -9, 23, 21, 24, 49, 3, 56, -23, 53, edge=True)
        thigh(kit, -20, 1, -9, -11, 15, -7, 21, 19, 21, 45, -4, 49, -17, 42, 1, 37, -14, 37, -21, 25)
        thigh(trim, -18, 3, -6, -8, 8, -5, -10, 6, -16, 24)
        thigh(ink, -22, 12, -13, 28, -10, 47, -18, 44)
        thigh(trim, -20, 48, 0, 52, 21, 46, 21, 49, 2, 54)

    arm(3)
    leg(9)
    hip, shoulder, head = p[:3]
    down = hip - shoulder
    body = frame(shoulder, down)
    body(
        deep,
        -34,
        3,
        -26,
        -12,
        -5,
        -19,
        22,
        -12,
        33,
        1,
        35,
        21,
        26,
        48,
        23,
        79,
        27,
        100,
        -29,
        100,
        -23,
        65,
        -32,
        33,
        edge=True,
    )
    body(skin, -30, 3, -23, -11, 2, -16, 22, -9, 31, 5, 32, 23, 23, 32, 4, 29, -19, 13)
    body(light, -23, -8, -4, -15, 15, -10, 1, -9, -11, -4)
    body(light, 1, 10, 23, 1, 30, 10, 29, 20, 17, 24)
    body(shade, -26, 19, -7, 25, 6, 36, 1, 53, -16, 71, -13, 84, -22, 78, -20, 54)
    body(skin, -16, 36, 0, 38, -9, 45, -18, 43, -4, 49, -13, 58)
    for j in (37, 51, 65):
        body(skin, 5, j, 24, j - 4, 21, j + 9, 12, j + 12, 4, j + 10)
        body(light, 12, j + 1, 22, j - 2, 20, j + 4)
    neck = frame(head, shoulder - head)
    neck(shade, -17, 12, 13, 18, 16, 89, 23, 108, -20, 94, edge=True)
    neck(skin, -15, 23, -7, 32, 3, 98, -16, 75)
    neck(light, -14, 34, -11, 34, -7, 76, -14, 67)
    body(fold, -26, 79, 24, 80, 28, 99, 10, 120, -16, 119, -30, 104, edge=True)
    leg(12)
    waist = frame(hip, down, False)
    waist(ink, -26, -22, 26, -20, 26, -10, -27, -12)
    waist(kit, -25, -20, 25, -18, 24, -16, -25, -18)

    face = frame(head, down, False)
    face(
        shade,
        -21,
        -6,
        -15,
        -19,
        -3,
        -24,
        13,
        -21,
        19,
        -14,
        22,
        -3,
        20,
        1,
        26,
        8,
        21,
        9,
        20,
        18,
        17,
        24,
        7,
        24,
        -7,
        17,
        -17,
        12,
        edge=True,
    )
    face(skin, -5, -15, 14, -17, 19, -9, 20, -4, 13, 1, 18, 4, 23, 7, 17, 8, 19, 15, 11, 18, -3, 9)
    face(light, 3, -14, 14, -16, 19, -6, 10, -8)
    face(light, 4, 5, 12, 2, 16, 6, 10, 11)
    face(ink, 4, -4, 10, -6, 20, -2, 18, 2, 12, 2)
    face("#fff3df", 10, -2, 15, 0, 13, 1)
    face(ink, 10, 12, 20, 11, 19, 13)
    if side:
        face(
            ink,
            -19,
            10,
            -24,
            -5,
            -21,
            -17,
            -14,
            -25,
            -4,
            -24,
            4,
            -30,
            3,
            -26,
            16,
            -28,
            22,
            -23,
            17,
            -14,
            3,
            -11,
            -4,
            2,
            -11,
            4,
        )
        face(steel, -21, -12, -15, -22, -3, -23, -13, -18, -5, -19, -17, -14)
        face("#302025", -5, 4, 5, 12, 10, 10, 19, 9, 19, 11, 10, 12, 14, 16, 21, 15, 18, 25, 8, 26, -5, 17)
    else:
        face(
            ink,
            -18,
            10,
            -22,
            -3,
            -21,
            -12,
            -15,
            -21,
            -5,
            -25,
            7,
            -25,
            16,
            -21,
            18,
            -16,
            1,
            -17,
            0,
            -7,
            -6,
            -6,
            -7,
            5,
        )
        face(steel, -20, -9, -15, -19, -5, -23, 8, -23, -8, -20)
        face(deep, -5, 7, 0, 13, 10, 19, 19, 17, 17, 23, 8, 23, -6, 16)
    face(skin, -13, 3, -11, -1, -6, 0, -4, 9, -8, 11)
    face(light, -12, 4, -10, 1, -7, 2, -10, 4, -8, 8)
    face(rim, 13, -15, 16, -15, 19, -7)
    arm(6)


def bones(d, p, color):
    for indices in ([5, 4, 3, 6, 7, 8], [11, 10, 9, 12, 13, 14], [2, 1, 0], [3, 9], [6, 12]):
        line = xy(*p[indices])
        d.line(line, INK, 9)
        d.line(line, color, 5)
    for x, y in xy(*p[2:]):
        draw = d.ellipse if color == PINK else d.rectangle
        draw((x - 9, y - 9, x + 9, y + 9), color, INK, 3)


def sample(t, values):
    times, points = zip(*values)
    return round(np.interp(t, times, points))


def panel(d, t):
    win = sample(
        t,
        [(0, 48), (1.9, 48), (2.4, 57), (3.7, 55), (5, 39), (6, 38), (7, 31), (8, 29), (9.4, 18), (10.8, 14)],
    )
    risk = sample(t, [(0, 3), (4, 3), (5, 9), (6, 14), (7, 29), (8.6, 67), (9.4, 76), (10.8, 84)])
    d.rectangle((0, 0, 1760, 180), INK)
    for x, name, number, col, anchor in [
        (26, "Vega", win, PINK, "lm"),
        (854, "Rook", 100 - win, WHITE, "rm"),
    ]:
        label(d, x, 41, name, 39, col, anchor, " Bold Italic")
        label(d, x + (119 if x < 440 else -119), 42, f"{number}%", 31, col, anchor)
    split = round(8.8 * win)
    d.rectangle((0, 164, 1760, 180), WHITE)
    d.rectangle((0, 164, 2 * split, 180), PINK)
    d.rectangle((split * 2 - 4, 164, split * 2 + 4, 180), INK)
    label(d, 440, 24, "Win chance", 16, GREY, "mm", "")
    phase = "Standing" if t < 3.5 else "Takedown" if t < 5 else "Guard" if t < 6.8 else "Full mount"
    label(d, 440, 54, phase, 25, WHITE, "mm", " Bold Italic")
    d.rectangle((0, 984, 1760, 1232), INK)
    label(d, 24, 517, "Submission danger", 18)
    label(d, 24, 550, "Rook", 25, WHITE, "lm", " Bold Italic")
    label(d, 233, 550, f"{risk}%", 31, PINK if risk >= 40 else WHITE, "rm")
    for i in range(26):
        d.rectangle((48 + i * 16, 1146, 59 + i * 16, 1160), PINK if i < round(risk * 0.26) else "#444950")
    d.line((520, 1016, 520, 1162), "#42474f", 2)
    label(d, 286, 517, "Fight timeline", 18)
    label(d, 854, 517, f"0:{int(t):02}  /  0:12", 16, GREY, "rm")
    px = 286 + 568 * t / 12
    for i in range(61):
        x = round(572 + i * 568 / 30)
        d.line((x, 1080, x, 1100 if i % 5 == 0 else 1090), GREY if x <= px * 2 else "#555b62", 2)
    d.line((572, 1080, 1708, 1080), "#656a6c", 3)
    d.line((572, 1080, px * 2, 1080), PINK, 4)
    for when, name in [(2, "Cross"), (4.7, "Takedown"), (6.8, "Mount"), (9, "Choke")]:
        x = 286 + 568 * when / 12
        col = WHITE if t >= when else GREY
        d.ellipse(xy((x - 5, 535), (x + 5, 545)), col, INK, 2)
        label(d, x, 567, name, 16, col, "mm")
    d.polygon(xy((px - 6, 529), (px + 6, 529), (px, 537)), PINK)
    label(d, 24, 600, "Concept animation, sample data", 14, GREY, "lm", "")


def frame(t):
    t %= 12
    im = arena().copy()
    d = ImageDraw.Draw(im)
    pair = poses(t)
    for p in pair:
        x = p[0, 0]
        d.ellipse(xy((x - 136, 456), (x + 136, 484)), "#545961")
    for side, p in enumerate(pair):
        fighter(d, p, side)
        bones(d, p, (PINK, WHITE)[side])
    if t >= 5.3:
        im = im.crop((160, 196, 1600, 1204)).resize(im.size, Image.Resampling.BILINEAR)
        d = ImageDraw.Draw(im)
        pair = (np.array(pair) - [80, 98]) * 880 / 720
    if 1.76 <= t < 2.8:
        point = max(pair[0][[5, 8]], key=lambda pt: pt[0])
        tag(d, point, 686, 237, "Cross", PINK)
    if 3.6 <= t < 5.3:
        tag(d, pair[1][1], 683, 201, "Double leg", WHITE)
    if 6.75 <= t < 8.95:
        tag(d, pair[1][0], 642, 147, "Mount", WHITE)
    if 8.95 <= t < 11.5:
        tag(d, pair[0][1], 370, 156, "Arm triangle", WHITE)
    panel(d, t)
    if t >= 11.5:
        edge = (t - 11.5) * 2750 - 160
        mask = Image.new("1", im.size)
        ImageDraw.Draw(mask).polygon(xy((0, 0), (edge + 125, 0), (edge, 616), (0, 616)), 1)
        im.paste(frame(0), mask=mask)
        d.polygon(xy((edge + 125, 0), (edge + 159, 0), (edge + 34, 586), (edge, 586)), PINK)
    return im


def tag(d, point, x, y, name, col):
    width = font(25, " Bold Italic").getlength(name) / 2 + 32
    d.line(xy(point, (x - 24, y), (x, y)), INK, 7)
    d.line(xy(point, (x - 24, y), (x, y)), col, 4)
    d.polygon(xy((x, y - 20), (x + width, y - 20), (x + width - 9, y + 20), (x - 9, y + 20)), col)
    label(d, x + 10, y, name, 25, INK, "lm", " Bold Italic")


def render():
    OUT.mkdir(exist_ok=True, parents=True)
    frame(2).save(OUT / "fight-vision.png")
    frames = [frame(i * 0.1).resize((880, 616), Image.Resampling.BOX) for i in range(120)]
    palette = Image.new("RGB", (880, 616 * 6))
    for i, n in enumerate((0, 20, 40, 53, 70, 100)):
        palette.paste(frames[n], (0, i * 616))
    # Reserve the skin tones so the arena greys don't crowd them out.
    palette = palette.quantize(32)
    colors = (*SKIN[0], *SKIN[1], INK, PINK, WHITE, GREY, "#a1204d", "#8490a4")
    palette.putpalette(palette.getpalette()[:96] + [v for c in colors for v in ImageColor.getrgb(c)])
    indexed = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    indexed[0].save(
        OUT / "fight-vision.gif",
        save_all=True,
        append_images=indexed[1:],
        loop=0,
        duration=100,
        optimize=True,
        disposal=1,
    )


if __name__ == "__main__":
    render()
