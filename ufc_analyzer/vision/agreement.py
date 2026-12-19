"""How consistent the founder's labels are with themselves, from blind repeats of the same window.

A repeat is paired with its original by window id, never by order. A label names the fighter (A or B),
not a screen side, and is stored per window, so a repeat cannot flip sides and needs no normalising.
"""

import json
import random
from pathlib import Path

MIN_PAIRS = 10
POSITIONS = ("apart", "clinch", "ground", "back", "scramble")
CONTROLS = ("A", "B", "none")


def read_rows(path):
    """Every live person label in a label file (blind repeats included), undone rows removed."""
    live = []
    for line in Path(path).read_text().splitlines() if Path(path).exists() else []:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if "undo" in row:
            live = [r for r in live if r["id"] != row["undo"]]
        elif row.get("source") == "person":
            live.append(row)
    return list({r["key"]: r for r in live}.values())


def pairs(rows):
    """(original, repeat) label rows sharing a window id; only the person's labels, one per key."""
    orig, rep = {}, {}
    for r in rows:
        if r.get("source") != "person":
            continue
        w = r.get("window") or str(r["key"]).removeprefix("r:")
        (rep if r.get("blind") or str(r["key"]).startswith("r:") else orig)[w] = r
    return [(orig[w], rep[w]) for w in sorted(rep) if w in orig]


def kappa(a, b):
    """Cohen's kappa for two label lists; None when chance agreement is total (kappa undefined)."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return None if pe >= 1 else (po - pe) / (1 - pe)


def _stats(a, b, draws, seed):
    n = len(a)
    out = {"n": n, "agreed": sum(x == y for x, y in zip(a, b))}
    if n < MIN_PAIRS:
        return out | {"agreement": None, "kappa": None, "ci": None, "note": "too few repeats yet"}
    rng, agree, kap = random.Random(seed), [], []
    for _ in range(draws):
        i = [rng.randrange(n) for _ in range(n)]
        x, y = [a[j] for j in i], [b[j] for j in i]
        agree.append(sum(p == q for p, q in zip(x, y)) / n)
        k = kappa(x, y)
        if k is not None:
            kap.append(k)

    def band(v):
        v.sort()
        return [v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]] if v else None

    return out | {
        "agreement": out["agreed"] / n,
        "agreement_ci": band(agree),
        "kappa": kappa(a, b),
        "ci": band(kap),
        "note": None,
    }


def consistency(rows, draws=2000, seed=20261218):
    """Position over every pair; control over contact pairs (neither labeled apart) with A/B/none on both
    sides. 'unclear' is reported as a rate over all repeated control labels and left out of kappa."""
    ps = pairs(rows)
    pos = _stats([o["position"] for o, _ in ps], [r["position"] for _, r in ps], draws, seed)
    contact = [(o, r) for o, r in ps if "apart" not in (o["position"], r["position"])]
    labels = [c for p in contact for c in (p[0]["control"], p[1]["control"])]
    clear = [
        (o["control"], r["control"])
        for o, r in contact
        if o["control"] in CONTROLS and r["control"] in CONTROLS
    ]
    ctl = _stats([c[0] for c in clear], [c[1] for c in clear], draws, seed + 1)
    ctl["unclear_rate"] = labels.count("unclear") / len(labels) if labels else None
    ctl["unclear"] = labels.count("unclear")
    ctl["labels"] = len(labels)
    return {"pairs": len(ps), "position": pos, "control": ctl}


def lines(c):
    """Plain-text summary for a report."""

    def one(name, s):
        if s["kappa"] is None and s["note"]:
            return f"{name}: {s['agreed']} of {s['n']} repeats agree, too few repeats yet (need {MIN_PAIRS})"
        k = "undefined" if s["kappa"] is None else f"{s['kappa']:.2f}"
        ci = "" if not s["ci"] else f" [{s['ci'][0]:.2f}, {s['ci'][1]:.2f}]"
        return f"{name}: agreement {s['agreement']:.0%}, kappa {k}{ci}, n={s['n']}"

    out = [one("position", c["position"]), one("control", c["control"])]
    if c["control"]["unclear_rate"] is not None:
        out[1] += f"; unclear {c['control']['unclear']} of {c['control']['labels']} labels"
    return ["Label consistency (blind repeats): " + f"{c['pairs']} pairs", *out]
