"""Read a finished card recording: how ESPN's live fighter statistics behaved.

Do they change during rounds, how long after the matching play, and can each knockdown, takedown
and submission attempt be put on one fighter? Feed timing only: no forecast is scored and no
result is read.
"""

import argparse
import json
import statistics
import sys
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# play label: the statistic that counts it
KINDS = {
    "knockdown": "knockDowns",
    "takedown": "takedownsLanded",
    "takedown attempt": "takedownsAttempted",
    "submission attempt": "submissions",
}
BATCH = 1.5  # receipts this close together arrived in one polling batch
EARLY = 10  # a statistic may arrive this long before its play's own time stamp
WINDOW = 420  # a rise this long after a play cannot be for it (one round and a break)


def assign(events, rises):
    """Give each event time a fighter from the rises that arrived next.

    events: sorted play times. rises: sorted (receipt time, fighter, units).
    Returns (play time, fighter or None if it cannot be told, receipt time or None if no rise).
    Events waiting together are one group: it has a fighter only if every rise that used them
    up was that fighter's.
    """
    batches = []
    for ts, fighter, units in rises:
        if not batches or ts - batches[-1][0] > BATCH:
            batches.append((ts, []))
        batches[-1][1].append((fighter, units))
    out, waiting, matched, takers, i = [], [], [], set(), 0

    def close(clean):
        owner = next(iter(takers)) if clean and len(takers) == 1 else None
        out.extend((event, owner, seen) for event, seen in matched)
        out.extend((event, None, None) for event in waiting)
        matched.clear()
        waiting.clear()
        takers.clear()

    for ts, batch in batches:
        while i < len(events) and events[i] <= ts + EARLY:
            if waiting and events[i] - waiting[0] > WINDOW:
                close(False)
            waiting.append(events[i])
            i += 1
        if waiting and ts - waiting[0] > WINDOW:
            late = [e for e in waiting if ts - e > WINDOW]
            keep = [e for e in waiting if ts - e <= WINDOW]
            waiting[:] = late
            close(False)
            waiting.extend(keep)
        units = sum(n for _, n in batch)
        for _ in range(min(units, len(waiting))):
            matched.append((waiting.pop(0), ts))
        if matched:
            takers.update(fighter for fighter, _ in batch)
        if not waiting:
            close(True)
    close(False)
    out.extend((event, None, None) for event in events[i:])
    return sorted(out, key=lambda r: r[0])


def rises_of(rows, field, fighter, first_bell):
    """(receipt time, fighter, units) each time the count went up, and how often it went down."""
    out, down, before = [], 0, None
    for ts, values in rows:
        now = int(values.get(field) or 0)
        if before is None:
            # A first reading just after the opening bell starts from nothing; a later one does not.
            before = 0 if ts <= first_bell + 60 else now
        if now > before:
            out.append((ts, fighter, now - before))
        down += now < before
        before = now
    return out, down


def in_round(ts, starts, ends, over):
    return any(start < ts <= ends.get(n, over or start + 300) for n, start in starts.items())


def play_delays(record, rows):
    """Seconds between a play's time stamp and the first reply that held it."""
    seen, out = None, []
    for received, body in rows:
        try:
            found = {(ts, label, period) for ts, label, period in record.timeline(json.loads(body)["items"])}
        except record.SHAPE:
            continue
        # Plays already there at the first reading say nothing about delay.
        if seen is not None:
            out += [received - ts for ts, _, _ in found - seen]
            seen |= found
        else:
            seen = found
    return out


def analyse(path):
    """Numbers for every bout that has a fight clock."""
    from ufc_analyzer import inplay_record as record

    feeds, event, bouts, _ = record.load(path)
    boards = sorted(row for url, rows in feeds.items() if url.startswith(record.SCHEDULE) for row in rows)
    states = {}  # bout: state -> first receipt showing it
    for received, body in boards:
        try:
            for e in json.loads(body)["events"]:
                if str(e["id"]) == event:
                    known = {}
                    record.read_bouts(e, known)
                    for cid, bout in known.items():
                        states.setdefault(cid, {}).setdefault(bout["state"], received)
        except record.SHAPE:
            continue
    out = []
    for cid, bout in sorted(bouts.items(), key=lambda kv: kv[1]["order"]):
        base = f"{record.ESPN}{event}/competitions/{cid}"
        play_rows = feeds.get(base + "/plays?limit=1000", [])
        plays = record.last_timeline(play_rows)
        starts, ends, over = record.round_clock(plays)
        if not starts:
            continue
        first_bell = min(starts.values())
        stats = [record.stat_rows(feeds.get(f"{base}/competitors/{a}/statistics", [])) for a in bout["ids"]]
        changes, spacing, wall_moves, wall_age, rounds_changed = [], [], 0, [], set()
        for rows in stats:
            moved = []
            for (_, old), (ts, new) in pairwise(rows):
                during = in_round(ts, starts, ends, over)
                if during and new.get("wallclock") != old.get("wallclock"):
                    wall_moves += 1
                    wall_age.append(ts - new["wallclock"]) if new.get("wallclock") else None
                if {k: v for k, v in new.items() if k != "wallclock"} != {
                    k: v for k, v in old.items() if k != "wallclock"
                }:
                    changes.append("round" if during else "break")
                    if during:
                        moved.append(ts)
                        rounds_changed.add(max(n for n, start in starts.items() if start < ts))
            spacing += [b - a for a, b in pairwise(moved)]
        kinds, revised = {}, 0
        for label, field in KINDS.items():
            events = sorted(ts for ts, kind, _ in plays if kind == label)
            rises = []
            for name, rows in zip(bout["names"], stats):
                found, down = rises_of(rows, field, name, first_bell)
                rises += found
                revised += down
            kinds[label] = assign(events, sorted(rises))
        seen = states.get(cid, {})
        out.append(
            {
                "name": " vs ".join(bout["names"]) or cid,
                "rounds": len(starts),
                "rounds_changed": len(rounds_changed),
                "in_round": changes.count("round"),
                "at_break": changes.count("break"),
                "spacing": spacing,
                "wall_moves": wall_moves,
                "wall_age": wall_age,
                "kinds": kinds,
                "revised": revised,
                "no_stats": not all(stats),
                "play_delay": play_delays(record, play_rows),
                "start_seen": [seen["in"] - first_bell] if "in" in seen else [],
                "finish_seen": [seen["post"] - over] if over and "post" in seen and "in" in seen else [],
            }
        )
    return out


def spread(values):
    if not values:
        return "not measured"
    return f"median {statistics.median(values):.0f} s, worst {max(values):.0f} s ({len(values)} seen)"


def report(path):
    from ufc_analyzer import inplay_record as record

    bouts = analyse(path)

    def every(key):
        return [v for b in bouts for v in b[key]]

    rounds, changed = sum(b["rounds"] for b in bouts), sum(b["rounds_changed"] for b in bouts)
    in_r, at_break = sum(b["in_round"] for b in bouts), sum(b["at_break"] for b in bouts)
    lines = [f"{path}: {len(bouts)} bouts with a fight clock, {rounds} rounds", ""]
    if not bouts:
        answer = "UNKNOWN: no bout has a fight clock"
    elif not in_r + at_break:
        answer = "UNKNOWN: the statistics never changed"
    else:
        answer = "YES" if changed > rounds / 2 else "SOMETIMES" if changed else "NO"
    lines.append(f"1. Do fighter statistics change during rounds? {answer}")
    lines.append(
        f"   {changed} of {rounds} rounds had a change; {in_r} changes in rounds, {at_break} outside"
    )
    lines.append(f"   time between changes in a round: {spread(every('spacing'))}")
    lines += ["", "2. Can each play be put on one fighter from the statistics that arrived next?"]
    for label in KINDS:
        rows = [r for b in bouts for r in b["kinds"][label]]
        named = sum(1 for _, who, _ in rows if who)
        unseen = sum(1 for _, _, seen in rows if seen is None)
        lines.append(
            f"   {label}: {len(rows)} plays, {named} assigned, {len(rows) - named - unseen} ambiguous, "
            f"{unseen} with no rise within {WINDOW} s"
        )
        lines.append(f"      rise arrived after the play: {spread([s - e for e, _, s in rows if s])}")
    lines.append(f"   counts revised downwards: {sum(b['revised'] for b in bouts)}")
    moves = sum(b["wall_moves"] for b in bouts)
    lines += ["", f"3. Does the `wallclock` statistic move during rounds? {'YES' if moves else 'NO'}"]
    if moves:
        lines.append(f"   {moves} moves; its age when received: {spread(every('wall_age'))}")
    lines += ["", "4. How late was each feed?"]
    lines.append(f"   plays, after their own time stamp: {spread(every('play_delay'))}")
    lines.append(f"   scoreboard 'in progress', after round 1 began: {spread(every('start_seen'))}")
    lines.append(f"   scoreboard 'finished', after the finish: {spread(every('finish_seen'))}")
    lines += ["", "Per bout (rounds with a change / rounds, plays assigned / plays):"]
    for b in bouts:
        rows = [r for group in b["kinds"].values() for r in group]
        lines.append(
            f"   {b['name']}: {b['rounds_changed']}/{b['rounds']}, "
            f"{sum(1 for _, who, _ in rows if who)}/{len(rows)}"
            + (", a fighter's statistics never arrived" if b["no_stats"] else "")
        )
    received = [(t, url.startswith(record.SCHEDULE)) for t, url, _ in record.observations(path)]
    # Before polling starts only the schedule is asked, every 15 minutes.
    first = min((t for t, schedule in received if not schedule), default=float("inf"))
    times = sorted(t for t, _ in received if t >= first)
    silent = [(a, b) for a, b in pairwise(times) if b - a > record.HOLE]
    lines += ["", f"5. Gaps. Stretches with nothing received at all: {len(silent)}"]
    lines += [f"   {record.utc(a)} for {b - a:.0f} s" for a, b in silent]
    lines.append(record.summary(path))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", type=Path, help="a recording, data/recordings/card-<event>.sqlite")
    args = p.parse_args()
    if not args.file.is_file():
        p.error(f"no recording at {args.file}")
    print(report(args.file))


if __name__ == "__main__":
    main()
