"""Replay synthetic careers. Only the simulator knows the bout serial and winning corner."""

import csv
import json
import random
from itertools import permutations

import pandas as pd
import pytest
from test_feed_robustness import board, bouts, run

from scripts.ufc_live_eval import decisive_picks
from ufc_analyzer import espn, live, site

DAY = pd.Timedelta(days=1)
START = pd.Timestamp("2099-03-15T02:00Z")
EMPTY = pd.DataFrame(columns=["date", "fighter_a", "fighter_b", "result"])


def snapshot(entries, now, priced=False):
    sb = board()
    template = bouts(sb)[0]
    bouts(sb).clear()
    for serial, start, corners in entries:
        competitors = [
            {"order": i, "id": athlete, "athlete": {"displayName": name}}
            for i, (athlete, name) in enumerate(corners)
        ]
        bouts(sb).append(template | {"id": serial, "date": start.isoformat(), "competitors": competitors})
    card = espn.parse_card(sb)
    stamp = now.strftime(live.UTC_FORMAT)
    picks = card.loc[live.open_bouts(card, now)].assign(
        edge_1="",
        edge_2="",
        p_1=0.63,
        p_elo_1=0.52,
        known_1=True,
        known_2=False,
        predicted_at=stamp,
        logged_at=stamp,
        model_version="v1",
        train_cutoff="2098-01-01",
        inputs_sha="a" * 64,
        p_market_1=0.58 if priced else None,
        ml_1=-150 if priced else None,
        ml_2=130 if priced else None,
    )
    return card, picks


def evaluate(path, feed, now):
    def files():
        return {p.name: p.read_bytes() for p in path.parent.iterdir()}

    before = files()
    scored = decisive_picks(path, feed, now)
    assert files() == before
    return scored


@pytest.mark.parametrize("seed", range(16))
def test_replay(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    # Ten independent pairings share a card. Archive order tracks their simulator serials.
    original, changed, final, rematch, outcomes = [], [], [], [], []
    for i in range(10):
        a, b = str(100 + i), str(200 + i)
        letter = chr(65 + i)
        one, two = f"Joao Alpha {letter}", f"Ben Beta {letter}"
        fid = str(7000 + i)
        original.append((fid, START, [(a, one), (b, two)]))
        if rng.randrange(6) == 0:
            continue
        if seed % 4 == 0:
            a = str(300 + i)
        elif seed % 4 == 1:
            a = rng.choice([None, "", " "])
        elif seed % 4 == 2:
            one = rng.choice([one + " Jr.", f'Joao "Ace" Alpha {letter}', f"John Alpha {letter}"])
        pair = [(a, one), (b, two)]
        moved = seed % 4 == 2
        current = str(8000 + i) if moved else fid
        changed.append((current, START + 4 * DAY if moved else START, pair[::-1]))
        if rng.choice([True, False]):
            changed.append((current, changed[-1][1], pair))
        when = START + 12 * DAY if moved else START
        final.append((current, when, rng.choice([pair, pair[::-1]])))
        gap = rng.randint(7, 10) if seed % 4 != 1 else rng.randint(1, 2)
        # Same competition ID can reappear for a renamed athlete after settlement.
        again = fid if seed % 4 == 3 else str(9000 + i)
        next_one = f"Joe Alpha {letter}" if seed % 4 == 3 else one
        rematch.append((again, when + gap * DAY, [(a, next_one), (b, two)]))
        won = rng.randrange(2)
        day = pd.Timestamp("2099-03-14") + (12 if moved else 0) * DAY
        outcomes.append((i, (day, two, one, 1 - won), (day + gap * DAY, next_one, two, 1 - won)))

    def replay(entries, now, count, feed=EMPTY):
        card, picks = snapshot(entries, now)
        before = path.read_bytes() if path.exists() else b""
        log, added = live.append_picks(path, picks, feed)
        assert path.read_bytes().startswith(before)
        assert added == count
        with path.open() as stream:
            assert len(list(csv.DictReader(stream))) == len(log) == len(expected)
        assert list(zip(log.fight_id, log.fighter_1, log.start)) == expected
        active = site.current_card(log, now, card)
        assert set(active.fight_id) == {e[0] for e in entries}
        return live.grade_log(path, log, feed, now)

    expected = [(fid, pair[0][1], start) for fid, start, pair in original]
    replay(original, START - 4 * DAY, 10)
    for entries in (changed, final, final):
        for fid, start, _ in entries:
            i = int(fid) % 100
            expected[i] = (*expected[i][:2], start)
        replay(entries, START - 3 * DAY, 0)
    after = final[0][1] + pd.Timedelta(hours=12)
    first = [r for _, r, _ in outcomes]
    second = [r for _, _, r in outcomes]
    late = seed % 4 == 1
    feed = pd.DataFrame([] if late else first, columns=EMPTY.columns)
    graded = live.grade_log(path, live.read_log(path), feed, after)
    if not late:
        for i, r, _ in outcomes:
            assert graded.result_1[i] == 1 - r[3]
    expected.extend((fid, pair[0][1], start) for fid, start, pair in rematch)
    for count in (len(rematch), 0):
        replay(rematch, after, count, feed)
    now = after + 15 * DAY
    for delivered in [second, first + second] if late else [first + second]:
        rows = delivered * 2
        rng.shuffle(rows)
        feed = pd.DataFrame(rows, columns=EMPTY.columns)
        graded = live.grade_log(path, live.read_log(path), feed, now)
        truth = [None] * 10 + [r[3] for r in second]
        if len(delivered) > len(second):
            for i, r, _ in outcomes:
                truth[i] = 1 - r[3]
        assert graded.result_1.fillna(-1).tolist() == [-1 if x is None else x for x in truth]
        assert len(evaluate(path, feed, now)) == len(delivered)


@pytest.mark.parametrize("gap", [1, 2])
def test_overnight_neighbors(tmp_path, gap):
    path = tmp_path / "picks.csv"
    pair = [("11", "Joao Alpha"), ("12", "Ben Beta")]
    for i in range(2):
        start = START + i * gap * DAY
        _, picks = snapshot([(str(7001 + i), start, pair)], start - pd.Timedelta(hours=8))
        log, _ = live.append_picks(path, picks)
    results = [(pd.Timestamp("2099-03-14") + gap * DAY, "Joao Alpha", "Ben Beta", 1)]
    if gap == 1:
        results.append((pd.Timestamp("2099-03-14"), "Joao Alpha", "Ben Beta", 0))
    feed = pd.DataFrame(results * 2, columns=EMPTY.columns)
    graded = live.grade_log(path, log, feed, START + 6 * DAY)
    assert graded.result_1.fillna(-1).tolist() == [0 if gap == 1 else -1, 1]


@pytest.mark.parametrize("suffix", [".csv", ".schedule.csv", ".lines.csv"])
@pytest.mark.parametrize("seed", range(15))
def test_interrupted_batch(tmp_path, seed, suffix):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    entries = [("7001", START, [("11", 'João "Ace" Alpha'), ("12", "Ben Beta")])]
    _, picks = snapshot(entries, START - 4 * DAY)
    _, later = snapshot(entries, START - 3 * DAY, True)
    live.append_picks(path, picks)
    if suffix == ".lines.csv":
        live.append_picks(path, later)
    target = path.with_suffix(suffix)
    data = target.read_bytes()
    header = data.index(b"\n")
    cut = rng.randrange(1, header) if seed < 5 else rng.randrange(header + 1, len(data))
    if seed == 5:
        cut = data.index(b"\xc3") + 1
    target.write_bytes(data[:cut])
    evaluate(path, EMPTY, START)
    before = path.read_bytes()
    schedule = path.with_suffix(".schedule.csv")
    prefix = schedule.read_bytes()
    for _ in range(2):
        log, _ = live.append_picks(path, later if suffix == ".lines.csv" else picks)
        assert path.read_bytes().startswith(before)
        assert schedule.read_bytes().startswith(prefix)
        assert log.fight_id.tolist() == ["7001"]
        assert log.id_1.tolist() == ["11"]
        if suffix == ".lines.csv":
            assert log.later_ml_1.tolist() == [-150]
        before = path.read_bytes()
        prefix = schedule.read_bytes()


def test_reused_id_same_names(tmp_path):
    path = tmp_path / "picks.csv"
    pair = [("11", "Joao Alpha"), ("12", "Ben Beta")]
    feed = EMPTY
    for i in range(2):
        start = START + i * 7 * DAY
        card, picks = snapshot([("7001", start, pair)], start - DAY)
        log, added = live.append_picks(path, picks, feed)
        assert added == 1
        assert site.current_card(log, start, card).start.tolist() == [start]
        feed = pd.concat(
            [
                *([feed] if len(feed) else []),  # pandas 2.x warns on concat with an empty frame
                pd.DataFrame(
                    [(pd.Timestamp("2099-03-14") + i * 7 * DAY, "Joao Alpha", "Ben Beta", i)],
                    columns=EMPTY.columns,
                ),
            ]
        )
        graded = live.grade_log(path, log, feed, start + DAY)
        assert graded.result_1.tolist() == list(range(i + 1))
    assert evaluate(path, feed, START + 10 * DAY).result.tolist() == [0, 1]


def test_append_after_legacy_header(tmp_path):
    path = tmp_path / "picks.csv"
    _, picks = snapshot(
        [("7001", START, [("11", "A"), ("12", "B")]), ("7002", START, [("13", "C"), ("14", "D")])],
        START - DAY,
    )
    picks.iloc[:1][live.LEGACY_COLUMNS].to_csv(path, index=False)
    before = path.read_bytes()
    log, _ = live.append_picks(path, picks)
    assert path.read_bytes().startswith(before)
    assert log.logged_at.iloc[1] == picks.logged_at.iloc[1]


def test_settled_bout_survives_partial_feed(tmp_path):
    path = tmp_path / "picks.csv"
    _, picks = snapshot([("7001", START, [("11", "Joao Alpha"), ("12", "Ben Beta")])], START - DAY)
    log, _ = live.append_picks(path, picks)
    feed = pd.DataFrame([("2099-03-14", "Joao Alpha", "Ben Beta", 1)], columns=EMPTY.columns)
    live.grade_log(path, log, feed, START + DAY)
    partial = feed.assign(date="2099-03-21", fighter_b="Dan Delta")
    assert live.grade_log(path, log, partial, START + 9 * DAY).result_1.tolist() == [1]


def test_intermediate_correction_after_id_only_move(tmp_path):
    path = tmp_path / "picks.csv"
    for fid, one in [("7001", "Joao Alpha"), ("7101", "John Alpha"), ("7101", "Jon Alpha")]:
        _, picks = snapshot([(fid, START, [("11", one), ("12", "Ben Beta")])], START - DAY)
        log, _ = live.append_picks(path, picks)
        assert len(log) == 1
    feed = pd.DataFrame([("2099-03-14", "John Alpha", "Ben Beta", 1)], columns=EMPTY.columns)
    assert live.grade_log(path, log, feed, START + DAY).result_1.tolist() == [1]


def test_settlement_cannot_migrate_to_neighbor(tmp_path):
    path = tmp_path / "picks.csv"
    pair = [("11", "Joao Alpha"), ("12", "Ben Beta")]
    _, picks = snapshot([("7001", START, pair)], START - DAY)
    log, _ = live.append_picks(path, picks)
    feed = pd.DataFrame([("2099-03-14", "Joao Alpha", "Ben Beta", 1)], columns=EMPTY.columns)
    live.grade_log(path, log, feed, START + DAY)
    other = feed.assign(date="2099-03-16", result=0)
    assert live.grade_log(path, log, other, START + 4 * DAY).result_1.tolist() == [1]


@pytest.mark.parametrize("athlete", ["11", None])
def test_competition_changes_through_chain(tmp_path, athlete):
    path = tmp_path / "picks.csv"
    pair = [(athlete, "Joao Alpha"), ("12", "Ben Beta")]
    for i, move in enumerate((0, 0, 4, 12)):
        start = START + move * DAY
        card, picks = snapshot([(str(7001 + i), start, pair)], START - DAY)
        log, _ = live.append_picks(path, picks)
        assert len(log) == 1
        assert site.current_card(log, START, card).start.tolist() == [start]


def test_old_schedule_header_cut(tmp_path):
    path = tmp_path / "picks.csv"
    _, picks = snapshot([("7001", START, [("11", "A"), ("12", "B")])], START - DAY)
    prefix = b"fight_id,fighter_1,fighter_2,current_id,current_start,current_event,id_"
    schedule = path.with_suffix(".schedule.csv")
    schedule.write_bytes(prefix)
    log, _ = live.append_picks(path, picks)
    assert schedule.read_bytes().startswith(prefix)
    assert log.id_1.tolist() == ["11"]


def test_invalid_later_price_is_ignored(tmp_path):
    path = tmp_path / "picks.csv"
    entries = [("7001", START, [("11", "A"), ("12", "B")])]
    live.append_picks(path, snapshot(entries, START - 2 * DAY)[1])
    _, picks = snapshot(entries, START - DAY, True)
    log, _ = live.append_picks(path, picks.assign(p_market_1="bad"))
    assert log.later_p_market_1.isna().all()


@pytest.mark.parametrize("tail", [b'7002,"UFC\nOpen', b"7002,Jo\xc3"])
def test_torn_tail_survives_different_next_batch(tmp_path, tail):
    path = tmp_path / "picks.csv"
    pair = [("11", "Joao Alpha"), ("12", "Ben Beta")]
    _, picks = snapshot([("7001", START, pair)], START - DAY)
    live.append_picks(path, picks)
    before = path.read_bytes() + tail
    path.write_bytes(before)
    _, next_batch = snapshot([("7003", START, [("13", "Cal"), ("14", "Dan")])], START - DAY)
    log, _ = live.append_picks(path, next_batch)
    assert path.read_bytes().startswith(before)
    assert log.fight_id.tolist() == ["7001", "7003"]


def test_grade_repeated_snapshot(tmp_path):
    path = tmp_path / "picks.csv"
    _, picks = snapshot([("7001", START, [("11", "A"), ("12", "B")])], START - DAY)
    feed = pd.DataFrame([("2099-03-14", "A", "B", 1)], columns=EMPTY.columns)
    graded = live.grade_log(path, picks, feed, START + DAY)
    assert live.grade_log(path, graded, EMPTY, START + DAY).result_1.tolist() == [1]


PAIR = [("11", "Joao Alpha"), ("12", "Ben Beta")]


def outcome(day, first, second, result):
    return pd.DataFrame([(day, first, second, result)], columns=EMPTY.columns)


def settled(path, feed, now):
    return live.grade_log(path, live.read_log(path), feed, now).result_1.tolist()


@pytest.mark.parametrize("seed", range(8))
def test_short_delays_keep_one_forecast(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    # Starts straddle New York midnight, and seeds 4+ straddle the March DST change.
    start = pd.Timestamp("2099-03-08T05:00Z" if seed >= 4 else "2099-03-15T02:00Z")
    start += pd.Timedelta(minutes=rng.randrange(0, 300, 15))
    live.append_picks(path, snapshot([("7001", start, PAIR)], start - 2 * DAY)[1])
    final = start
    for _ in range(rng.randint(1, 3)):
        final += pd.Timedelta(minutes=rng.randrange(10, 600, 10))
        now = final - pd.Timedelta(minutes=rng.randrange(10, 90))
        card, picks = snapshot([("7001", final, rng.choice([PAIR, PAIR[::-1]]))], now)
        log, added = live.append_picks(path, picks)
        assert added == 0 and len(log) == 1
    log = live.read_log(path)
    assert len(site.current_card(log, final - DAY, card)) == 1
    feed = outcome(live.bout_day(rng.choice([start, final])).tz_localize(None), "Joao Alpha", "Ben Beta", 1)
    assert settled(path, feed, final + 4 * DAY) == [1]


@pytest.mark.parametrize("seed", range(8))
def test_overlapping_stale_and_replacement_listings(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    stale = ("7001", START, PAIR if seed % 2 else PAIR[::-1])
    fresh = (str(7100 + seed), START + rng.randint(2, 6) * DAY, PAIR)
    entries = [stale, fresh][:: rng.choice([1, -1])]
    for second in (False, True):
        card, picks = snapshot(entries[:1] if second and seed % 4 > 1 else entries, START - 8 * DAY)
        log, added = live.append_picks(path, picks)
        assert added == (0 if second else 1) and len(log) == 1
        assert len(site.current_card(log, START - 8 * DAY, card)) == 1


@pytest.mark.parametrize("seed", range(6))
def test_results_only_settle_forecasts_made_before_the_bout(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    start = START + 7 * DAY + pd.Timedelta(hours=rng.randrange(0, 12))
    live.append_picks(path, snapshot([("7002", start, PAIR)], START + DAY)[1])
    day = live.bout_day(start).tz_localize(None)
    # An earlier bout between the same two, never forecast, ended before this rematch.
    earlier = outcome(day - DAY, "Joao Alpha", "Ben Beta", rng.randrange(2))
    for now in (start - DAY, start - pd.Timedelta(minutes=10), start + DAY, start + 2 * DAY):
        assert settled(path, earlier, now) == [pytest.approx(float("nan"), nan_ok=True)]
    exact = outcome(day, "Joao Alpha", "Ben Beta", 1)
    assert pd.isna(settled(path, exact, start - DAY)[0])  # a result cannot settle a bout not yet fought
    assert settled(path, pd.concat([earlier, exact]), start + 4 * DAY) == [1]


@pytest.mark.parametrize("seed", range(6))
def test_contradictory_results_are_withheld(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    live.append_picks(path, snapshot([("7001", START, PAIR)], START - DAY)[1])
    day = pd.Timestamp("2099-03-14")
    contradiction = [(day, "Joao Alpha", "Ben Beta", 1), (day, "Ben Beta", "Joao Alpha", 1)]
    agreement = [(day, "Joao Alpha", "Ben Beta", 1), (day, "Ben Beta", "Joao Alpha", 0)]
    for rows, expected in ((contradiction, []), (agreement, [1.0])):
        rows = rows * rng.randint(1, 2)
        rng.shuffle(rows)
        feed = pd.DataFrame(rows, columns=EMPTY.columns)
        assert pd.Series(settled(path, feed, START + 4 * DAY)).dropna().tolist() == expected
        assert evaluate(path, feed, START + 4 * DAY).result.tolist() == expected


@pytest.mark.parametrize("seed", range(4))
def test_live_opener_with_missing_competitor_blocks_the_event(seed):
    rng = random.Random(seed)
    sb = board()
    template = bouts(sb)[0]
    opener = template | {
        "id": "7000",
        "status": {"type": {"state": "in"}},
        "competitors": template["competitors"][: rng.randrange(0, 2)],
    }
    bouts(sb).insert(rng.randrange(0, 2), opener)
    card = espn.parse_card(sb)
    assert card.empty or not live.open_bouts(card, START - DAY).any()


FIELDS = 21


def versioned_row(path):
    _, picks = snapshot([("7003", START, PAIR)], START - DAY)
    live.append_picks(path, picks)
    return path.read_bytes().split(b"\n")[1] + b"\n"


@pytest.mark.parametrize("field", range(1, FIELDS))
def test_every_field_boundary_cut_is_retried(tmp_path, field):
    path = tmp_path / "picks.csv"
    row = versioned_row(path)
    cuts = [i for i, byte in enumerate(row) if byte == ord(",")]
    cut = row[: cuts[field - 1]]
    path.write_bytes(path.read_bytes().replace(row, cut))
    before = path.read_bytes()
    assert live.read_log(path, repair=False).empty
    log, added = live.append_picks(path, snapshot([("7003", START, PAIR)], START - DAY)[1])
    assert added == 1 and log.fight_id.tolist() == ["7003"]
    assert path.read_bytes().startswith(before)


@pytest.mark.parametrize("seed", range(6))
def test_newline_terminated_invalid_utf8_before_a_seal(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    row = versioned_row(path)
    bad = bytearray(row)
    bad[rng.randrange(0, 12)] = 0xC3
    damaged = path.read_bytes() + bytes(bad)
    path.write_bytes(damaged)
    for fid in ("7004", "7005"):
        other = [
            (f"{fid}1", f"Cal {chr(int(fid) - 7000 + 64)}"),
            (f"{fid}2", f"Dan {chr(int(fid) - 7000 + 64)}"),
        ]
        log, _ = live.append_picks(path, snapshot([(fid, START, other)], START - DAY)[1])
        assert path.read_bytes().startswith(damaged)
    assert log.fight_id.tolist() == ["7003", "7004", "7005"]


@pytest.mark.parametrize("failing", [1, 2])
def test_sidecar_loss_between_writes_keeps_athlete_identity(tmp_path, monkeypatch, failing):
    path = tmp_path / "picks.csv"
    real = live._append_csv
    calls = []

    def flaky(target, batch):
        calls.append(target.name)
        if len(calls) == failing:
            raise OSError("disk full")
        real(target, batch)

    _, picks = snapshot([("7001", START, PAIR)], START - 2 * DAY)
    monkeypatch.setattr(live, "_append_csv", flaky)
    with pytest.raises(OSError):
        live.append_picks(path, picks)
    monkeypatch.setattr(live, "_append_csv", real)
    renamed = [("11", "John Alpha"), ("12", "Ben Beta")]
    log, _ = live.append_picks(path, snapshot([("7001", START, renamed)], START - DAY)[1])
    assert len(log) == 1


@pytest.mark.parametrize("suffix", [".settlements.csv", ".schedule.csv", ".lines.csv"])
def test_truncated_sidecar_headers_never_crash(tmp_path, suffix):
    path = tmp_path / "picks.csv"
    entries = [("7001", START, PAIR)]
    live.append_picks(path, snapshot(entries, START - 2 * DAY)[1])
    live.append_picks(path, snapshot(entries, START - DAY, True)[1])
    feed = outcome("2099-03-14", "Joao Alpha", "Ben Beta", 1)
    live.grade_log(path, live.read_log(path), feed, START + 4 * DAY)
    target = path.with_suffix(suffix)
    data = target.read_bytes()
    header = data.split(b"\n")[0]
    _, unpriced = snapshot(entries, START - DAY)
    commas = [i for i, byte in enumerate(header) if byte == ord(",")]
    for cut in sorted({1, len(header), *(c + d for c in commas for d in (-1, 0, 1))}):
        target.write_bytes(data[:cut])
        log = live.read_log(path, repair=False)
        live.grade_log(path, log, feed, START + 4 * DAY)
        evaluate(path, feed, START + 4 * DAY)
        target.write_bytes(data[:cut])
        assert len(live.append_picks(path, unpriced)[0]) == 1


@pytest.mark.parametrize("seed", range(8))
def test_replacement_after_stale_start(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    stale = ("7001", START, PAIR[::-1])
    fresh = ("7101", START + rng.randint(2, 6) * DAY, PAIR)
    if seed % 2:
        live.append_picks(path, snapshot([stale], START - 9 * DAY)[1])
    entries = [stale, fresh][:: 1 if seed < 4 else -1]
    live.append_picks(path, snapshot(entries, START - 8 * DAY)[1])
    before = path.read_bytes()
    card, picks = snapshot([fresh], START + DAY)
    log, added = live.append_picks(path, picks.assign(p_1=0.81))
    assert added == 0 and path.read_bytes() == before
    assert site.current_card(log, START + DAY, card).start.tolist() == [fresh[1]]
    feed = outcome(live.bout_day(fresh[1]), "Joao Alpha", "Ben Beta", 1)
    assert len(evaluate(path, feed, fresh[1] + DAY)) == 1


@pytest.mark.parametrize("seed", range(8))
def test_partial_identity_rename(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    missing = rng.choice([None, "", " "])
    pair = [PAIR[0], (missing, "Ben Beta")]
    original = pair if seed < 4 else PAIR
    live.append_picks(path, snapshot([("7001", START, original)], START - 2 * DAY)[1])
    renamed = [("11", "John Alpha"), pair[1]]
    card, picks = snapshot([("7101", START, renamed[::-1] if seed % 2 else renamed)], START - DAY, True)
    log, added = live.append_picks(path, picks)
    assert added == 0 and len(site.current_card(log, START - DAY, card)) == 1
    assert log.later_ml_1.tolist() == [130 if seed % 2 else -150]
    assert settled(path, outcome("2099-03-14", "John Alpha", "Ben Beta", 1), START + DAY) == [1]


@pytest.mark.parametrize("seed", range(4))
def test_incomplete_athlete_recovery(seed, capsys):
    rng = random.Random(seed)
    sb = board()
    fighter = rng.choice(bouts(sb))["competitors"][rng.randrange(2)]
    original = fighter["athlete"]
    fighter["athlete"] = [None, {}, {"displayName": " "}, []][seed]
    assert espn.parse_card(sb).empty
    assert sb["events"][0]["id"] in capsys.readouterr().out
    fighter["athlete"] = original
    assert len(espn.parse_card(sb)) == 2


@pytest.mark.parametrize("seed", range(4))
def test_multiline_cut_after_timestamp(tmp_path, seed):
    path = tmp_path / "picks.csv"
    _, picks = snapshot([("7001", START, PAIR)], START - DAY)
    picks["event"] = 'UFC, "Main"' + "\n" * (seed + 1) + "Card"
    live.append_picks(path, picks)
    prefix = path.read_bytes().split(b",v1,")[0]
    path.write_bytes(prefix)
    assert live.read_log(path, repair=False).empty
    log, added = live.append_picks(path, picks.assign(model_version="v2", inputs_sha="b" * 64))
    assert path.read_bytes().startswith(prefix)
    assert added == 1 and log.model_version.tolist() == ["v2"]
    assert log.inputs_sha.tolist() == ["b" * 64]


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_legacy_archive_without_final_lf(tmp_path, ending):
    path = tmp_path / "picks.csv"
    entries = [
        (str(i), START, [(None, f"A {chr(65 + i % 26)}{chr(65 + i // 26)}"), (None, "Ben Beta")])
        for i in range(27)
    ]
    _, picks = snapshot(entries, START - DAY)
    prefix = picks.iloc[:-1][live.LEGACY_COLUMNS].to_csv(index=False, lineterminator=ending).encode()[:-1]
    path.write_bytes(prefix)
    assert live.read_log(path, repair=False).fight_id.tolist() == picks.fight_id.tolist()[:-1]
    log, added = live.append_picks(path, picks.iloc[-1:])
    assert added == 1 and path.read_bytes().startswith(prefix)
    assert log.fight_id.tolist() == picks.fight_id.tolist()


@pytest.mark.parametrize("seed", range(8))
def test_conflict_overrides_other_matches(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    for name in ("Joao Alpha", "John Alpha"):
        pair = [("11", name), PAIR[1]]
        live.append_picks(path, snapshot([("7001", START, pair)], START - 2 * DAY)[1])
    day = pd.Timestamp("2099-03-14")
    now = START + 4 * DAY
    clean = outcome(day, "Joao Alpha", "Ben Beta", 1)
    if seed % 2:
        assert settled(path, clean, now) == [1]
    name, alias = ("Joao Alpha", "John Alpha") if seed < 4 else ("John Alpha", "Joao Alpha")
    rows = [(day, name, "Ben Beta", 1), (day, "Ben Beta", name, 1)]
    if seed % 4 >= 2:
        rows.append((day, alias, "Ben Beta", 1))
    else:
        rows.append((day + rng.choice([-1, 1]) * DAY, name, "Ben Beta", 1))
    rng.shuffle(rows)
    feed = pd.DataFrame(rows, columns=EMPTY.columns)
    assert evaluate(path, feed, now).empty
    assert pd.isna(settled(path, feed, now)[0])
    assert evaluate(path, EMPTY, now).empty
    assert settled(path, clean.assign(result=0), now) == [0]


@pytest.mark.parametrize("damage", ["2099-03-1", "2099-3-14", "2099-03-14T00:00", "duplicate", "disagree"])
def test_settlement_corruption(tmp_path, damage):
    path = tmp_path / "picks.csv"
    live.append_picks(path, snapshot([("7001", START, PAIR)], START - DAY)[1])
    feed = outcome("2099-03-14", "Joao Alpha", "Ben Beta", 1)
    now = START + DAY
    assert settled(path, feed, now) == [1]
    target = path.with_suffix(".settlements.csv")
    header, row = target.read_text().splitlines()
    if damage in ("duplicate", "disagree"):
        row += "\n" + (row if damage == "duplicate" else row.replace("won,1", "lost,0"))
    else:
        row = row.replace("2099-03-14", damage)
    target.write_text(f"{header}\n{row}\n")
    assert evaluate(path, EMPTY, now).result.tolist() == ([1] if damage == "duplicate" else [])
    assert settled(path, feed.assign(result=0), now) == [0]


def test_opposite_results_across_aliases(tmp_path):
    path = tmp_path / "picks.csv"
    for name in ("Joao Alpha", "John Alpha"):
        pair = [("11", name), PAIR[1]]
        live.append_picks(path, snapshot([("7001", START, pair)], START - DAY)[1])
    feed = outcome("2099-03-14", "Joao Alpha", "Ben Beta", 1)
    conflicting = pd.concat([feed, feed.assign(fighter_a="John Alpha", result=0)])
    assert evaluate(path, conflicting, START + DAY).empty


@pytest.mark.parametrize("seed", range(8))
def test_archive_identity_spans_the_duplicate_group(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    live.append_picks(
        path, snapshot([("7001", START, [(None, "Joao Alpha"), (None, "Ben Beta")])], START - 8 * DAY)[1]
    )
    later = START + rng.randint(2, 6) * DAY
    entries = [
        (rng.choice(["7001", "7002"]), later, [("11", "Joao Alpha"), ("12", "Ben Beta")]),
        ("7101", later, [("11", "John Alpha"), ("12", "Ben Beta")]),
    ]
    rng.shuffle(entries)
    log, added = live.append_picks(path, snapshot(entries, START - 5 * DAY)[1])
    assert (added, len(log)) == (0, 1)
    feed = outcome(live.bout_day(later).tz_localize(None), "Joao Alpha", "Ben Beta", 1)
    assert settled(path, feed, later + 3 * DAY) == [1]


@pytest.mark.parametrize("seed", range(8))
def test_neighbour_settlement_yields_to_exact_day_results(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    live.append_picks(path, snapshot([("7001", START, PAIR)], START - DAY)[1])
    day = pd.Timestamp("2099-03-14")
    now = START + 4 * DAY
    neighbour = outcome(day + rng.choice([-1, 1]) * DAY, "Joao Alpha", "Ben Beta", 1)
    assert settled(path, neighbour, now) == [1]
    conflict = seed % 2 == 0
    rows = [(day, "Joao Alpha", "Ben Beta", 1 if conflict else 0), (day, "Ben Beta", "Joao Alpha", 1)]
    rng.shuffle(rows)
    feed = pd.concat([neighbour, pd.DataFrame(rows[: 2 if conflict else 1], columns=EMPTY.columns)])
    assert evaluate(path, feed, now).result.tolist() == ([] if conflict else [0])


@pytest.mark.parametrize("seed", range(8))
def test_versioned_retry_keeps_every_legacy_row(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    count = rng.randint(1, 30)
    entries = [
        (str(7000 + i), START, [(None, f"A {chr(65 + i % 26)}{chr(65 + i // 26)}"), (None, "Ben Beta")])
        for i in range(count + 1)
    ]
    _, picks = snapshot(entries, START - DAY)
    picks.iloc[:count][live.LEGACY_COLUMNS].to_csv(path, index=False)
    legacy = path.read_bytes()
    live.append_picks(path, picks.iloc[count:])
    row = path.read_bytes()[len(legacy) :].rstrip(b"\n")
    cuts = [i for i, byte in enumerate(row) if byte == ord(",")]
    path.write_bytes(legacy + row[: cuts[rng.randrange(16, len(live.LOG_COLUMNS) - 1)]])
    log, added = live.append_picks(path, picks.iloc[count:])
    assert (added, len(log), path.read_bytes().startswith(legacy)) == (1, count + 1, True)
    assert log.model_version.notna().tolist() == [False] * count + [True]


@pytest.mark.parametrize("seed", range(4))
def test_simultaneous_aliases(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    anon = [(None, name) for _, name in PAIR]
    live.append_picks(path, snapshot([("7001", START, anon)], START - 3 * DAY)[1])
    renamed = [("11", "John Alpha"), PAIR[1]]
    entries = [("7002", START, PAIR), ("7101", START, renamed[::-1] if seed % 2 else renamed)]
    _, picks = snapshot(entries[:: 1 if seed < 2 else -1], START - DAY)
    log, added = live.append_picks(path, picks)
    assert (added, len(log)) == (0, 1)
    day = "2099-03-14"
    rows = [(day, "Joao Alpha", "Ben Beta", 1), (day, "Ben Beta", "John Alpha", 1)]
    rng.shuffle(rows)
    feed = pd.DataFrame(rows, columns=EMPTY.columns)
    assert evaluate(path, feed, START + DAY).empty
    assert pd.isna(settled(path, feed, START + DAY)[0])
    assert settled(path, outcome(day, "John Alpha", "Ben Beta", 1), START + DAY) == [1]


@pytest.mark.parametrize("order", list(permutations(range(3))))
@pytest.mark.parametrize("seed", range(2))
def test_connected_listings(tmp_path, order, seed):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    anon = [(None, name) for _, name in PAIR]
    if seed:
        live.append_picks(path, snapshot([("7000", START, anon)], START - 4 * DAY)[1])
    pairs = [anon, [PAIR[0], anon[1]], [("11", "John Alpha"), PAIR[1]]]
    entries = [(str(7001 + i), START + i * DAY, pairs[i][:: rng.choice([-1, 1])]) for i in order]
    card, picks = snapshot(entries, START - DAY)
    log, added = live.append_picks(path, picks)
    assert (added, len(log)) == (1 - seed, 1)
    assert site.current_card(log, START, card).start.tolist() == [START + 2 * DAY]
    day = "2099-03-16"
    conflict = pd.concat(
        [outcome(day, "Joao Alpha", "Ben Beta", 1), outcome(day, "John Alpha", "Ben Beta", 0)]
    )
    assert evaluate(path, conflict, START + 3 * DAY).empty
    before = path.read_bytes()
    for entry in entries:
        assert live.append_picks(path, snapshot([entry], START - DAY)[1])[1] == 0
    assert path.read_bytes() == before


@pytest.mark.parametrize("seed", range(7))
def test_malformed_legacy_marker(tmp_path, seed, capsys):
    rng = random.Random(seed)
    path = tmp_path / "picks.csv"
    entries = [(str(7000 + i), START, [(None, f"A {chr(65 + i)}"), PAIR[1]]) for i in range(26)]
    _, picks = snapshot(entries, START - DAY)
    picks["event"] = "UFC\nOpen"
    raw = picks[live.LEGACY_COLUMNS].to_csv(index=False).encode().rstrip(b"\n")
    path.write_bytes(raw)
    marker = path.with_suffix(".legacy")
    inside = raw.index(b"Open")
    marker.write_bytes(
        [b"oops", b"\xff", b"", b"-1", str(len(raw) + 1).encode(), b"100", str(inside).encode()][seed]
    )
    i = rng.randrange(26)
    feed = outcome("2099-03-14", f"A {chr(65 + i)}", "Ben Beta", 1)
    assert evaluate(path, feed, START + DAY).result.tolist() == [1]
    report = capsys.readouterr().out
    assert "picks.legacy" in report and str(len(raw)) in report
    assert len(live.read_log(path)) == 26
    assert path.read_bytes() == raw


@pytest.mark.parametrize("seed", range(2))
def test_schedule_bridges_duplicate_listings(tmp_path, seed):
    path = tmp_path / "picks.csv"
    for name in ("Joao Alpha", "John Alpha"):
        pair = [("11", name), PAIR[1]]
        live.append_picks(path, snapshot([("7001", START, pair)], START - 4 * DAY)[1])
    # These two have no direct match, but both spellings are in the same schedule.
    stale = ("7001", START, [(None, "Joao Alpha"), (None, "Ben Beta")])
    later = ("7002", START + DAY, [(None, "Ben Beta"), (None, "John Alpha")])
    _, picks = snapshot([stale, later][:: 1 if seed else -1], START - DAY, True)
    log, added = live.append_picks(path, picks)
    assert (added, len(log)) == (0, 1)
    assert log.start.tolist() == [START + DAY]
    assert log.later_ml_1.tolist() == [130]


@pytest.mark.parametrize("seed", range(4))
def test_stale_id_cannot_replace_archived_id(tmp_path, seed):
    path = tmp_path / "picks.csv"
    live.append_picks(path, snapshot([("7001", START, PAIR)], START - 5 * DAY)[1])
    before = path.read_bytes()
    later = START + 3 * DAY
    stale = ("7001", START, [("99", "Joao Alpha"), PAIR[1]])
    fresh = ("7101", later, [(None, "Joao Alpha"), PAIR[1]][:: -1 if seed % 2 else 1])
    entries = [stale, fresh][:: 1 if seed < 2 else -1]
    moved, _ = live.append_picks(path, snapshot(entries, START - 4 * DAY)[1])
    renamed = ("7201", later, [("11", "John Alpha"), PAIR[1]])
    log, added = live.append_picks(path, snapshot([renamed], START - DAY)[1])
    assert (added, len(log), moved.id_1.tolist()) == (0, 1, ["11"])
    assert path.read_bytes() == before


@pytest.mark.parametrize("seed", range(4))
def test_separate_archives_later_linked(tmp_path, seed, monkeypatch, capsys):
    path = tmp_path / "predictions" / "picks.csv"
    anonymous = ("7001", START, [(None, name) for _, name in PAIR])
    renamed = ("7101", START, [("11", "John Alpha"), PAIR[1]][:: -1 if seed % 2 else 1])
    for entry in [anonymous, renamed][:: 1 if seed < 2 else -1]:
        assert live.append_picks(path, snapshot([entry], START - 3 * DAY)[1])[1] == 1
    before = path.read_bytes()
    linked = [("7001", START, PAIR), renamed]
    assert live.append_picks(path, snapshot(linked, START - DAY)[1])[1] == 0
    assert path.read_bytes() == before
    day = "2099-03-14"
    feed = outcome(day, "Joao Alpha", "Ben Beta", 1)
    conflict = pd.concat([feed, outcome(day, "Ben Beta", "John Alpha", 1)])
    assert evaluate(path, conflict, START + DAY).empty
    assert pd.isna(settled(path, conflict, START + DAY)).all()
    agreement = pd.concat([feed, outcome(day, "Ben Beta", "John Alpha", 0)])
    assert evaluate(path, agreement, START + DAY).result.tolist() == [0 if seed == 3 else 1]
    now = START + DAY / 2
    graded = live.grade_log(path, live.read_log(path), agreement, now)
    assert graded.status.tolist() == ["lost" if seed == 3 else "won", "duplicate"]
    assert site.current_card(graded, now).fighter_1.tolist() == [graded.fighter_1[0]]
    fights = json.loads(site.next_json(graded, now))["fights"]
    assert [(f["fighter_1"], f["status"]) for f in fights] == [(graded.fighter_1[0], graded.status[0])]
    run(tmp_path, monkeypatch, ({"fights": agreement}, None), OSError(), now=now)
    counts = {"lost": 1} if seed == 3 else {"won": 1}
    assert f"Log: 1 picks {counts}" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("marker", [b"oops", b"100", b""])
def test_malformed_marker_with_torn_append(tmp_path, marker):
    path = tmp_path / "picks.csv"
    entries = [(str(7000 + i), START, [(None, f"A {chr(65 + i)}"), PAIR[1]]) for i in range(26)]
    _, picks = snapshot(entries + [("7101", START, PAIR)], START - DAY)
    picks.iloc[:-1][live.LEGACY_COLUMNS].to_csv(path, index=False)
    retry = picks.iloc[-1:]
    live.append_picks(path, retry)
    torn = path.read_bytes().split(b",v1,")[0]
    path.write_bytes(torn)
    path.with_suffix(".legacy").write_bytes(marker)
    assert len(live.read_log(path, repair=False)) == 26
    log, added = live.append_picks(path, retry)
    assert added == 1 and path.read_bytes().startswith(torn)
    assert log.model_version.notna().tolist() == [False] * 26 + [True]


@pytest.mark.parametrize("reverse", [False, True])
def test_linked_settlements_must_agree(tmp_path, reverse):
    path = tmp_path / "picks.csv"
    anon = ("7001", START, [(None, name) for _, name in PAIR])
    john = ("7101", START, [("11", "John Alpha"), PAIR[1]][:: -1 if reverse else 1])
    for entry in [anon, john]:
        live.append_picks(path, snapshot([entry], START - 3 * DAY)[1])
    day = "2099-03-14"
    feed = pd.concat([outcome(day, "Joao Alpha", "Ben Beta", 1), outcome(day, "John Alpha", "Ben Beta", 0)])
    assert len(evaluate(path, feed, START + DAY)) == 2
    settled(path, feed, START + DAY)
    live.append_picks(path, snapshot([("7001", START, PAIR), john], START - DAY)[1])
    assert evaluate(path, EMPTY, START + DAY).empty
    assert pd.isna(settled(path, EMPTY, START + DAY)).all()


@pytest.mark.parametrize("athlete", ["11", "99"])
@pytest.mark.parametrize("reverse", [False, True])
def test_disputed_first_listing_keeps_both_aliases(tmp_path, athlete, reverse):
    path = tmp_path / "picks.csv"
    disputed = [("99", "Joao Alpha"), PAIR[1]]
    entries = [("7001", START, PAIR), ("7101", START, disputed[::-1] if reverse else disputed)]
    log, added = live.append_picks(path, snapshot(entries, START - 3 * DAY)[1])
    assert added == 1 and pd.isna(log.id_1[0])
    renamed = ("7201", START, [(athlete, "John Alpha"), PAIR[1]])
    log, added = live.append_picks(path, snapshot([renamed], START - DAY)[1])
    assert added == 0 and log.id_1.tolist() == [athlete]


@pytest.mark.parametrize("reverse", [False, True])
def test_disputed_alias_cannot_override_fixed_id(tmp_path, reverse):
    path = tmp_path / "picks.csv"
    first = ("7001", START, PAIR)
    live.append_picks(path, snapshot([first], START - 4 * DAY)[1])
    dispute = ("7101", START, [("99", "Joao Alpha"), PAIR[1]])
    log, added = live.append_picks(path, snapshot([dispute, first], START - 3 * DAY)[1])
    assert added == 0 and log.id_1.tolist() == ["11"]
    replacement = [("99", "Dan Delta"), PAIR[1]]
    entry = ("7201", START, replacement[::-1] if reverse else replacement)
    _, added = live.append_picks(path, snapshot([entry], START - DAY)[1])
    feed = outcome("2099-03-14", "Dan Delta", "Ben Beta", 1)
    assert evaluate(path, feed, START + DAY).fighter_1.tolist() == [entry[2][0][1]]
    assert added == 1


@pytest.mark.parametrize("offset", [-2, -1, 1, 2])
def test_settled_neighbour_rechecks_opposite_day(tmp_path, offset):
    path = tmp_path / "picks.csv"
    anon = ("7001", START, [(None, "Joao Alpha"), PAIR[1]])
    john = ("7101", START, [("11", "John Alpha"), PAIR[1]])
    for entry in [anon, john]:
        live.append_picks(path, snapshot([entry], START - 4 * DAY)[1])
    live.append_picks(path, snapshot([("7001", START, PAIR), john], START - DAY)[1])
    day = pd.Timestamp("2099-03-14")
    now = START + 5 * DAY
    win = outcome(day + offset * DAY, "Joao Alpha", "Ben Beta", 1)
    loss = outcome(day - offset * DAY, "Ben Beta", "John Alpha", 1)
    assert settled(path, win, now)[0] == 1
    assert evaluate(path, pd.concat([win, loss]), now).empty
    assert evaluate(path, loss, now).empty
    assert pd.isna(settled(path, pd.concat([win, loss]), now)).all()
