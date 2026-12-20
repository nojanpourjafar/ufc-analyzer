"""Replay synthetic careers. Only the simulator knows the bout serial and winning corner."""

import csv
import random

import pandas as pd
import pytest
from test_feed_robustness import board, bouts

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
