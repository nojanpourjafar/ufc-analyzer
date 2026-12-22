import pandas as pd
from test_live_invariants import DAY, START, decisive_picks, live, outcome, snapshot

B = ("22", "Ben Beta")


def linked_pair(path):
    anon = ("7001", START, [(None, "Joao Alpha"), B])
    john = ("7101", START, [("11", "John Alpha"), B])
    for e in (anon, john):
        live.append_picks(path, snapshot([e], START - 3 * DAY)[1])
    live.append_picks(path, snapshot([("7001", START, [("11", "Joao Alpha"), B]), john], START - DAY)[1])


def test_neighbour_days_opposite_results_withheld(tmp_path):
    p = tmp_path / "picks.csv"
    linked_pair(p)
    feed = pd.concat(
        [
            outcome("2099-03-13", "Joao Alpha", "Ben Beta", 1),
            outcome("2099-03-15", "Ben Beta", "John Alpha", 1),
        ]
    )
    assert decisive_picks(p, feed, START + 5 * DAY).empty  # same fighter 11 both ways: withhold


def test_same_start_stale_id_does_not_fix_identity(tmp_path):
    p = tmp_path / "picks.csv"
    live.append_picks(p, snapshot([("7001", START, [(None, "Joao Alpha"), B])], START - 5 * DAY)[1])
    stale = ("7001", START, [("99", "Joao Alpha"), B])
    fresh = ("7101", START, [("11", "Joao Alpha"), B])
    live.append_picks(p, snapshot([stale, fresh], START - 4 * DAY)[1])
    _, added = live.append_picks(p, snapshot([("7201", START, [("11", "John Alpha"), B])], START - DAY)[1])
    assert added == 0


def test_linked_rows_all_get_a_status(tmp_path):
    p = tmp_path / "picks.csv"
    linked_pair(p)
    feed = outcome("2099-03-14", "Joao Alpha", "Ben Beta", 1)
    g = live.grade_log(p, live.read_log(p), feed, START + 5 * DAY)
    assert sorted(g.status) == ["duplicate", "won"]  # graded once, the linked copy never counts twice


def test_later_start_stale_id_does_not_fix_identity(tmp_path):
    p = tmp_path / "picks.csv"
    live.append_picks(p, snapshot([("7001", START, [(None, "Joao Alpha"), B])], START - 5 * DAY)[1])
    stale = ("7001", START, [("99", "Joao Alpha"), B])
    fresh = ("7101", START + 3 * DAY, [("11", "Joao Alpha"), B])
    live.append_picks(p, snapshot([stale, fresh], START - 4 * DAY)[1])
    _, added = live.append_picks(
        p, snapshot([("7201", START + 3 * DAY, [("11", "John Alpha"), B])], START - DAY)[1]
    )
    assert added == 0
