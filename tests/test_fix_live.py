from http.client import IncompleteRead

import pandas as pd
import pytest
from test_feed_robustness import START, board, both_odds, bouts, run
from test_live_invariants import PAIR, snapshot
from test_live_site import _tables

from scripts.ufc_live_eval import decisive_picks
from ufc_analyzer import espn, live, site


@pytest.fixture(scope="module")
def model():
    tables = _tables()
    return tables, live.train_live(tables)


def moved(days):
    sb = board()
    sb["events"][0].update(id="701", name="UFC 901: Moved")
    for comp in bouts(sb):
        comp["id"] = str(int(comp["id"]) + 100)
        comp["date"] = comp["date"].replace("03-14", f"03-{14 + days}")
    return sb


def results(day):
    return pd.DataFrame(
        {
            "date": pd.Timestamp(f"2099-03-{day}"),
            "fighter_a": ["Ben Beta", "Cal Gamma"],
            "fighter_b": ["Joao Alpha", "Dan Delta"],
            "result": [0.0, 0.5],
        }
    )


def test_move_keeps_forecasts_on_card_and_grades_new_date(tmp_path, monkeypatch, model):
    original = run(tmp_path, monkeypatch, model, board(), both_odds())
    path = tmp_path / "predictions/picks.csv"
    before = path.read_bytes()
    sb = moved(4)
    run(tmp_path, monkeypatch, model, sb)
    log = live.read_log(path)
    assert path.read_bytes() == before
    card = site.current_card(log, START + pd.Timedelta(days=3), espn.parse_card(sb))
    assert sorted(card.fight_id) == ["7101", "7102"]
    assert card.start.min() == START + pd.Timedelta(days=4)
    assert card.sort_values("fight_id").p_1.tolist() == original.p_1.tolist()
    graded = live.grade(log, results(18), START + pd.Timedelta(days=9))
    assert graded.result_1.tolist() == [1.0, 0.5]


def test_completed_bouts_can_rematch_in_a_week(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board())
    tables, lm = model
    current = (tables | {"fights": results(14)}, lm)
    log = run(tmp_path, monkeypatch, current, moved(7), now="2099-03-16T12:00Z")
    assert sorted(log.fight_id) == ["7001", "7002", "7101", "7102"]


def test_suffix_replacement_uses_athlete_id(tmp_path, monkeypatch, model):
    sb = board()
    fighter = bouts(sb)[0]["competitors"][0]
    fighter["athlete"]["displayName"] += " Jr."
    run(tmp_path, monkeypatch, model, sb)
    fighter["id"] = "15"
    fighter["athlete"]["displayName"] = "Joao Alpha Sr."
    log = run(tmp_path, monkeypatch, model, sb)
    assert log.fighter_1.tolist() == ["Joao Alpha Jr.", "Cal Gamma", "Joao Alpha Sr."]


@pytest.mark.parametrize("bad", [None, "not-a-date"])
def test_invalid_start_excludes_only_its_event(tmp_path, monkeypatch, model, bad):
    sb = board()
    sb["events"][0]["date"] = bouts(sb)[0]["date"] = bad
    sb["events"].extend(moved(4)["events"])
    log = run(tmp_path, monkeypatch, model, sb)
    assert sorted(log.fight_id) == ["7101", "7102"]


def test_repeat_check_handles_nat():
    card = espn.parse_card(board())
    assert not live._is_repeat(card.assign(start=pd.NaT), card).any()


def test_title_follows_selected_bout():
    roster = pd.concat([espn.parse_card(moved(4)), espn.parse_card(board())], ignore_index=True)
    card = site.current_card(roster.assign(event=roster.event + " old"), START, roster)
    assert set(card.event) == {"UFC 900: Alpha vs. Beta"}


def test_unreported_result_does_not_erase_first_bout(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board())
    log = run(tmp_path, monkeypatch, model, moved(7), now="2099-03-15T12:00Z")
    assert log.fight_id.tolist() == ["7001", "7002", "7101", "7102"]
    fights = pd.concat([results(14), results(21).assign(result=1.0)], ignore_index=True)
    graded = live.grade(log, fights, START + pd.Timedelta(days=9))
    assert graded.result_1.tolist() == [1.0, 0.5, 0.0, 1.0]


@pytest.mark.parametrize("tail", [b"1", b'"open', b"\xc4"])
def test_torn_schedule_cannot_replace_last_valid_move(tmp_path, monkeypatch, model, tail):
    run(tmp_path, monkeypatch, model, board())
    run(tmp_path, monkeypatch, model, moved(4))
    path = tmp_path / "predictions/picks.csv"
    schedule = path.with_suffix(".schedule.csv")
    valid = schedule.read_bytes()
    row = valid.splitlines()[3].replace(b"7101", b"7201")
    assert row.endswith(b",11,12")
    short = row.rsplit(b",", 1)[0]
    invalid = row.replace(b",11,12", b",11,bad")
    torn = b"\n".join([valid.rstrip(), short, invalid, row[:-2] + tail])
    schedule.write_bytes(torn)
    log = live.read_log(path, repair=False)
    assert (log.current_id[0], log.id_2[0]) == ("7101", "12")
    assert len(run(tmp_path, monkeypatch, model, moved(4))) == 2
    assert schedule.read_bytes() == torn
    other = moved(5)
    bouts(other).pop(0)
    log = run(tmp_path, monkeypatch, model, other)
    assert schedule.read_bytes().startswith(torn)
    assert (log.current_id[0], log.id_2[0]) == ("7101", "12")
    assert log.start[1] == START + pd.Timedelta(days=5)


def test_reordered_duplicate_keeps_logged_member(tmp_path, model):
    card = espn.parse_card(board()).iloc[:1].assign(ml_1=None, ml_2=None)
    flipped = card.assign(fight_id="7003", fighter_1="Ben Beta", fighter_2="Joao Alpha", id_1="12", id_2="11")
    card = pd.concat([card, flipped], ignore_index=True)
    picks = live.make_picks(card, model[1], START - pd.Timedelta(days=4)).join(card[["id_1", "id_2"]])
    path = tmp_path / "picks.csv"
    assert [live.append_picks(path, p)[1] for p in (picks, picks, picks.iloc[::-1])] == [1, 0, 0]


def test_later_line_on_reversed_move(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board())
    sb = moved(4)
    for fighter in bouts(sb)[0]["competitors"]:
        fighter["order"] = 3 - fighter["order"]
    odds = {"7101": both_odds()["7001"]}
    for day in (11, 12):
        log = run(tmp_path, monkeypatch, model, sb, odds, now=f"2099-03-{day}T12:00Z")
        first = log.iloc[0]
        assert (first.fight_id, first.later_ml_1, first.later_ml_2) == ("7001", -150, 130)
        assert first.later_p_market_1 == pytest.approx(69 / 119)
        assert first.later_logged_at == "2099-03-11T12:00:00Z"


def test_chained_move_uses_current_id(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board())
    run(tmp_path, monkeypatch, model, moved(4))
    log = run(tmp_path, monkeypatch, model, moved(12))
    assert log.fight_id.tolist() == ["7001", "7002"]
    assert log.current_id.tolist() == ["7101", "7102"]
    assert log.start.min() == START + pd.Timedelta(days=12)


@pytest.mark.parametrize("missing", [None, "", "  "])
def test_null_athlete_ids_fall_back_to_names(tmp_path, monkeypatch, model, missing):
    sb = board()
    for bout in bouts(sb):
        for fighter in bout["competitors"]:
            fighter["id"] = missing
    log = run(tmp_path, monkeypatch, model, sb)
    assert log.fight_id.tolist() == ["7001", "7002"]
    assert espn.parse_card(sb)[["id_1", "id_2"]].isna().all().all()


def test_grade_reserves_exact_rematch_before_nearby_forecast(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board())
    log = run(tmp_path, monkeypatch, model, moved(2), now="2099-03-15T12:00Z")
    path = tmp_path / "predictions/picks.csv"
    graded = live.grade_log(path, log, results(16), START + pd.Timedelta(days=6))
    assert graded.result_1.isna().tolist() == [True, True, False, False]
    assert graded.result_1.iloc[2:].tolist() == [1.0, 0.5]
    fights = pd.concat([results(16), results(13).assign(result=1.0)])
    assert live.grade_log(path, log, fights, START + pd.Timedelta(days=6)).result_1.tolist() == [
        0.0,
        1.0,
        1.0,
        0.5,
    ]


@pytest.mark.parametrize("missing", [None, "", "  ", "absent"])
def test_missing_competition_id_cannot_move_a_settled_pick(tmp_path, monkeypatch, model, missing):
    for days in (0, 7):
        sb = moved(days) if days else board()
        event = sb["events"][0]
        sb["events"].append(event | {"id": "702", "competitions": [bouts(sb).pop()]})
        if missing == "absent":
            del bouts(sb)[0]["id"]
        else:
            bouts(sb)[0]["id"] = missing
        if days:
            fights = pd.concat([results(14), results(21).assign(result=1.0)], ignore_index=True)
            log = run(tmp_path, monkeypatch, ({"fights": fights}, model[1]), sb, now="2099-03-15T12:00Z")
        else:
            log = run(tmp_path, monkeypatch, model, sb)
    assert "Joao Alpha" not in espn.parse_card(sb).fighter_1.tolist()
    assert log.fight_id.tolist() == ["7002", "7102"]


@pytest.mark.parametrize("chained", [False, True])
def test_renamed_athlete_keeps_original_or_current_competition(tmp_path, monkeypatch, model, chained):
    run(tmp_path, monkeypatch, model, board())
    path = tmp_path / "predictions/picks.csv"
    original = path.read_bytes()
    if chained:
        run(tmp_path, monkeypatch, model, moved(4))
        sb = moved(12)
    else:
        sb = board()
        bouts(sb).insert(0, bouts(sb)[0] | {"id": "7003"})
    bouts(sb)[0]["competitors"][0]["athlete"]["displayName"] += " Jr."
    log = run(tmp_path, monkeypatch, model, sb)
    assert path.read_bytes() == original
    assert log.current_id.tolist() == (["7101", "7102"] if chained else ["7001", "7002"])
    if chained:
        assert log.start.min() == START + pd.Timedelta(days=12)


@pytest.mark.parametrize("end", [b"cut", b""])
def test_torn_multiline_event_does_not_swallow_next_batch(tmp_path, monkeypatch, model, end):
    run(tmp_path, monkeypatch, model, board())
    schedule = tmp_path / "predictions/picks.schedule.csv"
    torn = schedule.read_bytes() + b'7001,Joao Alpha,Ben Beta,7201,2099-03-20T22:00Z,"UFC\n' + end
    schedule.write_bytes(torn)
    sb = moved(4)
    if not end:
        sb["events"][0]["name"] = "UFC 901\nMoved"
    log = run(tmp_path, monkeypatch, model, sb)
    assert schedule.read_bytes().startswith(torn)
    assert log.current_id.tolist() == ["7101", "7102"]
    assert log.event.tolist() == [sb["events"][0]["name"]] * 2


@pytest.mark.parametrize("reversed_move", [False, True])
def test_later_odds_follow_ids_after_name_correction(tmp_path, monkeypatch, model, reversed_move):
    moved_log = run(tmp_path, monkeypatch, model, board())
    if reversed_move:
        reverse = moved(4)
        for fighter in bouts(reverse)[0]["competitors"]:
            fighter["order"] = 3 - fighter["order"]
        moved_log = run(tmp_path, monkeypatch, model, reverse)
    sb = moved(4)
    bouts(sb)[0]["competitors"][0]["athlete"]["displayName"] = "John Alpha"
    log = run(tmp_path, monkeypatch, model, sb, {"7101": both_odds()["7001"]}, now="2099-03-11T12:00Z")
    assert (log.later_ml_1[0], log.later_ml_2[0]) == (-150, 130)
    assert log.later_p_market_1[0] == pytest.approx(69 / 119)
    assert (moved_log.id_1[0], moved_log.id_2[0]) == ("11", "12")


def test_blank_ids_do_not_match_unrelated_bouts_in_a_batch():
    card = espn.parse_card(board()).assign(id_1=" ", id_2="")
    assert not live._is_repeat(card).any()


def test_missing_competition_id_does_not_hide_event_start(tmp_path, monkeypatch, model):
    sb = board()
    bouts(sb)[1]["id"] = None
    assert run(tmp_path, monkeypatch, model, sb, now="2099-03-14T22:30Z").empty


DAY = pd.Timedelta(days=1)
OPENING = pd.Timestamp("2099-03-15T02:00Z")


def test_delay_across_new_york_midnight_is_the_same_bout(tmp_path):
    path = tmp_path / "picks.csv"
    live.append_picks(path, snapshot([("7001", OPENING, PAIR)], OPENING - DAY)[1])
    later = OPENING + pd.Timedelta(hours=2)
    log, added = live.append_picks(
        path, snapshot([("7001", later, PAIR)], OPENING + pd.Timedelta(minutes=30))[1]
    )
    assert (added, len(log)) == (0, 1)


@pytest.mark.parametrize("stale_first", [True, False])
def test_simultaneous_stale_and_replacement_listings_make_one_forecast(tmp_path, stale_first):
    entries = [("7001", OPENING, PAIR), ("7101", OPENING + 4 * DAY, PAIR[::-1])]
    card, picks = snapshot(entries[:: 1 if stale_first else -1], OPENING - 8 * DAY)
    log, added = live.append_picks(tmp_path / "picks.csv", picks)
    assert (added, len(log), len(site.current_card(log, OPENING - 8 * DAY, card))) == (1, 1, 1)


def test_unlogged_earlier_result_cannot_settle_a_rematch(tmp_path):
    path = tmp_path / "picks.csv"
    start = OPENING + 7 * DAY
    live.append_picks(path, snapshot([("7002", start, PAIR)], OPENING)[1])
    earlier = pd.DataFrame(
        [("2099-03-20", "Joao Alpha", "Ben Beta", 0)], columns=["date", "fighter_a", "fighter_b", "result"]
    )
    for now in (start - pd.Timedelta(hours=2), start + 2 * DAY):
        assert live.grade_log(path, live.read_log(path), earlier, now).status.tolist() == ["pending"]
    exact = earlier.assign(date="2099-03-21", result=1)
    graded = live.grade_log(path, live.read_log(path), pd.concat([earlier, exact]), start + 4 * DAY)
    assert graded.result_1.tolist() == [1.0]


@pytest.mark.parametrize("flip", [False, True])
def test_conflicting_duplicate_results_are_withheld(tmp_path, flip):
    path = tmp_path / "picks.csv"
    live.append_picks(path, snapshot([("7001", OPENING, PAIR)], OPENING - DAY)[1])
    rows = [("2099-03-14", "Joao Alpha", "Ben Beta", 1), ("2099-03-14", "Ben Beta", "Joao Alpha", 1)]
    feed = pd.DataFrame(rows[:: -1 if flip else 1], columns=["date", "fighter_a", "fighter_b", "result"])
    graded = live.grade_log(path, live.read_log(path), feed, OPENING + 4 * DAY)
    assert graded.status.tolist() != ["won"] and graded.result_1.isna().all()


def test_live_opener_missing_a_competitor_blocks_the_whole_event():
    sb = board()
    opener = bouts(sb)[0] | {"id": "7000", "status": {"type": {"state": "in"}}}
    opener["competitors"] = opener["competitors"][:1]
    bouts(sb).insert(0, opener)
    assert espn.parse_card(sb).empty


def test_pick_cut_after_predicted_at_is_not_a_legacy_row(tmp_path):
    path = tmp_path / "picks.csv"
    live.append_picks(path, snapshot([("7001", OPENING, PAIR)], OPENING - DAY)[1])
    row = path.read_bytes().splitlines()[1]
    path.write_bytes(path.read_bytes().replace(row + b"\n", b",".join(row.split(b",")[:17])))
    assert live.read_log(path, repair=False).empty
    log, added = live.append_picks(path, snapshot([("7001", OPENING, PAIR)], OPENING - DAY)[1])
    assert (added, log.fight_id.tolist()) == (1, ["7001"])


def test_invalid_utf8_followed_by_newline_before_a_seal(tmp_path):
    path = tmp_path / "picks.csv"
    live.append_picks(path, snapshot([("7001", OPENING, PAIR)], OPENING - DAY)[1])
    path.write_bytes(path.read_bytes() + b"7002,Jo\xc3\n")
    for fid in ("7003", "7004"):
        other = [
            (f"{fid}1", f"Cal {chr(int(fid) - 7000 + 64)}"),
            (f"{fid}2", f"Dan {chr(int(fid) - 7000 + 64)}"),
        ]
        log, _ = live.append_picks(path, snapshot([(fid, OPENING, other)], OPENING - DAY)[1])
    assert log.fight_id.tolist() == ["7001", "7003", "7004"]


def test_schedule_lost_between_writes_then_rename_is_one_pick(tmp_path, monkeypatch):
    path = tmp_path / "picks.csv"
    real, calls = live._append_csv, []

    def crash_second(target, batch):
        calls.append(target)
        if len(calls) == 2:
            raise OSError("interrupted")
        real(target, batch)

    monkeypatch.setattr(live, "_append_csv", crash_second)
    with pytest.raises(OSError):
        live.append_picks(path, snapshot([("7001", OPENING, PAIR)], OPENING - 2 * DAY)[1])
    monkeypatch.setattr(live, "_append_csv", real)
    renamed = [("11", "John Alpha"), ("12", "Ben Beta")]
    assert len(live.append_picks(path, snapshot([("7001", OPENING, renamed)], OPENING - DAY)[1])[0]) == 1


def test_truncated_settlements_header_is_ignored(tmp_path):
    path = tmp_path / "picks.csv"
    live.append_picks(path, snapshot([("7001", OPENING, PAIR)], OPENING - DAY)[1])
    feed = pd.DataFrame(
        [("2099-03-14", "Joao Alpha", "Ben Beta", 1)], columns=["date", "fighter_a", "fighter_b", "result"]
    )
    live.grade_log(path, live.read_log(path), feed, OPENING + 4 * DAY)
    path.with_suffix(".settlements.csv").write_bytes(b"fight_id,fighter_1")
    graded = live.grade_log(path, live.read_log(path), feed, OPENING + 4 * DAY)
    assert graded.result_1.tolist() == [1.0]


def test_versioned_retry_after_torn_row_in_legacy_archive(tmp_path):
    path = tmp_path / "picks.csv"
    entries = [(str(7000 + i), OPENING, [(None, f"A {chr(65 + i)}"), (None, "Ben Beta")]) for i in range(27)]
    _, picks = snapshot(entries, OPENING - DAY)
    picks.iloc[:26][live.LEGACY_COLUMNS].to_csv(path, index=False)
    legacy = path.read_bytes()
    live.append_picks(path, picks.iloc[26:])
    whole = path.read_bytes()
    path.write_bytes(legacy + b",".join(whole.splitlines()[-1].split(b",")[:17]))
    log, added = live.append_picks(path, picks.iloc[26:])
    assert (added, len(log), path.read_bytes().startswith(legacy)) == (1, 27, True)
    assert log.model_version.notna().tolist() == [False] * 26 + [True]


@pytest.mark.parametrize("renamed_first", [True, False])
def test_archived_pick_without_ids_survives_simultaneous_renamed_listings(tmp_path, renamed_first):
    path = tmp_path / "picks.csv"
    anon = [(None, "Joao Alpha"), (None, "Ben Beta")]
    live.append_picks(path, snapshot([("7001", OPENING, anon)], OPENING - 8 * DAY)[1])
    later = OPENING + 4 * DAY
    entries = [("7002", later, [("11", "Joao Alpha"), ("12", "Ben Beta")]),
               ("7101", later, [("11", "John Alpha"), ("12", "Ben Beta")])]  # fmt: skip
    card, picks = snapshot(entries[:: -1 if renamed_first else 1], OPENING - 5 * DAY)
    log, added = live.append_picks(path, picks)
    assert (added, len(log), len(site.current_card(log, OPENING - 5 * DAY, card))) == (0, 1, 1)
    feed = pd.DataFrame(
        [("2099-03-18", "Joao Alpha", "Ben Beta", 1)], columns=["date", "fighter_a", "fighter_b", "result"]
    )
    assert live.grade_log(path, log, feed, later + 2 * DAY).result_1.tolist() == [1.0]


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("exact", ["conflict", "opposite"])
def test_exact_day_results_withdraw_a_neighbour_settlement(tmp_path, flip, exact):
    path = tmp_path / "picks.csv"
    live.append_picks(path, snapshot([("7001", OPENING, PAIR)], OPENING - DAY)[1])
    cols = ["date", "fighter_a", "fighter_b", "result"]
    neighbour = pd.DataFrame([("2099-03-15", "Joao Alpha", "Ben Beta", 1)], columns=cols)
    now = OPENING + 4 * DAY
    assert live.grade_log(path, live.read_log(path), neighbour, now).result_1.tolist() == [1.0]
    rows = [("2099-03-14", "Joao Alpha", "Ben Beta", 0 if exact == "opposite" else 1)]
    rows.append(("2099-03-14", "Ben Beta", "Joao Alpha", 1) if exact == "conflict" else rows[0])
    feed = pd.concat([neighbour, pd.DataFrame(rows[:: -1 if flip else 1], columns=cols)])
    graded = live.grade_log(path, live.read_log(path), feed, now)
    assert graded.result_1.tolist() == (
        [0.0] if exact == "opposite" else [pytest.approx(float("nan"), nan_ok=True)]
    )
    assert exact == "opposite" or decisive_picks(path, feed, now).empty


def test_truncated_odds_only_drop_one_market(tmp_path, monkeypatch, model):
    odds = both_odds() | {"7001": IncompleteRead(b"{")}
    log = run(tmp_path, monkeypatch, model, board(), odds).set_index("fight_id")
    assert pd.isna(log.loc["7001", "p_market_1"])
    assert 0 < log.loc["7002", "p_market_1"] < 1


def test_truncated_scoreboard_still_rebuilds(tmp_path, monkeypatch, model, capsys):
    assert run(tmp_path, monkeypatch, model, IncompleteRead(b"{")).empty
    assert "Site:" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["STATUS_CANCELED", "STATUS_POSTPONED"])
@pytest.mark.parametrize("whole_event", [False, True])
def test_withdrawn_listing_is_neither_predicted_nor_shown(tmp_path, monkeypatch, model, name, whole_event):
    sb = board()
    original = run(tmp_path, monkeypatch, model, sb)
    target = sb["events"][0] if whole_event else bouts(sb)[0]
    target["status"] = {"type": {"state": "pre", "name": name}}
    expected = [] if whole_event else ["7002"]
    card = site.current_card(original, START, espn.parse_card(sb))
    assert card.fight_id.tolist() == expected
    picks = run(tmp_path / "fresh", monkeypatch, model, sb)
    assert list(picks.get("fight_id", [])) == expected


@pytest.mark.parametrize("state", ["in", "post"])
def test_started_event_with_only_future_bouts_is_closed(tmp_path, monkeypatch, model, state):
    sb = board()
    sb["events"][0]["status"] = {"type": {"state": state}}
    assert run(tmp_path, monkeypatch, model, sb).empty


@pytest.mark.parametrize("title", [None, "  ", 42])
def test_bad_event_title_never_appends_a_rejected_pick(tmp_path, monkeypatch, model, title):
    sb = board()
    sb["events"][0]["name"] = title
    sb["events"].append({"id": "701", "name": "Healthy", "competitions": [bouts(sb).pop()]})
    run(tmp_path, monkeypatch, model, sb)
    path = tmp_path / "predictions" / "picks.csv"
    assert pd.read_csv(path).fight_id.tolist() == [7002]
    assert not path.with_suffix(".quarantine.csv").exists()


@pytest.mark.parametrize("status", [None, {}, {"type": None}])
def test_event_without_a_status_keeps_its_bouts(status):
    sides = [
        {"id": i, "order": int(i), "athlete": {"displayName": n}} for i, n in (("1", "Ann"), ("2", "Bo"))
    ]
    bout = {
        "id": "5",
        "date": "2027-01-01T00:00Z",
        "status": {"type": {"state": "pre"}},
        "competitors": sides,
    }
    event = {"id": "1", "name": "UFC", "date": "2027-01-01T00:00Z", "status": status, "competitions": [bout]}
    assert espn.parse_card({"events": [event]})["state"].tolist() == ["pre"]
