import json

import pytest
from test_feed_robustness import run
from test_fix_live10 import linked_pair
from test_live_invariants import DAY, START, outcome

from ufc_analyzer import live, site

NOW = START + DAY / 2


@pytest.fixture
def linked_log(tmp_path):
    path = tmp_path / "predictions" / "picks.csv"
    linked_pair(path)
    return path, outcome("2099-03-14", "Joao Alpha", "Ben Beta", 1)


def test_next_card_keeps_the_graded_pick(linked_log):
    path, feed = linked_log
    graded = live.grade_log(path, live.read_log(path), feed, NOW)
    fights = json.loads(site.next_json(graded, NOW))["fights"]
    assert [(f["fighter_1"], f["status"]) for f in fights] == [("Joao Alpha", "won")]


def test_cli_counts_linked_pick_once(tmp_path, linked_log, monkeypatch, capsys):
    _, feed = linked_log
    run(tmp_path, monkeypatch, ({"fights": feed}, None), OSError(), now=NOW)
    assert "Log: 1 picks {'won': 1}" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("now", [START - DAY / 2, NOW])
def test_unsettled_card_keeps_first_linked_pick(linked_log, now):
    path, feed = linked_log
    graded = live.grade_log(path, live.read_log(path), feed.iloc[:0], now)
    assert graded.status.tolist() == ["pending", "duplicate"]
    fights = json.loads(site.next_json(graded, now))["fights"]
    assert [f["fighter_1"] for f in fights] == ["Joao Alpha"]
