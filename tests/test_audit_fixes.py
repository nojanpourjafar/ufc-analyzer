"""Write-path and trust-boundary checks: atomic fetches, torn logs, cached empties, name escaping."""

import json
import sqlite3
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import data, inplay_data, inplay_markets, inplay_training, live, site


def _stub_sources(monkeypatch, n_fights):
    monkeypatch.setattr(data, "download_csv", lambda url: pd.DataFrame({"OUTCOME": ["W/L"]}))
    monkeypatch.setattr(data, "download", lambda url: b"")
    monkeypatch.setattr(data, "to_fights", lambda r, e: (pd.DataFrame({"x": range(n_fights)}), 0))
    monkeypatch.setattr(data, "to_fight_stats", lambda s: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(data, "to_fighters", lambda t: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(data, "parse_odds_arff", lambda t: pd.DataFrame({"x": [1]}))


def test_fetch_all_writes_atomically_and_refuses_a_shrunk_table(tmp_path, monkeypatch):
    _stub_sources(monkeypatch, 200)
    data.fetch_all(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "fight_stats.csv", "fighters.csv", "fights.csv", "odds.csv",
    ]  # fmt: skip
    _stub_sources(monkeypatch, 10)
    with pytest.raises(ValueError, match="shrank"):
        data.fetch_all(tmp_path)
    assert len(pd.read_csv(tmp_path / "fights.csv")) == 200


def test_fetch_all_crash_mid_write_leaves_old_tables(tmp_path, monkeypatch):
    _stub_sources(monkeypatch, 5)
    data.fetch_all(tmp_path)
    before = (tmp_path / "odds.csv").read_text()
    _stub_sources(monkeypatch, 5)
    monkeypatch.setattr(data, "parse_odds_arff", lambda t: pd.DataFrame({"x": [9]}))
    real = pd.DataFrame.to_csv
    calls = []

    def flaky(self, path, *a, **k):
        calls.append(path)
        if len(calls) == 4:
            raise OSError("disk full")
        return real(self, path, *a, **k)

    monkeypatch.setattr(pd.DataFrame, "to_csv", flaky)
    with pytest.raises(OSError, match="disk full"):
        data.fetch_all(tmp_path)
    assert (tmp_path / "odds.csv").read_text() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_pick_log_survives_a_torn_row_and_a_missing_newline(tmp_path):
    path = tmp_path / "picks.csv"
    row = {c: "" for c in live.LOG_COLUMNS} | {
        "fight_id": "1",
        "event": "Fight Night",
        "fighter_1": "A",
        "fighter_2": "B",
        "start": "2026-01-01T00:00:00Z",
        "bout_order": 0,
        "p_1": 0.6,
        "p_elo_1": 0.55,
        "known_1": False,
        "known_2": True,
        "predicted_at": "2025-12-31T00:00:00Z",
    }
    pd.DataFrame([row], columns=live.LOG_COLUMNS).to_csv(path, index=False)
    path.write_text(path.read_text().rstrip("\n"))  # crash before the newline
    new = pd.DataFrame([row | {"fight_id": "2"}], columns=live.LOG_COLUMNS)
    log, added = live.append_picks(path, new)
    assert added == 1 and list(log["fight_id"]) == ["1", "2"]
    path.write_text(path.read_text() + ",".join(["x"] * 99) + "\n")  # hand-edited row with too many fields
    assert len(live.read_log(path)) >= 2  # does not raise


def test_empty_plays_are_refetched_but_full_ones_stay_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(inplay_data, "ROOT", tmp_path)
    monkeypatch.setattr(inplay_data.time, "sleep", lambda s: None)
    bodies = iter([b'{"items": []}', b'{"items": [1]}', b"unused"])
    hits = []

    class Resp:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

    monkeypatch.setattr(inplay_data, "urlopen", lambda r, timeout: (hits.append(1), Resp(next(bodies)))[1])
    c = sqlite3.connect(":memory:")
    c.executescript("create table responses(url text primary key, received real, payload blob);"
                    "create table snapshots(received real,url text,payload blob);")  # fmt: skip
    url = "https://x/plays"
    assert inplay_data.get(c, url) == b'{"items": []}'
    assert inplay_data.get(c, url) == b'{"items": [1]}'  # empty page was not trusted
    assert inplay_data.get(c, url) == b'{"items": [1]}' and len(hits) == 2
    c.close()


def test_winners_wording_gate_rejects_a_different_contract_text():
    ev = "KXUFCFIGHT-26JAN10AB"
    mk = lambda who, rule: {
        "event_ticker": ev, "ticker": f"{ev}-{who[:2].upper()}", "yes_sub_title": who, "rules_primary": rule,
    }  # fmt: skip
    ok = "If {w} wins the Alpha Aaa vs Bravo Bbb professional MMA fight originally scheduled for Jan 10, 2026, then the market resolves to Yes."
    good = [mk("Alpha Aaa", ok.format(w="Alpha Aaa")), mk("Bravo Bbb", ok.format(w="Bravo Bbb"))]
    assert len(inplay_markets.winner_pair(good, "Alpha Aaa", "Bravo Bbb", "2026-01-10")) == 2
    bad = [good[0], mk("Bravo Bbb", "If Bravo Bbb wins by KO, then the market resolves to Yes.")]
    assert inplay_markets.winner_pair(bad, "Alpha Aaa", "Bravo Bbb", "2026-01-10") == {}


def test_timing_mass_sums_to_the_non_decision_probability():
    row = SimpleNamespace(n=1, total=3, finish=2, m=0, c=0.0, x=np.array([1.0, 2.0]))
    w = np.zeros(len(inplay_training.hazard_features(row, 2)))
    out = inplay_training.timing(w, row, {"a_decision": 0.3, "b_decision": 0.2})
    assert sum(out.values()) == pytest.approx(0.5)


def test_save_helper_leaves_no_tmp_on_success(tmp_path):
    inplay_training.save(tmp_path / "a.json", {"k": 1})
    assert json.loads((tmp_path / "a.json").read_text()) == {"k": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_site_scripts_escape_names_before_innerhtml():
    for js in (site.MATCHUP_JS, site.TIMEMACHINE_JS):
        assert "const esc" in js
    assert "${a} vs ${b}" not in site.TIMEMACHINE_JS and "${e[0]}" not in site.TIMEMACHINE_JS
    assert "${fav}" not in site.MATCHUP_JS
    out = subprocess.run(
        ["node", "-e", "const esc = " + site.MATCHUP_JS.split("const esc = ")[1].split(";\n")[0] + ";"
         "console.log(esc(`<img src=x onerror=1>&\"'`))"],
        check=False, capture_output=True, text=True,
    )  # fmt: skip
    assert "<" not in out.stdout and "&#60;img" in out.stdout
