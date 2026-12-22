"""The audit uses the same trailing interval as position training."""

import json

import pytest

from scripts import ufc_fightvision as cli

ITEM = {
    "fight_id": "401760308",
    "live": [[20, 320]],
    "boxes_at": 26,
    "boxes": [[80, 40, 64, 240], [480, 40, 64, 240]],
}


def window(t):
    return {"id": f"401760308:{t}", "fight": "401760308", "t0": t, "t1": t + 3}


def test_preflight_reads_only_index_and_audit(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cli.INDEX.parent.mkdir(parents=True)
    cli.INDEX.write_text(json.dumps([ITEM]))
    audit = tmp_path / "data/labels/audit.json"
    audit.parent.mkdir()
    audit.write_text(json.dumps({"windows": [window(20), window(317)]}))
    cli.main(["preflight"])
    assert "0 uncovered" in capsys.readouterr().out
    audit.write_text(json.dumps({"windows": [window(19), window(20), window(318)]}))
    for command in (["preflight"], ["cache", "401760308"]):
        with pytest.raises(SystemExit):
            cli.main(command)
        error = capsys.readouterr().err
        assert "401760308:19" in error and "401760308:318" in error and "401760308:20" not in error
    audit.write_text('{"windows":[]}')
    with pytest.raises(SystemExit):
        cli.main(["preflight"])
