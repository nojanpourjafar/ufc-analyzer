import json

import pytest

from scripts.ufc_windows import Tracked
from tests.test_position_model import fixture, run


@pytest.mark.parametrize("missing", [False, True], ids=["replaced", "missing"])
def test_unanswered_frozen_fight_withholds_training(monkeypatch, tmp_path, missing):
    labels, tracks = fixture(fights=7, per_fight=150)
    tracked = Tracked(tracks)
    tracked.shas = {f: "s" + f for f in tracks}
    for row in labels:
        row["sha256"] = tracked.shas[row["fight"]]
    windows = [
        {"id": r["key"], **{k: r[k] for k in ("fight", "sha256", "t0", "t1")}}
        for r in labels
        if r["origin"] == "audit"
    ]
    (tmp_path / "audit.json").write_text(json.dumps({"windows": windows, "repeats": []}))
    labels = [r for r in labels if r["fight"] != "f6" or r["origin"] == "proposal"]
    assert sum(r["fight"] == "f6" for r in labels) == 78
    if missing:
        del tracked["f6"], tracked.shas["f6"]
        labels = [r for r in labels if r["fight"] != "f6"]
        reason = "fights_missing_from_index"
    else:
        tracked.shas["f6"] = "REPLACED"
        reason = "fights_with_replaced_audit_footage"

    athletes = {f: [f, f + "b"] for f in tracked}
    assert run(monkeypatch, tmp_path, labels, tracked, athletes) == 1
    out = tmp_path / "out"
    assert not list(out.glob("lr-*"))
    pilot = json.loads((out / "pilot.json").read_text())
    assert pilot[reason] == ["f6"]
    assert pilot["labels"] == 900 and "protocols" not in pilot
