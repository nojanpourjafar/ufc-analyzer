import json

import pytest

from scripts import ufc_label_status as ls


def build(tmp_path, labeled, repeats=()):
    """labeled: (fight, t, position, control, received). Audit: 3 fights x 10 windows."""
    windows = [{"id": f"{f}:{t}", "fight": f, "t0": t, "t1": t + 3} for f in "abc" for t in range(10)]
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"windows": windows, "repeats": [f"a:{t}" for t in range(3)]}))
    rows = []
    for i, (f, t, pos, ctl, at) in enumerate([*labeled, *repeats]):
        blind = (f, t, pos, ctl, at) in repeats
        key = f"{f}:{t}"
        rows.append(
            {
                "id": f"e{i}",
                "key": ("r:" if blind else "") + key,
                "window": key,
                "fight": f,
                "t0": t,
                "t1": t + 3,
                "origin": "audit",
                "blind": blind,
                "position": pos,
                "control": ctl,
                "source": "person",
                "received": at,
            }
        )
    rows.append({"id": "u", "undo": "e0"})
    path = tmp_path / "contact.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path, audit


def test_pace_splits_sessions_and_ignores_undo(tmp_path):
    path, _ = build(
        tmp_path,
        [
            ("a", 0, "clinch", "A", 0),
            ("a", 1, "apart", "none", 10),
            ("a", 2, "apart", "none", 30),
            ("a", 3, "apart", "none", 5000),
            ("a", 4, "apart", "none", 5006),
        ],
    )
    p = ls.pace(path)
    # the first save was undone, so 4 count: gaps 20, 4970, 6
    assert p == {"saves": 4, "sessions": 2, "median_seconds": 13}


def test_status_counts_remaining_and_needed_fights(tmp_path, monkeypatch):
    monkeypatch.setattr(ls, "MIN_SAVES", 1)
    path, audit = build(
        tmp_path,
        [
            ("a", 0, "clinch", "A", 0),
            ("a", 1, "clinch", "B", 8),
            ("a", 2, "apart", "none", 16),
            ("b", 0, "ground", "none", 24),
        ],
    )
    s = ls.status(path, audit)
    # a:0 was undone, so a has 2 labeled; b has 1
    assert s["contacts"] == 2 and s["contact_fights"] == 2 and s["clear"] == 2
    t = {r["fight"]: r for r in s["fights"]}
    assert (t["a"]["labeled"], t["a"]["remaining"], t["a"]["contacts"]) == (2, 8, 1)
    assert t["c"]["labeled"] == 0
    assert s["need_fights"]["contact"] == {"fights": ["c"], "short": 3}  # only c is left of the 3
    assert s["pace"]["median_seconds"] == 8 and s["hours_left"] > 0


@pytest.mark.parametrize("change", [{"id": "old"}, {"fight": "b"}, {"t0": 0}, {"t1": 5}])
def test_status_excludes_stale_audit_answers(tmp_path, change):
    path, audit = build(tmp_path, [("a", 0, "apart", "none", 0), ("a", 1, "ground", "A", 8)])
    frozen = json.loads(audit.read_text())
    frozen["windows"][1].update(change)
    audit.write_text(json.dumps(frozen))

    s = ls.status(path, audit)
    assert (s["contacts"], s["clear"], s["audit_labeled"]) == (0, 0, 0)


def test_small_samples_give_no_hours(tmp_path):
    path, audit = build(tmp_path, [("a", 0, "clinch", "A", 0), ("a", 1, "clinch", "B", 8)])
    s = ls.status(path, audit)
    assert s["hours_left"] is None and "of 20" in ls.render(s)


def test_blind_repeats_counted_and_render_fits(tmp_path):
    path, audit = build(
        tmp_path,
        [("a", 0, "clinch", "A", 0)],
        repeats=[("a", 0, "clinch", "A", 8)],
    )
    s = ls.status(path, audit)
    assert s["repeats_done"] == 1 and s["repeats_total"] == 3
    assert len(ls.render(s).splitlines()) <= 15


def test_empty_label_file(tmp_path):
    _, audit = build(tmp_path, [])
    s = ls.status(tmp_path / "none.jsonl", audit)
    assert s["hours_left"] is None and "cannot estimate" in ls.render(s)
    json.dumps(s)


def test_main_rejects_explicit_missing_labels(tmp_path, capsys):
    _, audit = build(tmp_path, [])
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(SystemExit) as exc:
        ls.main(["--labels", str(missing), "--audit", str(audit)])
    assert str(exc.value) == f"Labels file is missing: {missing}"
    assert capsys.readouterr().out == ""


def test_main_accepts_missing_default_labels(tmp_path, monkeypatch, capsys):
    _, audit = build(tmp_path, [])
    monkeypatch.setattr(ls, "ROOT", tmp_path / "cold")
    ls.main(["--audit", str(audit), "--json"])
    assert json.loads(capsys.readouterr().out)["audit_labeled"] == 0


def test_unversioned_exit_checks_are_reported_but_not_counted(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    labels, audit = build(tmp_path, [])
    (tmp_path / "exits.json").write_text(json.dumps([{"fight": "a", "exit_id": 1, "outcome": "ok"}]))
    ls.main(["--labels", str(labels), "--audit", str(audit), "--json"])
    out, err = capsys.readouterr()
    assert "legacy" in err
    result = json.loads(out)
    assert result["exits"] == 0 and result["legacy_exits"] == 1 and result["exit_minimum"] == 100
