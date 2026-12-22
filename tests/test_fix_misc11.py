from ufc_analyzer import inplay_history


def test_inplay_history_explains_dropped_results(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(inplay_history, "ROOT", tmp_path)
    results, events, _ = (tmp_path / filename for filename in inplay_history.FILES)
    events.write_text('EVENT,DATE\nKnown Card,"February 01, 2026"\n')
    results.write_text(
        "EVENT,BOUT,OUTCOME,WEIGHTCLASS,METHOD,ROUND,TIME,TIME FORMAT\n"
        "Unknown Card,Alpha vs. Bravo,W/L,Lightweight,KO/TKO,2,1:10,3 Rnd (5-5-5)\n"
    )

    assert list(inplay_history.history()) == []
    assert capsys.readouterr().err == (
        "In-play history: skipped 1 fight result without an event date in ufc_event_details.csv\n"
    )
