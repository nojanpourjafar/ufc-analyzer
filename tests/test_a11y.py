from pathlib import Path

from ufc_analyzer import layout, ringside_page, site

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"


def test_matchup_table_corner_header_has_text_for_screen_readers():
    # axe empty-table-header: the first column header of the matchup comparison was blank
    assert '<th><span class="sr">Stat</span></th>' in site.MATCHUP_JS
    assert "<th></th>" not in site.MATCHUP_JS
    assert ".sr {" in layout.STYLE


def test_no_blank_table_headers_in_any_page_source():
    sources = [Path(m.__file__).read_text() for m in (site, layout, ringside_page)]
    sources += [p.read_text() for p in DASHBOARD.glob("*.html")]
    assert not [s for s in sources if "<th></th>" in s]
