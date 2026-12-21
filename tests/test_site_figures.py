from ufc_analyzer.layout import STYLE as CSS
from ufc_analyzer.layout import THEME_JS
from ufc_analyzer.site import picture


def test_figure_renders_both_themes_with_one_announced():
    html = picture("calibration", 'Curves "a" & b')
    assert "<picture" not in html and "<source" not in html
    assert html.count("<img") == 2
    assert 'class="fig-light" src="figures/calibration-light.png" alt=""' in html
    assert 'class="fig-dark" src="figures/calibration-dark.png" alt=""' in html
    assert html.count('aria-label="Curves &quot;a&quot; &amp; b"') == 1
    assert html.count('loading="lazy"') == 2


def test_figure_scroller_is_a_labelled_region():
    html = picture("bankroll", "Cumulative profit")
    assert 'role="region" aria-label="Cumulative profit"' in html


def test_theme_attribute_and_os_both_pick_the_image():
    assert ':root[data-theme="dark"] .figure .fig-dark { display: block; }' in CSS
    assert ':root:not([data-theme="light"]) .figure .fig-dark' in CSS


def test_scroller_is_focusable_without_javascript():
    assert 'tabindex="0"' in picture("bankroll", "Cumulative profit")


def test_scroller_is_focusable_only_when_it_overflows_with_javascript():
    assert "f.scrollWidth > f.clientWidth) f.tabIndex = 0" in THEME_JS
    assert 'removeAttribute("tabindex")' in THEME_JS


def test_stacked_tables_keep_table_roles_and_badges_have_text(monkeypatch):
    import pandas as pd

    from ufc_analyzer import site

    monkeypatch.setattr(site, "year_chart", lambda bt: "")
    log = pd.DataFrame(
        {
            "status": ["won", "lost"],
            "start": pd.to_datetime(["2026-01-03", "2026-01-02"], utc=True),
            "fighter_1": ["A", "C"],
            "fighter_2": ["B", "D"],
            "p_1": [0.6, 0.7],
            "p_elo_1": [0.55, 0.6],
            "p_market_1": [0.5, 0.65],
            "result_1": [1.0, 0.0],
        }
    )
    html = site.record_page(log, None)
    assert '<table class="stack" role=table><tbody role=rowgroup><tr role=row><th role=columnheader>' in html
    assert html.count("<tr role=row>") == 3 and html.count("<td role=cell") == 14
    assert 'aria-label="Won"' not in html and '<span class="sr">Won</span>' in html
    assert '<span class="sr">Lost</span>' in html


def test_time_machine_table_roles_and_badges():
    from ufc_analyzer.site import TIMEMACHINE_JS as js

    assert 'role="table"' in js and 'role="rowgroup"' in js and js.count('role="columnheader"') == 7
    assert js.count('role="cell"') == 7 and 'role="row"' in js
    assert "aria-label" not in js and '<span class="sr">Right</span>' in js
