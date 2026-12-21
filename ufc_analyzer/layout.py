"""The site's shared look: one stylesheet and one page frame (navigation bar and footer).

The stylesheet is the same as nba-analyzer's, so the two projects' sites look like one family.
Colours are the validated chart palette (light and dark), chosen by the visitor's system setting
or the toggle.
"""

from __future__ import annotations

from datetime import datetime
from html import escape

REPO = "https://github.com/nojanpourjafar/ufc-analyzer"
SITE = "https://nojanpourjafar.github.io/ufc-analyzer/"
NBA_SITE = "https://nojanpourjafar.github.io/nba-analyzer/"
NAV = [
    ("index.html", "Next card"),
    ("ringside.html", "Ringside"),
    ("record.html", "Record"),
    ("rankings.html", "Rankings"),
    ("matchup.html", "Matchup"),
    ("timemachine.html", "Time machine"),
    ("about.html", "Case study"),
]

STYLE = """
.viz-root {
  color-scheme: light;
  --page: #f6f7f9; --surface-1: #ffffff; --surface-2: #f2f4f7; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --series-1: #257de0; --series-3: #00b894; --track: #cce3fd; --accent-soft: #e8f1fc;
  --good: #006c10; --bad: #c42f30; --link: #1b66bf;
}
/* Dark: the system setting, unless the visitor chose light with the toggle; or the toggle's dark. */
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #161718; --surface-2: #1f2123; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --series-1: #338ced; --series-3: #00a888; --track: #0f4a96; --accent-soft: #14253b;
    --good: #53c556; --bad: #eb6263; --link: #338ced;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0b0b0b; --surface-1: #161718; --surface-2: #1f2123; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
  --series-1: #338ced; --series-3: #00a888; --track: #0f4a96; --accent-soft: #14253b;
  --good: #53c556; --bad: #eb6263; --link: #338ced;
}
.theme-toggle { margin-left: auto; border: 1px solid var(--border); background: var(--surface-1); color: var(--text-secondary);
  border-radius: 8px; padding: 5px 9px; font: inherit; font-size: 13px; cursor: pointer; white-space: nowrap; }
.theme-toggle:hover { color: var(--text-primary); }
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { background: var(--page); color: var(--text-primary); min-height: 100vh;
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 28px 20px 48px; }
a { color: var(--link); }
:focus-visible { outline: 2px solid var(--link); outline-offset: 2px; border-radius: 4px; }
p { margin: 0 0 8px; }
h1 { font-size: 34px; line-height: 1.15; margin: 0 0 10px; font-weight: 700; letter-spacing: -0.01em; }
h2 { font-size: 19px; margin: 0; font-weight: 650; }
h3.sub-h { font-size: 15px; font-weight: 600; margin: 20px 0 8px; }
.sub, .note, th { color: var(--text-secondary); }
.sub { font-size: 16px; max-width: 760px; }
.note { font-size: 13px; }

/* navigation */
.topbar { position: sticky; top: 0; z-index: 10; background: color-mix(in srgb, var(--surface-1) 88%, transparent);
  backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); }
.topbar-inner { max-width: 1040px; margin: 0 auto; padding: 0 20px; display: flex; align-items: center; gap: 20px; height: 54px; }
.brand { font-weight: 700; color: var(--text-primary); text-decoration: none; white-space: nowrap; display: flex; gap: 8px; align-items: center; }
.brand-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--series-1); box-shadow: 0 0 0 3px var(--accent-soft); }
.nav { display: flex; gap: 4px; overflow-x: auto; scrollbar-width: none; }
.nav::-webkit-scrollbar { display: none; }
.nav a { color: var(--text-secondary); text-decoration: none; font-size: 14px; padding: 6px 10px; border-radius: 8px; white-space: nowrap; }
.nav a:focus-visible { outline-offset: -2px; }
.nav a:hover { background: var(--surface-2); color: var(--text-primary); }
.nav a.active { color: var(--text-primary); background: var(--accent-soft); font-weight: 600; }

/* sections and cards */
.hero { padding: 18px 0 8px; }
.kicker { text-transform: uppercase; letter-spacing: 0.08em; font-size: 12px; font-weight: 650; color: var(--link); margin-bottom: 8px; }
.section { margin-top: 34px; }
.section-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }
.section-head a { font-size: 14px; text-decoration: none; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-top: 16px; }
.card > h2 { margin-bottom: 10px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-top: 18px; }
.tile { background: var(--surface-1); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }
.tile .label { color: var(--text-secondary); font-size: 13px; }
.tile .value { font-size: 28px; font-weight: 650; margin: 2px 0; font-variant-numeric: tabular-nums; }
.tile .delta { font-size: 13px; color: var(--text-secondary); }
.tile .headline { font-size: 18px; font-weight: 650; margin: 2px 0; }

/* tonight's game cards */
.games { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 12px; }
.game { background: var(--surface-1); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px;
  display: flex; flex-direction: column; gap: 8px; }
.game-top { display: flex; justify-content: space-between; align-items: center; font-size: 13px; color: var(--text-secondary); }
.matchup { font-size: 17px; font-weight: 650; }
.matchup .at { color: var(--text-secondary); font-weight: 400; margin: 0 4px; }
.pick { display: flex; align-items: baseline; gap: 8px; }
.pick .team-name { font-size: 15px; font-weight: 600; }
.pick .big { font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums; }
.pick .label { font-size: 13px; color: var(--text-secondary); }
.odds { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin: 2px 0 0; padding: 0; }
.odds div { background: var(--surface-2); border-radius: 8px; padding: 6px 8px; }
.odds dt { font-size: 11px; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.04em; }
.odds dd { margin: 0; font-size: 14px; font-weight: 600; font-variant-numeric: tabular-nums; }
.why-text { font-size: 13px; color: var(--text-secondary); margin: 0; }
.game .track { flex: none; height: 8px; }
.result { font-size: 14px; font-weight: 600; }

/* home: focal main event, compact lineup, track-record strip */
.hero { padding: 32px 0 0; }
.status { margin: 12px 0 0; font-size: 14px; color: var(--text-secondary); font-variant-numeric: tabular-nums; }
.focal { background: var(--surface-1); border: 1px solid var(--border); border-radius: 14px; padding: 24px 32px;
  display: grid; gap: 12px; }
.focal-h { font-size: 13px; font-weight: 600; margin: 0; color: var(--link); }
.focal-h span { color: var(--text-secondary); font-weight: 400; margin-left: 8px; }
.focal .matchup { font-size: 24px; letter-spacing: -0.01em; }
.focal-pick { display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap; color: var(--text-secondary); }
.focal-pick .big { font-size: 56px; line-height: 1; font-weight: 700; letter-spacing: -0.03em; color: var(--text-primary); font-variant-numeric: tabular-nums; }
.focal-pick b { color: var(--text-primary); }
.cmp { display: grid; grid-template-columns: 72px 1fr 48px; align-items: center; gap: 12px; font-size: 14px; max-width: 560px; }
.cmp-l { color: var(--text-secondary); }
.cmp-v { text-align: right; font-variant-numeric: tabular-nums; }
.cmp .track { height: 8px; background: var(--grid); }
.cmp-cap { margin: 8px 0 6px; }
.lineup-cap { margin: -4px 0 8px; }
.fill.mkt { background: var(--text-primary); }
.fill.elo { background: var(--axis); }
.cmp-none { margin: 0; }
.lineup-h { font-size: 15px; font-weight: 600; margin: 32px 0 8px; }
.lineup-head, .row { display: grid; grid-template-columns: 1fr 64px 64px; gap: 8px; align-items: baseline; }
.lineup-head { font-size: 12px; color: var(--text-secondary); padding: 0 0 4px; border-bottom: 1px solid var(--grid); }
.lineup-head span + span, .row-p { text-align: right; font-variant-numeric: tabular-nums; }
.lineup { list-style: none; margin: 0; padding: 0; }
.row { padding: 12px 0; border-bottom: 1px solid var(--grid); font-size: 15px; }
.row-wc { display: block; font-size: 12px; color: var(--text-secondary); }
.row-p { font-weight: 600; }
.row-m details { margin-top: 4px; }
.no-mkt.lineup-head, .lineup.no-mkt .row { grid-template-columns: 1fr 64px; }
.row-m .edge { margin-top: 4px; }
.strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 24px; margin: 0; }
.strip div { border-top: 1px solid var(--grid); padding-top: 12px; }
.strip dt { font-size: 13px; color: var(--text-secondary); }
.strip dd:nth-of-type(1) { margin: 4px 0; font-size: 28px; font-weight: 650; font-variant-numeric: tabular-nums; }
.strip dd + dd { margin: 0; font-size: 13px; color: var(--text-secondary); }

/* tables */
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--grid); font-size: 14px; }
th { font-weight: 500; font-size: 13px; }
td.num, th.num { text-align: right; }
.scroll { overflow-x: auto; }
a.team { color: inherit; text-decoration: none; border-bottom: 1px dotted var(--axis); }
.meter { display: flex; align-items: center; gap: 8px; min-width: 150px; }
.track { flex: 1; height: 8px; border-radius: 4px; background: var(--track); overflow: hidden; }
.fill { height: 100%; border-radius: 4px; background: var(--series-1); }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
.ok { color: var(--good); font-weight: 600; }
.miss { color: var(--bad); font-weight: 600; }
.pill { font-size: 11px; border: 1px solid var(--border); border-radius: 999px; padding: 2px 8px; color: var(--text-secondary); white-space: nowrap; background: var(--surface-1); }
.pill.accent { border-color: transparent; background: var(--accent-soft); color: var(--link); font-weight: 600; }

/* charts */
.legend { display: flex; gap: 16px; font-size: 13px; color: var(--text-secondary); margin-bottom: 8px; }
.key { display: inline-block; width: 16px; height: 2px; vertical-align: middle; margin-right: 6px; }
.chart { position: relative; }
.chart svg { width: 100%; height: auto; display: block; overflow: visible; }
.chart text { fill: var(--text-secondary); font-size: 12px; }
.tip { position: absolute; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 8px; padding: 6px 10px; font-size: 13px; box-shadow: 0 2px 8px rgba(0,0,0,0.12); white-space: nowrap; display: none; }
.tip b { font-weight: 600; }
details { margin-top: 12px; }
summary { cursor: pointer; color: var(--text-secondary); font-size: 13px; }

/* teams grid */
.team-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }
.team-card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px;
  text-decoration: none; color: inherit; display: block; }
.team-card:hover { border-color: var(--series-1); }
.team-card .abbr { font-size: 20px; font-weight: 700; }
.team-card .rank { float: right; font-size: 13px; color: var(--text-secondary); }
.team-card .line { font-size: 13px; color: var(--text-secondary); }

/* matchup tool */
.mu-controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin: 8px 0 12px; }
.mu-controls select { min-width: 0; max-width: 100%; flex: 1 1 220px; font: inherit; padding: 6px 8px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--surface-1); color: var(--text-primary); }
.mu-track { height: 12px; border-radius: 6px; }
.mu-headline { font-size: 24px; font-weight: 700; margin: 10px 0 2px; font-variant-numeric: tabular-nums; }
.mu-rosters { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin-top: 14px; }
.mu-head { font-weight: 600; margin-bottom: 4px; }
.mu-player { display: flex; gap: 8px; align-items: baseline; font-size: 14px; padding: 2px 0; cursor: pointer; }

/* case study */
.prose { max-width: 720px; font-size: 16px; line-height: 1.7; }
.prose h2 { font-size: 22px; margin: 32px 0 10px; }
.prose p { margin: 0 0 14px; }
.prose ul { padding-left: 20px; }
.prose li { margin-bottom: 6px; }
.prose .callout { background: var(--accent-soft); border-radius: 12px; padding: 14px 18px; margin: 18px 0; }

.vs { color: var(--text-secondary); font-weight: 400; margin: 0 6px; }
.edge { font-size: 13px; color: var(--text-secondary); margin: 0; }
.edge b { color: var(--text-primary); font-weight: 600; }
.division { margin-top: 28px; }
.mu-controls input { font: inherit; padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--surface-1); color: var(--text-primary); min-width: 240px; }
.figure img { width: 100%; height: auto; border-radius: 12px; border: 1px solid var(--border); }
.figure .fig-dark { display: none; }
:root[data-theme="dark"] .figure .fig-light { display: none; }
:root[data-theme="dark"] .figure .fig-dark { display: block; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) .figure .fig-light { display: none; }
  :root:not([data-theme="light"]) .figure .fig-dark { display: block; }
}
.figure:focus-visible { outline: 2px solid var(--link); outline-offset: 2px; }

/* long tables become one card per row on a phone; roles keep the table semantics */
table.rank { table-layout: fixed; }
table.rank th:nth-child(1) { width: 36px; }
table.rank th:nth-child(3) { width: 208px; }
.meter { min-width: 0; }
.meter .track { flex: 1 1 auto; min-width: 0; }
.meter span { flex: none; width: 3.2ch; text-align: right; }
@media (max-width: 600px) {
  table.rank { table-layout: auto; }
  table.rank th:nth-child(3) { width: auto; }
  table.rank td:nth-child(2) { min-width: 96px; }
  table.rank td:last-child { white-space: nowrap; }
  table.years td:first-child { white-space: nowrap; }
  table.years td:nth-child(2) { font-size: 12px; color: var(--text-secondary); }
  .meter .track { display: none; }
  .meter span { width: auto; }
  table.stack, table.stack tbody { display: block; }
  table.stack tr:first-child { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
  table.stack tr { display: grid; grid-template-columns: repeat(3, 1fr); column-gap: 8px; row-gap: 2px;
    padding: 10px 0; border-bottom: 1px solid var(--grid); }
  table.stack td { display: block; border: 0; padding: 0; font-size: 13px; min-width: 0; }
  table.stack td.f { grid-column: 1 / 3; grid-row: 1; font-size: 15px; font-weight: 600; line-height: 1.3; }
  table.stack td.r { grid-column: 3; grid-row: 1; justify-self: end; align-self: start; }
  table.stack td.p { grid-column: 1 / 4; grid-row: 2; font-weight: 600; }
  table.stack td.p::before { content: "Pick "; font-weight: 400; color: var(--text-secondary); }
  table.stack td.m, table.stack td.e, table.stack td.k { grid-row: 3; text-align: left; margin-top: 4px; }
  table.stack td.m::before, table.stack td.e::before, table.stack td.k::before { content: attr(data-label); display: block;
    font-size: 11px; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.04em; }
  table.stack td.d, table.stack td.w { grid-column: 1 / 4; grid-row: 4; color: var(--text-secondary); font-size: 12px; margin-top: 4px; }
  table.stack td.w::before { content: "Winner "; }
  table.stack .ok, table.stack .miss { font-size: 16px; line-height: 1; }
  table.stack .note { border: 1px solid var(--border); border-radius: 999px; padding: 1px 8px; font-size: 11px; white-space: nowrap; }
}

footer { border-top: 1px solid var(--border); margin-top: 48px; }
.footer-inner { max-width: 1040px; margin: 0 auto; padding: 20px; font-size: 13px; color: var(--text-secondary); }
.footer-inner a { color: var(--text-secondary); }

@media (max-width: 640px) {
  main { padding: 18px 14px 40px; }
  .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .tile { padding: 12px 14px; }
  .tile .value { font-size: 22px; }
  .tile .headline { font-size: 16px; }
  .hero { padding-top: 16px; }
  .focal { padding: 16px; }
  .focal .matchup { font-size: 19px; }
  .focal-pick .big { font-size: 44px; }
  .cmp { grid-template-columns: 64px 1fr 40px; gap: 8px; }
  .lineup-head, .row { grid-template-columns: 1fr 52px 52px; }
  .no-mkt.lineup-head, .lineup.no-mkt .row { grid-template-columns: 1fr 52px; }
  .strip { gap: 16px; }
  h1 { font-size: 27px; }
  .topbar { position: static; }
  .topbar-inner { gap: 10px; padding: 6px 12px; height: auto; flex-wrap: wrap; }
  .brand-text { display: none; }
  .nav { order: 3; width: 100%; flex-wrap: wrap; overflow: visible; }
  .theme-toggle { order: 4; }  /* after the nav, as in the DOM, so Tab order matches what is seen */
  .mu-controls input { min-width: 0; width: 100%; }
  .card { padding: 14px; }
  th, td { padding: 8px 4px; font-size: 13px; }
  .chart { overflow-x: auto; }
  .chart svg { min-width: 560px; }
  .figure { overflow-x: auto; }
  .figure img { min-width: 520px; }
}
"""


THEME_JS = """<script>
(() => {
  const fit = () => document.querySelectorAll(".figure").forEach((f) => {
    if (f.scrollWidth > f.clientWidth) f.tabIndex = 0; else f.removeAttribute("tabindex");
  });
  fit();
  addEventListener("resize", fit);
  addEventListener("load", fit);
  const button = document.getElementById("theme-toggle");
  if (!button) return;
  const root = document.documentElement;
  const dark = () => root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  const label = () => { button.textContent = dark() ? "Light mode" : "Dark mode"; };
  button.addEventListener("click", () => {
    root.dataset.theme = dark() ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
    label();
  });
  label();
})();
</script>"""


def page(
    title: str,
    body: str,
    active: str,
    now: datetime | None = None,
    description: str = "Every UFC fight predicted before it happens from public fight data, with the reasoning, "
    "the betting market's price and a public record.",
    scripts: str = "",
) -> str:
    """A complete page: head (with link-preview tags), the navigation bar, `body` and the footer."""

    def link(href: str, label: str) -> str:
        current = ' class="active" aria-current="page"' if href == active else ""
        return f'<a href="{href}"{current}>{label}</a>'

    links = "".join(link(href, label) for href, label in NAV)
    updated = f"Updated {now:%Y-%m-%d %H:%M} UTC &middot; " if now else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<meta name="description" content="{escape(description)}">
<meta property="og:type" content="website">
<meta property="og:title" content="{escape(title)}">
<meta property="og:description" content="{escape(description)}">
<meta property="og:url" content="{SITE}">
<meta property="og:image" content="{SITE}figures/scoreboard-light.png">
<meta name="twitter:card" content="summary_large_image">
<script>try {{ const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; }} catch (e) {{}}</script>
<style>{STYLE}</style>
</head>
<body>
<div class="viz-root">
<header class="topbar"><div class="topbar-inner">
<a class="brand" href="index.html" aria-label="UFC fight predictions, home"><span class="brand-dot"></span><span class="brand-text">UFC fight predictions</span></a>
<nav class="nav" aria-label="Site">{links}</nav>
<button class="theme-toggle" type="button" id="theme-toggle">Theme</button>
</div></header>
<main>
{body}
</main>
<footer><div class="footer-inner">
{updated}Paper trading only, not betting advice. Every pick is committed to
<a href="{REPO}">the repository</a> before its fight. Data: ufcstats.com via Greco1899/scrape_ufc_stats;
historical odds from OpenML (CC BY 4.0); the next card and DraftKings lines via ESPN.
JSON: <a href="api/next.json">next card</a>. Also by the same author: <a href="{NBA_SITE}">NBA win probabilities</a>.
</div></footer>
</div>
{THEME_JS}
{scripts}
</body>
</html>
"""
