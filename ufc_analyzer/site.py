"""The website in docs/: the next card, the live record, rankings, a matchup tool, a time machine
over the backtest and a case study. Every page is static HTML rebuilt by scripts/ufc_live.py."""

from __future__ import annotations

import json
from html import escape
from itertools import groupby
from operator import attrgetter
from pathlib import Path

import pandas as pd

from ufc_analyzer.backtest import Backtest
from ufc_analyzer.evaluate import accuracy, log_loss
from ufc_analyzer.features import DIFF_FEATURES, FEATURES, GLICKO_FAST, keyed_fights
from ufc_analyzer.layout import page
from ufc_analyzer.live import LiveModel, _same_pair

ET = "America/New_York"
DIVISIONS = ["Heavyweight", "Light Heavyweight", "Middleweight", "Welterweight", "Lightweight", "Featherweight",
             "Bantamweight", "Flyweight", "Women's Featherweight", "Women's Bantamweight", "Women's Flyweight",
             "Women's Strawweight"]  # fmt: skip


def pct(p: float) -> str:
    return "–" if pd.isna(p) else f"{p:.0%}"


def when_et(ts: pd.Timestamp) -> str:
    t = ts.tz_convert(ET)
    return f"{t:%a %b} {t.day}, {t:%I:%M %p}".replace(" 0", " ") + " ET"


def meter(p: float) -> str:
    return f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%"></div></div>'


def picture(name: str, alt: str) -> str:
    a = escape(alt)
    return (
        f'<div class="figure" role="region" aria-label="{a}" tabindex="0">'
        f'<img class="fig-light" src="figures/{name}-light.png" alt="" loading="lazy">'
        f'<img class="fig-dark" src="figures/{name}-dark.png" alt="" loading="lazy"></div>'
    )


def anchor(div: str) -> str:
    return div.lower().replace("'", "").replace(" ", "-")


def division(weight_class: str) -> str | None:
    wc = str(weight_class).lower()
    for d in sorted(DIVISIONS, key=len, reverse=True):  # "light heavyweight" before "heavyweight"
        if d.lower() in wc:
            return d
    return None


# ---------------------------------------------------------------- next card


NO_LINE = "No line at prediction time"


def _forecast(r) -> str:
    version = getattr(r, "model_version", None)
    label = (
        f"Model {escape(str(version))}" if pd.notna(version) and str(version).strip() else "legacy forecast"
    )
    timestamp = pd.to_datetime(getattr(r, "logged_at", None), utc=True, errors="coerce")
    if pd.isna(timestamp):
        timestamp = pd.to_datetime(getattr(r, "predicted_at", None), utc=True, errors="coerce")
    return f"Picked {timestamp:%Y-%m-%d %H:%M:%S} UTC &middot; {label}" if pd.notna(timestamp) else label


def _debuts(r) -> str:
    return "".join(
        f'<div class="note">{escape(name)} &middot; possible UFC debut</div>'
        for name, known in (
            (r.fighter_1, getattr(r, "known_1", None)),
            (r.fighter_2, getattr(r, "known_2", None)),
        )
        if pd.notna(known) and not known
    )


def _edges(r) -> str:
    return "".join(
        f'<p class="edge"><b>{escape(n)}</b>: {escape(e)}</p>'
        for n, e in ((r.fighter_1, getattr(r, "edge_1", None)), (r.fighter_2, getattr(r, "edge_2", None)))
        if isinstance(e, str) and e
    )


def fight_card(r) -> str:
    fav_1 = r.p_1 >= 0.5
    pick, p = (r.fighter_1, r.p_1) if fav_1 else (r.fighter_2, 1 - r.p_1)
    p_elo = r.p_elo_1 if fav_1 else 1 - r.p_elo_1
    p_mkt = r.p_market_1 if fav_1 else 1 - r.p_market_1
    slot = {0: "Main event", 1: "Co-main"}.get(r.rank_from_top, "")
    result = ""
    if r.status in ("won", "lost", "draw"):
        winner = r.fighter_1 if r.result_1 == 1 else r.fighter_2
        cls, mark = (
            ("ok", "✓ Right")
            if r.status == "won"
            else ("miss", "✗ Wrong")
            if r.status == "lost"
            else ("", "Draw")
        )
        result = (
            f'<div class="result {cls}">{mark}{"" if r.status == "draw" else f": {escape(winner)} won"}</div>'
        )
    top = f"<span>{escape(str(r.weight_class))}</span>{f'<span class=pill>{slot}</span>' if slot else ''}"
    return f"""<article class="game">
<div class="game-top">{top}</div>
<div class="matchup">{escape(r.fighter_1)}<span class="vs">vs</span>{escape(r.fighter_2)}</div>
<div class="pick"><span class="team-name">{escape(pick)}</span><span class="big">{pct(p)}</span><span class="label">to win</span></div>
{meter(p)}
<dl class="odds"><div><dt>Model</dt><dd>{pct(p)}</dd></div><div><dt>Elo only</dt><dd>{pct(p_elo)}</dd></div>
<div><dt>Market</dt><dd>{pct(p_mkt) if pd.notna(p_mkt) else NO_LINE}</dd></div></dl>
{_edges(r)}{_debuts(r)}{result}
<p class="note">{_forecast(r)}</p>
</article>"""


def current_card(log: pd.DataFrame, now: pd.Timestamp, roster: pd.DataFrame | None = None) -> pd.DataFrame:
    """The picks of the latest event that started within the last day or hasn't started yet."""
    if "status" in log:
        log = log[log["status"] != "duplicate"]
    if "current_id" in log:
        log = log.assign(fight_id=log["current_id"])
    if roster is not None:
        active = {r.fight_id: r for r in roster.itertuples()}
        titles = [
            active[p.fight_id].event if p.fight_id in active and _same_pair(p, active[p.fight_id]) else None
            for p in log.itertuples()
        ]
        log = log.assign(event=titles).dropna(subset=["event"])
    recent = log[log["start"] >= now - pd.Timedelta(days=1)]
    if recent.empty:
        return recent
    first = recent.sort_values("start").iloc[0]
    # ESPN may rename an event between runs: bouts within 12 h of the opener are the same card
    same = (log["event"] == first.event) | ((log["start"] - first.start).abs() <= pd.Timedelta(hours=12))
    card = log[same].drop_duplicates("fight_id", keep="last")  # the latest pairing per bout
    order = card["bout_order"].rank(ascending=False, method="first").astype(int) - 1
    card = card.assign(rank_from_top=order, weight_class=card["weight_class"].astype(object).fillna(""))
    return card.sort_values("rank_from_top")


def _sides(r) -> tuple[str, str, float, float, float]:
    """Pick, opponent, and the pick's model, Elo and market probabilities."""
    fav_1 = r.p_1 >= 0.5
    flip = (lambda x: x) if fav_1 else (lambda x: 1 - x)
    pick, other = (r.fighter_1, r.fighter_2) if fav_1 else (r.fighter_2, r.fighter_1)
    return pick, other, flip(r.p_1), flip(r.p_elo_1), flip(r.p_market_1)


def _result_mark(r) -> str:
    if r.status not in ("won", "lost", "draw"):
        return ""
    cls, mark = {"won": ("ok", "✓ Right"), "lost": ("miss", "✗ Wrong")}.get(r.status, ("", "Draw"))
    winner = "" if r.status == "draw" else f": {escape(r.fighter_1 if r.result_1 == 1 else r.fighter_2)} won"
    return f'<span class="result {cls}">{mark}{winner}</span>'


def _bar(label: str, p: float, cls: str = "") -> str:
    fill = f'<div class="fill {cls}" style="width:{p * 100:.1f}%"></div>' if pd.notna(p) else ""
    return f'<div class="cmp"><span class="cmp-l">{label}</span><div class="track">{fill}</div><b class="cmp-v">{pct(p)}</b></div>'


def main_event(r) -> str:
    """The focal card: the pick, with the model's probability set against the market's."""
    pick, other, p, p_elo, p_mkt = _sides(r)
    mkt = _bar("Market", p_mkt, "mkt") if pd.notna(p_mkt) else f'<p class="note cmp-none">{NO_LINE}</p>'
    return f"""<article class="focal"><h2 class="focal-h">Main event <span>{escape(str(r.weight_class))}</span></h2>
<div class="matchup">{escape(r.fighter_1)}<span class="vs">vs</span>{escape(r.fighter_2)}</div>
<div class="focal-pick"><span class="big">{pct(p)}</span><span>Model picks <b>{escape(pick)}</b> to beat {escape(other)}</span></div>
<p class="note cmp-cap">Chance {escape(pick)} wins</p>
{_bar("Model", p)}{mkt}{_bar("Elo only", p_elo, "elo")}
{_debuts(r)}{_edges(r)}{_result_mark(r)}
<p class="note">{_forecast(r)}</p></article>"""


def lineup_row(r, market: bool) -> str:
    pick, _, p, _, p_mkt = _sides(r)
    names = [f"<b>{escape(n)}</b>" if n == pick else escape(n) for n in (r.fighter_1, r.fighter_2)]
    edges = _edges(r)
    missing = f" &middot; {NO_LINE}" if pd.isna(p_mkt) else ""
    why = f"<details><summary>Why</summary>{edges}</details>" if edges else ""
    slot = "Co-main &middot; " if r.rank_from_top == 1 else ""
    mkt = f'<span class="row-p">{pct(p_mkt)}</span>' if market else ""
    return (
        f'<li class="row"><div class="row-m"><span class="row-wc">{slot}{escape(str(r.weight_class))}</span>'
        f'{names[0]}<span class="vs">vs</span>{names[1]} {_result_mark(r)}{_debuts(r)}'
        f'<div class="note">{_forecast(r)}{missing}</div>{why}</div>'
        f'<span class="row-p">{pct(p)}</span>{mkt}</li>'
    )


def index_page(
    log: pd.DataFrame, bt: Backtest, lm: LiveModel, now: pd.Timestamp, roster: pd.DataFrame | None = None
) -> str:
    m = bt.matched
    comparison = "No matched fights with odds"
    backtest = f"<dt>Backtest accuracy</dt><dd>{comparison}</dd>"
    if not m.empty:
        y = m["result"].to_numpy()
        acc = accuracy(m["p_model"].to_numpy(), y)
        acc_elo = accuracy(m["p_elo"].to_numpy(), y)
        acc_mkt = accuracy(m["p_market"].to_numpy(), y)
        sample = f"{len(m):,} matched fights, {m['date'].min():%Y-%m-%d} to {m['date'].max():%Y-%m-%d}"
        comparison = f"Backtest on {sample} &middot; model {acc:.1%} vs bookmakers {acc_mkt:.1%}"
        backtest = (
            f"<dt>Backtest accuracy on {sample}</dt><dd>Model {acc:.1%}</dd>"
            f"<dd>Elo alone {acc_elo:.1%} &middot; bookmakers {acc_mkt:.1%}</dd>"
        )
    graded = log[log["status"].isin(["won", "lost"])]
    won = int((graded["status"] == "won").sum())
    record_tile = (
        f"<dd>{won}–{len(graded) - won}</dd><dd>{won / len(graded):.0%} of decided fights</dd>"
        if len(graded)
        else "<dd>0–0</dd><dd>The first card is still to be graded</dd>"
    )
    card = current_card(log, now, roster)
    disagree = ""
    if card.empty:
        hero = '<h1>Waiting for the next card</h1><p class="sub">Picks appear here once ESPN lists the next event.</p>'
        body = ""
    else:
        first = card.iloc[0]
        hero = (
            f"<h1>{escape(first.event)}</h1>"
            f'<p class="sub">{when_et(card["start"].min())} &middot; {len(card)} fights</p>'
        )
        market = bool(card["p_market_1"].notna().any())  # drop the Market column until a line exists
        body = main_event(first) + (
            '<h2 class="lineup-h">Rest of the card</h2>'
            '<p class="note lineup-cap">Each percentage is the chance the bold fighter wins.</p>'
            f'<div class="lineup-head{"" if market else " no-mkt"}" aria-hidden="true"><span>Fight</span>'
            f"<span>Model</span>{'<span>Market</span>' if market else ''}</div>"
            f'<ol class="lineup{"" if market else " no-mkt"}">'
            + "".join(lineup_row(r, market) for r in card.iloc[1:].itertuples())
            + "</ol>"
        )
        with_mkt = card.dropna(subset=["p_market_1"])
        if len(with_mkt):
            gap = (with_mkt["p_1"] - with_mkt["p_market_1"]).abs()
            r = with_mkt.loc[gap.idxmax()]
            name, pm, pk = (
                (r.fighter_1, r.p_1, r.p_market_1)
                if r.p_1 >= r.p_market_1
                else (r.fighter_2, 1 - r.p_1, 1 - r.p_market_1)
            )
            disagree = (
                f"<div><dt>Biggest disagreement with the market</dt>"
                f"<dd>{escape(name)}</dd><dd>model {pct(pm)}, market {pct(pk)}</dd></div>"
            )
    live = f"{won}–{len(graded) - won} live" if len(graded) else "No graded picks yet"
    status = f'<p class="status">{live} &middot; {comparison}</p>'
    return f"""<section class="hero">{hero}{status}</section>
<section class="section">{body}</section>
<section class="section"><h2 class="lineup-h">Track record</h2>
<dl class="strip">
<div>{backtest}</div>
<div><dt>Live record</dt>{record_tile}</div>
{disagree}
</dl>
<p class="note" style="margin-top:12px">Model: logistic regression on ratings, age, reach, layoffs and striking and grappling records from
earlier UFC fights, refit on all {lm.n_fights:,} fights through {lm.trained_through:%b} {lm.trained_through.day}, {lm.trained_through.year}. Market: DraftKings moneyline via ESPN
when the pick was made, bookmaker margin removed. <a href="about.html">How it works</a>.</p></section>"""


# ---------------------------------------------------------------- record


CHART_JS = """<script>
document.querySelectorAll(".chart[data-series]").forEach(chart => {
  const svg = chart.querySelector("svg"), tip = chart.querySelector(".tip"), cross = svg.querySelector(".cross");
  const data = JSON.parse(chart.dataset.series);
  const show = (i, evt) => {
    const x = +svg.querySelectorAll(".hit")[i].dataset.x;
    cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.style.display = "";
    tip.innerHTML = `<b>${data.labels[i]}</b>` + data.series.filter(s => s.values[i] !== null)
      .map(s => `<br><span class="key" style="background:${s.color}"></span>${s.name}: ${s.values[i]}`).join("") +
      `<br><span style="opacity:.7">${data.counts[i]}</span>`;
    tip.style.display = "block";
    const box = chart.getBoundingClientRect(), r = evt.target.getBoundingClientRect();
    tip.style.left = Math.min(r.left - box.left + 12, box.width - tip.offsetWidth - 4) + "px";
    tip.style.top = "8px";
  };
  svg.querySelectorAll(".hit").forEach((h, i) => {
    h.addEventListener("mouseenter", e => show(i, e));
    h.addEventListener("focus", e => show(i, e));
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; cross.style.display = "none"; });
});
</script>"""


def year_chart(bt: Backtest) -> str:
    """Accuracy per year: model, Elo and (where odds exist) the market. Hover shows each year's values."""
    s, m = bt.scored, bt.matched
    years = sorted(s["date"].dt.year.unique())
    series = [
        ("Model", "var(--series-1)", s, "p_model"),
        ("Elo only", "var(--series-3)", s, "p_elo"),
        ("Market", "#f47230", m, "p_market"),
    ]
    vals = {}
    for name, _, df, col in series:
        by_year = {y: g for y, g in df.groupby(df["date"].dt.year)}
        vals[name] = [
            accuracy(by_year[y][col].to_numpy(), by_year[y]["result"].to_numpy()) if y in by_year else None
            for y in years
        ]
    W, H, L, R, T, B = 900, 300, 44, 70, 14, 28
    lo, hi = 0.45, 0.75
    x = {y: L + (W - L - R) * i / (len(years) - 1) for i, y in enumerate(years)}

    def yv(v):
        return T + (H - T - B) * (hi - v) / (hi - lo)

    grid = "".join(
        f'<line x1="{L}" x2="{W - R}" y1="{yv(t):.1f}" y2="{yv(t):.1f}" stroke="var(--grid)"/>'
        f'<text x="{L - 8}" y="{yv(t) + 4:.1f}" text-anchor="end">{t:.0%}</text>'
        for t in (0.5, 0.55, 0.6, 0.65, 0.7)
    )
    xlab = "".join(
        f'<text x="{x[y]:.1f}" y="{H - 8}" text-anchor="middle">{y}</text>' for y in years if y % 2 == 0
    )
    lines = ""
    for name, color, _, _ in series:
        pts = [(x[y], yv(v)) for y, v in zip(years, vals[name]) if v is not None]
        path = " ".join(f"{'M' if i == 0 else 'L'}{a:.1f},{b:.1f}" for i, (a, b) in enumerate(pts))
        dots = "".join(
            f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{color}" stroke="var(--surface-1)" stroke-width="2"/>'
            for a, b in pts
        )
        end = pts[-1]
        lift = -10 if name == "Market" else 4  # the market's line ends mid-chart, above the others
        lines += (
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>{dots}'
            f'<text x="{end[0] + 10:.1f}" y="{end[1] + lift:.1f}" style="fill:var(--text-primary);font-weight:600">{name}</text>'
        )
    step = (W - L - R) / (len(years) - 1)
    hits = "".join(
        f'<rect class="hit" data-x="{x[y]:.1f}" x="{x[y] - step / 2:.1f}" y="{T}" width="{step:.1f}" height="{H - T - B}" '
        f'fill="transparent" tabindex="0"/>'
        for y in years
    )
    n_mkt = m["date"].dt.year.value_counts()
    counts = [
        f"{int((s['date'].dt.year == y).sum())} fights"
        + (f", {n_mkt[y]} with odds" if y in n_mkt.index else "")
        for y in years
    ]
    data = {
        "labels": [str(y) for y in years],
        "counts": counts,
        "series": [
            {"name": n, "color": c, "values": [None if v is None else f"{v:.1%}" for v in vals[n]]}
            for n, c, _, _ in series
        ],
    }
    legend = "".join(
        f'<span><span class="key" style="background:{c}"></span>{n}</span>' for n, c, _, _ in series
    )
    table = "".join(
        f"<tr><td>{y}</td><td class=num>{counts[i]}</td>"
        + "".join(
            f"<td class=num>{'–' if vals[n][i] is None else f'{vals[n][i]:.1%}'}</td>" for n, *_ in series
        )
        + "</tr>"
        for i, y in enumerate(years)
    )
    return f"""<div class="legend">{legend}</div>
<div class="chart" data-series='{escape(json.dumps(data))}'>
<svg viewBox="0 0 {W} {H}" role="img" aria-label="Accuracy by year for the model, Elo and the market">
{grid}{xlab}<line class="cross" y1="{T}" y2="{H - B}" stroke="var(--axis)" style="display:none"/>{lines}{hits}</svg>
<div class="tip"></div></div>
<details><summary>Table</summary><div class="scroll"><table class="years"><tr><th>Year</th><th class=num>Fights</th>
{"".join(f"<th class=num>{n}</th>" for n, *_ in series)}</tr>{table}</table></div></details>"""


def record_page(log: pd.DataFrame, bt: Backtest, now: pd.Timestamp | None = None) -> str:
    graded = log[log["status"].isin(["won", "lost"])].sort_values("start", ascending=False)
    tiles = ""
    if len(graded):
        y = graded["result_1"].to_numpy(dtype=float)
        rows = [("Model", graded["p_1"]), ("Elo only", graded["p_elo_1"])]
        mk = graded.dropna(subset=["p_market_1"])
        tiles = "".join(
            f'<div class="tile"><div class="label">{n}</div><div class="value">{accuracy(p.to_numpy(), y):.0%}</div>'
            f'<div class="delta">log loss {log_loss(p.to_numpy(), y):.3f}, {len(y)} fights</div></div>'
            for n, p in rows
        )
        if len(mk):
            ym = mk["result_1"].to_numpy(dtype=float)
            tiles += (
                f'<div class="tile"><div class="label">Market</div><div class="value">{accuracy(mk["p_market_1"].to_numpy(), ym):.0%}</div>'
                f'<div class="delta">log loss {log_loss(mk["p_market_1"].to_numpy(), ym):.3f}, {len(ym)} fights</div></div>'
            )
        tiles = f'<div class="tiles">{tiles}</div>'

    def row(r) -> str:
        fav = r.p_1 >= 0.5
        pick = r.fighter_1 if fav else r.fighter_2
        flip = (lambda v: v) if fav else (lambda v: 1 - v)
        mark = {
            "won": '<span class="ok" title="Won"><span aria-hidden="true">✓</span><span class="sr">Won</span></span>',
            "lost": '<span class="miss" title="Lost"><span aria-hidden="true">✗</span><span class="sr">Lost</span></span>',
        }.get(
            r.status,
            f'<span class="note">{escape(r.status.replace("_", " ").replace("pending", "awaiting result"))}</span>',
        )
        market = pct(flip(r.p_market_1)) if pd.notna(r.p_market_1) else NO_LINE
        return (
            f"<tr role=row><td role=cell class=d>{r.start.tz_convert(ET):%b %d}</td><td role=cell class=f>{escape(r.fighter_1)} vs {escape(r.fighter_2)}</td>"
            f"<td role=cell class=p>{escape(pick)}<br><small>{_forecast(r)}</small></td><td role=cell class='num m' data-label=Model>{pct(flip(r.p_1))}</td>"
            f"<td role=cell class='num e' data-label=Elo>{pct(flip(r.p_elo_1))}</td>"
            f"<td role=cell class='num k' data-label=Market>{market}</td><td role=cell class=r>{mark}</td></tr>"
        )

    # A fight that has started but is not graded yet (stale results) stays listed instead of vanishing.
    if now is not None and now.tzinfo is None:
        now = now.tz_localize("UTC")
    started = log["start"] <= now if now is not None else False
    shown = log[((log["status"] != "pending") | started) & (log["status"] != "duplicate")].sort_values(
        "start", ascending=False
    )
    table = (
        '<div class="scroll"><table class="stack" role=table><tbody role=rowgroup>'
        "<tr role=row><th role=columnheader>Date</th><th role=columnheader>Fight</th><th role=columnheader>Pick</th>"
        "<th role=columnheader class=num>Model</th><th role=columnheader class=num>Elo</th>"
        "<th role=columnheader class=num>Market</th><th role=columnheader>Result</th></tr>"
        + "".join(row(r) for r in shown.itertuples())
        + "</tbody></table></div>"
        if len(shown)
        else '<p class="note">No fights graded yet. Results arrive the day after each card.</p>'
    )
    return f"""<section class="hero"><div class="kicker">Record</div><h1>Every pick, graded</h1>
<p class="sub">Picks are made before each card, committed to the repository and never changed. Results come from
ufcstats.com the day after.</p>{tiles}</section>
<section class="section card"><h2>Live picks</h2>{table}</section>
<section class="section card"><h2>The backtest, year by year</h2>
<p class="note">Each year predicted by a model fitted only on earlier years. Odds data covers 2010 to early 2020.</p>
{year_chart(bt)}</section>
<section class="section card"><h2>Calibration</h2>{picture("calibration", "Calibration curves: when the model or the market says a fighter wins X% of the time, how often they do")}<p class="note">A curve on the diagonal means the stated chance matches how often it happens.</p></section>"""


# ---------------------------------------------------------------- rankings


def rankings_page(fights: pd.DataFrame, lm: LiveModel) -> str:
    last = fights["date"].max()
    fights = keyed_fights(fights)
    long = pd.concat(
        [
            fights[["date", "fighter_a", "result", "weight_class"]].rename(columns={"fighter_a": "f"}),
            fights[["date", "fighter_b", "result", "weight_class"]]
            .rename(columns={"fighter_b": "f"})
            .assign(result=lambda d: 1 - d["result"]),
        ]
    )
    weights = long["weight_class"]
    long["div"] = weights.map({wc: division(wc) for wc in weights.unique()})
    long["w"] = long["result"] == 1
    long["l"] = long["result"] == 0
    long["d"] = long["result"] == 0.5
    rec = long.groupby("f").agg(
        w=("w", "sum"),
        l=("l", "sum"),
        d=("d", "sum"),
        last_fight=("date", "max"),
    )
    divs = long.dropna(subset=["div"]).sort_values("date").groupby("f")["div"].last()
    active = rec[rec["last_fight"] >= last - pd.Timedelta(days=730)].join(divs, how="inner")
    active["elo"] = [lm.hist.elo.rating(f) for f in active.index]
    lo, hi = 1500, active["elo"].max()
    nav, sections = [], ""
    for d in DIVISIONS:
        top = active[active["div"] == d].sort_values("elo", ascending=False).head(10)
        if top.empty:
            continue
        nav.append(f'<a class="pill" href="#{anchor(d)}">{d}</a>')
        rows = "".join(
            f"<tr><td>{i}</td><td>{escape(lm.hist.names[f])}</td><td><div class='meter'>{meter(max(0, (r.elo - lo) / (hi - lo)))}"
            f"<span>{r.elo:.0f}</span></div></td><td class=num>{r.w}–{r.l}{f'–{r.d}' if r.d else ''}</td>"
            f"<td>{r.last_fight:%b %Y}</td></tr>"
            for i, (f, r) in enumerate(top.iterrows(), 1)
        )
        sections += (
            f'<section class="card division" id="{anchor(d)}"><h2>{d}</h2><div class="scroll"><table class="rank">'
            f"<tr><th>#</th><th>Fighter</th><th>Elo</th><th class=num>UFC record</th><th>Last fight</th></tr>{rows}"
            "</table></div></section>"
        )
    return f"""<section class="hero"><div class="kicker">Rankings</div><h1>Elo rankings by division</h1>
<p class="sub">Fighters with a UFC fight in the past two years, placed in the division of their latest fight. Elo only
looks at who beat whom, so it rewards strength of schedule but knows nothing about styles.</p>
<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:14px">{" ".join(nav)}</div></section>{sections}"""


# ---------------------------------------------------------------- matchup


MATCHUP_JS = """<script>
(() => {
  const esc = s => String(s).replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
  const M = JSON.parse(document.getElementById("model-data").textContent);
  const names = Object.keys(M.fighters).sort();
  document.getElementById("fighter-list").innerHTML = names.map(n => `<option value="${esc(n)}">`).join("");
  const today = Date.now(), DAY = 864e5;
  const side = name => {
    if (!Object.hasOwn(M.fighters, name)) return null;
    const f = M.fighters[name];
    const s = {}; M.side.forEach((k, i) => s[k] = f.v[i]);
    s.age = f.dob === null ? null : (today - f.dob) / (DAY * 365.25);
    s.days_since_last = f.last === null ? null : Math.floor((today - f.last) / DAY);
    const gap = s.days_since_last;
    s.log_gap = gap === null ? null : Math.log1p(gap);
    s.gap_year = Number(gap > 365); s.gap_two = Number(gap > 730);
    s.busy = (f.dates || []).filter(d => Math.floor((today - d) / DAY) <= 365).length;
    s.elo = f.elo; s.method = f.method; s.glicko = f.glicko; s.gap = gap; return s;
  };
  const glickoLogit = (a, b) => {
    const G = M.glicko, q = Math.LN10 / 400;
    const rd = s => Math.min(Math.sqrt(s.glicko[1] ** 2 + G.rd_per_day ** 2 * (s.gap || 0)), G.start_rd);
    const both = Math.hypot(rd(a), rd(b));
    return q / Math.sqrt(1 + 3 * q ** 2 * both ** 2 / Math.PI ** 2) * (a.glicko[0] - b.glicko[0]);
  };
  const fmt = (v, d) => v === null || Number.isNaN(v) ? "–" : v.toFixed(d);
  const rows = [["UFC fights", "ufc_fights", 0], ["Age", "age", 1], ["Reach (in)", "reach_in", 0],
    ["Strikes landed / min", "sig_landed_pm", 2], ["Strikes absorbed / min", "sig_absorbed_pm", 2],
    ["Takedowns / 15 min", "td_per15", 2], ["Takedown defence", "td_defence", 2], ["Days since last fight", "days_since_last", 0]];
  const run = () => {
    const a = document.getElementById("f1").value, b = document.getElementById("f2").value;
    const sa = side(a), sb = side(b), out = document.getElementById("result");
    if (!sa || !sb || a === b) { out.innerHTML = '<p class="note">Pick two different fighters from the list.</p>'; return; }
    let z = 0;
    M.features.forEach((f, i) => {
      let d;
      if (f === "elo_logit") d = (sa.elo - sb.elo) * Math.LN10 / 400;
      else if (f === "elo_method") d = (sa.method - sb.method) * Math.LN10 / 400;
      else if (f === "elo_glicko_fast") d = glickoLogit(sa, sb);
      else { const k = f.replace(/_diff$/, ""); d = sa[k] === null || sb[k] === null ? 0 : sa[k] - sb[k]; }
      z += M.coef[i] * d / M.scale[i];
    });
    const p = 1 / (1 + Math.exp(-z)), pe = 1 / (1 + Math.pow(10, (sb.elo - sa.elo) / 400));
    const fav = p >= 0.5 ? a : b, pf = Math.max(p, 1 - p);
    out.innerHTML = `<div class="mu-headline">${esc(fav)} ${(pf * 100).toFixed(0)}%</div>
      <p class="note">${esc(a)} ${(p * 100).toFixed(1)}% &middot; ${esc(b)} ${(100 - p * 100).toFixed(1)}% &middot; Elo alone: ${(pe * 100).toFixed(0)}% for ${esc(a)}</p>
      <div class="track mu-track"><div class="fill" style="width:${(p * 100).toFixed(1)}%"></div></div>
      <div class="scroll"><table style="margin-top:14px"><tr><th><span class="sr">Stat</span></th><th class="num">${esc(a)}</th><th class="num">${esc(b)}</th></tr>
      <tr><td>Elo</td><td class="num">${sa.elo.toFixed(0)}</td><td class="num">${sb.elo.toFixed(0)}</td></tr>
      ${rows.map(([l, k, d]) => `<tr><td>${l}</td><td class="num">${fmt(sa[k], d)}</td><td class="num">${fmt(sb[k], d)}</td></tr>`).join("")}
      </table></div>`;
    history.replaceState(null, "", "#" + encodeURIComponent(a) + "|" + encodeURIComponent(b));
  };
  let [h1, h2] = [];
  try { [h1, h2] = decodeURIComponent(location.hash.slice(1)).split("|"); } catch (e) {}
  if (h1 && Object.hasOwn(M.fighters, h1)) document.getElementById("f1").value = h1;
  if (h2 && Object.hasOwn(M.fighters, h2)) document.getElementById("f2").value = h2;
  ["f1", "f2"].forEach(id => document.getElementById(id).addEventListener("change", run));
  document.getElementById("swap").addEventListener("click", () => {
    const f1 = document.getElementById("f1"), f2 = document.getElementById("f2"); [f1.value, f2.value] = [f2.value, f1.value]; run();
  });
  run();
})();
</script>"""


def matchup_page(fights: pd.DataFrame, lm: LiveModel, default: tuple[str, str]) -> str:
    """The live model in the browser: features for every fighter active in the past three years."""
    last = fights["date"].max()
    recent = keyed_fights(fights[fights["date"] >= last - pd.Timedelta(days=1095)])
    names = sorted(set(recent["fighter_a"]) | set(recent["fighter_b"]))
    # The browser works these out for today's date.
    dated = ("age", "days_since_last", "log_gap", "gap_year", "gap_two", "busy")
    keep = [f for f in DIFF_FEATURES if f not in dated]
    ms = lambda d: int(d.timestamp() * 1000)

    def num(v):
        return None if v is None or pd.isna(v) else round(float(v), 4)

    fighters = {}
    for n in names:
        sd = lm.hist.side(n, last)
        dob = lm.hist.profile.get(n, {}).get("dob")
        label = lm.hist.names[n] if n == lm.hist.names[n] else f"{lm.hist.names[n]} ({n})"
        fighters[label] = {
            "elo": round(lm.hist.elo.rating(n), 1),
            "dob": int(dob.timestamp() * 1000) if isinstance(dob, pd.Timestamp) and pd.notna(dob) else None,
            "last": ms(lm.hist.last_date[n]) if n in lm.hist.last_date else None,
            "dates": [ms(d) for d in lm.hist.dates[n]],
            "method": round(lm.hist.method_elo.rating(n), 4),
            "glicko": [round(float(lm.hist.glicko.rating[n]), 4), round(float(lm.hist.glicko.rd[n]), 4)],
            "v": [num(sd[f]) for f in keep],
        }
    data = {
        "features": FEATURES,
        "coef": [round(float(c), 6) for c in lm.model.coef],
        "scale": [round(float(s), 6) for s in lm.model.scale],
        "side": keep,
        "glicko": GLICKO_FAST,
        "fighters": fighters,
    }
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    a, b = (
        escape(x if x not in lm.hist.names or x == lm.hist.names[x] else f"{lm.hist.names[x]} ({x})")
        for x in default
    )
    return f"""<section class="hero"><div class="kicker">Matchup</div><h1>Any two fighters</h1>
<p class="sub">The same model as the picks, running in your browser, for the {len(names):,} fighters with a UFC fight in
the past three years. Weight classes are ignored, so cross-division matchups are just for fun.</p></section>
<section class="card"><div class="mu-controls">
<input id="f1" list="fighter-list" value="{a}" aria-label="First fighter">
<button class="theme-toggle" id="swap" type="button" style="margin-left:0">Swap</button>
<input id="f2" list="fighter-list" value="{b}" aria-label="Second fighter"><datalist id="fighter-list"></datalist></div>
<div id="result"></div></section>
<script type="application/json" id="model-data">{blob}</script>"""


# ---------------------------------------------------------------- time machine


TIMEMACHINE_JS = """<script>
(() => {
  const esc = s => String(s).replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
  const E = JSON.parse(document.getElementById("events").textContent);
  const sel = document.getElementById("event"), out = document.getElementById("night");
  sel.innerHTML = E.map((e, i) => `<option value="${i}">${esc(e[0])} · ${esc(e[1])}</option>`).join("");
  const pc = v => v === null ? "–" : v > 0.5 && v < 0.505 ? "&gt;50%" :
    v < 0.5 && v >= 0.495 ? "&lt;50%" : Math.round(v * 100) + "%";
  const show = i => {
    const [date, name, fights] = E[i];
    let mr = 0, er = 0, kr = 0, kn = 0;
    const rows = fights.map(([a, b, pm, pe, pk, r]) => {
      const fav = pm >= 0.5, pick = fav ? a : b, f = v => v === null ? null : (fav ? v : 1 - v);
      const right = fav === (r === 1); mr += right; er += (pe >= 0.5) === (r === 1);
      if (pk !== null) { kn++; kr += (pk >= 0.5) === (r === 1); }
      return `<tr role="row"><td role="cell" class="f">${esc(a)} vs ${esc(b)}</td><td role="cell" class="p">${esc(pick)}</td><td role="cell" class="num m" data-label="Model">${pc(f(pm))}</td><td role="cell" class="num e" data-label="Elo">${pc(f(pe))}</td>
        <td role="cell" class="num k" data-label="Market">${pc(f(pk))}</td><td role="cell" class="w">${esc(r === 1 ? a : b)}</td><td role="cell" class="r">${right ? '<span class="ok" title="Right"><span aria-hidden="true">✓</span><span class="sr">Right</span></span>' : '<span class="miss" title="Wrong"><span aria-hidden="true">✗</span><span class="sr">Wrong</span></span>'}</td></tr>`;
    }).join("");
    out.innerHTML = `<h2>${esc(name)}</h2><p class="note">${esc(date)} · model ${mr}/${fights.length}, Elo ${er}/${fights.length}` +
      (kn ? `, market ${kr}/${kn}` : "") + `</p><div class="scroll"><table class="stack" role="table"><tbody role="rowgroup"><tr role="row"><th role="columnheader">Fight</th><th role="columnheader">Model's pick</th>
      <th role="columnheader" class="num">Model</th><th role="columnheader" class="num">Elo</th><th role="columnheader" class="num">Market</th><th role="columnheader">Winner</th><th role="columnheader">Right?</th></tr>${rows}</tbody></table></div>`;
    sel.value = i; history.replaceState(null, "", "#" + i);
  };
  sel.addEventListener("change", () => show(+sel.value));
  document.getElementById("prev").addEventListener("click", () => show(Math.min(+sel.value + 1, E.length - 1)));
  document.getElementById("next").addEventListener("click", () => show(Math.max(+sel.value - 1, 0)));
  const h = parseInt(location.hash.slice(1)); show(Number.isInteger(h) && E[h] ? h : 0);
})();
</script>"""


def timemachine_page(bt: Backtest) -> str:
    def compact(p):
        # Keep the original side of 50% when rounding would turn a lean into a tie.
        rounded = round(p, 3)
        return p if rounded == 0.5 else rounded

    s = bt.scored.merge(
        bt.matched[["date", "fighter_a", "fighter_b", "p_market"]],
        on=["date", "fighter_a", "fighter_b"],
        how="left",
    )
    events = []
    ordered = s.dropna(subset=["date", "event"]).sort_values(["date", "event"], ascending=False)
    for (date, event), group in groupby(ordered.itertuples(index=False), attrgetter("date", "event")):
        fights = [
            [r.fighter_a, r.fighter_b, compact(r.p_model), compact(r.p_elo),
             None if pd.isna(r.p_market) else compact(r.p_market), int(r.result)]
            for r in group
        ]  # fmt: skip
        events.append([f"{date:%Y-%m-%d}", event, fights])
    blob = json.dumps(events, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    return f"""<section class="hero"><div class="kicker">Time machine</div><h1>Any card since 2010, before the first bell</h1>
<p class="sub">{len(events):,} events as the walk-forward backtest saw them: each prediction uses only fights from before
that night, next to Elo, the betting market (2010 to 2020) and the result.</p></section>
<section class="card"><div class="mu-controls"><button class="theme-toggle" id="prev" type="button" style="margin-left:0">← Older</button>
<select id="event" aria-label="Event"></select><button class="theme-toggle" id="next" type="button" style="margin-left:0">Newer →</button></div>
<div id="night"></div></section>
<script type="application/json" id="events">{blob}</script>"""


# ---------------------------------------------------------------- case study


def about_page(bt: Backtest) -> str:
    s, m, bets = bt.scored, bt.matched, bt.bets

    def acc(df, c):
        return accuracy(df[c].to_numpy(), df["result"].to_numpy())

    def ll(df, c):
        return log_loss(df[c].to_numpy(), df["result"].to_numpy())

    scoreboard = "<p>No matched fights with odds.</p>"
    if not m.empty:
        scores = m.assign(coin_flip=0.5)
        rows = "".join(
            f"<tr><th scope=row>{name}</th><td class=num>{acc(scores, col):.1%}</td>"
            f"<td class=num>{ll(scores, col):.3f}</td></tr>"
            for name, col in (
                ("Coin flip", "coin_flip"),
                ("Elo", "p_elo"),
                ("Model", "p_model"),
                ("Betting market", "p_market"),
            )
        )
        scoreboard = f"""<div class="scroll"><table>
<caption>{len(m):,} fights with odds, {m["date"].min():%Y-%m-%d} to {m["date"].max():%Y-%m-%d}</caption>
<tr><th scope=col>Forecast</th><th scope=col class=num>Accuracy (higher is better)</th>
<th scope=col class=num>Log loss (lower is better)</th></tr>{rows}</table></div>
<p class="note">At 50–50 the scorer picks the first fighter alphabetically.</p>"""

    two_numbers = ""
    if not m.empty:
        two_numbers = (
            f'<p class="note">Two accuracy figures appear on this site. {acc(s, "p_model"):.1%} counts all {len(s):,} fights. '
            f"The next-card page quotes {acc(m, 'p_model'):.1%}, which counts only the {len(m):,} fights that also have "
            "bookmaker odds, so the model and the market are scored on the same fights.</p>"
        )

    betting = ""
    if not bets.empty:
        profit = bets["profit"].sum()
        betting = f"""<h2>Betting against the market</h2>
<p>Betting the model wherever it disagreed with the market by 5 points or more would have returned
{profit:+.0f} units over {len(bets):,} bets ({profit / len(bets):+.1%} per bet).
The market can account for injuries, camp changes, weight cuts and fights outside the UFC,
none of which is in the model.</p>
{picture("bankroll", "Cumulative paper betting profit")}"""
    return f"""<section class="hero"><h1>Predicting UFC fights, honestly</h1></section>
<div class="prose">
<p>The question: from public data only, how well can you call a UFC fight before it happens, and is that good enough to
beat the bookmakers? The model picked <b>{acc(s, "p_model"):.1%}</b> of winners over {len(s):,} fights,
against {acc(s, "p_elo"):.1%} for plain Elo ratings.</p>
{two_numbers}
<div class="callout">Each annual fit uses earlier years. But we chose features after reviewing this history,
and current profiles can include information missing on fight night. Future cards will give a cleaner test.</div>
{scoreboard}
<h2>What goes in</h2>
<p>Results, per-round fight stats and fighter profiles for every UFC fight since 1993 come from ufcstats.com. Earlier fights
supply Elo and Glicko ratings, striking and grappling rates (also measured against what each opponent usually allows), experience, recent form and layoffs. Current fighter
profiles supply height, reach and birth date for calculating age at the fight. A regularised logistic regression learns
how much each difference between fighters matters.</p>
<p>In a 2026-12-25 check on 7,632 decisive fights, refitting without profiles raised log loss from 0.64754 to 0.65816
(lower is better). That measures the value of all three profile inputs together. It cannot tell us how much came
from later edits. <a href="https://github.com/nojanpourjafar/ufc-analyzer/blob/main/docs/MODEL_CARD.md#profile-sensitivity">Reproduce the comparison</a>.</p>
<h2>Backtest safeguards</h2>
<ul><li><b>Winner-first ordering.</b> ufcstats.com lists the winner first in about 64% of fights. Keep that order and a model
"learns" to pick the first name. Fighters are put in alphabetical order before anything else.</li>
<li><b>Same-night leaks.</b> Every fight on a card is predicted before any result from that card updates a rating.</li>
<li><b>Elo tuning.</b> Only earlier years inform the choice of K.</li></ul>
<h2>What matters</h2>
{picture("features", "Model weights per feature")}
<p>Age matters most among single inputs: with everything else equal, the younger fighter has a real edge. Three ratings
of past results (Elo, Glicko and an Elo that counts finishes for more) are read together, so no one of their weights
means much on its own. Outstriking what opponents usually allow and takedowns help, while absorbing strikes hurts.
Recent form and experience come out slightly negative, because they mostly repeat what the ratings already say.</p>
<h2>Is it calibrated?</h2>
{picture("calibration", "Calibration curves")}
<p>Fighters it gives 60 to 70% won about 66% of the time; the market is equally well calibrated but more confident, and more
often right.</p>
{betting}
<h2>Going live</h2>
<p>A scheduled job saves each pick before the card along with the DraftKings line if available.
It keeps the original snapshot even if odds appear later and grades picks the day after. The <a href="record.html">record</a> builds up one card at a
time.</p>
<p class="note">Code, data sources and tests: <a href="https://github.com/nojanpourjafar/ufc-analyzer">github.com/nojanpourjafar/ufc-analyzer</a>.</p>
</div>"""


# ---------------------------------------------------------------- build


def _utc_z(t: pd.Timestamp) -> str:
    t = pd.Timestamp(t)
    return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")


def next_json(log: pd.DataFrame, now: pd.Timestamp, roster: pd.DataFrame | None = None) -> str:
    card = current_card(log, now, roster)
    fights = [
        {
            "fighter_1": r.fighter_1, "fighter_2": r.fighter_2, "weight_class": r.weight_class,
            "start": _utc_z(r.start), "p_1": r.p_1, "p_elo_1": r.p_elo_1,
            "p_market_1": None if pd.isna(r.p_market_1) else r.p_market_1, "predicted_at": r.predicted_at,
            "status": r.status,
        }
        for r in card.itertuples()
    ]  # fmt: skip
    event = card["event"].iloc[0] if len(card) else None
    return json.dumps({"generated_at": _utc_z(now), "event": event, "fights": fights}, indent=1)


def build(
    out: Path,
    tables: dict,
    bt: Backtest,
    lm: LiveModel,
    log: pd.DataFrame,
    now: pd.Timestamp,
    roster: pd.DataFrame | None = None,
) -> list[Path]:
    """Write every page; returns the files written."""
    fights = tables["fights"]
    card = current_card(log, now, roster)
    default = (
        (lm.resolve(card.iloc[0].fighter_1), lm.resolve(card.iloc[0].fighter_2))
        if len(card)
        else ("Islam Makhachev", "Arman Tsarukyan")
    )
    stamp = now.tz_convert("UTC").tz_localize(None).to_pydatetime()
    pages = {
        "index.html": ("UFC fight predictions: the next card", index_page(log, bt, lm, now, roster), ""),
        "record.html": ("Record: every UFC pick, graded", record_page(log, bt, now), CHART_JS),
        "rankings.html": ("UFC Elo rankings by division", rankings_page(fights, lm), ""),
        "matchup.html": ("UFC matchup predictor", matchup_page(fights, lm, default), MATCHUP_JS),
        "timemachine.html": ("UFC time machine: every card since 2010", timemachine_page(bt), TIMEMACHINE_JS),
        "about.html": ("Case study: predicting UFC fights", about_page(bt), ""),
    }
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, (title, body, js) in pages.items():
        (out / name).write_text(page(title, body, name, now=stamp, scripts=js), encoding="utf-8")
        written.append(out / name)
    (out / "api").mkdir(exist_ok=True)
    (out / "api" / "next.json").write_text(next_json(log, now, roster), encoding="utf-8")
    (out / ".nojekyll").touch()
    return [*written, out / "api" / "next.json"]
