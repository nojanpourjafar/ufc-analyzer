// Renders window.PROOF only. No number is computed or typed here; formatting only.
const $ = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const MINUS = "\u2212";
const minus = (t) => t.replace(/-(?=\d)/g, MINUS);
const fmt = (v) => (typeof v === "number" ? minus(Number.isInteger(v) ? String(v) : v.toFixed(3)) : v ?? "");
const pc = (v) => minus((100 * v).toFixed(1)) + "%";
const money = (v) => (v < 0 ? MINUS : "") + "$" + Math.abs(v).toFixed(2);
const RATE = /F1|precision|recall|accuracy|acc\.|joint|share|agreement|^value$|^needed$/i;
const NUM = /^(>= )?-?\d*\.\d+( to -?\d*\.\d+)?$/;
// Rate columns, and the interval beside them, show percentages; every other number keeps three decimals.
const asPct = (c) => c.replace(/-?\d*\.\d+/g, (n) => pc(+n)).replace(">=", "\u2265");
const cellText = (c, rate, ci) =>
  typeof c === "number" ? (rate && c >= 0 && c <= 1 && !Number.isInteger(c) ? pc(c) : fmt(c))
    : typeof c === "string" && (rate || ci) && NUM.test(c) ? asPct(c) : minus(String(c ?? "")).replace(/^>= /, "\u2265 ");
const LABEL = { passed: "Passed", failed: "Failed", "not yet": "Not yet", inconclusive: "Inconclusive" };

function table(b) {
  const wrap = $("div");
  wrap.append($("h3", "", b.title));
  const t = $("table");
  t.setAttribute("aria-label", b.title);
  const head = $("tr");
  b.head.forEach((h) => { const th = $("th", "", h); th.setAttribute("scope", "col"); head.append(th); });
  t.append(head);
  if (!b.rows.length) wrap.append($("p", "empty", "not run yet"));
  const rate = b.head.map((h) => RATE.test(h));
  const ratey = rate.some(Boolean) && !b.head.some((h) => /gain|brier/i.test(h));
  b.rows.forEach((r) => {
    const tr = $("tr");
    r.forEach((c, i) => tr.append($("td", typeof c === "number" ? "num" : "", cellText(c, rate[i], ratey && /interval/i.test(b.head[i])))));
    t.append(tr);
  });
  if (b.rows.length) {
    // a keyboard user can only scroll a wide table if its scroller can take focus
    const scroller = $("div", "scroll");
    scroller.tabIndex = 0;
    scroller.setAttribute("role", "region");
    scroller.setAttribute("aria-label", b.title);
    scroller.style.overflowX = "auto";
    t.style.display = "table";
    scroller.append(t);
    wrap.append(scroller);
  }
  return wrap;
}

function calib(b) {
  const wrap = $("div");
  wrap.append($("h3", "", `${b.title}: Brier ${fmt(b.brier)} over ${b.n} forecasts`));
  const S = 300, M = 32, ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${S + M * 2} ${S + M * 2}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Calibration chart. Predicted chance against how often it happened, Brier ${fmt(b.brier)} over ${b.n} forecasts`);
  const el = (n, a) => { const e = document.createElementNS(ns, n); Object.entries(a).forEach(([k, v]) => e.setAttribute(k, v)); return e; };
  const x = (p) => M + p * S, y = (p) => M + (1 - p) * S;
  svg.append(el("rect", { x: M, y: M, width: S, height: S, fill: "none", stroke: "#999e9e" }));
  svg.append(el("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "#656a6c", "stroke-dasharray": "4 4" }));
  const max = Math.max(1, ...b.bins.map((r) => r[0]));
  b.bins.forEach(([n, pred, seen]) => svg.append(el("rect", { x: x(pred) - 4, y: y(seen) - 4, width: 8 + 8 * (n / max), height: 8 + 8 * (n / max), fill: "#ff6684", transform: `translate(${-4 * (n / max)} ${-4 * (n / max)})` })));
  [["predicted chance", M + S / 2, S + M * 2 - 4], ["happened", 10, M + S / 2]].forEach(([t, tx, ty], i) => {
    const e = el("text", { x: tx, y: ty, "text-anchor": "middle" });
    if (i) e.setAttribute("transform", `rotate(-90 ${tx} ${ty})`);
    e.textContent = t;
    svg.append(e);
  });
  wrap.append(svg, $("p", "small", "On the dashed line means calibrated. Bigger squares hold more forecasts."));
  return wrap;
}

function render(P) {
  const app = document.getElementById("app");
  app.replaceChildren();
  const m = P.market;
  const hero = $("section");
  hero.append($("h2", "", m ? (m.brier_gap > 0 ? "The market beat our model" : "Our model matched or beat the market") : "Market comparison"));
  if (m) {
    const grid = $("div", "market");
    [
      [`${fmt(m.market_brier)} vs ${fmt(m.model_brier)}`, `Brier, Kalshi midpoint vs our model (lower is better), ${m.n} comparisons`],
      [money(m.net), `Paper result on ${money(m.debit)} staked, ${m.delay} s delay. Interval ${money(m.net_ci[0])} to ${money(m.net_ci[1])}`],
      [`${m.brier_gap > 0 ? "+" : ""}${fmt(m.brier_gap)}`, `Brier gap ${m.brier_gap > 0 ? "against us" : "in our favour"}, interval ${fmt(m.brier_gap_ci[0])} to ${fmt(m.brier_gap_ci[1])}.${m.brier_gap_ci[0] > 0 || m.net < 0 ? " No edge demonstrated." : ""}`],
    ].forEach(([big, small]) => { const d = $("div"); d.append($("strong", "big", big), $("span", "small", small)); grid.append(d); });
    hero.append(grid);
  } else hero.append($("p", "empty", "Market comparison: not run yet"));
  app.append(hero);
  P.gates.forEach((g) => {
    const s = $("section");
    s.id = g.id;
    const head = $("div", "head");
    head.append($("h2", "", `${g.id} · ${g.title}`), $("span", `status ${g.status.replace(" ", "-")}`, LABEL[g.status]));
    s.append(head, $("p", "small", g.status === "not yet" ? `Not run yet. ${g.why}` : g.why));
    g.blocks.forEach((b) => s.append(b.type === "table" ? table(b) : b.type === "calib" ? calib(b) : $("p", "empty", b.text)));
    app.append(s);
  });
  const C = P.consistency;
  if (C) {
    const s = $("section");
    s.id = "consistency";
    s.append($("h2", "", "Label consistency"));
    s.append($("p", "small", "A model cannot be judged above the labels' own consistency: the founder labeled some windows twice, blind, and this is how often the two answers match."));
    const cell = (x) => (x.kappa === null ? [x.n, `${x.agreed} agree`, "too few repeats yet", ""] : [x.n, fmt(x.agreement), fmt(x.kappa), `${fmt(x.ci[0])} to ${fmt(x.ci[1])}`]);
    s.append(table({ title: "Repeated windows", head: ["Label", "Pairs", "Agreement", "Kappa", "95% interval"], rows: [["Position", ...cell(C.position)], ["Control (A, B, none)", ...cell(C.control)]] }));
    if (C.control.unclear_rate !== null) s.append($("p", "small", `Unclear: ${C.control.unclear} of ${C.control.labels} repeated control labels, left out of kappa.`));
    app.append(s);
  }
  const lim = $("section", "limits");
  lim.append($("h2", "", "What this does not show"));
  const ul = $("ul");
  P.limits.forEach((t) => ul.append($("li", "", t)));
  lim.append(ul);
  app.append(lim);
}
render(window.PROOF || { market: null, gates: [], limits: [] });
