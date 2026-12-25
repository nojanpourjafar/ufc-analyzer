"""Browser replay for the static site. The exporter supplies only historical model snapshots."""

BODY = """
<style>
#ringside { font-variant-numeric:tabular-nums; --left:var(--series-1); --right:var(--series-3) }
#ringside .rs-row { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap }
#ringside h1 { margin:0; letter-spacing:-.03em }
#ringside button,#ringside select { border:1px solid var(--axis); border-radius:8px; background:var(--surface-1);
  color:inherit; font:inherit; cursor:pointer; padding:8px 12px; min-height:44px; min-width:0; max-width:100% }
#ringside button:hover,#ringside button[aria-current=true] { background:var(--accent-soft); border-color:var(--left) }
#ringside #rs-play { background:var(--text-primary); color:var(--surface-1); min-width:96px; font-weight:650 }
#rs-board { display:grid; grid-template-columns:1fr auto 1fr; align-items:center; gap:12px; padding:8px 0 16px }
#rs-board strong { display:block; line-height:1.1; font-size:clamp(27px,5vw,56px); letter-spacing:-.04em }
#rs-board h2 { overflow-wrap:anywhere; margin-bottom:4px; position:relative; padding-left:16px }
#rs-board div:last-child h2 { padding:0 16px 0 0 }
#rs-board i { position:absolute; top:.52em; left:0 }
#rs-board div:last-child i { left:auto; right:0 }
#rs-board div:last-child { text-align:right }
#rs-clock { font-weight:650; font-size:19px; text-align:center }
#rs-clock small { display:block; font-weight:400 }
#rs-split { height:8px; background:var(--right); border-radius:4px; overflow:hidden }
#rs-split div { height:100%; background:var(--left); border-right:2px solid var(--surface-1) }
#rs-chart { width:100%; display:block; height:96px; margin-top:12px }
#rs-seek { width:100%; margin:0; height:32px; cursor:pointer; accent-color:var(--left) }
#rs-rounds { display:flex; gap:4px }
#rs-rounds button { padding:8px; min-width:44px }
#rs-detail { display:grid; grid-template-columns:1fr 1fr; gap:32px; margin:24px 0 12px }
#rs-detail td:last-child { text-align:right }
#rs-detail th { text-align:center }
#rs-detail td { width:24%; font-weight:650 }
#rs-detail h2 { padding-bottom:8px }
#rs-risk { margin-top:16px; padding:12px 0; border-block:1px solid var(--grid) }
#rs-risk b { margin-left:4px }
#ringside .rs-key { width:10px; height:10px; display:inline-block; border-radius:50%; vertical-align:1px }
@media(max-width:640px){
 #rs-detail { grid-template-columns:1fr; gap:16px }
 #rs-board h2 { font-size:15px }
 #rs-board { gap:4px }
 #rs-board div { min-width:0 }
 #rs-clock { font-size:15px }
 #rs-rounds { width:100% }
 #rs-rounds button { flex:1 }
 #ringside .rs-row { gap:8px }
 #rs-choice { width:100% }
}
</style>
<section id="ringside" aria-label="Historical fight replay">
<div class="rs-row">
  <h1>Ringside</h1>
  <select id="rs-choice" aria-label="Choose a past fight"></select>
</div>
<div class="card">
  <div class="rs-row note"><span id="rs-date">Historical replay</span><span id="rs-basis"></span></div>
  <div id="rs-board">
    <div><h2><i class="rs-key" style="background:var(--left)"></i> <span id="rs-a"></span></h2>
      <strong id="rs-pa"></strong></div>
    <div id="rs-clock"></div>
    <div><h2><span id="rs-b"></span> <i class="rs-key" style="background:var(--right)"></i></h2>
      <strong id="rs-pb"></strong></div>
  </div>
  <div id="rs-split"><div></div></div>
  <svg id="rs-chart" viewBox="0 0 1000 100" preserveAspectRatio="none" role="img"
      aria-label="Win probabilities up to the replay cursor. Dashed center line marks fifty percent.">
    <path d="M0 50H1000" stroke="var(--axis)" stroke-dasharray="6 6"/>
    <path id="rs-line-a" stroke="var(--left)" stroke-width="3" fill="none"/>
    <path id="rs-line-b" stroke="var(--right)" stroke-width="3" fill="none"/>
    <path id="rs-now" stroke="currentColor" stroke-width="2"/>
  </svg>
  <input id="rs-seek" type="range" min="0" value="0" aria-label="Seek through replay">
  <div class="rs-row">
    <button id="rs-play" type="button">Play</button>
    <span class="note" id="rs-time"></span>
    <select id="rs-speed" aria-label="Playback speed">
      <option value="1">1×</option><option value="10">10×</option><option value="30" selected>30×</option>
    </select>
    <div id="rs-rounds" role="group" aria-label="Jump to round"></div>
  </div>
  <div class="rs-row" id="rs-risk">
    <span>Submission in 60s <b id="rs-sub"></b></span>
    <span>Any finish in 60s <b id="rs-finish"></b></span>
    <span>Submission by end <b id="rs-eventual"></b></span>
  </div>
  <div id="rs-detail">
    <div><h2>Fight totals</h2><table aria-label="Cumulative statistics by fighter"><tbody id="rs-stats"></tbody></table></div>
    <div><h2>Win by method</h2><table aria-label="Joint method probabilities by fighter"><tbody id="rs-method"></tbody></table>
      <p class="note" id="rs-round-risk"></p></div>
  </div>
  <p class="note">The lines track win probability. Replay controls show the recorded length and rounds reached. Round totals and method forecasts update when the next
  round begins. Short-term risks use active seconds and ESPN events. Timing follows archived play clocks,
  so publication delays are unknown.</p>
</div>
<noscript>Enable JavaScript to play this historical replay.</noscript>
</section>
"""

SCRIPTS = """<script>
(() => {
  const el = id => document.getElementById('rs-' + id);
  const set = (id, v) => { el(id).textContent = v; };
  const fights = JSON.parse(document.getElementById('fight-data').textContent);
  const pct = p => p == null ? '—' : (100*p).toFixed(1)+'%';
  const clock = s => Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
  const seek = el('seek'), choice = el('choice');
  let frames, timer, index;
  function rows(id, entries) {
    el(id).replaceChildren();
    for (const [a, label, b] of entries) {
      const tr = el(id).insertRow();
      tr.insertCell().textContent = a;
      const heading = document.createElement('th');
      heading.scope = 'row';
      heading.textContent = label;
      tr.append(heading);
      tr.insertCell().textContent = b;
    }
  }
  function stop() {
    clearTimeout(timer);
    timer = null;
    set('play', index === frames.length-1 ? 'Restart' : 'Play');
  }
  function render(i) {
    index = i;
    const {offset,n,seconds,phase,through,stats,p,mass,risk,model} = frames[i];
    const duration = frames.at(-1).offset;
    seek.value = i;
    seek.setAttribute('aria-valuetext', clock(offset)+' elapsed, round '+n);
    set('time',clock(offset)+' / '+clock(duration));
    set('clock','R'+n+' · '+clock(Math.max(0,n*300-seconds)));
    const status = document.createElement('small');
    status.className = 'note';
    status.textContent = phase;
    el('clock').append(status);
    set('basis',phase==='Ended' ? 'Final forecast before the bell' : through ? 'Win forecast after R'+through+(model==='shipped' ? ' · earlier model' : '') : 'Pre-fight Elo');
    set('pa',pct(p.a));
    set('pb',pct(p.b));
    el('split').firstElementChild.style.width = 100*p.a+'%';
    const x = t => 1000*t/duration;
    for (const side of ['a','b']) {
      let path = 'M0 '+(100-100*frames[0].p[side]);
      for (let j=1;j<=i;j++) {
        if (frames[j].through !== frames[j-1].through)
          path += 'H'+x(frames[j].offset)+'V'+(100-100*frames[j].p[side]);
      }
      el('line-'+side).setAttribute('d', path+'H'+x(offset));
    }
    el('now').setAttribute('d','M'+x(offset)+' 0v100');
    [...el('rounds').children].forEach((button,j) => button.setAttribute('aria-current',String(j+1===n)));
    set('sub',pct(risk.submission60));
    set('finish',pct(risk.finish60));
    set('eventual',pct(risk.submission));
    const stat = (k,name,fmt=String) => [stats?fmt(stats[0][k]):'—',name,stats?fmt(stats[1][k]):'—'];
    rows('stats',[stat(1,'Significant strikes'),stat(3,'Takedowns'),stat(5,'Submission attempts'),stat(6,'Control',clock)]);
    rows('method',[['ko','KO / TKO'],['sub','Submission'],['decision','Decision']].map(
      ([k,name]) => [pct(p['a_'+k]),name,pct(p['b_'+k])]));
    set('round-risk',phase==='Ended' ? 'Replay complete' : through ? 'Finish by round · '+Object.entries(mass).map(([r,v])=>'R'+r+' '+pct(v)).join(' · ')
                              : 'Waiting for the first complete round');
    if (i === frames.length-1 || !timer) stop();
  }
  function advance() {
    set('play','Pause');
    timer = setTimeout(() => {
      render(index+1);
      if (timer) advance();
    }, 1000*(frames[index+1].offset-frames[index].offset)/Number(el('speed').value));
  }
  function jump(i) { stop(); render(i); }
  function load() {
    const fight = fights[choice.selectedIndex];
    frames = fight.frames;
    seek.max = frames.length-1;
    set('date','Replay · '+fight.day+' · '+fight.total+' rounds scheduled');
    set('a',fight.names[0]);
    set('b',fight.names[1]);
    el('rounds').replaceChildren();
    frames.forEach((f,i) => {
      if (i && f.n===frames[i-1].n) return;
      const button = document.createElement('button');
      button.textContent = 'R'+f.n;
      button.onclick = () => jump(i);
      el('rounds').append(button);
    });
    jump(Math.max(0,frames.findIndex(f => f.through===1)));
  }
  fights.forEach(f => choice.add(new Option(f.names.join(' vs '))));
  choice.onchange = load;
  seek.oninput = () => jump(Number(seek.value));
  el('speed').onchange = () => { if (timer) { stop(); advance(); } };
  el('play').onclick = () => {
    if (timer) return stop();
    if (index===frames.length-1) render(0);
    advance();
  };
  load();
})();
</script>"""
