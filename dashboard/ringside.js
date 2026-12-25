"use strict";
const $ = id => document.getElementById(id);
function setText(el, text) { if (el.textContent !== text) el.textContent = text; } // a live region only hears real changes
const show = (id, text) => setText($(id), text);
const pct = x => x == null ? "—" : (100*x).toFixed(1)+"%";
const cents = x => x == null ? "—" : Math.round(100*x)+"¢";
const signed = (x, unit) => x == null ? "—" : (x > 0 ? "+" : x < 0 ? "−" : "")+Math.abs(x).toFixed(unit === "¢" ? 0 : 1)+unit;
const mmss = s => Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0");
const money = x => (x < 0 ? "−$" : "$")+Math.abs(x).toFixed(2);
const KIND = {"round start":"Start","round end":"End","takedown":"Takedown","takedown attempt":"TD attempt",
  "knockdown":"Knockdown","submission attempt":"Sub attempt","reversal":"Reversal"};
const TYPES = ["Rear naked choke","Guillotine","Armbar","Triangle","Other"];
let timelineRetry=0, offset=0, playing=false, busy=false, lastTick=performance.now(), recent=false, swapped=false;
let hashed=false, d=null, line=[], moves=[], events=[], duration=0, livePoints=[];
let fighter="a", typeIndex=0, marks=[];
const noteEl=document.querySelector("output");
let noteTimer;
function say(text){setText(noteEl,text);clearTimeout(noteTimer);noteTimer=setTimeout(()=>setText(noteEl,""),3000);}

function tag(){ // name markers follow shorts: dark = circle + accent, white = square
  const dark=swapped?1:0, names=d?d.names:["Fighter A","Fighter B"];
  document.querySelectorAll("[data-n]").forEach(el=>{
    const i=Number(el.dataset.n);el.textContent=names[i];
    if(el.tagName==="B"||el.tagName==="STRONG")el.className=i===dark?"dot":"box";
  });
  $("shorts").replaceChildren(...[dark,1-dark].map((i,k)=>{
    const b=document.createElement("b");b.className=k?"box":"dot";b.textContent=names[i];
    const s=document.createElement("span");s.append(b,k?" white shorts":" dark shorts · assumed, press S to swap");return s;}));
}
function cell(tr,tagName,text){const c=document.createElement(tagName);c.textContent=text;tr.append(c);}

function mom(points,i){ // win chance now minus 60 active seconds earlier, null until 60 active seconds exist
  const now=points[i];
  for(let j=i;j>=0;j--)if(points[j].s<=now.s-60)return now.p-points[j].p;
  return null;
}
function points(){return d.replay?line:livePoints;}
function renderPlot(){
  const pts=points().filter(p=>p.o<=(d.replay?offset:Infinity));
  const total=d.replay?duration:Math.max(60,pts.at(-1)?.o||0);
  const lo=recent?Math.max(0,(d.replay?offset:total)-120):0, hi=recent?lo+120:total;
  const at=[];pts.forEach((p,i)=>{if(p.o>=lo&&p.o<=hi)at.push(i);});
  const vis=at.map(i=>pts[i]);
  const x=p=>1000*(p.o-lo)/(hi-lo||1);
  const mv=at.map(i=>mom(pts,i));
  const scale=Math.max(10,Math.ceil(Math.max(0,...mv.map(v=>Math.abs((v??0)*100)))/5)*5);
  const path=(arr,f)=>arr.reduce((s,[p,v])=>v==null?s:s+(s?"L":"M")+x(p).toFixed(1)+" "+f(v).toFixed(1),"");
  $("changeline").setAttribute("d",path(vis.map((p,i)=>[p,mv[i]]),v=>50-50*v*100/scale));
  show("ym1","+"+scale);show("ym2","−"+scale);
  const prices=vis.map(p=>p.mid).filter(v=>v!=null),buys=vis.map(p=>p.buy).filter(v=>v!=null);
  const all=[...prices.map(v=>100*v),...buys];
  if(all.length){
    const top=Math.ceil(Math.max(...all)/5)*5+5,bot=Math.max(0,Math.floor(Math.min(...all)/5)*5-5);
    const y=v=>99-98*(v-bot)/(top-bot||1);
    $("priceline").setAttribute("d",path(vis.map(p=>[p,p.mid==null?null:100*p.mid]),y));
    $("buyline").setAttribute("d",path(vis.map(p=>[p,p.buy]),y));
    show("yp1",top+"¢");show("yp0",Math.round((top+bot)/2)+"¢");show("yp2",bot+"¢");
  }else{
    for(const id of ["priceline","buyline"])$(id).setAttribute("d","");
    for(const id of ["yp1","yp0","yp2"])show(id,"—");
  }
  const now=d.replay?offset:total;
  $("nowline").setAttribute("d","M"+(1000*(now-lo)/(hi-lo||1)).toFixed(1)+" 0V100");
  drawCursor(lo,hi);
  const lanes=[-1,-1,-1];
  $("events").replaceChildren(...(d.replay?[...events.filter(e=>e.o<=offset),...moves.filter(e=>e.o<=offset)]:[])
    .filter(e=>e.o>=lo&&e.o<=hi).sort((a,b)=>a.o-b.o).flatMap(e=>{
      const at=100*(e.o-lo)/(hi-lo||1),lane=lanes.findIndex(end=>end<at-(e.text.length*.5+1));
      if(lane<0)return [];
      lanes[lane]=at+e.text.length*.5;
      const s=document.createElement("span");s.style.left=at.toFixed(1)+"%";s.style.top=lane*20+"px";
      s.textContent=e.text;s.title=e.when;return [s];}));
  show("chartnote",d.replay?"Win chance changes only when a round's stats arrive. Momentum from video is not trained yet. Click the plot to jump.":
    "Live: built from this page's polls since it opened. No video momentum yet.");
}
function deriveTimeline(t){
  line=t.points;duration=line.at(-1)?.o||0;
  events=t.events.filter(e=>KIND[e.k]).map(e=>({o:e.o,text:KIND[e.k]||e.k,when:"R"+e.n+" "+mmss(Math.max(0,e.n*300-e.s))}));
  moves=[];let last=-1e9;
  line.forEach((p,i)=>{
    const old=line.slice(0,i).findLast(q=>q.o<=p.o-60);
    if(p.mid==null||!old||old.mid==null||Math.abs(p.mid-old.mid)<.03||p.o-last<60)return;
    last=p.o;moves.push({o:p.o,text:"Price "+signed((p.mid-old.mid)*100,"¢"),when:"R"+p.n});
  });
}

function renderMarket(m){
  const body=$("kalshi");body.replaceChildren();
  for(const i of [0,1]){
    const q=m[i?"b":"a"],tr=document.createElement("tr");
    cell(tr,"th",d.names[i]);
    cell(tr,"td",q?cents(q.mid):"—");cell(tr,"td",q?Math.round(q.bid*100)+" / "+Math.round(q.ask*100)+"¢":"—");
    cell(tr,"td",q?signed(q.change60==null?null:q.change60*100,"¢"):"—");
    for(const kind of ["ko","sub"]){const w=d.method?.[i?"b":"a"]?.[kind];cell(tr,"td",w?.bid!=null?Math.round(w.bid*100)+" / "+Math.round(w.ask*100)+"¢":w?.reason||"not read in live mode");}
    body.append(tr);
    setText(document.querySelector('[data-market="'+i+'"]'),q?"Kalshi "+cents(q.mid):"No Kalshi price");
  }
  show("kalshinote",(Object.keys(m).length?"Market data is for comparison only. It never feeds the model.":
    "No Kalshi quotes at this moment (missing, stale or suspended). Everything else keeps running.")+(d.method?.note?" · "+d.method.note:""));
}
function renderPaper(){
  const a=d.paper;
  if(!a)return show("account","Paper ledger off · start the server with a paper directory");
  const held=a.positions.map(p=>p.qty+" "+d.names[p.side==="a"?0:1]+" at "+cents(p.avg)+(p.bid==null?" (no quote)":" · bid "+cents(p.bid))).join(" · ")||"Flat";
  show("account",held+" · Fees "+money(a.fees)+" · "+(a.settled?"Final session P&L ":"Session ")+money(a.pnl)+" · Ledger "+a.session);
  const body=$("trades");body.replaceChildren();
  if(!a.trades.length){const tr=document.createElement("tr");cell(tr,"td","");cell(tr,"td","No paper trades yet");cell(tr,"td","Buy from the Kalshi table to open one");body.append(tr);}
  for(const t of a.trades){
    const tr=document.createElement("tr");
    [t.clock,(t.action==="buy"?"Buy ":t.action==="settle"?"Settled ":"Sell ")+t.qty+" "+d.names[t.side==="a"?0:1]+" · "+cents(t.price)+" · fee "+money(t.fee),t.reason.text].forEach(x=>cell(tr,"td",x));
    body.append(tr);
  }
}
function rewound(to){ // a jump back starts a fresh ledger session on the server
  if(d?.replay&&to<offset-1)fetch("/paper/rewind",{method:"POST",body:JSON.stringify({o:Math.floor(to)})}).then(r=>r.json()).then(r=>{if(!r.error){d.paper=r;renderPaper();}}).catch(()=>{});
}
let paperBusy=false;  // one ledger post at a time: a double key press must not buy twice
async function paperPost(path,body){
  if(paperBusy)return;
  paperBusy=true;
  try{
    const r=await (await fetch(path,{method:"POST",body:JSON.stringify({...body,o:Math.floor(offset)})})).json();
    if(r.error)return say(r.error);
    d.paper=r;renderPaper();return true;
  }catch{say("Could not reach the paper ledger");}
  finally{paperBusy=false;}
}
async function buy(list){
  if(!d||d.review)return;
  const row=d[list]?.[0];
  if(!row)return say(list==="value"?"No pick clears the 5-point edge right now":"No most-likely pick right now");
  if(await paperPost("/paper/buy",{side:row.side,list,qty:10}))say("Paper buy filled at the ask");
}
async function sellAll(){
  if(paperBusy)return say("Sell-all blocked while a paper order is pending. Try again once it finishes.");
  if(!d?.paper?.positions.length)return say("No open paper positions");
  if(await paperPost("/paper/sellall",{}))say("Paper positions closed at the bid");
}
function clockText(){return "R"+d.n+" "+mmss(Math.max(0,d.n*300-d.seconds));}
function renderWhy(){
  const box=$("why");box.replaceChildren();
  const now=d.replay?offset:0,items=[...events,...moves].filter(e=>e.o<=now&&!e.text.match(/^(Start|End)$/)).sort((a,b)=>b.o-a.o).slice(0,5);
  if(!items.length){const p=document.createElement("p");p.textContent=d.replay?"Nothing notable yet.":"Events are available in replay only.";return box.append(p);}
  for(const e of items){
    const p=document.createElement("p"),mid=line.filter(q=>q.mid!=null),after=mid.findLast(q=>q.o<=offset),at=mid.findLast(q=>q.o<=e.o);
    const move=after&&at&&after.o>at.o?" · price since "+signed((after.mid-at.mid)*100,"¢"):"";
    p.textContent=e.when+" · "+e.text+move;box.append(p);
  }
}
let delayInfo=null, delaying=false;
async function loadDelays(){
  const list=marks.filter(m=>m.market);
  if(!d?.replay||!list.length){delayInfo=null;return;}
  if(delaying)return;
  delaying=true;
  try{
    const got=await (await fetch("/delay",{method:"POST",body:JSON.stringify({marks:list.map(m=>m.o),o:offset}),signal:AbortSignal.timeout(5000)})).json();
    if(Array.isArray(got.rows)&&got.rows.length===list.length)list.forEach((m,i)=>{m.delay=got.rows[i].delay;m.why=got.rows[i].reason;});
    delayInfo=got;
  }catch{delayInfo=null;}
  finally{delaying=false;}
}
function renderMarks(){
  const m=marks.at(-1);
  if(!m)return show("mark","No marks yet. Marks save with a loaded video, otherwise they stay in this session.");
  const thr=delayInfo?Math.round(delayInfo.threshold*100):2,list=marks.filter(x=>x.market);
  const med=delayInfo?.median!=null?" · median delay "+Math.round(delayInfo.median)+"s over "+list.filter(x=>x.delay!=null).length+" of "+list.length+" marks (price move of "+thr+"¢ or more, measured on this replay)":"";
  show("mark",m.text+(m.market?(m.delay!=null?" → price moved "+thr+"¢+ after "+Math.round(m.delay)+"s":" · "+(m.why||"waiting for a price move")):"")+med);
}

// Which model made the win forecast. Older recordings carry no `model`, so they keep the plain line.
function renderBasis(){
  const m=d.model,history=" · Elo "+d.history.join(" / ");
  if(!m)return show("basis",(d.through?"Win forecast after R"+d.through:"Pre-fight Elo")+history);
  const flag=document.createElement("span");flag.className="attention";
  flag.textContent=m.why&&m.why!=="no completed round"?" · "+(m.winner==="shipped"?"Earlier model: ":"")+m.why:"";
  const day=m.history_through?" · History through "+new Date(m.history_through).toLocaleDateString("en-GB",{day:"numeric",month:"short",year:"numeric",timeZone:"UTC"}):"";
  $("basis").replaceChildren("Win forecast · "+(m.winner==="elo"?"Pre-fight Elo":"After round "+d.through),flag,history+day);
}

function render(next){
  d=next;
  if(d.review){
    document.body.classList.add("review");
    show("mode","Review");show("round","Video review · "+d.fight);show("clock","—");
    show("notice","No forecasts or picks in review mode");show("ages","");tag();
    for(const i of [0,1])setText(document.querySelector('[data-market="'+i+'"]'),"");
    return;
  }
  const dur=d.duration;
  if(d.replay&&dur&&dur!==duration)duration=dur;
  const {names,p,stats,risk,ages,vision}=d;
  tag();
  show("mode",d.replay?"Replay":"Live");
  show("clock",d.phase==="Active"?mmss(Math.max(0,d.n*300-d.seconds)):d.phase);
  const out=d.outcome&&d.phase==="Ended"?" · Result: "+names[d.outcome.winner==="a"?0:1]+" won"+(d.outcome.method?" by "+{ko:"KO/TKO",sub:"submission",decision:"decision"}[d.outcome.method]:""):"";
  show("round",names[0]+" vs "+names[1]+" · "+d.day+" · "+(d.replay?"Replay clock · ":"")+"Round "+Math.max(d.n,1)+" of "+d.total+out);
  $("round").title="Fight "+d.fight;
  $("transport").hidden=!d.replay;
  if(d.phase==="Ended")pause();
  const feeds=d.replay?["Last play","Kalshi","Round stats"]:["ESPN","Last play","Stats A","Stats B","Kalshi"];
  show("ages",[(video.hidden?"Video none":"Video "+(fps||"—")+" fps"),...feeds.map(k=>k+" "+(d.errors[k]?"unavailable":ages[k]==null?"—":
    ages[k]+"s"+(d.replay&&k==="Kalshi"?" in replay time":"")+(!d.replay&&k!=="Last play"&&ages[k]>5?" stale":"")+(d.latency[k]!=null?" ("+d.latency[k]+" ms)":"")))].join(" · "));
  const trained=vision.available&&vision.trained;
  const untrained=vision.available?[!vision.position_trained&&"position",!vision.submission_attempt&&"submission read"].filter(Boolean):["all video stages"];
  const warnings=(vision.reasons||[]).filter(r=>r!=="Untrained placeholder");
  show("notice","Win chances: round model, trained · "+(trained&&!untrained.length?"video models trained":"video models not trained: "+(untrained.join(", ")||"fight state")+" (no effect on win chances)")+(warnings.length?" · "+warnings.join(" · "):""));
  renderBasis();
  show("pa",pct(p.a));show("pb",pct(p.b));$("split").style.width=p.a*100+"%";
  $("splitbar").setAttribute("aria-label","Win split "+pct(p.a)+" to "+pct(p.b));
  // momentum: change in the win split over 60 active seconds, from the same series as the plot
  if(!d.replay)livePoints.push({o:livePoints.length?livePoints.at(-1).o+1:0,s:d.seconds,n:d.n,p:p.a,mid:d.market.a?.mid??null,buy:null});
  const pts=points().filter(q=>q.o<=(d.replay?offset:Infinity)),mo=pts.length?mom(pts,pts.length-1):null;
  show("ma",mo==null?"waiting for 60 s of fight":signed(mo*100,"")+" pp / 60s");show("mb",mo==null?"waiting for 60 s of fight":signed(-mo*100,"")+" pp / 60s");
  for(const [id,sign] of [["mba",1],["mbb",-1]]){const e=$(id),v=mo==null?0:mo*sign;
    e.style.width=Math.min(30,Math.abs(v)*300)+"%";e.style.left=v>=0?"50%":(50-Math.min(30,Math.abs(v)*300))+"%";}
  show("position",vision.available?(vision.position_trained?"Position · "+vision.position+" · "+pct(vision.position_confidence)+(vision.top==null?"":" · Control: "+names[vision.top]):"Position · not trained yet"):"Vision stages unavailable");
  $("stats").replaceChildren();
  const row=(a,name,b)=>{const tr=document.createElement("tr");cell(tr,"td",a);cell(tr,"th",name);cell(tr,"td",b);$("stats").append(tr);};
  for(const [i,name] of [[1,"Sig. strikes"],[3,"Takedowns"],[6,"Control (s)"],[5,"Sub attempts"]])
    row(stats?.[0][i]??"—",name,stats?.[1][i]??"—");
  for(const [k,name] of [["sub","Win by submission"],["ko","Win by KO/TKO"],["decision","Win by decision"]])
    row(pct(p["a_"+k]),name,pct(p["b_"+k]));
  const attempt=vision.available&&vision.submission_attempt;
  show("forecasttag",attempt?"video model trained":"video model not trained yet");
  show("sub0",attempt?names[0]+" "+pct(attempt[0]):names[0]+" —");show("sub1",attempt?names[1]+" "+pct(attempt[1]):names[1]+" —");
  show("risk","Events model · submission in 60s "+pct(risk.submission60)+" · any finish in 60s "+pct(risk.finish60)+
    " · submission by end "+pct(risk.submission)+" · round finish "+(Object.entries(d.mass).map(([k,v])=>"R"+k+" "+pct(v)).join(" / ")||"pending"));
  renderMarket(d.market);
  for(const id of ["likely","value"]){
    $(id).replaceChildren();
    if(!d[id].length){const li=document.createElement("li");li.textContent="No pick · "+(d.reason||"below minimum net margin");$(id).append(li);}
    for(const q of d[id]){
      const li=document.createElement("li");
      li.textContent=names[q.side==="a"?0:1]+" win · "+pct(q.p)+" model · "+(q.ask*100).toFixed(0)+"¢ ask · "+(100*q.fee).toFixed(0)+"¢ fee · "+
        signed(q.edge*100,"")+" pts net · "+q.age+"s old · "+(q.edge<0?"overpriced":q.edge<.05?"thin margin":"clears 5-point threshold");
      $(id).append(li);
    }
  }
  renderPaper();renderWhy();renderMarks();renderPlot();
}
setInterval(()=>loadDelays().then(()=>d&&!d.review&&renderMarks()),2000);

function pause(){playing=false;show("play","Play");}
function toggle(){if(!d?.replay)return say("Live feed is always running");playing=!playing;lastTick=performance.now();show("play",playing?"Pause":"Play");}
async function update(){
  if(busy)return;
  busy=true;
  const now=performance.now();
  if(playing)offset=Math.min(duration||Infinity,offset+(now-lastTick)*Number($("speed").value)/1000);
  lastTick=now;
  try{
    if(!line.length&&(d===null||d.replay)&&now>=timelineRetry){
      timelineRetry=now+30000; // an empty or failed fetch is retried every 30 s, not every tick
      const r=await fetch("/timeline",{signal:AbortSignal.timeout(20000)});
      if(r.ok)deriveTimeline(await r.json());
    }
    const settle=duration>0&&offset>=duration;
    const o=settle?Math.ceil(offset):Math.floor(offset);
    render(await (await fetch("/state?"+o,{method:settle?"POST":"GET",signal:AbortSignal.timeout(2500)})).json());
    if(!hashed&&d?.replay&&line.length){hashed=true;applyHash();}
  }catch{show("notice","Monitor disconnected · showing the last good frame");for(const id of ["likely","value"])show(id,"No pick · disconnected");}
  finally{busy=false;}
}
$("reset").onclick=()=>{pause();rewound(0);offset=0;update();syncHash();};
$("forward").onclick=()=>{offset+=60;update();syncHash();};
$("full").onclick=()=>setRange(false);$("recent").onclick=()=>setRange(true);
function setRange(r){recent=r;$("recent").setAttribute("aria-pressed",String(r));$("full").setAttribute("aria-pressed",String(!r));if(d&&!d.review)renderPlot();}
function jump(to){rewound(to);offset=to;update();syncHash();}
// Shareable moment: #t=R1-2:30 (round, clock remaining) or #t=150 (fight seconds); anything else is ignored.
function parseMoment(h){
  const m=/^#t=(?:R([1-5])-(\d{1,2}):([0-5]\d)|(\d+(?:\.\d+)?))$/i.exec(h||"");
  if(!m)return null;
  if(m[4]!==undefined)return Number(m[4]);
  const left=Number(m[2])*60+Number(m[3]);
  return left>300?null:Number(m[1])*300-left;
}
function warp(from,to,v){ // line is sorted in both o and s, so one interpolation serves both directions
  const i=line.findLastIndex(p=>p[from]<=v);
  if(i<0)return line.length?0:null;
  const a=line[i],b=line[i+1];
  return b&&b[from]>a[from]?a[to]+(b[to]-a[to])*(v-a[from])/(b[from]-a[from]):a[to];
}
function syncHash(){
  const s=warp("o","s",offset);
  if(s==null||!d?.replay)return;
  const n=Math.min(5,Math.max(1,Math.ceil(s/300))),left=Math.max(0,n*300-s);
  history.replaceState(null,"","#t=R"+n+"-"+mmss(left));
}
// A link naming a round with no samples, or a time past the last sample, is ignored rather than clamped to the end
function inReplay(s){
  const round=/^#t=R(\d)/i.exec(location.hash)?.[1];
  return s<=line.at(-1)?.s&&(!round||line.some(p=>p.n===Number(round)));
}
function applyHash(){
  const s=parseMoment(location.hash),o=s==null||!d?.replay||!inReplay(s)?null:warp("s","o",s);
  if(o!=null)jump(Math.min(duration||o,o));
}
addEventListener("hashchange",applyHash);
$("plot").onclick=e=>{
  if(!d?.replay||!duration)return;
  const box=e.currentTarget.getBoundingClientRect(),f=(e.clientX-box.left)/box.width;
  const to=recent?Math.max(0,offset-120)+120*f:duration*f;
  jump(to);
  e.currentTarget.focus();if(cur==null)moveCursor(Math.min(to,duration)); // a mouse click is not :focus-visible, so the cursor is set here
};
// Keyboard cursor: only while the plot has focus, so page shortcuts are untouched.
let cur=null;
const latest=()=>d?.replay?offset:(livePoints.at(-1)?.o||0);
function curSummary(){
  const pts=points().filter(p=>p.o<=Math.min(cur,latest()));
  if(!pts.length)return "no data yet";
  const p=pts.at(-1),mo=mom(pts,pts.length-1),at="R"+p.n+" "+mmss(Math.max(0,p.n*300-p.s));
  if(cur>latest())return "after the replay position, not played yet";
  return at+", "+(mo==null?"no 60 s change yet":d.names[mo<0?1:0]+" "+signed(Math.abs(mo)*100,"")+" pp over 60 s");
}
function drawCursor(lo,hi){
  const el=$("plot");
  if(cur==null||!d){$("curline").setAttribute("d","");return;}
  cur=Math.max(0,Math.min(cur,d.replay?duration:latest()));
  $("curline").setAttribute("d","M"+Math.max(0,Math.min(1000,1000*(cur-lo)/(hi-lo||1))).toFixed(1)+" 0V100");
  el.setAttribute("aria-valuemax",d.replay?duration:latest());el.setAttribute("aria-valuenow",Math.round(cur));
}
function moveCursor(to){cur=to;if(d)renderPlot();show("plotcur",curSummary());}
$("plot").addEventListener("focus",e=>{if(cur==null&&d&&e.target.matches(":focus-visible"))moveCursor(latest());});
$("plot").addEventListener("blur",()=>{cur=null;show("plotcur","");if(d)renderPlot();});
$("plot").addEventListener("keydown",e=>{
  if(e.ctrlKey||e.altKey||e.metaKey||cur==null||!d)return;
  const step=e.shiftKey?60:5,to={ArrowLeft:cur-step,ArrowRight:cur+step,Home:0,End:latest()}[e.key];
  if(to!==undefined){e.preventDefault();e.stopPropagation();moveCursor(Math.max(0,Math.min(to,d.replay?duration:latest())));}
  else if(e.key==="Enter"){e.preventDefault();e.stopPropagation();if(d.replay&&duration)jump(cur);}
});
show("chartnote","Loading the plot…");
update();setInterval(update,1000);

// Video: local file or camera, only ever read by this page
const video=$("video"), canvas=document.createElement("canvas");
const session=crypto.randomUUID();
let readyAt=Infinity, pose=null, name="", serial=0, pending=false, lastFrame=null, lastMediaTime=-1, fps=0, frames=0, lastSeen=null, busyBug=false;
function stop(){
  serial++;pose=null;drawPose();show("posenote",""); name=""; lastFrame=null;lastMediaTime=-1;fps=0;
  lastSeen=null;show("graphic","Graphic · not read yet");show("audio","Audio · not read yet");
  video.srcObject?.getTracks().forEach(t=>t.stop());
  video.srcObject=null;
  if(video.src)URL.revokeObjectURL(video.src);
  video.removeAttribute("src");video.load();video.hidden=true;$("empty").hidden=false;$("stop").hidden=true;
  show("frame","Video missing");show("source","No video loaded. Choose authorized footage. Video never affects odds or forecasts.");show("signal","");
}
$("stop").onclick=stop;
async function loadPose(file){
  pose=null;show("posenote","Looking for stored pose…");
  try{
    const r=await (await fetch("/pose?"+encodeURIComponent(file),{signal:AbortSignal.timeout(8000)})).json();
    if(name!==file)return;
    pose=r.rows.length?r:null;
    show("posenote",pose?"Pose from stored samples · one per second":r.missing||"No pose for this video");
  }catch{show("posenote","No pose for this video");}
}
const EDGES=[[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
function drawPose(){
  const c=$("pose"),g=c.getContext("2d"),w=c.clientWidth,h=c.clientHeight;
  if(c.width!==w||c.height!==h){c.width=w;c.height=h;}
  g.clearRect(0,0,w,h);
  if(!pose||video.hidden||!video.videoWidth)return;
  const row=pose.rows.findLast(r=>r.t<=video.currentTime);
  if(!row||video.currentTime-row.t>1.5){show("posenote","No pose sample near this moment");return;}
  show("posenote","Pose sample at "+mmss(row.t)+" · "+pose.rows.length+" samples");
  const k=Math.min(w/video.videoWidth,h/video.videoHeight),ox=(w-video.videoWidth*k)/2,oy=(h-video.videoHeight*k)/2;
  const [pw,ph]=pose.size||[video.videoWidth,video.videoHeight],sx=video.videoWidth*k/pw,sy=video.videoHeight*k/ph;
  const X=x=>ox+x*sx,Y=y=>oy+y*sy,ink=getComputedStyle(document.body).getPropertyValue("--ink"),dark=swapped?1:0;
  if(row.contact){
    const [x,y,bw,bh]=row.contact;
    g.setLineDash([8,5]);g.lineWidth=3;g.strokeStyle=getComputedStyle(document.body).getPropertyValue("--stone");
    g.strokeRect(X(x),Y(y),bw*sx,bh*sy);g.setLineDash([]);
    g.fillStyle=g.strokeStyle;g.font="700 14px Arial";g.fillText("Contact · one shared region",X(x),Y(y)-6);
  }
  row.bodies.forEach((j,i)=>{
    if(!j)return; // lost bodies are never drawn
    g.strokeStyle=i===dark?"#ff6684":"#fff";g.fillStyle=g.strokeStyle;
    for(const [pass,width] of [[ink,7],[g.strokeStyle,3]]){
      g.strokeStyle=pass;g.lineWidth=width;g.beginPath();
      for(const [a,b] of EDGES)if(Math.min(j[a][2],j[b][2])>.3){g.moveTo(X(j[a][0]),Y(j[a][1]));g.lineTo(X(j[b][0]),Y(j[b][1]));}
      g.stroke();
    }
    for(const p of j)if(p[2]>.3){ // circles for the dark shorts, squares for white: readable without colour
      g.fillStyle=i===dark?"#ff6684":"#fff";g.beginPath();
      if(i===dark)g.arc(X(p[0]),Y(p[1]),4,0,7);else g.rect(X(p[0])-4,Y(p[1])-4,8,8);
      g.fill();
    }
  });
}
setInterval(drawPose,100);
function start(label){video.hidden=false;$("empty").hidden=true;$("stop").hidden=false;show("source",label);show("frame","Video loaded");}
$("file").onchange=()=>{
  const file=$("file").files[0];if(!file)return;
  stop();name=file.name;video.src=URL.createObjectURL(file);start(name);$("file").value="";loadPose(name);
};
$("camera").onclick=async()=>{
  stop();
  const id=serial;
  try{
    const stream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
    if(id!==serial){stream.getTracks().forEach(t=>t.stop());return;} // a newer choice won while the camera was starting
    video.srcObject=stream;
    video.srcObject.getVideoTracks()[0].onended=()=>{stop();show("source","Camera disconnected");};
    name="camera-"+Date.now()+".mp4";show("posenote","No pose for this video");start("Not recording. Save matching footage separately as data/videos/"+name);
    await video.play();
  }catch{if(id===serial){stop();show("source","Camera unavailable");}}
};
video.onseeking=()=>{serial++;lastFrame=null;show("signal","");show("frame","Seeking");};
video.onseeked=()=>{readyAt=performance.now();show("frame","Play to analyze");};
video.addEventListener("loadeddata",()=>{readyAt=performance.now();});
video.addEventListener("emptied",()=>{readyAt=Infinity;});
video.onpause=()=>{show("signal","");serial++;};
video.onerror=()=>{if(video.src||video.srcObject){show("frame","Video unavailable");show("signal","This browser cannot decode that file");}};
if("requestVideoFrameCallback" in video){
  const tick=()=>{frames++;video.requestVideoFrameCallback(tick);};video.requestVideoFrameCallback(tick);
}
setInterval(()=>{fps=frames;frames=0;},1000);
setInterval(async()=>{
  const begin=performance.now(), id=serial;
  if(lastFrame!==null){
    show("frame",((begin-lastFrame)/1000).toFixed(1)+"s since frame");
    if(begin-lastFrame>3000)show("signal","Stale video · no current signal");
  }
  if(pending||!name||video.paused||video.readyState<2||video.currentTime===lastMediaTime)return;
  pending=true;
  try{
    const t=video.currentTime;lastMediaTime=t;
    canvas.width=384; canvas.height=Math.round(video.videoHeight*384/video.videoWidth);
    canvas.getContext("2d").drawImage(video,0,0,canvas.width,canvas.height);
    const body=await new Promise(resolve=>canvas.toBlob(resolve,"image/jpeg",0.75));
    const r=await (await fetch("/frame",{method:"POST",body,headers:{Time:String(t),Source:session+"-"+id},signal:AbortSignal.timeout(4000)})).json();
    if(id!==serial)return;
    lastFrame=begin;
    show("signal",r.error||Object.entries(r).map(([k,v])=>k==="status"?v:k+" "+(typeof v==="number"?v.toFixed(2):v)).join(" · ")+" · "+Math.round(performance.now()-begin)+" ms");
  }catch{if(id===serial)show("signal","Video analysis unavailable");}
  finally{pending=false;}
},1000);

// Input health: the score bug and the file's audio track, read from the stored file on the local server
setInterval(async()=>{
  if(!name||video.hidden||video.paused||video.readyState<2||busyBug)return;
  busyBug=true;const id=serial,file=name,t=video.currentTime;
  try{
    const r=await (await fetch("/bug?name="+encodeURIComponent(file)+"&t="+t.toFixed(1),{signal:AbortSignal.timeout(6000)})).json();
    if(id!==serial||file!==name)return;
    show("audio","Audio · "+(r.audio==null?"unknown":r.audio?"yes":"no"));
    if(!r.read){show("graphic","Graphic · not read ("+(r.why||"frame unreadable")+")");return;}
    if(r.seen){
      lastSeen=performance.now();
      const clk=r.clock==null?"":" "+mmss(r.clock),rd=r.round==null?"":" R"+r.round,nm=r.matched&&r.matched[0]?" · "+r.matched.join(" vs "):"";
      const alt=d?.replay&&r.round!=null&&r.clock!=null&&clockText()!=="R"+r.round+" "+mmss(r.clock)?" · Replay clock "+clockText():"";
      show("graphic","Graphic ok · Video:"+(rd+clk||" no clock")+nm+alt);
    }else show("graphic","Graphic · not seen"+(lastSeen==null?"":" for "+Math.round((performance.now()-lastSeen)/1000)+" s"));
  }catch{if(id===serial)show("graphic","Graphic · not read (server unavailable)");}
  finally{busyBug=false;}
},2000);

// Marks: saved through the local label route when a video is loaded, otherwise kept for this session
// a clip that is still seeking or has just been cued is not the moment the key was meant for
const clipReady=()=>!video.seeking&&video.readyState>=2&&performance.now()-readyAt>=500;
// Saves and undos run one at a time, so a save that finishes during an undo still lands on the stack in order
let chain=Promise.resolve();
const inOrder=fn=>(chain=chain.then(fn,fn));
// Undo the newest mark by the id the server gave it, and drop it only once the server confirms
async function undoTop(stack,post,current){
  const e=stack.at(-1);
  if(!e)return "No new marks";
  if(e.saved){
    if(e.fight!==current)return "Undo failed · this mark belongs to another session, entry kept";
    // an edit goes back to exactly the previous fighter (or none) with one more edit; a label is removed by its id
    if(!e.id)return "Undo failed · this mark has no id, entry kept";
    // the server refuses an undo when the row was edited since (expect = the revision this entry left it at)
    const body=e.edit?{key:e.prev?e.prev.toLowerCase():"n",id:e.id,expect:e.rev,t:e.t,video:e.video}
      :e.market?{label:"undo",undo:e.id,o:e.o,t:e.t,video:e.video}:{key:"u",id:e.id,expect:e.rev,t:e.t,video:e.video};
    try{
      const r=await post(e.market&&!e.edit,body);
      if(r.error)return "Undo failed · "+r.error+" · entry kept";
      // the restored state is what the entry below recorded, at the row's new revision
      const below=stack.slice(0,-1).findLast(x=>x.id===e.id&&!x.market);
      if(e.edit&&below)below.rev=r.rev;
    }catch{return "Undo failed · could not reach local labels, entry kept";}
  }
  stack.pop();
  return e.edit?"Fighter edit undone · "+(e.prev?"restored "+e.prev.toUpperCase():"fighter cleared"):"Last mark removed";
}
function save(key,text,market,label){
  // the moment of the keypress, not of whenever the queue gets to it
  const cap={ready:!name||clipReady(),t:name?video.currentTime:null,o:offset,name,fight:session,d};
  return inOrder(()=>saveNow(key,text,market,label,cap));
}
async function saveNow(key,text,market,label,cap){
  const dd=cap.d,name=cap.name;
  const when=dd?.replay?"R"+dd.n+" "+mmss(Math.max(0,dd.n*300-dd.seconds)):"Live";
  const m={text:when+" · "+text,market,o:cap.o,delay:null,saved:false,video:name,fight:cap.fight,t:null,edit:false,id:null,rev:0};
  if(name&&!cap.ready)return say("Video is still cueing · key ignored, press again");
  if(name&&(key||label)){
    const t=cap.t,fix=key==="a"||key==="b";
    // a fighter edit can only extend this tab's revision history for this label
    const own=fix&&marks.findLast(x=>x.saved&&!x.market&&x.id&&x.video===name&&x.fight===cap.fight);
    if(fix&&!own)return say("Mark a moment first");
    try{
      const r=await (await fetch(label?"/ringside/mark":"/mark",{method:"POST",body:JSON.stringify(label?{label,o:cap.o,t,video:name}:{key,t,video:name,...(fix&&{id:own.id,expect:own.rev})})})).json();
      if(r.error){say(r.error);return;}
      m.text+=" · saved at "+t.toFixed(1)+"s";m.saved=true;m.t=t;m.id=r.id;m.rev=r.rev||0;
      if(fix){m.edit=true;m.key=key;m.prev=r.prev||null;}
    }catch{say("Could not reach local labels");return;}
  }else m.text+=" · this session only";
  marks.push(m);renderMarks();say(m.text);
}
async function queue(){
  if(!name||video.readyState<1)return say("Choose a video first");
  try{
    const r=await (await fetch("/queue",{method:"POST",body:JSON.stringify({key:"",t:video.currentTime,video:name})})).json();
    if(r.error)return say(r.error);
    show("queue","Review ("+r.length+")");
    if(!r.length)return show("clip","Queue empty · scan this file first");
    video.pause();video.currentTime=r[0].t;show("clip",r[0].t+"s · "+(r[0].weak?"weak label":"uncertain")+" · "+r.length+" remaining");
  }catch{say("Could not access local labels");}
}
const commands={
  p:toggle,
  b(){if(!d?.replay)return say("Replay needs a replay session");setRange(true);rewound(Math.max(0,offset-120));offset=Math.max(0,offset-120);playing=true;lastTick=performance.now();show("play","Pause");update();syncHash();say("Replaying the last two minutes");},
  f:sellAll,
  v:()=>buy("value"),
  l:()=>buy("likely"),
  s(){swapped=!swapped;if(d){tag();say("Names swapped · dark shorts now "+d.names[swapped?1:0]);}},
  m:()=>save("","Moment",true,"moment"),
  e:()=>save("","Finish",true,"finish"),
  u:()=>save("p","Submission possible · "+(d?d.names[fighter==="a"?0:1]:"")+" · "+TYPES[typeIndex]),
  q:queue,
  1(){fighter="a";save("a","Fighter · "+d?.names[0]);},
  2(){fighter="b";save("b","Fighter · "+d?.names[1]);},
  t(){typeIndex=(typeIndex+1)%TYPES.length;show("type",TYPES[typeIndex]);save(String(typeIndex+1),"Type · "+TYPES[typeIndex]);},
  x:()=>save("f","False alarm"),
  z(){
    return inOrder(async()=>{
      say(await undoTop(marks,(market,body)=>fetch(market?"/ringside/mark":"/mark",{method:"POST",body:JSON.stringify(body)}).then(r=>r.json()),session));
      renderMarks();
    });
  }
};
document.querySelectorAll("[data-key]").forEach(b=>b.onclick=commands[b.dataset.key]);
$("yes").onclick=()=>save("p","Review · confirmed");$("no").onclick=()=>save("f","Review · rejected");
document.addEventListener("keydown",e=>{
  if(e.repeat||e.ctrlKey||e.altKey||e.metaKey||/^(INPUT|SELECT)$/.test(e.target.tagName))return;
  const k=e.key.toLowerCase();
  if(Object.hasOwn(commands,k)){e.preventDefault();commands[k]();}
});
