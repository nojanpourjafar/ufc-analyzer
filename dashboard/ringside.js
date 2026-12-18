"use strict";
const $ = id => document.getElementById(id);
const show = (id, text) => { $(id).textContent = text; };
const pct = x => x == null ? "—" : (100*x).toFixed(1)+"%";
const cents = x => x == null ? "—" : Math.round(100*x)+"¢";
const signed = (x, unit) => x == null ? "—" : (x > 0 ? "+" : x < 0 ? "−" : "")+Math.abs(x).toFixed(unit === "¢" ? 0 : 1)+unit;
const mmss = s => Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0");
const money = x => (x < 0 ? "−$" : "$")+Math.abs(x).toFixed(2);
const KIND = {"round start":"Start","round end":"End","takedown":"Takedown","takedown attempt":"TD attempt",
  "knockdown":"Knockdown","submission attempt":"Sub attempt","reversal":"Reversal"};
const TYPES = ["Rear naked choke","Guillotine","Armbar","Triangle","Other"];
let offset=0, playing=false, busy=false, lastTick=performance.now(), recent=false, swapped=false;
let d=null, line=[], moves=[], events=[], duration=0, livePoints=[], seenOffset=0;
let fighter="a", typeIndex=0, marks=[];
const paper={pos:null, fees:0, cash:0, log:[]};
const noteEl=document.querySelector("output");
let noteTimer;
function say(text){noteEl.textContent=text;clearTimeout(noteTimer);noteTimer=setTimeout(()=>noteEl.textContent="",3000);}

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
  const vis=pts.filter(p=>p.o>=lo&&p.o<=hi);
  const x=p=>1000*(p.o-lo)/(hi-lo||1);
  const m=pts.map((p,i)=>mom(pts,i)), mv=vis.map(p=>m[pts.indexOf(p)]);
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
    cell(tr,"td",q?signed(q.change60==null?null:q.change60*100,"¢"):"—");cell(tr,"td","—");cell(tr,"td","—");
    body.append(tr);
    document.querySelector('[data-market="'+i+'"]').textContent=q?"Kalshi "+cents(q.mid)+" · model "+pct(d.p[i?"b":"a"]):"No Kalshi price · model "+pct(d.p[i?"b":"a"]);
  }
  show("kalshinote",Object.keys(m).length?"Market data is for comparison only. It never feeds the model.":
    "No Kalshi quotes at this moment (missing, stale or suspended). Everything else keeps running.");
}
function renderPaper(){
  const q=d.market[paper.pos?.side];
  if(!paper.pos&&d.value?.length&&d.phase==="Active"){
    const v=d.value[0],mk=d.market[v.side];
    if(mk){
      const qty=10,cost=v.fee*qty;
      paper.pos={side:v.side,qty,entry:mk.ask};paper.fees+=cost;
      paper.log.unshift([clockText(),"Buy "+qty+" "+d.names[v.side==="a"?0:1]+" · "+cents(mk.ask),
        "Model "+pct(v.p)+" vs ask "+cents(mk.ask)+" · net "+signed(v.edge*100,"")+" pts after costs"]);
    }
  }
  const open=paper.pos&&q?(q.bid-paper.pos.entry)*paper.pos.qty:0;
  show("account",(paper.pos?paper.pos.qty+" "+d.names[paper.pos.side==="a"?0:1]+" at "+cents(paper.pos.entry):"Flat")+
    " · Fees "+money(paper.fees)+" · Session "+money(paper.cash+open-paper.fees)+(paper.pos?" at bid"+(q?"":" (no quote)"):""));
  const body=$("trades");body.replaceChildren();
  for(const row of paper.log){const tr=document.createElement("tr");row.forEach(t=>cell(tr,"td",t));body.append(tr);}
}
function clockText(){return "R"+d.n+" "+mmss(Math.max(0,d.n*300-d.seconds));}
function sellAll(){
  if(!d||!paper.pos)return say("No open paper positions");
  const q=d.market[paper.pos.side],name=d.names[paper.pos.side==="a"?0:1];
  if(!q)return say("No quote to sell into");
  paper.cash+=(q.bid-paper.pos.entry)*paper.pos.qty;
  const cost=0.07*q.bid*(1-q.bid)*paper.pos.qty;paper.fees+=cost;
  paper.log.unshift([clockText(),"Sell "+paper.pos.qty+" "+name+" · "+cents(q.bid),"Manual sell all"]);
  paper.pos=null;renderPaper();say("Paper position closed at "+cents(q.bid));
}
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
function renderMarks(){
  for(const m of marks)if(m.market&&m.delay==null&&d.replay){
    const base=line.findLast(p=>p.o<=m.o&&p.mid!=null);
    const hit=base&&line.find(p=>p.o>m.o&&p.o<=offset&&p.mid!=null&&Math.abs(p.mid-base.mid)>=.01);
    if(hit)m.delay=hit.o-m.o;
  }
  const m=marks.at(-1);
  show("mark",m?m.text+(m.market?(m.delay!=null?" → price move after "+m.delay+"s (15s samples)":" · waiting for a price move"):""):
    "No marks yet. Marks save with a loaded video, otherwise they stay in this session.");
}

function render(next){
  d=next;
  if(d.review){
    document.body.classList.add("review");
    show("mode","Review");show("round","Video review · "+d.fight);show("clock","—");
    show("notice","No forecasts or picks in review mode");show("ages","");tag();
    for(const i of [0,1])document.querySelector('[data-market="'+i+'"]').textContent="";
    return;
  }
  const dur=d.duration;
  if(d.replay&&dur&&dur!==duration)duration=dur;
  const {names,p,stats,risk,ages,vision}=d;
  tag();
  show("mode",d.replay?"Replay":"Live");
  show("clock",d.phase==="Active"?mmss(Math.max(0,d.n*300-d.seconds)):d.phase);
  show("round","Round "+Math.max(d.n,1)+" of "+d.total+" · "+d.day+" · "+d.fight);
  $("transport").hidden=!d.replay;
  if(d.phase==="Ended")pause();
  const feeds=d.replay?["Last play","Kalshi","Round stats"]:["ESPN","Last play","Stats A","Stats B","Kalshi"];
  show("ages",[(video.hidden?"Video none":"Video "+(fps||"—")+" fps"),...feeds.map(k=>k+" "+(d.errors[k]?"unavailable":ages[k]==null?"—":
    ages[k]+"s"+(!d.replay&&k!=="Last play"&&ages[k]>5?" stale":"")+(d.latency[k]!=null?" ("+d.latency[k]+" ms)":"")))].join(" · "));
  const trained=vision.available&&vision.trained;
  show("notice",trained?"Video models trained":"Models not trained yet · win split from clock, stats and history only");
  show("basis",(d.through?"Win forecast after R"+d.through:"Pre-fight Elo")+" · history "+d.history.join(" / "));
  show("pa",pct(p.a));show("pb",pct(p.b));$("split").style.width=p.a*100+"%";
  $("splitbar").setAttribute("aria-label","Win split "+pct(p.a)+" to "+pct(p.b));
  // momentum: change in the win split over 60 active seconds, from the same series as the plot
  if(!d.replay)livePoints.push({o:livePoints.length?livePoints.at(-1).o+1:0,s:d.seconds,n:d.n,p:p.a,mid:d.market.a?.mid??null,buy:null});
  const pts=points().filter(q=>q.o<=(d.replay?offset:Infinity)),mo=pts.length?mom(pts,pts.length-1):null;
  show("ma",mo==null?"— / 60 active s":signed(mo*100,"")+" pp / 60s");show("mb",mo==null?"— / 60 active s":signed(-mo*100,"")+" pp / 60s");
  for(const [id,sign] of [["mba",1],["mbb",-1]]){const e=$(id),v=mo==null?0:mo*sign;
    e.style.width=Math.min(30,Math.abs(v)*300)+"%";e.style.left=v>=0?"50%":(50-Math.min(30,Math.abs(v)*300))+"%";}
  show("position",vision.available?(vision.position_trained?"Position · "+vision.position+" · "+pct(vision.position_confidence):"Position · not trained yet"):"Vision stages unavailable");
  $("stats").replaceChildren();
  const row=(a,name,b)=>{const tr=document.createElement("tr");cell(tr,"td",a);cell(tr,"th",name);cell(tr,"td",b);$("stats").append(tr);};
  for(const [i,name] of [[1,"Sig. strikes"],[3,"Takedowns"],[6,"Control (s)"],[5,"Sub attempts"]])
    row(stats?.[0][i]??"—",name,stats?.[1][i]??"—");
  for(const [k,name] of [["sub","Win by submission"],["ko","Win by KO/TKO"],["decision","Win by decision"]])
    row(pct(p["a_"+k]),name,pct(p["b_"+k]));
  const attempt=vision.available&&vision.submission_attempt;
  show("forecasttag",attempt?"trained":"not trained yet");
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
  if(offset<seenOffset-1){paper.pos=null;paper.fees=paper.cash=0;paper.log=[];}
  seenOffset=offset;renderPaper();renderWhy();renderMarks();renderPlot();
}

function pause(){playing=false;show("play","Play");}
function toggle(){if(!d?.replay)return say("Live feed is always running");playing=!playing;lastTick=performance.now();show("play",playing?"Pause":"Play");}
async function update(){
  if(busy)return;
  busy=true;
  const now=performance.now();
  if(playing)offset=Math.min(duration||Infinity,offset+(now-lastTick)*Number($("speed").value)/1000);
  lastTick=now;
  try{
    if(!line.length&&(d===null||d.replay)){
      const r=await fetch("/timeline",{signal:AbortSignal.timeout(20000)});
      if(r.ok)deriveTimeline(await r.json());
    }
    render(await (await fetch("/state?"+Math.floor(offset),{signal:AbortSignal.timeout(2500)})).json());
  }catch{show("notice","Monitor disconnected · showing the last good frame");for(const id of ["likely","value"])show(id,"No pick · disconnected");}
  finally{busy=false;}
}
$("reset").onclick=()=>{pause();offset=0;update();};
$("forward").onclick=()=>{offset+=60;update();};
$("full").onclick=()=>setRange(false);$("recent").onclick=()=>setRange(true);
function setRange(r){recent=r;$("recent").setAttribute("aria-pressed",String(r));$("full").setAttribute("aria-pressed",String(!r));if(d&&!d.review)renderPlot();}
$("plot").onclick=e=>{
  if(!d?.replay||!duration)return;
  const box=e.currentTarget.getBoundingClientRect(),f=(e.clientX-box.left)/box.width;
  offset=recent?Math.max(0,offset-120)+120*f:duration*f;update();
};
update();setInterval(update,1000);

// Video: local file or camera, only ever read by this page
const video=$("video"), canvas=document.createElement("canvas");
const session=crypto.randomUUID();
let name="", serial=0, pending=false, lastFrame=null, lastMediaTime=-1, fps=0, frames=0;
function stop(){
  serial++; name=""; lastFrame=null;lastMediaTime=-1;fps=0;
  video.srcObject?.getTracks().forEach(t=>t.stop());
  video.srcObject=null;
  if(video.src)URL.revokeObjectURL(video.src);
  video.removeAttribute("src");video.load();video.hidden=true;$("empty").hidden=false;$("stop").hidden=true;
  show("frame","Video missing");show("source","No video loaded. Choose authorized footage. Video never affects odds or forecasts.");show("signal","");
}
$("stop").onclick=stop;
function start(label){video.hidden=false;$("empty").hidden=true;$("stop").hidden=false;show("source",label);show("frame","Video loaded");}
$("file").onchange=()=>{
  const file=$("file").files[0];if(!file)return;
  stop();name=file.name;video.src=URL.createObjectURL(file);start(name);$("file").value="";
};
$("camera").onclick=async()=>{
  stop();
  try{
    video.srcObject=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
    video.srcObject.getVideoTracks()[0].onended=()=>{stop();show("source","Camera disconnected");};
    name="camera-"+Date.now()+".mp4";start("Not recording. Save matching footage separately as data/videos/"+name);
    await video.play();
  }catch{stop();show("source","Camera unavailable");}
};
video.onseeking=()=>{serial++;lastFrame=null;show("signal","");show("frame","Seeking");};
video.onseeked=()=>show("frame","Play to analyze");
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

// Marks: saved through the local label route when a video is loaded, otherwise kept for this session
async function save(key,text,market){
  const when=d?.replay?"R"+d.n+" "+mmss(Math.max(0,d.n*300-d.seconds)):"Live";
  const m={text:when+" · "+text,market,o:offset,delay:null};
  if(name&&video.readyState>=1&&key){
    try{
      const r=await (await fetch("/mark",{method:"POST",body:JSON.stringify({key,t:video.currentTime,video:name})})).json();
      if(r.error){say(r.error);return;}
      m.text+=" · saved at "+video.currentTime.toFixed(1)+"s";
    }catch{say("Could not reach local labels");}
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
  b(){if(!d?.replay)return say("Replay needs a replay session");setRange(true);offset=Math.max(0,offset-120);playing=true;lastTick=performance.now();show("play","Pause");update();say("Replaying the last two minutes");},
  f:sellAll,
  s(){swapped=!swapped;if(d){tag();say("Names swapped · dark shorts now "+d.names[swapped?1:0]);}},
  m:()=>save("","Moment",true),
  e:()=>save("","Finish",true),
  u:()=>save("p","Submission possible · "+(d?d.names[fighter==="a"?0:1]:"")+" · "+TYPES[typeIndex]),
  q:queue,
  1(){fighter="a";save("a","Fighter · "+d?.names[0]);},
  2(){fighter="b";save("b","Fighter · "+d?.names[1]);},
  t(){typeIndex=(typeIndex+1)%TYPES.length;show("type",TYPES[typeIndex]);save(String(typeIndex+1),"Type · "+TYPES[typeIndex]);},
  x:()=>save("f","False alarm"),
  z(){
    if(!marks.length)return say("No new marks");
    marks.pop();renderMarks();say("Last mark removed");
    if(name&&video.readyState>=1)fetch("/mark",{method:"POST",body:JSON.stringify({key:"u",t:video.currentTime,video:name})}).catch(()=>{});
  }
};
document.querySelectorAll("[data-key]").forEach(b=>b.onclick=commands[b.dataset.key]);
$("yes").onclick=()=>save("p","Review · confirmed");$("no").onclick=()=>save("f","Review · rejected");
document.addEventListener("keydown",e=>{
  if(e.repeat||e.ctrlKey||e.altKey||e.metaKey||/^(INPUT|SELECT)$/.test(e.target.tagName))return;
  const k=e.key.toLowerCase();
  if(Object.hasOwn(commands,k)){e.preventDefault();commands[k]();}
});
