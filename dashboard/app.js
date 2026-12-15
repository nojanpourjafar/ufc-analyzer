"use strict";
const $ = id => document.getElementById(id);
const put = (id, value) => { $(id).textContent = value; };
const pct = value => Number.isFinite(value) ? (value*100).toFixed(1) + "%" : "—";
const decimal = value => Number.isFinite(value) ? value.toFixed(4) : "—";
const {rows, report, scenarios, snapshot} = JSON.parse($("data").textContent);
const demo = [.43,.66,.58,.78].map((a,i) => ({
  event:"Synthetic illustration", date:"Demo", a:"Corner A", b:"Corner B", n:i+1, total:5,
  prob:{a,b:1-a,a_sub:a*.1,a_ko:a*.3,a_decision:a*.6,b_sub:(1-a)*.25,b_ko:(1-a)*.15,b_decision:(1-a)*.6}
}));
let fights, rounds, step=0, timer;
function stat(container, key, value) {
  const div = document.createElement("div");
  div.className = "row stat";
  const label = document.createElement("span");
  label.textContent = key;
  div.append(label, String(value));
  $(container).append(div);
}
function svg(id, type, attrs, text="") {
  const el = document.createElementNS("http://www.w3.org/2000/svg",type);
  for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
  el.textContent = text;
  $(id).append(el);
  return el;
}
function plot(n) {
  put("timeline","");
  const x = i => 48+i*432/Math.max(1,n-2);
  const y = p => 117-p*104;
  for(const p of [0,.5,1]) {
    svg("timeline","line",{x1:48,x2:480,y1:y(p),y2:y(p),stroke:"var(--line)"});
    svg("timeline","text",{x:0,y:y(p)+4},p*100+"%");
  }
  for(let i=0;i<n-1;i++){
    svg("timeline","line",{x1:x(i),x2:x(i),y1:13,y2:117,stroke:"var(--line)","stroke-dasharray":"3 4"});
    svg("timeline","text",{x:x(i),y:142,"text-anchor":"middle"},"R"+(i+1));
  }
  const visible = rounds.slice(0,step+1);
  for(const [side,color] of [["a","var(--accent)"],["b","var(--ink)"]]){
    const points = visible.map(r=>[x(r.n-1),y(r.prob[side])]);
    svg("timeline","polyline",{points:points.join(" "),stroke:color,"stroke-width":3,fill:"none"});
    if(points.length===1){
      svg("timeline","text",{x:60,y:points[0][1]+(visible[0].prob[side]>.5 || visible[0].prob[side]===.5 && side==="a" ? 0:14)},pct(visible[0].prob[side]));
    }
    points.forEach(([cx,cy],i)=>{
      const point = svg("timeline","circle",{cx,cy,r:i===step?6:4,fill:color});
      const title = document.createElementNS(point.namespaceURI,"title");
      title.textContent = visible[i][side]+" · "+pct(visible[i].prob[side]);
      point.append(title);
    });
  }
}
function calibration(n) {
  const r = report[n];
  put("metrics","");put("calibration","");put("caption","");
  $("calibration").style.display = r?"block":"none";
  put("cohort",r ? r.n+" fights after round "+n : "Round metrics unavailable");
  if(!r)return;
  stat("metrics","Winner accuracy",pct(r.accuracy));
  stat("metrics","Brier score",decimal(r.brier));
  stat("metrics","Log loss",decimal(r.loss));
  for(const v of [0,.5,1]){
    svg("calibration","line",{x1:42,x2:282,y1:132-v*120,y2:132-v*120,stroke:"var(--line)"});
    svg("calibration","text",{x:0,y:136-v*120},v*100+"%");
    svg("calibration","text",{x:42+240*v,y:155,"text-anchor":"middle"},v*100+"%");
  }
  svg("calibration","line",{x1:42,x2:282,y1:132,y2:12,stroke:"var(--muted)","stroke-dasharray":"4 4"});
  for(const [count,p,y] of r.reliability){
    const point = svg("calibration","circle",{cx:42+240*p,cy:132-120*y,r:3+4*Math.sqrt(count/r.n),fill:"var(--accent)"});
    const title = document.createElementNS(point.namespaceURI,"title");
    title.textContent = count+" fights · forecast "+pct(p)+" · observed "+pct(y);
    point.append(title);
  }
  put("caption","Calibration · Forecast on the horizontal axis, observed wins on the vertical. The dashed line marks perfect calibration.");
}
function pause(){
  clearInterval(timer);timer=null;put("play",step===rounds.length-1?"Restart":"Play");
}
function render(){
  const r=rounds[step], p=r.prob;
  put("event",r.date+" / "+r.event);
  put("clock","Round "+(r.n+1)+" of "+r.total+" · 5:00");
  for(const side of ["a","b"]){
    put("name"+side.toUpperCase(),r[side]);
    put("win"+side.toUpperCase(),pct(p[side]));
  }
  $("share").style.width=pct(p.a);
  put("methods","");
  for(const [key,name] of [["sub","Submission"],["ko","KO / TKO"],["decision","Decision"]]){
    const tr=document.createElement("tr");
    for(const [tag,text] of [["td",pct(p["a_"+key])],["th",name],["td",pct(p["b_"+key])]]){
      const cell=document.createElement(tag);
      cell.textContent=text;
      if(tag==="td"){
        const marker=document.createElement("i");
        marker.style.width=pct((tr.children.length ? p["b_"+key] : p["a_"+key]));
        cell.append(marker);
      }
      tr.append(cell);
    }
    $("methods").append(tr);
  }
  const diff=step ? 100*(p.a-rounds[step-1].prob.a):0;
  put("delta",step?r.a+" "+(diff>=0?"+":"")+diff.toFixed(1)+" pp":"First observation");
  put("finish","");
  if(r.finish_mass)stat("finish","Finish in round "+(r.n+1),pct(r.finish_mass[r.n+1]));
  plot(r.total);
  calibration(r.n);
  put("source",($("mode").selectedIndex?"Simulated probabilities":"Archived round statistics")+" · Either fighter by submission "+pct(p.a_sub+p.b_sub)+". Clock shows the scheduled restart. No live feed.");
  $("previous").disabled=step===0;
  $("next").disabled=step===rounds.length-1;
  $("play").disabled=rounds.length===1;
  if(step===rounds.length-1 || !timer) pause();
}
function selectBout(){
  rounds=fights[$("bout").selectedIndex];
  step=0;pause();render();
}
function selectMode(){
  const grouped=new Map();
  for(const row of ($("mode").selectedIndex?demo:rows)){
    const key=JSON.stringify([row.date,row.event,row.a,row.b]);
    if(!grouped.has(key))grouped.set(key,[]);
    grouped.get(key).push(row);
  }
  fights=[...grouped.values()].map(f=>f.sort((a,b)=>a.n-b.n));
  put("bout","");
  fights.forEach(([r],i)=>$("bout").add(new Option(r.date+" · "+r.a+" vs "+r.b,i)));
  $("bout").selectedIndex=0;
  selectBout();
}
$("mode").onchange=selectMode;
$("bout").onchange=selectBout;
$("previous").onclick=()=>{step--;pause();render();};
$("next").onclick=()=>{step++;pause();render();};
$("play").onclick=()=>{
  if(timer){pause();return;}
  if(step===rounds.length-1)step=0;
  timer=setInterval(()=>{step++;render();},2200);
  put("play","Pause");render();
};
if(!rows.length){$("mode").options[0].disabled=true;$("mode").selectedIndex=1;}
selectMode();

const groups=Object.keys(scenarios).filter(k=>!["warning","no_trade"].includes(k) && scenarios[k]?.["0"]);
function ledger(){
  const s=scenarios[$("group").value][$("lag").value];
  put("ledger","");
  stat("ledger","Eligible fights",s.eligible);
  stat("ledger","Paper entries",s.count);
  stat("ledger","Net P&L","$"+s.net.toFixed(2));
  stat("ledger","ROI",pct(s.roi));
  stat("ledger","No-trade baseline","$0.00");
  if(s.net_ci)stat("ledger","95% day bootstrap",s.net_ci.map(x=>"$"+x.toFixed(2)).join(" to "));
  if(Number.isFinite(s.rejections))stat("ledger","Rejected",s.rejections);
  if(Number.isFinite(s.drawdown))stat("ledger","Max drawdown","$"+s.drawdown.toFixed(2));
  if(Number.isFinite(s.profit_factor))stat("ledger","Profit factor",s.profit_factor.toFixed(2));
  if(s.model && s.market)stat("ledger","Model / market Brier",decimal(s.model.brier)+" / "+decimal(s.market.brier));
  for(const t of (s.trades||[]).slice(-5)){
    stat("ledger",t.day+" · "+t.ticker,"$"+t.pnl.toFixed(2));
    if(Number.isFinite(t.mid))stat("ledger","Forecast / midpoint",pct(t.p)+" / "+pct(t.mid));
  }
}
$("choices").hidden=!groups.length;
put("market",groups.length?"All replay fights · "+scenarios.warning:"No market replay loaded. Run the replay with mapped contracts to compare costs and simulated returns.");
if(groups.length){
  groups.forEach(g=>$("group").add(new Option(g,g)));
  $("group").onchange=()=>{
    put("lag","");
    for(const k of Object.keys(scenarios[$("group").value]))$("lag").add(new Option(k+" s",k));
    ledger();
  };
  $("lag").onchange=ledger;
  $("group").onchange();
}

const clip=$("clip"), overlay=$("overlay"), ctx=overlay.getContext("2d");
let tracks, videoURL, annotations=[], loadedFile="";
const fps=()=>Number($("fps").value)||30;
const frameIndex=()=>Math.floor(clip.currentTime*fps()+1e-6);
for(const name of "standing exchange|clinch|takedown attempt|takedown|ground control|guard|half guard|side control|mount|back control|submission attempt|reversal|knockdown|unknown".split("|")){
  $("label").add(new Option(name,name));
}
function annotateState(){
  $("save").disabled=$("undo").disabled=!annotations.length;
  $("tag").disabled=$("prevFrame").disabled=$("nextFrame").disabled=clip.readyState<1;
  put("labelStatus",annotations.length?annotations.length+" labels · Last saved at "+annotations.at(-1).seconds.toFixed(3)+" s":"No annotations");
}
function draw(){
  const index=frameIndex();
  put("time",clip.currentTime.toFixed(3)+" s · Frame "+index);
  ctx.clearRect(0,0,overlay.width,overlay.height);
  if(!tracks)return;
  const frame=tracks.frames[index];
  if(!frame){put("trackStatus","No tracking data at this time");return;}
  let lost=0;
  for(const [i,box] of frame.boxes.entries()){
    if(!box){lost++;continue;}
    const [x,y,w,h]=box;
    ctx.lineWidth=Math.max(2,overlay.width/360);
    ctx.font="bold "+Math.max(16,overlay.width/36)+"px system-ui";
    ctx.strokeStyle=ctx.fillStyle=getComputedStyle(document.documentElement).getPropertyValue(i?"--ink":"--accent").trim();
    ctx.strokeRect(x,y,w,h);
    const pose=frame.pose?.[i];
    if(Array.isArray(pose) && pose.length===17) {
      for(const pt of pose) {
        if(!Array.isArray(pt)||!pt.every(Number.isFinite)||!(pt[2]>=.5))continue;
        ctx.beginPath();
        ctx.arc(pt[0],pt[1],ctx.lineWidth,0,Math.PI*2);
        ctx.fill();
      }
    }
    ctx.fillText(i?"B":"A",x+4,y+Math.max(20,overlay.width/30));
  }
  const quality=frame.tracking_confidence;
  const detail=Array.isArray(quality)?" · Feature retention A "+pct(quality[0])+" / B "+pct(quality[1]):"";
  const score=Number.isFinite(frame.label_score)?" ("+pct(frame.label_score)+")":"";
  put("trackStatus","Experimental · "+frame.label+score+" · "+(2-lost)+" of 2 tracks visible"+detail);
}
function paint(){draw();if(!clip.paused&&!clip.ended)requestAnimationFrame(paint);}
clip.onplay=paint;clip.onseeked=clip.onpause=$("fps").onchange=draw;
clip.onloadedmetadata=()=>{annotateState();draw();};
clip.onerror=()=>{put("trackStatus","Video could not load. Try a browser-compatible file.");annotateState();};
$("videoFile").onchange=e=>{
  const file=e.target.files[0];if(!file)return;
  if(videoURL)URL.revokeObjectURL(videoURL);
  tracks=null;$("tracks").value="";$("fps").disabled=false;
  loadedFile=file.name;
  videoURL=URL.createObjectURL(file);clip.src=videoURL;
  put("trackStatus","Load the matching tracking JSON if available");
  draw();
};
$("tracks").onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  const source=videoURL;
  try{
    const parsed=JSON.parse(await file.text());
    if(source!==videoURL||file!==e.target.files[0])return;
    if(!clip.videoWidth || parsed.width!==clip.videoWidth || parsed.height!==clip.videoHeight ||
      !(parsed.fps>0 && parsed.fps<=1000) || !Array.isArray(parsed.frames) || !parsed.frames.length ||
      !parsed.frames.every(f=>Array.isArray(f.boxes)&&f.boxes.length===2 &&
        f.boxes.every(b=>b===null || (Array.isArray(b)&&b.length===4&&b.every(Number.isFinite)))))throw Error();
    tracks=parsed;
    $("fps").value=parsed.fps;$("fps").disabled=true;
    overlay.width=tracks.width;overlay.height=tracks.height;
  }catch{
    tracks=null;$("fps").disabled=false;
    put("trackStatus","Load a video first, then choose a valid tracking file with matching dimensions.");
  }
  draw();
};
function seek(by){
  clip.pause();
  clip.currentTime=Math.max(0,Math.min(clip.duration,(frameIndex()+by+.01)/fps()));
}
$("prevFrame").onclick=()=>seek(-1);
$("nextFrame").onclick=()=>seek(1);
$("tag").onclick=()=>{
  clip.pause();
  if(!$("fps").reportValidity())return;
  annotations.push({video:loadedFile,frame:frameIndex(),fps:fps(),seconds:clip.currentTime,label:$("label").value,subject:$("subject").value});
  annotateState();
};
$("undo").onclick=()=>{annotations.pop();annotateState();};
$("save").onclick=()=>{
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(annotations,null,2)],{type:"application/json"}));
  a.download="annotations.json";a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
annotateState();

// Only the age clock advances. A replay forecast must never use this quote.
let receiptTimer;
function showSnapshot(q){
  clearInterval(receiptTimer);
  put("price","");put("receipt","");put("age","");
  if(!q || !Object.keys(q).length){
    put("snapshotStatus","No capture loaded. A saved public quote is required.");
    return;
  }
  const stamp=new Date(1000*q.received);
  if(typeof q.ticker!=="string" || !q.ticker || !Number.isFinite(q.received) || !Number.isFinite(stamp.getTime())){
    put("snapshotStatus","Invalid snapshot. Expected a ticker and Unix receipt time in seconds.");
    return;
  }
  const dollars=value=>{
    if(value==null || !String(value).trim())return "Unavailable";
    const n=Number(value);
    return n>=0 && n<=1 ? "$"+n.toFixed(4) : "Unavailable";
  };
  function age(){
    const seconds=Math.floor((Date.now()-stamp.getTime())/1000);
    const units=seconds<60 ? seconds+" s" : seconds<3600 ? Math.floor(seconds/60)+" min" :
      seconds<86400 ? Math.floor(seconds/3600)+" h" : Math.floor(seconds/86400)+" d";
    put("age", seconds<0 ? "Receipt clock ahead of device" : "Captured "+units+" ago");
  }
  age();receiptTimer=setInterval(age,1000);
  stat("price","Contract",q.ticker);
  stat("price","Status at receipt",q.status || "Unavailable");
  stat("price","YES bid / ask",dollars(q.yes_bid_dollars)+" / "+dollars(q.yes_ask_dollars));
  stat("receipt","Received",stamp.toISOString());
  stat("receipt","Market update",q.updated_time || "Unavailable");
  stat("receipt","Request latency",Number.isFinite(q.request_ms)?q.request_ms+" ms":"Unavailable");
  put("snapshotStatus","Receipt age measures time since capture. The exchange quote may be older.");
}
$("snapshotFile").onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  try{
    const q=JSON.parse(await file.text());
    if(file===e.target.files[0])showSnapshot(q);
  }catch{
    showSnapshot(null);
    put("snapshotStatus","Capture could not be read. Choose a valid JSON file.");
  }
};
showSnapshot(snapshot);

// File System Access is optional. The user chooses a single local JSON file.
if(typeof globalThis.showOpenFilePicker === "function"){
  const button=$("watch");
  button.hidden=false;
  let monitor, busy=false;
  function stop(){
    clearInterval(monitor);
    monitor=null;
    button.textContent="Monitor local snapshot file";
    $("snapshotFile").disabled=false;
  }
  button.onclick=async()=>{
    if(monitor){stop();return;}
    try{
      const [handle]=await globalThis.showOpenFilePicker({types:[{description:"Quote",accept:{"application/json":[".json"]}}]});
      async function update(){
        if(busy)return;
        busy=true;
        try{
          const file=await handle.getFile();
          const data=JSON.parse(await file.text());
          if(monitor)showSnapshot(data);
        }catch{
          stop();
          showSnapshot(null);
          put("snapshotStatus","File monitoring paused. Select the latest snapshot again.");
        }finally{busy=false;}
      }
      button.textContent="Stop monitoring";
      $("snapshotFile").disabled=true;
      monitor=setInterval(update,2000);
      await update();
    }catch(error){
      if(error.name!=="AbortError")put("snapshotStatus","File monitoring unavailable. Load a snapshot manually.");
    }
  };
}

// Image-space motion only. Grayscale inputs and integer coordinates are on the analysis grid.
function overlapRatio(a,b){
  const w=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x));
  const h=Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y));
  return w*h/Math.min(a.w*a.h,b.w*b.h);
}
function displacement(prev,next,w,h,box,excluded,origin,radius){
  // Robust sampled SAD on textured points. Ignore borders that could leave the frame.
  const indices=[];
  const border=radius+Math.max(Math.abs(origin.dx),Math.abs(origin.dy))+1;
  const startX=box?box.x+1:border, startY=box?box.y+1:border;
  const endX=box?box.x+box.w-1:w-border, endY=box?box.y+box.h-1:h-border;
  const step=Math.max(1,Math.ceil(Math.sqrt((endX-startX)*(endY-startY)/(box?160:420))));
  for(let y=startY;y<endY;y+=step){
    for(let x=startX;x<endX;x+=step){
      if(excluded.some(b=>x>=b.x-2 && x<=b.x+b.w+2 && y>=b.y-2 && y<=b.y+b.h+2))continue;
      const i=y*w+x;
      if(Math.abs(prev[i]-prev[i+1])+Math.abs(prev[i]-prev[i+w])>=10)indices.push(i);
    }
  }
  if(indices.length<(box?12:25))return null;
  let best=Infinity,bestX=0,bestY=0;
  const scores=[];
  for(let dy=origin.dy-radius;dy<=origin.dy+radius;dy++){
    for(let dx=origin.dx-radius;dx<=origin.dx+radius;dx++){
      if(box&&(box.x+dx<0||box.y+dy<0||box.x+box.w+dx>w||box.y+box.h+dy>h))continue;
      const offset=dy*w+dx;
      let sum=0;
      for(const i of indices)sum+=Math.min(65,Math.abs(prev[i]-next[i+offset]));
      const cost=sum/indices.length;
      scores.push({dx,dy,cost});
      if(cost<best){best=cost;bestX=dx;bestY=dy;}
    }
  }
  let alternative=Infinity;
  for(const s of scores){
    if(Math.abs(s.dx-bestX)>1||Math.abs(s.dy-bestY)>1)alternative=Math.min(alternative,s.cost);
  }
  if(!Number.isFinite(alternative) || best>28 || alternative-best<3)return null;
  const quality=(1-best/65)*Math.min(1,(alternative-best)/12);
  if(quality<.32)return null;
  return {dx:bestX,dy:bestY,quality};
}
function motionStep(prev,next,w,h,boxes,dt){
  if(!(dt>0&&dt<=.32))return null;
  const bg=displacement(prev,next,w,h,null,boxes,{dx:0,dy:0},7);
  if(!bg)return null;
  const current=[];
  for(const box of boxes){
    const move=displacement(prev,next,w,h,box,[],bg,10);
    if(!move)return null;
    const speed=Math.hypot(move.dx-bg.dx,move.dy-bg.dy)/(dt*box.h);
    current.push({...box,x:box.x+move.dx,y:box.y+move.dy,quality:move.quality,speed});
  }
  if(overlapRatio(...current)>.45)return null;
  return {boxes:current,bg};
}

function mountMotion(){
  const feed=$("feed"), canvas=$("regions"), pen=canvas.getContext("2d");
  const grid=document.createElement("canvas");
  const gray=grid.getContext("2d",{willReadFrequently:true});
  const colors=["--accent","--ink"].map(k=>getComputedStyle(document.documentElement).getPropertyValue(k).trim());
  let url, stream, request=0, raf=0, boxes=[], history=[], drag, draft, previous, lastTime, lost=false;
  let w,h, initialized=false;
  function plotMotion(t){
    put("motionPlot","");
    const peak=Math.max(1,Math.ceil(Math.max(...history.flatMap(r=>r.values))));
    const scale=v=>116-v*100/peak;
    for(const v of [0,peak/2,peak]){
      svg("motionPlot","line",{x1:34,x2:310,y1:scale(v),y2:scale(v),stroke:"var(--line)"});
      svg("motionPlot","text",{x:0,y:scale(v)+4},v);
    }
    svg("motionPlot","text",{x:34,y:140},"−15 s");
    svg("motionPlot","text",{x:310,y:140,"text-anchor":"end"},"Now");
    colors.forEach((color,i)=>{
      const points=history.map(r=>[310-(t-r.t)*276/15,scale(r.values[i])]);
      if(!points.length)return;
      svg("motionPlot","polyline",{points:points.join(" "),stroke:color,"stroke-width":2,fill:"none"});
      svg("motionPlot","circle",{cx:310,cy:points.at(-1)[1],r:3,fill:color});
    });
  }
  function outline(){
    pen.clearRect(0,0,canvas.width,canvas.height);
    for(const [i,b] of (draft?[...boxes,draft]:boxes).entries()){
      pen.strokeStyle=pen.fillStyle=colors[i];pen.lineWidth=2;
      pen.strokeRect(b.x,b.y,b.w,b.h);
      pen.font="bold 12px system-ui";
      pen.fillText(i?"B":"A",b.x+2,b.y+12);
    }
  }
  function reset(message){
    boxes=[];history=[];previous=drag=draft=null;lost=false;lastTime=-1;
    outline();plotMotion(0);
    put("speedA","Awaiting selection");put("speedB","Awaiting selection");
    put("pan","Background estimate unavailable");
    put("guide",message||"Drag a box around a textured area on A, then B. Leave visible background.");
  }
  function close(message){
    request++;
    cancelAnimationFrame(raf);raf=0;
    if(stream)stream.getTracks().forEach(t=>t.stop());
    stream=null;initialized=false;
    feed.pause();feed.srcObject=null;feed.removeAttribute("src");feed.load();
    if(url)URL.revokeObjectURL(url);
    url=null;
    $("motionFile").value="";
    $("closeMotion").disabled=$("runMotion").disabled=$("clearMotion").disabled=$("scrub").disabled=true;
    $("scrub").value=0;put("runMotion","Play");put("sourceName","No source selected");
    reset(message||"Load a clip or start your camera to select two regions.");
  }
  function dropout(){
    lost=true;boxes=[];previous=null;
    put("guide","Tracking stopped. Reset regions to select both subjects again.");
    put("speedA","Signal lost");put("speedB","Signal lost");put("pan","Motion history frozen");
    outline();
  }
  function sample(t){
    gray.drawImage(feed,0,0,w,h);
    const data=gray.getImageData(0,0,w,h).data;
    const pixels=new Uint8Array(w*h);
    for(let i=0;i<pixels.length;i++){
      const j=i*4;
      pixels[i]=(data[j]+2*data[j+1]+data[j+2])>>2;
    }
    if(previous){
      const result=motionStep(previous,pixels,w,h,boxes,t-lastTime);
      if(!result){dropout();return;}
      boxes=result.boxes;
      const bg=result.bg;
      put("pan","Background shift "+bg.dx+", "+bg.dy+" grid px · "+pct(bg.quality)+" match");
      boxes.forEach((b,i)=>put(i?"speedB":"speedA",b.speed.toFixed(2)+" heights/s · "+pct(b.quality)+" match"));
      history.push({t,values:boxes.map(b=>b.speed)});
      while(history[0].t<t-15)history.shift();
      plotMotion(t);outline();
    }
    previous=pixels;lastTime=t;
  }
  function tick(){
    raf=0;
    if(!initialized||feed.paused||feed.ended)return;
    const t=feed.currentTime;
    if(!stream)$("scrub").value=t;
    if(boxes.length===2 && feed.readyState>=2 && !feed.seeking && t-lastTime>=.07){
      try{sample(t);}catch{dropout();}
    }
    raf=requestAnimationFrame(tick);
  }
  function init(){
    if(!feed.videoWidth || (!stream&&!url))return;
    const scale=Math.min(1,320/Math.max(feed.videoWidth,feed.videoHeight));
    w=canvas.width=grid.width=Math.round(feed.videoWidth*scale);
    h=canvas.height=grid.height=Math.round(feed.videoHeight*scale);
    $("clearMotion").disabled=false;
    $("runMotion").disabled=!!stream;
    $("scrub").disabled=!!stream || !Number.isFinite(feed.duration);
    if(!stream)$("scrub").max=feed.duration;
    initialized=true;reset();
    if(!raf)tick();
  }
  feed.onloadeddata=init;
  feed.onresize=()=>{if(initialized)init();};
  feed.onplaying=()=>{put("runMotion",stream?"Camera on":"Pause");if(!raf)tick();};
  feed.onpause=()=>put("runMotion","Play");
  feed.onerror=()=>{if(url||stream)close("This source could not be decoded. Try another video format.");};
  feed.onseeking=()=>{if(initialized)reset("Video position changed. Select A and B again.");};
  $("motionFile").onchange=e=>{
    const file=e.target.files[0];if(!file)return;
    close("Loading video…");url=URL.createObjectURL(file);feed.src=url;
    put("sourceName",file.name);$("closeMotion").disabled=false;
  };
  $("camera").onclick=async()=>{
    close("Waiting for permission to use the camera…");
    const id=request;
    $("closeMotion").disabled=false;
    try{
      const source=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
      if(id!==request){source.getTracks().forEach(t=>t.stop());return;}
      stream=source;
      if(document.hidden){close("Camera stopped while this page was hidden.");return;}
      feed.srcObject=source;
      source.getVideoTracks()[0].onended=()=>{if(id===request)close("Camera disconnected.");};
      put("sourceName","Camera · Local only");await feed.play();
    }catch{
      if(id===request)close("Camera unavailable. Check browser permissions or load a local clip.");
    }
  };
  $("runMotion").onclick=()=>{
    if(!feed.paused)feed.pause();
    else feed.play().catch(()=>put("guide","Unable to play this source."));
  };
  $("clearMotion").onclick=()=>reset();
  $("closeMotion").onclick=()=>close();
  $("scrub").oninput=e=>{feed.pause();feed.currentTime=Number(e.target.value);};
  window.addEventListener("pagehide",()=>close());
  document.addEventListener("visibilitychange",()=>{
    if(document.hidden&&stream)close("Camera stopped while this page was hidden.");
  });
  function point(e){
    const r=canvas.getBoundingClientRect();
    return [Math.max(0,Math.min(w,Math.round(w*(e.clientX-r.left)/r.width))),
            Math.max(0,Math.min(h,Math.round(h*(e.clientY-r.top)/r.height)))];
  }
  canvas.onpointerdown=e=>{
    if(!initialized||lost||boxes.length===2||!e.isPrimary||drag)return;
    if(!stream)feed.pause();
    canvas.setPointerCapture(e.pointerId);drag=point(e);
  };
  canvas.onpointermove=e=>{
    if(!drag||!e.isPrimary)return;
    const [x,y]=point(e);
    draft={x:Math.min(drag[0],x),y:Math.min(drag[1],y),w:Math.abs(x-drag[0]),h:Math.abs(y-drag[1])};
    outline();
  };
  canvas.onpointercancel=()=>{draft=drag=null;outline();};
  canvas.onpointerup=e=>{
    if(!drag||!e.isPrimary)return;
    canvas.onpointermove(e);
    if(draft.w<12||draft.h<12||boxes.some(b=>overlapRatio(b,draft)>.3)){
      put("guide","Choose a larger region with little overlap. Try again.");
    }else{
      boxes.push(draft);
      put(boxes.length===1?"speedA":"speedB","Selected");
      put("guide",boxes.length===1?"Now drag a second box around B.":stream?"Monitoring local camera.":"Press Play to measure motion.");
      if(boxes.length===2){
        try{sample(feed.currentTime);}catch{dropout();}
      }
    }
    draft=drag=null;outline();
  };
  plotMotion(0);
}
if(typeof window!=="undefined")mountMotion();
