"use strict";
const $ = id => document.getElementById(id);
const show = (id, text) => { $(id).textContent = text; };
const pct = x => x == null ? "—" : (100*x).toFixed(1)+"%";
const elapsed = s => Math.floor(s/60)+":"+String(s%60).padStart(2,"0");
let offset=0, playing=false, busy=false, lastTick=performance.now();
function render(d) {
  if (d.review){
    show("clock","Video review"); show("mode",d.fight);
    show("ages","A · "+d.names[0]+"   /   B · "+d.names[1]+"   ·   No forecasts or picks");
    document.querySelector("article").hidden=true;
    document.querySelector(".layout").style.display="block";
    $("ranking").hidden=true;
    return;
  }
  const {names,p,stats,risk,ages} = d;
  show("clock",d.phase+" · R"+d.n+"/"+d.total+" · "+elapsed(d.seconds)+" active");
  show("mode",(d.replay?"Replay":"Live")+" · "+d.day+" · "+d.fight);
  $("transport").hidden=!d.replay;
  if (d.phase==="Ended") pause();
  const feeds = d.replay ? ["Last play","Kalshi","Round stats"] : ["ESPN","Last play","Stats A","Stats B","Kalshi"];
  show("ages",feeds.map(k=>k+" "+(d.errors[k]?"unavailable":ages[k]==null?"—":
    ages[k]+"s"+(!d.replay && k!=="Last play" && ages[k]>5?" stale":"")+
    (d.latency[k]!=null?" ("+d.latency[k]+" ms)":""))).join("   ·   ")+"   ·   History before "+d.cutoff);
  show("a","A · "+names[0]); show("b",names[1]+" · B");
  show("pa",pct(p.a));show("pb",pct(p.b));$("share").style.width=p.a*100+"%";
  show("basis",(d.through?"Forecast through R"+d.through:"Pre-fight Elo · awaiting complete round")+
    " · "+d.history.join(" / ")+(d.replay?" · next-round publication proxy":" · ESPN cumulative stats"));
  $("stats").replaceChildren();
  function row(a,name,b){
    const tr=document.createElement("tr");
    for(const [tag,value] of [["td",a],["th",name],["td",b]]){
      const cell=document.createElement(tag); cell.textContent=value; tr.append(cell);
    }
    $("stats").append(tr);
  }
  for(const [i,name] of [[1,"Sig. strikes"],[3,"Takedowns"],[6,"Control (s)"],[5,"Sub attempts"]])
    row(stats?.[0][i]??"—",name,stats?.[1][i]??"—");
  for(const [key,name] of [["sub","Win by submission"],["ko","Win by KO/TKO"],["decision","Win by decision"]])
    row(pct(p["a_"+key]),name,pct(p["b_"+key]));
  show("risk","Submission in 60s "+pct(risk.submission60)+" · Any finish in 60s "+pct(risk.finish60));
  show("mass",(d.events?"ESPN events + ":"")+"Clock and priors · Submission by end "+pct(risk.submission)+
    " · Round finish "+(Object.entries(d.mass).map(([k,v])=>"R"+k+" "+pct(v)).join(" / ")||"pending"));
  show("notice",d.replay?"Minute-bar comparisons only. No pick or fill inferred.":d.reason?"No pick · "+d.reason:"Confirmed rounds only. Estimates can be wrong.");
  for(const id of ["likely","value"]){
    $(id).replaceChildren();
    if(!d[id].length) show(id,"No pick · "+(d.reason||"below minimum net margin"));
    for(const q of d[id]){
      const row=document.createElement("div");
      row.textContent=names[q.side==="a"?0:1]+" · "+pct(q.p)+" model · "+(q.ask*100).toFixed(1)+"¢ ask · "+
        (100*q.fee).toFixed(0)+"¢ fee · "+(q.edge*100).toFixed(1)+" pts net · "+q.age+"s · "+
        (q.edge<0?"overpriced":q.edge<.05?"thin margin":"clears 5-point threshold")+" after R"+d.through;
      $(id).append(row);
    }
  }
}
function pause(){playing=false; show("play","Play");}
async function update(){
  if(busy)return;
  busy=true;
  const now=performance.now();
  if(playing)offset+=(now-lastTick)*Number($("speed").value)/1000;
  lastTick=now;
  try{render(await (await fetch("/state?"+Math.floor(offset),{signal:AbortSignal.timeout(2500)})).json());}
  catch{show("ages","Monitor disconnected");for(const id of ["notice","likely","value"])show(id,"No pick · disconnected");}
  finally{busy=false;}
}
$("play").onclick=()=>{playing=!playing;lastTick=performance.now();show("play",playing?"Pause":"Play");};
$("reset").onclick=()=>{pause();offset=0;update();};
$("forward").onclick=()=>{offset+=60;update();};
update();setInterval(update,1000);

const video=$("video"), canvas=document.createElement("canvas");
const session=crypto.randomUUID();
let name="", serial=0, pending=false, lastFrame=null, lastMediaTime=-1;
function stop(){
  serial++; name=""; lastFrame=null;lastMediaTime=-1;
  video.srcObject?.getTracks().forEach(t=>t.stop());
  video.srcObject=null;
  if(video.src)URL.revokeObjectURL(video.src);
  video.removeAttribute("src");video.load();video.hidden=true;
  show("frame","Missing");show("source","No video");show("signal","");show("feedback","");
}
$("stop").onclick=stop;
$("file").onchange=()=>{
  const file=$("file").files[0];if(!file)return;
  stop();name=file.name;show("source",name+" · independent media clock");video.hidden=false;
  video.src=URL.createObjectURL(file);$("file").value="";
};
$("camera").onclick=async()=>{
  stop();
  try{
    video.srcObject=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
    video.srcObject.getVideoTracks()[0].onended=()=>{stop();show("source","Camera disconnected");};
    name="camera-"+Date.now()+".mp4";video.hidden=false;
    show("source","Not recording. Save matching footage separately as data/videos/"+name);
    await video.play();
  }catch{stop();show("source","Camera unavailable");}
};
video.onseeking=()=>{serial++;lastFrame=null;show("signal","");show("frame","Seeking");};
video.onseeked=()=>show("frame","Play to analyze");
video.onpause=()=>{show("signal","");serial++;};
video.onerror=()=>show("frame","Video unavailable");
setInterval(async()=>{
  const start=performance.now(), id=serial;
  if(lastFrame!==null){
    show("frame",((start-lastFrame)/1000).toFixed(1)+"s since frame");
    if(start-lastFrame>3000)show("signal","Stale video · no current signal");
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
    lastFrame=start;
    show("signal",r.error||Object.entries(r).map(([k,v])=>k==="status"?v:k+" "+(typeof v==="number"?v.toFixed(2):v)).join(" · ")+" · "+Math.round(performance.now()-start)+" ms");
  }catch{if(id===serial)show("signal","Video analysis unavailable");}
  finally{pending=false;}
},1000);
async function mark(key){
  if(!name||video.readyState<1)return show("feedback","Choose a video first");
  const body=JSON.stringify({key,t:video.currentTime,video:name});
  try{
    const r=await (await fetch(key?"/mark":"/queue",{method:"POST",body})).json();
    if(r.error)return show("feedback",r.error);
    if(key)return show("feedback",[r.label,r.type,r.fighter,r.t.toFixed(1)+"s"].filter(Boolean).join(" · "));
    if(!r.length)return show("feedback","Queue empty · scan this file first");
    video.pause();video.currentTime=r[0].t;show("feedback",r.length+" remaining · "+r[0].t+"s · "+(r[0].weak?"weak label":"uncertain"));
  }catch{show("feedback","Could not access local labels");}
}
document.addEventListener("keydown",e=>{
  if(e.repeat||e.ctrlKey||e.altKey||e.metaKey||!/^([pabufscwgmhdke1-5])$/i.test(e.key))return;
  e.preventDefault();mark(e.key.toLowerCase());
});
$("review").onclick=()=>mark("");$("reject").onclick=()=>mark("f");$("tag").onclick=()=>mark("p");
