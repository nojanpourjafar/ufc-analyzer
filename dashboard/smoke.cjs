// Run after generating data/dashboard.html. No browser dependencies.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync("data/dashboard.html","utf8");
const data = JSON.parse(html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const ids = [...html.matchAll(/ id="(.*?)"/g)].map(m=>m[1]);
class Node {
  constructor(){
    this.style={};this.options=[];this.children=[];this.selectedIndex=0;
  }
  set textContent(text){this.options=[];this.children=[];this.text=text;}
  get textContent(){return this.text;}
  append(...children){this.children.push(...children);}
  add(option){this.options.push(option);if(this.options.length===1)this.value=option.value;}
  setAttribute(key,value){this[key]=value;}
  getContext(){return {};}
  pause(){}
  reportValidity(){return true;}
}
function exercise(payload){
  const el=Object.fromEntries(ids.map(id=>[id,new Node()]));
  el.data.textContent=JSON.stringify(payload);
  el.mode.options=[{},{}];
  const document={getElementById:id=>el[id],createElement:()=>new Node(),createElementNS:()=>new Node()};
  vm.runInNewContext(script,{document,Option:class{constructor(name,value){this.value=value;}},clearInterval,setInterval:()=>1});
  if(payload.rows.length){
    assert(!("y" in payload.rows[0] || "m" in payload.rows[0]));
    for(let i=0;i<el.bout.options.length;i++){
      el.bout.selectedIndex=i;
      el.bout.onchange();
      let count=0;
      do {
        assert.match(el.winA.text,/^[0-9]+\.[0-9]%$/);
        assert.equal(el.timeline.children.filter(c=>c.r).length,2*(count+1));
        assert.equal(el.methods.children.length,3);
        if(el.next.disabled)break;
        el.next.onclick();
      }while(++count<5);
      assert(count<4);
    }
  }
  el.mode.selectedIndex=1;el.mode.onchange();
  assert.equal(el.winA.text,"43.0%");
  el.next.onclick();assert.equal(el.winA.text,"66.0%");
  el.previous.onclick();assert.equal(el.winA.text,"43.0%");
  el.fps.value=30;el.clip.currentTime=1.5;el.tag.onclick();
  assert.match(el.labelStatus.text,/1\.500/);
  el.undo.onclick();assert(el.save.disabled);
  console.log(payload.rows.length,"rows passed replay and annotation state checks");
  return el;
}
exercise(data);
exercise({rows:[],report:{},scenarios:{}});
const quote = exercise({rows:[],report:{},snapshot:{ticker:"TEST",status:"closed",
  received:1700000000,request_ms:120,yes_bid_dollars:"0.38",yes_ask_dollars:"0.41"},
  scenarios:{warning:"fixture",test:{"0":{eligible:2,count:1,net:-.24,roi:-1,trades:[]}}}});
assert.equal(quote.price.children[2].children[1],"$0.3800 / $0.4100");
assert.equal(quote.receipt.children[2].children[1],"120 ms");
assert.match(quote.age.text,/Captured/);
assert.equal(quote.ledger.children[2].children[1],"$-0.24");
console.log("Snapshot and scenario controls passed");

// Exercise integer block tracking under a known common camera translation.
const tracker={};
vm.runInNewContext(script.slice(script.indexOf("function overlapRatio("),script.indexOf("function mountMotion(")),tracker);
const W=240,H=140;
let seed=10;
function texture(w,h){
  return Uint8Array.from({length:w*h},()=>{seed=(seed*1664525+1013904223)>>>0;return seed>>>24;});
}
const bg=texture(W,H);
const boxes=[{x:32,y:35,w:34,h:50},{x:146,y:42,w:32,h:40}];
const images=boxes.map(b=>texture(b.w,b.h));
function frame(dx,dy,moveA,moveB,hide=false){
  const a=new Uint8Array(W*H);
  for(let y=0;y<H;y++)for(let x=0;x<W;x++)a[y*W+x]=bg[((y-dy+H)%H)*W+(x-dx+W)%W];
  boxes.forEach((b,i)=>{
    if(hide&&i===1)return;
    for(let y=0;y<b.h;y++)for(let x=0;x<b.w;x++){
      a[(b.y+y+dy)*W+b.x+x+dx+(i?moveB:moveA)]=images[i][y*b.w+x];
    }
  });
  return a;
}
const first=frame(0,0,0,0);
const measure=(next,dt=.1)=>tracker.motionStep(first,next,W,H,boxes,dt);
const panOnly=measure(frame(4,-2,0,0));
assert.equal(panOnly.bg.dx,4);assert.equal(panOnly.bg.dy,-2);
assert.equal(panOnly.boxes[0].speed,0);assert.equal(panOnly.boxes[1].speed,0);
const relative=measure(frame(-3,2,5,-2));
assert.equal(relative.boxes[0].speed,1);
assert.equal(relative.boxes[1].speed,.5);
assert.equal(relative.boxes[0].x,34);assert.equal(relative.boxes[1].x,141);
assert.equal(measure(frame(0,0,0,0,true)),null);
assert.equal(measure(texture(W,H)),null);
assert.equal(measure(first,.5),null);
assert.equal(measure(new Uint8Array(W*H)),null);
console.log("Pan compensation, relative movements, occlusion, cuts and time-gap checks passed");

// Mock only the camera & rendering boundaries. Never access a real camera here.
async function cameraLifecycle(){
  const el=Object.fromEntries(ids.map(id=>[id,new Node()]));
  el.data.textContent=JSON.stringify({rows:[],report:{},scenarios:{}});
  el.mode.options=[{},{}];
  const events={};
  const frameData=new Uint8Array(W*H*4);
  first.forEach((v,i)=>frameData.fill(v,i*4,i*4+3));
  const fakeCanvas={clearRect(){},strokeRect(){},fillText(){},drawImage(){},getImageData(){return {data:frameData};}};
  const document={
    getElementById:id=>el[id],createElement:()=>Object.assign(new Node(),{getContext:()=>fakeCanvas}),
    createElementNS:()=>new Node(),addEventListener:(type,fn)=>{events[type]=fn;}
  };
  const window={addEventListener:document.addEventListener};
  let stops=0;
  const track={stop(){stops++;}};
  const media={getTracks:()=>[track],getVideoTracks:()=>[track]};
  const navigator={mediaDevices:{getUserMedia:async()=>media}};
  Object.assign(el.regions,{getContext:()=>fakeCanvas,setPointerCapture(){},
    getBoundingClientRect:()=>({left:0,top:0,width:W,height:H})});
  Object.assign(el.feed,{videoWidth:W,videoHeight:H,currentTime:0,readyState:2,
    removeAttribute(){},load(){},play(){this.onloadeddata();this.onplaying();}});
  vm.runInNewContext(script,{document,window,navigator,Option:class{},clearInterval,setInterval:()=>1,
    requestAnimationFrame:()=>1,cancelAnimationFrame(){},getComputedStyle:()=>({getPropertyValue:()=>"#111"})});
  const pending=el.camera.onclick();
  el.closeMotion.onclick();
  await pending;
  assert.equal(stops,1);
  await el.camera.onclick();
  assert.equal(el.feed.srcObject,media);
  boxes.forEach(({x,y,w,h})=>{
    el.regions.onpointerdown({isPrimary:true,clientX:x,clientY:y});
    el.regions.onpointerup({isPrimary:true,clientX:x+w,clientY:y+h});
  });
  assert.match(el.guide.text,/Monitoring/);
  el.clearMotion.onclick();
  assert.equal(el.speedA.text,"Awaiting selection");
  document.hidden=true;
  events.visibilitychange();
  assert.equal(stops,2);
  assert.equal(el.feed.srcObject,null);
  console.log("Simulated camera cancellation, region selection, reset and shutdown passed");
}
cameraLifecycle().catch(error=>{console.error(error);process.exitCode=1;});
