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
