// node --test web/texis/engine.test.js
const test=require('node:test'),assert=require('node:assert'),T=require('./engine.js');
const all=v=>({scale:v,beat:v,loop:v,home:v});
const sum=p=>p.reduce((a,b)=>a+b);

test('強さ0なら、つながりのほかは何も選ばない',()=>{
  const p=T.pitchLaw(T.strength(all(0)),8,0,undefined);
  assert.ok(Math.abs(sum(p)-1)<1e-12);
  T.PITCH.forEach((x,j)=>assert.ok(Math.abs(p[j]/p[8]-Math.exp(-.1*Math.abs(x)))<1e-9));
  assert.equal(T.onLaw(T.strength(all(0)),1,undefined),.5);
});
test('音階の制約を強めるほど、外れの平均は減る',()=>{
  const m=[0,.2,.4,.6,1].map(v=>{const p=T.pitchLaw(T.strength({...all(0),scale:v}),8,0,undefined);return sum(p.map((q,j)=>q*T.OFF[8][j]))});
  for(let i=1;i<m.length;i++)assert.ok(m[i]<m[i-1]);
  assert.ok(m[4]<.01);
});
test('音階は長音階のふるいで、二つの音階は五音を共有する',()=>{
  const s=t=>[...Array(12).keys()].filter(n=>T.inScale(n,t));
  assert.deepEqual(s(0),[0,2,4,5,7,9,11]);
  assert.equal(s(8).length,7);assert.equal(s(10).length,7);
  assert.equal(s(8).filter(n=>s(10).includes(n)).length,5);
  assert.ok(s(8).includes(0)&&s(10).includes(0));
});
const run=(lever,bars=400)=>{const l=new T.Line(5),r=[];for(let n=0;n<bars*16;n++)r.push(l.step(n%(8*16),lever));return r.slice(64)};
const share=(r,f)=>r.filter(f).length/r.length;
test('それぞれの制約が、名前のとおりの所を固める',()=>{
  const base={scale:1,beat:.8,loop:.5,home:.3};
  assert.ok(share(run({...base,loop:1}),e=>e.same)>.93);
  assert.ok(share(run({...base,loop:0}),e=>e.same)<.35);
  assert.ok(share(run({...base,home:1}),e=>e.x===0)>.9);
  const free=run({...base,scale:0}).filter(e=>e.off>=.25).length;
  assert.ok(free>.4*(400*16));
  const beat=v=>{const l=new T.Line(5);let k=0;for(let n=0;n<6400;n++)k+=l.step(n%128,{...base,beat:v}).on===T.onBeat(n);return k/6400};
  assert.ok(beat(1)>.98);assert.ok(beat(0)<.6);
});
test('同じ種からは同じ曲ができ、途中から始めても変わらない',()=>{
  const f=(seek)=>{const e=new T.Engine(8000,303);e.reset();e.seek(seek);const L=new Float32Array(8000*2),R=new Float32Array(8000*2);return e.render(L,R,16000)};
  const a=new T.Line(303);let want;const e=new T.Engine(8000,303);for(let n=0;n<=640;n++)want=a.step(n,e.levers(n));
  assert.equal(f(640)[0].x,want.x);assert.equal(f(640)[0].on,want.on);
});
