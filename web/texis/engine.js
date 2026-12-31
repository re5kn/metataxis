// Texis: 音の並びをすべて中心の式から引く、アシッドベースの曲。ブラウザの Worker と Node の両方で動く。
(function(root){
'use strict';
const BARS=96, BPM=128, ROOT=33, STEPS=BARS*16; // 33 = A1 (55 Hz)

// ---- 場面 ---- 制約の強さとつまみは 0..1 で [始まり, 終わり]
// scale 音階, beat 拍, loop くり返し, home 中心の音
const SECTIONS=[
 {name:'ひとつの音',from:0,to:8,tonic:8,scale:[1,1],beat:[1,1],loop:[.6,.5],home:[1,.75],cut:[.08,.30],res:[.66,.76],env:[.24,.44],dec:[.28,.34],drive:[.28,.34],kick:1,hat:0,clap:0},
 {name:'中心がゆるむ',from:8,to:24,tonic:8,scale:[1,1],beat:[1,.85],loop:[.26,.46],home:[.45,.10],cut:[.26,.52],res:[.76,.84],env:[.44,.58],dec:[.32,.42],drive:[.34,.44],kick:1,hat:1,clap:0},
 {name:'くり返しがゆるむ',from:24,to:40,tonic:8,scale:[1,1],beat:[.85,.5],loop:[.55,.08],home:[.25,.20],cut:[.38,.60],res:[.80,.88],env:[.52,.64],dec:[.28,.46],drive:[.42,.52],kick:1,hat:1,clap:1},
 {name:'音階が溶ける',from:40,to:52,tonic:8,scale:[.62,.04],beat:[.8,.5],loop:[.55,.68],home:[.24,.10],cut:[.30,.86],res:[.86,.95],env:[.40,.66],dec:[.50,.80],drive:[.40,.60],kick:0,hat:0,clap:0,roll:1},
 {name:'別の音階に固まる',from:52,to:72,tonic:10,scale:[1,1],beat:[1,.9],loop:[.62,.36],home:[.45,.30],cut:[.50,.74],res:[.86,.91],env:[.60,.72],dec:[.30,.50],drive:[.58,.68],kick:1,hat:1,clap:1},
 {name:'拍が溶ける',from:72,to:84,tonic:10,scale:[1,.42],beat:[.6,0],loop:[.55,.12],home:[.32,.20],cut:[.60,.70],res:[.88,.92],env:[.66,.60],dec:[.36,.24],drive:[.62,.66],kick:1,hat:1,clap:1},
 {name:'ひとつの音へ戻る',from:84,to:96,tonic:10,scale:[1,1],beat:[1,1],loop:[.5,.75],home:[.5,1],cut:[.56,.05],res:[.86,.66],env:[.60,.20],dec:[.32,.26],drive:[.56,.26],kick:1,hat:1,clap:0}
];
const secAt=bar=>SECTIONS.find(s=>bar<s.to)||SECTIONS[SECTIONS.length-1];

function rng(seed){let a=seed>>>0;return()=>{a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}

// ---- ふるい ---- 長音階を法 3 と法 4 で書いたもの。tonic をずらすと別の音階になる
const mod=(n,m)=>((n%m)+m)%m;
const inScale=(n,tonic)=>{const t=mod(n-tonic,3),f=mod(n-tonic,4);return t!==2&&f===0||t!==1&&f===1||t===2&&f===2||t!==0&&f===3};
const onBeat=n=>n%8===0||n%8===3||n%8===6||n%16===10||n%16===13;   // 8₀ ∨ 8₃ ∨ 8₆ ∨ 16₁₀ ∨ 16₁₃

// ---- 中心の式 P(x) = μ(x) exp(-Σλφ(x)) / Z ----
// x は四分音きざみの音高（根音から -2..+19 半音）。μ はどれも平等
const PITCH=[];for(let x=-2;x<=19;x+=.25)PITCH.push(x);
const offBy=tonic=>PITCH.map(x=>{let d=9;for(let n=Math.floor(x)-2;n<=x+3;n++)if(inScale(n,tonic))d=Math.min(d,Math.abs(x-n));return d});
const OFF={8:offBy(8),10:offBy(10)};
const strength=l=>({scale:80*l.scale**3,beat:6*l.beat,loop:9*l.loop,home:8*l.home**1.5});
const LINK=1.2;                              // 前の音との隔たり 1 オクターブあたり
const homeCost=x=>x===0?0:x===12?.35:1;
const sameNote=(x,y)=>Math.abs(x-y)<=.75;     // 1小節前と同じ音とみなす幅。この幅の中では漂える
function pitchLaw(L,tonic,before,old){
  const off=OFF[tonic],p=PITCH.map((x,j)=>Math.exp(-L.scale*off[j]**2-L.home*homeCost(x)-LINK*Math.abs(x-before)/12
    -(old===undefined||sameNote(x,old)?0:L.loop)));
  const z=p.reduce((a,b)=>a+b);return p.map(v=>v/z)}
// 二つに一つを選ぶ式。φ は「ふるいと違う」「1小節前と違う」回数
function onLaw(L,n,old){const s=onBeat(n),f=v=>Math.exp(-L.beat*(v!==s)-(old===undefined||v===old?0:L.loop/2));return f(true)/(f(true)+f(false))}
const draw=(p,r)=>{for(let i=0;i<p.length;i++){r-=p[i];if(r<=0)return i}return p.length-1};

const KEYS=['cut','res','env','dec','drive'],LEVERS=['scale','beat','loop','home'];
function auto(song,step){
  const bar=step/16,s=secAt(Math.floor(bar)),x=Math.min(1,(bar-s.from)/(s.to-s.from)),o={};
  for(const k of [...KEYS,...LEVERS])o[k]=s[k][0]+(s[k][1]-s[k][0])*x;
  const q=step/4,i=Math.floor(q)%song.walk.length,j=(i+1)%song.walk.length,f=q-Math.floor(q);
  o.cut=Math.max(.02,Math.min(1,o.cut+song.walk[i]*(1-f)+song.walk[j]*f));
  return o}

class Line{                                   // 一歩ずつ式から引く。覚えているのは直前の16歩だけ
  constructor(seed){this.R=rng(seed);this.mem=[];this.before=0;
    this.walk=[];let w=0;const B=.08;for(let i=0;i<BARS*4;i++){w+=(this.R()-.5)*.07;if(w>B)w=2*B-w;if(w<-B)w=-2*B-w;this.walk.push(w)}}
  step(n,lever){
    const R=this.R,i=n%16,old=this.mem[i],L=strength(lever),tonic=secAt(n>>4).tonic;
    const x=PITCH[draw(pitchLaw(L,tonic,this.before,old&&old.x),R())];
    const on=R()<onLaw(L,n,old&&old.on);
    const keep=old&&R()<1-Math.exp(-L.loop);   // アクセントとスライドは、くり返しだけに従う
    const a=keep?old.a:R()<.32,s=keep?old.s:R()<.27;
    this.before=x;return this.mem[i]={x,on,a,s,off:OFF[tonic][PITCH.indexOf(x)],same:!!old&&old.on===on&&sameNote(x,old.x)}}
}

// ---- 303 風の声: 1発振器 + 4段ラダー + 減衰エンベロープ + アクセント + スライド ----
class Acid{
  constructor(sr){this.sr=sr;this.os=2*sr;this.ph=0;this.f=55;this.tf=55;this.gate=false;this.meg=0;this.amp=0;this.vca=0;this.acc=0;this.cap=0;this.isAcc=false;this.z=[0,0,0,0];this.hp=0;this.fb=0;this.dc=0;this.fcs=300;this.sq=false;this.glide=0}
  note(f,acc,slideIn){this.tf=f;if(slideIn&&this.gate){this.glide=1;this.isAcc=acc;return}
    this.glide=0;this.f=f;this.gate=true;this.meg=1;this.amp=1;this.isAcc=acc;if(acc)this.acc=1}
  off(){this.gate=false}
  set(p,accAmt){const sr=this.sr;this.p=p;
    this.kM=Math.exp(-1/(sr*(this.isAcc?.11:.09+1.1*p.dec*p.dec)));this.kA=Math.exp(-1/(sr*1.3));
    this.kAcc=Math.exp(-1/(sr*.10));this.kG=1-Math.exp(-1/(sr*.022));
    this.kOn=1-Math.exp(-1/(sr*.0015));this.kOff=1-Math.exp(-1/(sr*.006));this.kC=1-Math.exp(-1/(sr*.045));
    this.base=110*Math.pow(2,p.cut*5);this.oct=p.env*4;this.k=4.25*Math.pow(p.res,.8);this.aa=accAmt;
    this.kf=1-Math.exp(-6.283*120/this.os)}
  tick(){
    if(this.glide)this.f+=(this.tf-this.f)*this.kG;
    this.meg*=this.kM;this.amp*=this.kA;this.acc*=this.kAcc;
    this.cap+=(this.acc*this.aa-this.cap)*this.kC;               // 続けて踏むと積み上がるアクセント
    const tv=this.gate?this.amp*(1+(this.isAcc?.75*this.aa:0)):0;
    this.vca+=(tv-this.vca)*(this.gate?this.kOn:this.kOff);
    let fc=this.base*Math.pow(2,this.meg*this.oct+this.cap*2.4*(.3+this.p.res)-this.oct*.18);
    if(fc>11000)fc=11000;if(fc<40)fc=40;
    this.fcs+=(fc-this.fcs)*.08;
    const g=Math.tan(Math.PI*this.fcs/this.os),G=g/(1+g),i1=1/(1+g),k=this.k,z=this.z;
    const D=1/(1+k*G*G*G*G),dt=this.f/this.os;let out=0;
    for(let n=0;n<2;n++){
      this.ph+=dt;if(this.ph>=1)this.ph-=1;
      const ph=this.ph;let x;
      const bl=q=>q<dt?(q/=dt,q+q-q*q-1):q>1-dt?(q=(q-1)/dt,q*q+q+q+1):0;
      if(this.sq){let q=ph+.5;if(q>=1)q-=1;x=(ph<.5?1:-1)+bl(ph)-bl(q);x*=.75}else x=1-2*ph+bl(ph);
      const S=i1*(G*G*G*z[0]+G*G*z[1]+G*z[2]+z[3]);
      let u=(x*.55*(1+.28*k)-k*(S-this.hp))*D;
      u=u/(1+Math.abs(u)*.32);                                   // 発振を抑える飽和
      let v,y=u;
      for(let j=0;j<4;j++){v=(y-z[j])*G;y=v+z[j];z[j]=y+v}
      this.hp+=(y-this.hp)*this.kf*.5;                           // 帰還路の低域を落とし、低音を保つ
      out+=y;
    }
    out*=.5*this.vca;
    const d=1+this.p.drive*9, a=.12*this.p.drive;
    let s=Math.tanh(out*d*.8+a)-Math.tanh(a);s*=.95/Math.pow(d,.28);
    this.dc+=(s-this.dc)*.0006;return s-this.dc;
  }
}

class Engine{
  constructor(sr,seed){
    this.sr=sr;this.seed=seed||303;this.song=new Line(this.seed);this.R=rng(77);
    this.A=new Acid(sr);
    this.manual={};this.accent=.75;this.bpm=BPM;this.wave='saw';
    this.mute={bass:false,drums:false};
    this.pos=0;this.cnt=0;this.end=false;this.log=[];this.reset();
  }
  reset(){const sr=this.sr;this.step=-1;this.kt=9;this.ht=9;this.ot=9;this.ct=9;this.st=9;this.sv=0;this.hv=0;this.duck=0;
    this.dl=new Float32Array(sr*2|0);this.dr=new Float32Array(sr*2|0);this.di=0;this.dlp=0;this.drp=0;
    this.hz=[0,0,0,0];this.hph=[0,0,0,0,0,0];this.cz=[0,0];this.gA=-1;this.tail=0;
    this.rv=[1557,1617,1491,1422,1277,1356].map(n=>({b:new Float32Array(Math.round(n*sr/44100)),i:0,l:0}));this.kp=0}
  value(k,step){return this.manual[k]!==undefined?this.manual[k]:this.au[k]}
  seek(step){this.song=new Line(this.seed);this.ahead=null;for(let n=0;n<step;n++)this.song.step(n,this.levers(n));
    this.step=step-1;this.cnt=0;this.end=false;this.A.off();this.tie=false;this.gA=-1;this.tail=0}
  levers(n){const o=auto(this.song,n);for(const k of LEVERS)if(this.manual[k]!==undefined)o[k]=this.manual[k];return o}
  next(){
    const n=++this.step;if(n>=STEPS){this.end=true;return}
    const i=n%16,bar=n>>4,s=secAt(bar),R=this.R,mel=c=>440*Math.pow(2,(ROOT+c-69)/12);
    const e=this.ahead||this.song.step(n,this.levers(n));
    this.ahead=n+1<STEPS?this.song.step(n+1,this.levers(n+1)):null;     // スライドのため、一歩先まで引いておく
    if(e.on){this.A.note(mel(e.x),e.a,this.tie);this.tie=e.s&&!!this.ahead&&this.ahead.on;this.gA=this.tie?1.02:.56}else this.tie=false;
    const rb=bar-s.from,left=s.to-bar;
    if(!this.mute.drums){
      if(s.kick&&(bar>=4)&&i%4===0&&!(left===1&&i>=12&&bar<84))this.kt=0;
      if(s.hat){if(i%4===2)this.ot=0;else if(i%2===0||(n+4)%5===2){this.ht=0;this.hv=i%4===0?.35:.5+R()*.2}}
      if(s.clap&&(i===4||i===12))this.ct=0;
      if(s.roll&&rb>=8){const x=(n-(s.from+8)*16)/64;if(x<.5?i%4===0:x<.75?i%2===0:true){this.st=0;this.sv=.10+.5*x}}
    }
    this.log.push({t:this.cnt,step:n,x:e.x,on:e.on,a:e.a,s:this.tie,off:e.off,same:e.same});
  }
  render(L,Rr,N){
    const sr=this.sr;this.log=[];let t=0;
    while(t<N){
      const spb=sr*60/this.bpm/4;
      if(!this.end&&this.cnt<=0){this.cnt0=t;this.next();if(this.log.length)this.log[this.log.length-1].t=t;this.cnt+=spb;this.el=0}
      const frac=this.end?0:1-this.cnt/spb;
      this.au=auto(this.song,Math.max(0,Math.min(STEPS-1,this.step+frac)));
      const p={};for(const k of [...KEYS,...LEVERS])p[k]=this.value(k);this.now=p;
      this.A.sq=this.wave==='square';this.A.set(p,this.accent);
      const M=Math.min(N-t,this.end?N-t:Math.max(1,Math.ceil(this.cnt)),32);
      const dT=Math.round(sr*60/this.bpm*.75),dn=this.dl.length,m=this.mute;
      for(let q=0;q<M;q++,t++){
        const x=this.el/spb;this.el++;
        if(this.gA>0&&x>=this.gA&&this.gA<1){this.A.off();this.gA=-1}
        if(this.end)this.A.off();
        const dt=1/sr;
        let a=this.A.tick();if(m.bass)a=0;
        // キック
        let k=0;if(this.kt<.6){const f=46+190*Math.exp(-this.kt*42)+60*Math.exp(-this.kt*12);this.kp=this.kt===0?0:this.kp+f*dt;
          k=Math.tanh(Math.sin(6.28318*this.kp)*1.9*Math.exp(-this.kt*8.5))*.95+(this.kt<.004?(this.R()-.5)*.5:0);
          this.kt+=dt}
        const duck=this.kt<.25?1-.42*Math.exp(-this.kt*16):1;
        // ハット（6つの矩形波と雑音）
        let h=0;const he=(this.ht<.12?this.hv*Math.exp(-this.ht*70):0)+(this.ot<.4?.62*Math.exp(-this.ot*13):0);this.ht+=dt;this.ot+=dt;
        if(he>1e-4){let r=0;const F=[2053,3141,3697,4567,5401,6173];for(let j=0;j<6;j++){this.hph[j]=(this.hph[j]+F[j]*dt)%1;r+=this.hph[j]<.5?1:-1}
          r=r*.11+(this.R()*2-1)*.55;const z=this.hz;const c=.52;z[0]+=c*(r-z[0]);let y=r-z[0];z[1]+=c*(y-z[1]);y-=z[1];h=y*he*.62}
        // クラップとスネアのロール
        let c=0;if(this.ct<.35||this.st<.2){const w=this.R()*2-1;let ce=0;
          if(this.ct<.35){const u=this.ct;ce=u<.03?Math.exp(-(u%.01)*260):Math.exp(-(u-.03)*17)}
          if(this.st<.2)ce+=this.sv*1.5*Math.exp(-this.st*26);
          const z=this.cz,f=2*Math.sin(Math.PI*1450/sr);z[0]+=f*z[1];const hh=w-z[0]-.75*z[1];z[1]+=f*hh;c=z[1]*ce*.62;
          if(this.st<.2)c+=Math.sin(6.283*190*this.st)*this.sv*.35*Math.exp(-this.st*30)}
        this.ct+=dt;this.st+=dt;
        // こだま（付点8分）
        const di=this.di,rd=(di-dT+dn)%dn;let eL=this.dl[rd],eR=this.dr[rd];
        this.dlp+=.28*(eL-this.dlp);this.drp+=.28*(eR-this.drp);
        const send=a*.20;
        this.dl[di]=send+this.drp*.46;this.dr[di]=this.dlp*.62;this.di=(di+1)%dn;
        // 小さな残響
        const ri=(c*.32+h*.04+a*.05);let rl=0,rr=0;
        for(let j=0;j<6;j++){const v=this.rv[j],o=v.b[v.i];v.l+=.38*(o-v.l);v.b[v.i]=ri+v.l*.80;v.i=(v.i+1)%v.b.length;if(j&1)rr+=o;else rl+=o}
        const du=duck;
        let l=k*.56+a*1.18*du+h*.95+c*.62+eL*.62*du+rl*.20*du;
        let r=k*.56+a*1.18*du+h*1.08+c*.56+eR*.62*du+rr*.20*du;
        L[t]=Math.tanh(l*1.02)*.93;Rr[t]=Math.tanh(r*1.02)*.93;
      }
      if(!this.end)this.cnt-=M;else this.tail+=M;
    }
    return this.log;
  }
}
const api={BARS,BPM,STEPS,SECTIONS,KEYS,LEVERS,PITCH,OFF,strength,pitchLaw,onLaw,onBeat,inScale,secAt,auto,Line,Engine};
if(typeof module!=='undefined'&&module.exports)module.exports=api;
root.Texis=api;
// Worker として読み込まれたときは、頼まれた長さの音を作って返す
if(typeof WorkerGlobalScope!=='undefined'&&root instanceof WorkerGlobalScope){
  let e,ep=0;
  root.onmessage=({data:d})=>{
    if(d.init)e=new Engine(d.init.sr,d.init.seed);
    if(d.set)Object.assign(e,d.set);
    if(d.seek!==undefined){if(d.seed)e.seed=d.seed;e.reset();e.seek(d.seek);ep=d.ep}
    if(d.need){const L=new Float32Array(d.need),R=new Float32Array(d.need),log=e.render(L,R,d.need);
      root.postMessage({L,R,log,now:e.now,end:e.end&&e.tail>e.sr*3,ep},[L.buffer,R.buffer])}
  };
}
})(typeof self!=='undefined'?self:globalThis);
