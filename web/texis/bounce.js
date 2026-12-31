// node bounce.js out.wav [seed]  録音ファイルを書き出す
const {Engine,BARS,BPM}=require('./engine.js'),fs=require('fs');
const sr=44100,e=new Engine(sr,+process.argv[3]||303),n=Math.round(sr*(BARS*240/BPM+5)),L=new Float32Array(n),R=new Float32Array(n);
e.reset();e.seek(0);const t0=Date.now();const C=2048;for(let i=0;i<n;i+=C){const m=Math.min(C,n-i);e.render(L.subarray(i,i+m),R.subarray(i,i+m),m)}
console.log('render s',(Date.now()-t0)/1000,'audio s',n/sr);
const f=Math.round(sr*3);for(let i=0;i<f;i++){const g=i/f;L[n-1-i]*=g;R[n-1-i]*=g}
const b=Buffer.alloc(44+n*4);b.write('RIFF',0);b.writeUInt32LE(36+n*4,4);b.write('WAVEfmt ',8);b.writeUInt32LE(16,16);b.writeUInt16LE(1,20);b.writeUInt16LE(2,22);b.writeUInt32LE(sr,24);b.writeUInt32LE(sr*4,28);b.writeUInt16LE(4,32);b.writeUInt16LE(16,34);b.write('data',36);b.writeUInt32LE(n*4,40);
let bad=0;for(let i=0;i<n;i++){if(!isFinite(L[i])||!isFinite(R[i]))bad++;b.writeInt16LE(Math.max(-1,Math.min(1,L[i]||0))*32767|0,44+i*4);b.writeInt16LE(Math.max(-1,Math.min(1,R[i]||0))*32767|0,46+i*4)}
console.log('NaN',bad);fs.writeFileSync(process.argv[2],b);
