"use strict";
// Offline detector replay. Run from the repository root with the local Day 88 clips.
const fs=require("node:fs"),crypto=require("node:crypto"),assert=require("node:assert/strict");
const source=fs.readFileSync(process.argv.includes("--baseline")?
    "tmp/day88/before-quiet.js":"scripts/day88_turns.js","utf8");
const segmenter=require("node:vm").runInThisContext(source+"\nsegmenter");
const model=process.argv.includes("--holdout")?"venkatesh":"syspin";
const dir="tmp/day88/bench/"+model+"/";
const trials=fs.readFileSync(dir+"tts-te.jsonl","utf8").trim().split(/\r?\n/).map(JSON.parse).filter(t=>t.ok);
assert.equal(trials.length,42);
function replay(samples,gain,noise){
    const starts=[],ends=[];
    const detector=segmenter(t=>starts.push(t),(pcm,t,cut)=>ends.push({t,cut}),()=>{});
    let seed=88,first=Infinity,last=-1;
    const frame=new Float32Array(320);
    for(let i=-65;i<Math.ceil(samples.length/320)+40;i++){
        let power=0;
        for(let j=0;j<320;j++){
            const x=samples[i*320+j]||0;
            seed=(Math.imul(seed,1664525)+1013904223)>>>0;
            frame[j]=gain*x+noise*(seed/2147483648-1)*Math.sqrt(3);
            power+=x*x;
        }
        if(Math.sqrt(power/320)>.012){first=Math.min(first,i*20);last=(i+1)*20;}
        detector.push(frame,(i+66)*20);
    }
    const complete=starts.length===1 && ends.length===1 && !ends[0].cut &&
        starts[0]-1300<=first+220 && ends[0].t-1300>=last-220;
    return {detected:+!!starts.length,split:+(starts.length>1),complete:+complete};
}
const results=[];
for(const [gain,noise] of [[1,.001],[.05,.001],[.025,.0005],[.1,.003]]){
    const row={gain,noise,n:0,detected:0,split:0,complete:0};
    for(const trial of trials){
        assert.match(trial.id,/^te-[a-z]+-[0-9]+$/);
        const wav=fs.readFileSync(dir+trial.id+".wav");
        assert.equal(crypto.createHash("sha256").update(wav).digest("hex"),trial.sha);
        assert.equal(wav.toString("ascii",36,40),"data");
        assert.equal(wav.readUInt32LE(24),16000);
        const samples=Float32Array.from(new Int16Array(wav.buffer,wav.byteOffset+44,(wav.length-44)/2),v=>v/32768);
        const scores=replay(samples,gain,noise);
        for(const key of Object.keys(scores))row[key]+=scores[key];
        row.n++;
    }
    results.push(row);
}
const falseStarts=[.0005,.001,.003,.006,.012].map(noise=>replay(new Float32Array(160000),0,noise).detected);
console.log(JSON.stringify({model,results,falseStarts}));
