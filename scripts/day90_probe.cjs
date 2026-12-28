"use strict";
// Read only synthetic 16 kHz mono signed PCM supplied by the local probe.
const fs=require("node:fs"), vm=require("node:vm"), path=require("node:path");
const segmenter=vm.runInNewContext(fs.readFileSync(path.join(__dirname,"day88_turns.js"),"utf8")+"\nsegmenter");
const pcm=fs.readFileSync(0);
if(!pcm.length||pcm.length>256000||pcm.length%2)throw Error("Invalid synthetic turn");
const ends=[];
let seed=17;
const detector=segmenter(()=>{},samples=>ends.push(samples),()=>{});
for(let k=-70;k<Math.ceil(pcm.length/640)+45;k++){
    const frame=new Float32Array(320);
    for(let j=0;j<320;j++){
        const i=640*k+2*j;
        seed=(Math.imul(seed,1664525)+1013904223)>>>0;
        const noise=process.argv[2]==="noise" ? .003*(seed/2147483648-1) : 0;
        frame[j]=noise+(i>=0&&i<pcm.length?pcm.readInt16LE(i)/32768:0);
    }
    detector.push(frame,(k+71)*20);
}
if(ends.length===1&&ends[0])process.stdout.write(Buffer.from(ends[0].buffer));
