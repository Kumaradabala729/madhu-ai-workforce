"use strict";
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const base=fs.readFileSync(0,"utf8");
assert.match(base,/^http:\/\/127\.0\.0\.1:\d{1,5}\/[a-f0-9]{48}\/$/);
const url=new URL(base);
const code=["turns","live"].map(id=>fs.readFileSync(__dirname+"/day88_"+id+".js","utf8")).join("\n");
const expected=[
    ["identity","welcome"],["python_fee","fee"],["fee_unavailable","repair"],
    ["payment_concern","empathy"],["stop",null],["beginner","mixed"],
    ["fee_unavailable","repair"],["python_fee","fee"],["installments","empathy"],
    ["stop",null],["playful","joke"],["stop",null]
];
const rounds=Number(process.argv[2]);
assert(Number.isInteger(rounds)&&rounds>=1&&rounds<=20);
const checked=new Set();
let handled=0,interrupted=0;
async function run(round){
    const elements={kavitha:{hidden:false},lang:{value:"te"},replyList:{append(){}}};
    let at=0,posted=0;
    const ctx=vm.createContext({
        location:url,performance:{now:()=>at},crypto:{randomUUID:()=>"mock"},
        document:{getElementById:id=>elements[id]??={},addEventListener(){},
            createElement:()=>({append(){},add(){},style:{},dataset:{}})},
        window:{addEventListener(){}},Option:class {},AbortController,setTimeout,clearTimeout,
        Audio:class {constructor(src){this.src=src;this.paused=true}
            play(){this.paused=false;return Promise.resolve()}pause(){this.paused=true}
            load(){}removeAttribute(){}},
        fetch:async(path,opts)=>{
            assert.equal(path,"turn");
            posted++;
            const r=await fetch(base+path,{...opts,headers:{...opts.headers,Origin:url.origin}});
            assert.equal(r.status,200);
            const info=await r.json();
            assert.deepEqual(Object.keys(info).sort(),["clip","metrics","route","topic","turn"]);
            assert(Object.values(info.metrics).every(v=>v===null||typeof v==="number"||typeof v==="boolean"));
            return {ok:true,json:async()=>info};
        }
    });
    const evaluate=src=>vm.runInContext(src,ctx);
    evaluate(code+`\nsession={};capture=1;let pending;
        const detector=segmenter(recordStart,(...args)=>pending=respond(...args),()=>{});
        globalThis.frame=(level,ms)=>detector.push(new Float32Array(320).fill(level),ms);`);
    function frames(n,level){for(let i=0;i<n;i++)ctx.frame(level,at+=20)}
    const floor=round%2?.0007:0;
    frames(50,floor);
    for(const [route,clip] of expected){
        const overlap=evaluate("!!player");
        frames(10,floor);
        frames(2,.018);frames(20,floor);
        frames(35,.035);frames(32,floor);
        await evaluate("pending");
        const row=evaluate("records.at(-1)");
        assert.equal(row.route,route,"turn "+posted+" got "+(row.route||row.failure));
        assert.equal(row.interrupted,overlap);
        if(overlap){assert(row.onsetToStopCommandMs<=150);interrupted++}
        if(clip){
            const path="clip/kavitha-"+clip;
            assert.equal(evaluate("player.src"),path);
            if(!checked.has(path)){
                const res=await fetch(base+path,{redirect:"error"});
                assert.equal(res.status,200);
                assert.equal(Buffer.from(await res.arrayBuffer()).toString("ascii",0,4),"RIFF");
                checked.add(path);
            }
            evaluate("player.onplaying()");
            assert.equal(row.voice,"kavitha");
        }else assert(evaluate("player===null && history.length===0"));
        handled++;
    }
    assert.equal(posted,expected.length);
    evaluate("closeSession()");
}
(async()=>{
    for(let i=0;i<rounds;i++)await run(i);
    console.log({rounds,handled,interrupted,verifiedClips:checked.size});
})().catch(e=>{console.error(e.message);process.exitCode=1});
