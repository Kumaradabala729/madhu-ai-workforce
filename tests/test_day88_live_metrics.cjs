const {test}=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const source=require("node:fs").readFileSync(require("node:path").join(__dirname,"../scripts/day88_live.js"),"utf8");
function lab(){
    const el={},downloads=[];
    let serial=0;
    const ctx=vm.createContext({
        crypto:{randomUUID:()=>String(++serial)},performance:{now:()=>100},
        document:{getElementById:id=>el[id]??={},addEventListener(){},createElement:()=>({click(){}})},
        window:{addEventListener(){}},setTimeout(){},clearTimeout(){},Blob,AbortController,
        location:{pathname:"/local/"},
        URL:{createObjectURL(blob){downloads.push(blob)}},
        Audio:class {play(){return Promise.resolve()}pause(){}removeAttribute(){}load(){}}
    });
    const run=code=>vm.runInContext(code,ctx);
    run(source+"\nsession={};capture=1;");
    return {run,downloads,el};
}
test("retire a previous course after ambiguous, failed or clipped input",async()=>{
 for(const mode of ["clipped","error","clarify","complaint","human_escalation","demo_question"]){
  const {run}=lab();
  run('history=["Python"];recordStart(0);globalThis.audio=new Int16Array([123])');
  run('globalThis.fetch=async()=>({ok:'+ (mode!=="error") +',json:async()=>({turn,topic:"Python",route:"'+mode+'"})})');
  await run("respond(audio,250,"+(mode==="clipped")+")");
  assert.equal(run("history.length"),0,mode);
  assert.equal(run("audio[0]"),0);
 }
});
test("a stale answer cannot replace the current course during a barge-in",async()=>{
 const {run}=lab();
 run('history=["Python"];recordStart(0);globalThis.fetch=()=>new Promise(resolve=>globalThis.finish=resolve);globalThis.old=respond(new Int16Array(320),150,false)');
 assert.equal(run("history.length"),0);
 run('recordStart(200);globalThis.fetch=async()=>({ok:true,json:async()=>({turn,topic:"Java",route:"fee_unavailable"})})');
 await run("respond(new Int16Array(320),500,false)");
 await run('finish({ok:true,json:async()=>({turn:1,topic:"Python",route:"python_fee"})});old');
 assert.equal(run("history.join()"),"Java");
});
test("Telugu fee clarification prompts for just the name and clears on the next turn",async()=>{
 const {run,el}=lab();
 run('$("lang").value="te";recordStart(10);globalThis.fetch=async()=>({ok:true,json:async()=>({turn,topic:"unknown",route:"clarify",metrics:{clarification:"course_unresolved"}})})');
 await run("respond(new Int16Array(320),150,false)");
 assert.match(el.response.textContent,/పైథాన్ కోర్సు లేదా జావా/);
 run("recordStart(300)");
 assert.equal(el.response.textContent,"");
});
test("repeated downloads share the same page ID and preserve earlier turns",async()=>{
    const {run,downloads,el}=lab();
    run("recordStart(10)");el.download.onclick();
    run("capture++;recordStart(20)");el.download.onclick();
    const [a,b]=await Promise.all(downloads.map(async blob=>JSON.parse(await blob.text())));
    assert.equal(a.session,b.session);
    assert.deepEqual(a.records,b.records.slice(0,1));
    assert.deepEqual(b.records.map(r=>r.capture),[1,2]);
    assert.deepEqual(b.incompleteTurns,b.records.map(r=>r.turn));
    assert.match(el.saved.textContent,/unfinished/);
});
test("short detected spans are visible and completed replies are distinguished from unfinished input",async()=>{
    const {run,downloads,el}=lab();
    run('recordStart(10);globalThis.fetch=async()=>({ok:true,json:async()=>({turn,topic:"unknown",route:"clarify",clip:"clarify"})})');
    await run("respond(new Int16Array(320),150,false)");
    run("player.onplaying()");
    assert.match(el.span.textContent,/0.14 s/);
    assert.match(el.span.textContent,/microphone level/);
    el.download.onclick();
    assert.deepEqual(JSON.parse(await downloads[0].text()).incompleteTurns,[]);
    run("closeSession()");
    assert.equal(el.level.value,0);
});
test("recognition failures log only safe categories and clear PCM",async()=>{
    for (const reason of ["memory_guard","worker_timeout","private detail","no_speech"]){
        const {run}=lab();
        run('recordStart(10);globalThis.pcm=new Int16Array([12]);');
        const status=reason==="no_speech"?422:503;
        run('globalThis.fetch=async()=>({ok:false,status:'+status+',json:async()=>({failure:'+JSON.stringify(reason)+'})})');
        await run("respond(pcm,50,false)");
        const row=run("records[0]");
        assert.equal(row.failed,true);
        assert.equal(row.failure,reason==="private detail"?"http_error":reason);
        assert.equal(row.httpStatus,status);
        if(reason==="no_speech")assert.match(run('$("status").textContent'),/repeat the full question/);
        assert.equal(run("pcm[0]"),0);
        assert.equal(run("request"),null);
    }
});
test("only active playback overlapping onset gets a stop measurement",()=>{
    for(const [events,onset,expected] of [
        ["",100,false],["player.onplaying()",90,false],
        ["player.onplaying();player.onwaiting()",100,false],
        ["player.onplaying();player.onended()",100,false],
        ["player.onplaying()",100,true]
    ]){
        const {run}=lab();
        run('play("intro",{turn})');
        run(events);
        const row=run("recordStart("+onset+");records[0]");
        assert.equal(row.interrupted,expected);
        assert.equal("onsetToStopCommandMs" in row,expected);
    }
});
test("preparation uses the selected synthetic fixture without creating a live turn",async()=>{
    const {run,el,downloads}=lab();
    run(`session=null;$("lang").value="te";globalThis.calls=[];
        const wave=new ArrayBuffer(8044),v=new DataView(wave);
        v.setUint32(0,0x52494646);v.setUint32(8,0x57415645);
        v.setUint32(12,0x666d7420);v.setUint32(16,16,true);
        v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,16000,true);
        v.setUint16(34,16,true);v.setUint32(36,0x64617461);v.setUint32(40,8000,true);
        globalThis.fetch=async(url,opts)=>{
          calls.push([url,opts.body?.byteLength]);
          return {ok:true,arrayBuffer:async()=>wave,
             json:async()=>({turn:1,metrics:{cold:true},topic:"Python",clip:"never-play"})}
        };`);
    await el.prepare.onclick();
    assert.equal(run("JSON.stringify(calls)"),'[["clip/te-fee-100",null],["turn",8000]]');
    assert.equal(run("player===null&&session===null&&!history.length&&!turn"),true);
    assert.equal(el.start.disabled,false);
    el.download.onclick();
    const result=JSON.parse(await downloads[0].text());
    assert.deepEqual(result.records,[]);
    assert.equal(result.preparation[0].cold,true);
});
test("preparation rejects malformed fixtures and unlocks controls",async()=>{
    const {run,el}=lab();
    run('session=null;globalThis.fetch=async()=>({ok:true,arrayBuffer:async()=>new ArrayBuffer(80)})');
    await el.prepare.onclick();
    assert.match(el.status.textContent,/unavailable/);
    assert.equal(el.start.disabled,false);
    assert.equal(run("preparation.length"),0);
});
test("listener can report missed attempts even when the detector emitted no turn",async()=>{
    const {run,el,downloads}=lab();
    el.speak.onclick();run("player.onplaying()");
    el.observed.value="missed";el.observed.onchange();
    assert.equal(el.progress.textContent,"1 of 1 introductions rated");
    el.speak.onclick();run("player.onplaying()");
    assert.equal(el.observed.value,"");
    el.observed.value="private text";el.observed.onchange();
    assert.equal(el.progress.textContent,"1 of 2 introductions rated");
    el.download.onclick();
    const report=JSON.parse(await downloads[0].text());
    assert.deepEqual(report.records,[]);
    assert.deepEqual(report.introductions.map(r=>r.observation),["missed",null]);
    assert.ok(report.introductions.every(r=>r.playEventMs===0));
});
test("stop clears the last course so a later fee question cannot reuse it",async()=>{
    const {run}=lab();
    run('history=["Python"];recordStart(10);globalThis.fetch=async()=>({ok:true,json:async()=>({turn,topic:"unknown",route:"stop",clip:null})})');
    await run("respond(new Int16Array(320),150,false)");
    assert.equal(run("history.length"),0);
    assert.equal(run("player"),null);
});
test("review earlier trials after stopping without changing playback evidence",async()=>{
    const {run,el,downloads}=lab();
    el.speak.onclick();run("player.onplaying();recordStart(100)");
    el.speak.onclick();run("player.onplaying();player.onended()");
    el.stop.onclick();el.download.onclick();
    assert.match(el.saved.textContent,/Unrated introductions: 2/);
    el.earlier.onclick();el.observed.value="wrong";el.observed.onchange();
    el.later.onclick();assert.equal(el.observed.value,"");
    el.observed.value="silent";el.observed.onchange();
    el.earlier.onclick();assert.equal(el.observed.value,"wrong");
    el.download.onclick();
    const report=JSON.parse(await downloads[1].text());
    assert.deepEqual(report.introductions.map(x=>x.observation),["wrong","silent"]);
    assert.deepEqual(report.introductions.map(x=>x.playbackEnded),[false,true]);
    assert.equal(run("session===null&&player===null"),true);
});
test("an unresolved fee replaces the old subject for exactly one answer",async()=>{
    const {run,el}=lab();
    run(`history=["Python"];globalThis.sent=[];
        globalThis.fetch=async(url,opts)=>{
            sent.push(opts.headers["X-Topic"]);
            return {ok:true,json:async()=>({turn,topic:"unknown",route:"clarify",
                metrics:{clarification:sent.length===1?"course_unresolved":"request_unresolved"}})};
        }`);
    for(let i=0;i<3;i++)await run("recordStart(10);respond(new Int16Array(320),50,false)");
    assert.equal(run("JSON.stringify(sent)"),'["Python","awaiting_fee_course","unknown"]');
    run('history=["awaiting_fee_course"]');
    el.speak.onclick();
    assert.equal(run("history.length"),0);
});
