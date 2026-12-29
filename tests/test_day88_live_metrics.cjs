const {test}=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const source=require("node:fs").readFileSync(require("node:path").join(__dirname,"../scripts/day88_live.js"),"utf8");
function lab(trial=false){
    const el={},downloads=[];
    if(trial)el.consent={type:"checkbox",checked:false};
    let serial=0;
    const ctx=vm.createContext({
        crypto:{randomUUID:()=>String(++serial)},performance:{now:()=>100},
        document:{getElementById:id=>el[id]??={},addEventListener(){},createElement:()=>({click(){}})},
        window:{addEventListener(){}},setTimeout(){},clearTimeout(){},Blob,AbortController,
        location:{pathname:"/local/"},
        URL:{createObjectURL(blob){downloads.push(blob);return "blob:mock"},revokeObjectURL(){}},
        Audio:class {constructor(src){this.src=src}play(){return Promise.resolve()}pause(){}removeAttribute(){}load(){}}
    });
    const run=code=>vm.runInContext(code,ctx);
    run(source+"\nsession={};capture=1;");
    return {run,downloads,el};
}
test("trial prepares only after consent and stops before microphone on setup failure",async()=>{
    const {run,el}=lab(true);
    run(`session=null; globalThis.calls=[];
        globalThis.AudioContext=class{constructor(){this.sampleRate=16000}
          async resume(){} async close(){}};
        globalThis.fetch=async(url,opts)=>{
            calls.push([url,opts.body.byteLength,opts.headers["X-Trial-Consent"]]);
            return {ok:false}
        }`);
    await el.start.onclick();
    assert.equal(run("calls.length"),0);
    el.consent.checked=true;
    await el.start.onclick();
    assert.equal(run("JSON.stringify(calls)"),'[["prepare",0,"saaras-te"]]');
    assert.equal(run("session===null && preparing===null"),true);
    assert.match(el.status.textContent,/setup unavailable/);
});
test("trial cancellation rejects a delayed ready response",async()=>{
    const {run}=lab(true);
    run(`$("consent").checked=true;
        globalThis.fetch=()=>new Promise(resolve=>globalThis.done=resolve);
        globalThis.pending=prepareTrial(session);closeSession();
        done({ok:true,json:async()=>({ready:true})})`);
    assert.equal(await run("pending"),false);
    assert.equal(run("preparation.length"),0);
});
test("consented trial prepares before audio capture and releases it on revocation",async()=>{
    const {run,el}=lab(true);
    run(`session=null;$("consent").checked=true;
        globalThis.events=[];
        globalThis.AudioContext=class{
            constructor(){this.sampleRate=16000;this.audioWorklet={addModule:async()=>{}}}
            async resume(){} async close(){}
            createMediaStreamSource(){return {connect(){},disconnect(){}}}
        };
        globalThis.AudioWorkletNode=class{constructor(){this.port={}}disconnect(){}};
        globalThis.segmenter=()=>({});
        globalThis.fetch=async(url,opts)=>{
            events.push([url,opts.body.byteLength]);
            return {ok:true,json:async()=>({ready:true})}
        };
        globalThis.navigator={mediaDevices:{getUserMedia:async()=>{
            events.push("capture");
            return {getTracks:()=>[{stop:()=>events.push("released")}]}
        }}};`);
    await el.start.onclick();
    assert.equal(run("JSON.stringify(events)"),'[["prepare",0],"capture"]');
    assert.equal(run("preparation[0].localSetup"),true);
    el.consent.checked=false;
    el.consent.onchange();
    assert.equal(run("events.at(-1)"),"released");
    assert.equal(run("session"),null);
});
test("Java fee reply allows one payment concern and retires the fee before stop",async()=>{
    const {run}=lab();
    run(`$("kavitha").hidden=false;$("lang").value="te";
        globalThis.sent=[];globalThis.answers=[
            ["python_fee","Python","kavitha-fee"],
            ["fee_unavailable","Java","kavitha-repair"],
            ["payment_concern","unknown","kavitha-empathy"],
            ["stop","unknown",null]];
        globalThis.fetch=async(url,opts)=>{
            sent.push(opts.headers["X-Topic"]);
            const [route,topic,clip]=answers.shift();
            return {ok:true,json:async()=>({turn,topic,route,clip,metrics:{}})}
        }`);
    for(let i=0;i<4;i++){
        await run("recordStart(10);respond(new Int16Array(320),50,false)");
        if(i===2)assert.equal(run("player.src"),"clip/kavitha-empathy");
    }
    assert.equal(run("JSON.stringify(sent)"),'["unknown","Python","java_fee_unavailable","unknown"]');
    assert.equal(run("player===null&&!history.length"),true);
});
test("Kavitha review starts on playback once, retains only a bounded rating and clears on skip",async()=>{
 const {run,el}=lab();
 run(`$("kavitha").hidden=false;$("lang").value="te";
     globalThis.labels=[];
     $("replyList").append=x=>labels.push(x);
     globalThis.Option=class {};
     document.createElement=()=>({style:{},dataset:{},add(){},append(x){this.select=x}});
     recordStart(10);globalThis.fetch=async()=>({ok:true,json:async()=>({turn,topic:"Python",
     route:"installments",clip:"kavitha-empathy",metrics:{courseCue:false,feeCue:true,stopCue:false}})})`);
 await run("respond(new Int16Array(320),150,false)");
 assert.equal(run("labels.length"),0);
 run("player.onplaying();player.onwaiting();player.onplaying()");
 assert.equal(run("labels.length"),1);
 assert.match(run("labels[0].textContent"),/Recognized cues: fee/);
 assert.equal(el.turnRatings.hidden,false);
 assert.equal(run("history[0]"),"Python");
 assert.equal(run("records[0].voice"),"kavitha");
 for(const value of ["2","0","6","private","1.5","4"]){
    run(`labels[0].select.value="${value}";labels[0].select.onchange()`);
    assert.equal(run("records[0].replyRating"),["2","4"].includes(value)?Number(value):undefined);
 }
});
test("an interruption review can distinguish an attempted stop from noise without routing it",()=>{
    const {run}=lab();
    run(`globalThis.Option=class {};
        document.createElement=()=>({style:{},dataset:{},add(){},append(x){this.select=x}});
        globalThis.labels=[];$("interruptList").append=x=>labels.push(x);
        history=["Python"];
        globalThis.r={onset:1,endpoint:138,turn:1,interrupted:false,route:"clarify"};
        reviewInterruption(r);r.interrupted=true;reviewInterruption(r)`);
    assert.equal(run("labels.length"),1);
    for(const value of ["stop","noise","question","private",""]){
        run(`labels[0].select.value="${value}";labels[0].select.onchange()`);
        assert.equal(run("r.interruptionLabel"),["stop","noise","question"].includes(value)?value:undefined);
        assert.equal(run("r.route"),"clarify");
        assert.equal(run("history[0]"),"Python");
    }
});
test("only a short unresolved interruption with no cues gets the quiet prompt",async()=>{
    for(const [span,interrupted,route,courseCue,quiet] of [
        [137,true,"clarify",false,true],[180,true,"clarify",false,false],
        [137,false,"clarify",false,false],[137,true,"clarify",true,false],
        [137,true,"stop",false,false]
    ]){
        const {run,el}=lab();
        run(`$("lang").value="te";$("kavitha").hidden=false;
            history=["Java"];recordStart(10);records[0].interrupted=${interrupted};
            globalThis.fetch=async()=>({ok:true,json:async()=>({turn,topic:"unknown",
                route:"${route}",clip:${route==="stop"?"null":'"te-clarify"'},
                metrics:{clarification:"request_unresolved",courseCue:${courseCue},
                feeCue:false,stopCue:${route==="stop"}}})})`);
        await run(`respond(new Int16Array(320),${span+10},false)`);
        assert.equal(run("!!records[0].briefInterruption"),quiet);
        assert.equal(run("player===null"),quiet||route==="stop");
        assert.equal(run("history.length"),0);
        if(quiet){
            assert.match(el.response.textContent,/స్పష్టంగా/);
            assert.equal(run("records[0].route"),"clarify");
            assert.equal(run("records[0].choiceOffered"),undefined);
        }
    }
});
test("optional introduction labels never supply a course, personal text or an answer",async()=>{
 const {run,el,downloads}=lab();
 el.lang.value="te";
 el.speak.onclick();
 el.trialInput.value="python";el.trialInput.onchange();
 el.speak.onclick();
 assert.equal(el.trialInput.value,"");
 el.trialInput.value="private text";el.trialInput.onchange();
 el.earlier.onclick();
 assert.equal(el.trialInput.value,"python");
 run('recordStart(5);globalThis.fetch=async(_,opts)=>{globalThis.headers=opts.headers;return {ok:true,json:async()=>({turn,route:"clarify",topic:"unknown"})}}');
 await run("respond(new Int16Array(320),150,false)");
 assert.equal(run('headers["X-Topic"]'),"unknown");
 assert.equal(run("records[0].route"),"clarify");
 el.download.onclick();
 const result=JSON.parse(await downloads[0].text());
 assert.equal(result.introductions[0].trialInput,"python");
 assert.equal(result.introductions[1].trialInput,undefined);
 assert.equal(JSON.stringify(result).includes("private text"),false);
});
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
async function feePrompt(){
    const fixture=lab();
    const {run}=fixture;
    run(`$("lang").value="te";globalThis.clips=[];
        globalThis.Audio=class {constructor(key){clips.push(key)}play(){return Promise.resolve()}pause(){}removeAttribute(){}load(){}};
        recordStart(10);globalThis.fetch=async()=>({ok:true,json:async()=>({turn,topic:"unknown",
        route:"clarify",clip:"te-fees",metrics:{clarification:"course_unresolved"}})})`);
    await run("respond(new Int16Array(320),150,false)");
    return fixture;
}
test("Kavitha clarification keeps its question visible and manual choices stay in voice",async()=>{
    for(const [id,expected] of [["javaFee","kavitha-repair"],["pythonFee","kavitha-fee"]]){
        const {run,el}=await feePrompt();
        run('$("kavitha").hidden=false;recordStart(250)');
        await run("respond(new Int16Array(320),400,false)");
        assert.equal(run("clips.at(-1)"),"clip/kavitha-listen");
        assert.equal(run("records.at(-1).spokenFallback"),true);
        assert.equal(run("records.at(-1).route"),"clarify");
        assert.match(el.response.textContent,/ఏ కోర్సు ఫీజు/);
        el[id].onclick();
        assert.equal(run("clips.at(-1)"),"clip/"+expected);
        assert.equal(run("records.at(-1).manualRecovery"),"selected");
    }
});
test("a repeated fee miss waits for the listener without looping the same recording",async()=>{
    const {run,el}=await feePrompt();
    run(`$("kavitha").hidden=false; recordStart(200);
        $("replyList").append=()=>{};
        globalThis.Option=class {};
        document.createElement=()=>({style:{},dataset:{},add(){},append(){}});
        globalThis.fetch=async()=>({ok:true,json:async()=>({turn,route:"clarify",
            clip:"te-clarify",topic:"unknown",metrics:{feeCue:true,clarification:"request_unresolved"}})})`);
    await run("respond(new Int16Array(320),350,false)");
    run("player.onplaying()");
    assert.equal(el.feeChoice.hidden,false);
    assert.equal(run("history.length"),0);
    const stale=el.javaFee.onclick;
    await run("recordStart(400);respond(new Int16Array(320),550,false)");
    stale();
    assert.equal(run("player"),null);
    assert.equal(run("records.at(-1).visualFallback"),true);
    assert.equal(run("records.at(-1).playEventMs"),undefined);
    assert.equal(run("clips.filter(x=>x==='clip/kavitha-listen').length"),1);
    assert.equal(el.feeChoice.hidden,false);
    el.pythonFee.onclick();
    assert.equal(run("clips.at(-1)"),"clip/kavitha-fee");
    assert.equal(run("records.at(-1).route"),"clarify");
    assert.equal(run("records.at(-1).manualRecovery"),"selected");
    assert.equal(run("history.length"),0);
    await run("recordStart(650);respond(new Int16Array(320),850,false)");
    assert.equal(run("clips.at(-1)"),"clip/kavitha-listen");
});
test("course-only and repeated unclear turns allow a manual choice without guessing a fee",async()=>{
    for(const [courseCue,repeated] of [[true,false],[true,true],[false,true],[false,false]]){
        const {run,el}=lab();
        run(`$("kavitha").hidden=false;$("lang").value="te";session.lastFallback=${repeated};
            recordStart(20);globalThis.fetch=async()=>({ok:true,json:async()=>({turn,route:"clarify",
              topic:"unknown",clip:"te-clarify",metrics:{courseCue:${courseCue},feeCue:false,
              stopCue:false,clarification:"request_unresolved"}})})`);
        await run("respond(new Int16Array(320),300,false)");
        assert.equal(el.feeChoice.hidden,!(courseCue||repeated));
        assert.equal(run("!!records[0].choiceOffered"),courseCue||repeated);
        assert.equal(run("records[0].route"),"clarify");
        assert.equal(run("history.length"),0);
        assert.equal(run("player===null"),repeated);
        if(courseCue)assert.match(el.response.textContent,/కోర్సు పేరు/);
        if(courseCue||repeated){
            const stale=el.pythonFee.onclick;
            run("recordStart(400)");stale();
            assert.equal(run("records[0].manualRecovery"),undefined);
        }
    }
});
test("fee words in a stop or complaint never show a price choice",async()=>{
    for(const route of ["stop","complaint","clarify"]){
        const {run,el}=lab();
        run(`$("kavitha").hidden=false;$("lang").value="te";recordStart(20);
            globalThis.fetch=async()=>({ok:true,json:async()=>({turn,route:"${route}",
              clip:"${route}"==="stop"?null:"te-clarify",metrics:{feeCue:true,stopCue:true}})})`);
        await run("respond(new Int16Array(320),300,false)");
        assert.equal(el.feeChoice.hidden,true);
    }
});
test("Kavitha uses only her own audio for fallback prompts without changing routes",()=>{
    const {run}=lab();
    for(const [route,clip] of [["clarify","te-repeat-question"],["clarify","te-course-examples"],
        ["complaint","te-complaint"],["human_escalation","te-agent"],
        ["demo_question","mix-demo-100"],["fee_unavailable","te-fee-unavailable"]]){
        const result=run(`kavithaPlayback({route:"${route}",clip:"${clip}"})`);
        assert.equal(result[0],"kavitha-listen");
        assert.match(result[1],/[\u0c00-\u0c7f]/);
    }
});
test("spoken examples are confined to the Telugu fee prompt and do not select an answer",async()=>{
    const page=require("node:fs").readFileSync(require("node:path").join(__dirname,"../docs/day-88-live.html"),"utf8");
    const choices=page.match(/<fieldset id="feeChoice" hidden>([\s\S]*?)<\/fieldset>/)[1];
    assert.match(choices,/పైథాన్ కోర్సు అండి/);
    assert.match(choices,/జావా ఫీజు ఎంత/);
    const {run,el}=await feePrompt();
    assert.equal(el.feeChoice.hidden,false);
    assert.equal(run("records[0].manualRecovery"),undefined);
    run("recordStart(220)");
    assert.equal(el.feeChoice.hidden,true);
    assert.equal(run("history[0]"),"awaiting_fee_course");
});
test("manual course recovery keeps recognition as clarification and plays only the chosen fixture",async()=>{
    for(const [id,clip] of [["pythonFee","te-fee-100"],["javaFee","te-fee-unavailable"]]){
        const {run,el}=await feePrompt();
        assert.equal(el.feeChoice.hidden,false);
        const choose=el[id].onclick;
        choose();choose();
        run("player.onplaying()");
        assert.equal(run("clips.join()"),"clip/te-fees,clip/"+clip);
        assert.equal(run("history.length"),0);
        assert.equal(run("records[0].route"),"clarify");
        assert.equal(run("records[0].manualPlayback.playEventMs"),0);
        assert.equal(run("records[0].playEventMs"),undefined);
        assert.equal(el.feeChoice.hidden,true);
    }
});
test("stop, cancellation, playback error and new input invalidate stale fee choices",async()=>{
    for(const event of ["closeSession()","$('skipFee').onclick()","player.onerror()","recordStart(210)","$('speak').onclick()"]){
        const {run,el}=await feePrompt();
        const stale=el.pythonFee.onclick;
        run(event);stale();
        assert.equal(el.feeChoice.hidden,true);
        assert.equal(run("clips.includes('clip/te-fee-100')"),false);
        if(event!=="recordStart(210)")assert.equal(run("history.length"),0);
    }
});
test("an unsuccessful spoken retry asks for the full question without carrying the old price",async()=>{
    const {run,el}=await feePrompt();
    run(`recordStart(220);
        globalThis.fetch=async(url,opts)=>{
            globalThis.prior=opts.headers["X-Topic"];
            return {ok:true,json:async()=>({turn,topic:"unknown",route:"clarify",
                clip:"te-repeat-question",metrics:{clarification:"request_unresolved"}})};
        }`);
    await run("respond(new Int16Array(320),500,false)");
    assert.equal(run("prior"),"awaiting_fee_course");
    assert.equal(run("history.length"),0);
    assert.equal(run("records[1].route"),"clarify");
    assert.equal(run("records[1].manualRecovery"),undefined);
    assert.equal(run("clips.at(-1)"),"clip/te-repeat-question");
    assert.equal(el.feeChoice.hidden,true);
    assert.match(el.response.textContent,/ఇంకోసారి/);
    assert.match(el.response.textContent,/జావా ఫీజు ఎంత.*పైథాన్ ఫీజు ఎంత/);
    await run("recordStart(550);respond(new Int16Array(320),800,false)");
    assert.equal(run("prior"),"unknown");
});
test("language change stops playback and invalidates prior callbacks without a course leak",()=>{
 const {run,el}=lab();
 run('session.detector={boundary(){globalThis.cleared=true}};$("lang").value="te"');
 el.speak.onclick();
 run('history=["Java"];player.onplaying();globalThis.late=player.onplaying;$("lang").value="en"');
 el.lang.onchange();run("late()");
 assert.ok(run("cleared&&session&&player===null&&!history.length&&playingSince===null"));
 assert.match(el.status.textContent,/Language changed/);
});
test("resuming buffered playback preserves the first playing time",()=>{
 const {run,el}=lab();el.speak.onclick();
 run("player.onplaying();player.onwaiting();performance.now=()=>900;player.onplaying()");
 const intro=run("introductions[0]");
 assert.equal(intro.playEventMs,0);assert.equal(intro.stalls,1);assert.equal(intro.resumes,1);
});
test("an expired response is rejected even when a late transport ignores abort",async()=>{
 const {run}=lab();
 run('recordStart(1);globalThis.fetch=async()=>({ok:true,json:async()=>{request.abort();return {turn,route:"python_fee",topic:"Python",clip:"te-fee-100"}}})');
 await run('respond(new Int16Array(320),200,false)');
 assert.ok(run('records[0].failure==="client_timeout"&&!player&&!history.length'));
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
