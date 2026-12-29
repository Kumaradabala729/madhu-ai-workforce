"use strict";
const $=id=>document.getElementById(id);
const sarvamTrial=$("consent")?.type==="checkbox";
let session=null,turn=0,player=null,request=null,history=[],started=0;
const records=[];
// Downloads are cumulative within this page, including across microphone restarts.
const exportId=crypto.randomUUID();
let capture=0,playingSince=null;
let preparing=null;
const preparation=[];
const introductions=[];
let reviewIndex=-1;
function showProgress(){
    const rated=introductions.filter(item=>item.observation).length;
    $("progress").textContent=rated+" of "+introductions.length+" introductions rated";
    $("reviewNumber").textContent="Introduction "+(reviewIndex+1)+" of "+introductions.length;
    $("earlier").disabled=reviewIndex<=0;
    $("later").disabled=reviewIndex>=introductions.length-1;
}
function review(index){
    if(!introductions[index])return;
    reviewIndex=index;
    $("observed").value=introductions[index].observation||"";
    $("observed").disabled=false;
    $("trialInput").value=introductions[index].trialInput||"";
    $("trialInput").disabled=false;
    showProgress();
}
$("earlier").onclick=()=>review(reviewIndex-1);
$("trialInput").onchange=()=>{
    const intro=introductions[reviewIndex];
    if(!intro)return;
    const value=$("trialInput").value;
    if(["python","java","unnamed","stop","silence","other"].includes(value))intro.trialInput=value;
    else delete intro.trialInput;
};
$("later").onclick=()=>review(reviewIndex+1);
function state(text){$("status").textContent=text}
function kavithaTelugu(){
    return $("kavitha").hidden===false && $("lang").value==="te";
}
function kavithaPlayback(info){
    const course="ఏ కోర్సు ఫీజు కావాలండి? పైథాన్ లేదా జావా అని చెప్పండి.";
    const retry="క్షమించండి, మీ ప్రశ్న ఇంకోసారి చెప్తారా? కోర్సు పేరుతో పాటు ఫీజు కూడా అడగండి.";
    if(info.clip==="te-repeat-question")return ["kavitha-listen",retry];
    if(info.route==="clarify"||info.route==="python"){
        return ["kavitha-listen",info.metrics?.clarification==="course_unresolved"||info.route==="python"
            ? course : "మీ ప్రశ్న ఇంకోసారి చెప్తారా?"];
    }
    if(info.clip.startsWith("kavitha-"))return [info.clip,"Kavitha · "+info.route];
    const messages={
        fee_unavailable:"ఆ కోర్సు ఫీజు వివరాలు నా దగ్గర లేవండి.",
        human_escalation:"ఈ టెస్ట్‌లో కాల్ కలపలేనండి. మీ ప్రశ్న చెప్పండి.",
        complaint:"మీకు ఇబ్బంది కలిగినందుకు క్షమించండి. ఏం జరిగిందో చెప్పండి.",
        demo_question:"డెమోకి మీకు ఏ సమయం వీలవుతుంది?"
    };
    return ["kavitha-listen",messages[info.route]||retry];
}
function showReplyRating(row){
    const list=$("replyList");
    const label=document.createElement("label");
    label.style.display="block";
    label.textContent="Turn "+row.turn+" · "+(row.voice==="kavitha"?"Kavitha":"Lab voice")+" ";
    if(typeof row.courseCue==="boolean"){
        const cues=[];
        if(row.courseCue)cues.push("course name");
        if(row.feeCue)cues.push("fee");
        if(row.stopCue)cues.push("stop");
        label.textContent+=" · Recognized cues: "+(cues.join(", ")||"none")+" ";
    }
    const select=document.createElement("select");
    const choices=["Skip","Correct and natural","Correct but robotic","Wrong answer","Asked again","Cut off"];
    for(const [index,title] of choices.entries())select.add(new Option(title,String(index)));
    select.onchange=()=>{
        const value=Number(select.value);
        if(Number.isInteger(value)&&value>0&&value<choices.length)row.replyRating=value;
        else delete row.replyRating;
    };
    label.append(select);
    label.dataset.turn=String(row.turn);
    list.append(label);
    while(list.firstElementChild && Number(list.firstElementChild.dataset.turn)<records[0].turn)
        list.firstElementChild.remove();
    $("turnRatings").hidden=false;
}
function reviewInterruption(row){
    const list=$("interruptList");
    if(!row.interrupted || !list?.append)return;
    const label=document.createElement("label");
    label.style.display="block";
    label.dataset.turn=String(row.turn);
    label.textContent="Turn "+row.turn+" · "+Math.round(row.endpoint-row.onset)+" ms ";
    const select=document.createElement("select");
    const options=[["","Unsure"],["stop","I said stop or వద్దు"],
        ["question","I spoke to Maya"],["noise","I didn’t speak"]];
    for(const [value,title] of options)select.add(new Option(title,value));
    select.onchange=()=>{
        if(["stop","question","noise"].includes(select.value))row.interruptionLabel=select.value;
        else delete row.interruptionLabel;
    };
    label.append(select);
    list.append(label);
    while(list.firstElementChild && Number(list.firstElementChild.dataset.turn)<records[0].turn)
        list.firstElementChild.remove();
    $("interruptReview").hidden=false;
}
function clearChoice(){
    $("feeChoice").hidden=true;
    for(const id of ["pythonFee","javaFee","skipFee"])$(id).onclick=null;
}
function offerChoice(row, manualOnly=false){
    $("feeChoice").hidden=false;
    row.choiceOffered=true;
    function choose(topic){
        if(!session || row.turn!==turn || session.row!==row || $("lang").value!=="te")return;
        if(manualOnly ? !kavithaTelugu() || history.length!==0 :
            history[0]!=="awaiting_fee_course")return;
        cancelTurn();
        session.lastFallback=false;
        history=[];
        $("response").textContent="";
        if(!topic){row.manualRecovery="cancelled";state("Listening");return}
        // Preserve the original recognition outcome and timings.
        row.manualRecovery="selected";
        row.manualPlayback={turn};
        $("response").textContent="Manual choice · synthetic example";
        const clips=kavithaTelugu()?["kavitha-fee","kavitha-repair"]:["te-fee-100","te-fee-unavailable"];
        play(clips[topic==="Python"?0:1],row.manualPlayback);
    }
    $("pythonFee").onclick=()=>choose("Python");
    $("javaFee").onclick=()=>choose("Java");
    $("skipFee").onclick=()=>choose(null);
}
function cancelTurn(){
    clearChoice();
    turn++;
    playingSince=null;
    request?.abort();request=null;
    if(player){
        player.onended=player.onplaying=player.onerror=player.onwaiting=null;
        player.pause();player.removeAttribute("src");player.load();player=null;
    }
}
function closeSession(reason="Microphone off"){
    preparing?.abort();preparing=null;
    $("prepare").disabled=false;
    cancelTurn();
    const old=session;
    session=null;history=[];
    $("level").value=0;
    if(old){
        clearTimeout(old.timer);
        old.stream?.getTracks().forEach(track=>track.stop());
        if(old.node){old.node.port.onmessage=null;old.node.disconnect()}
        old.source?.disconnect();
        old.context?.close().catch(()=>{});
    }
    $("start").disabled=false;$("speak").disabled=true;$("lang").disabled=false;
    state(reason);
}
function play(key,record){
    if(!session || record.turn!==turn)return;
    const audio=player=new Audio("clip/"+key);
    const begin=performance.now();
    const valid=()=>audio===player && record.turn===turn;
    audio.onplaying=()=>{
        if(!valid())return;
        const now=performance.now();
        playingSince=now;
        if(record.playEventMs===undefined){
            record.playEventMs=now-begin;
            if(record.voice){
                session.lastFallback=!!record.spokenFallback;
                showReplyRating(record);
            }
            if(record.endpoint!==undefined)record.endToPlaybackMs=now-record.endpoint;
            if(record.onset!==undefined)record.onsetToPlaybackMs=now-record.onset;
        }else record.resumes=(record.resumes||0)+1;
        state("Maya speaking · interrupt now");
    };
    audio.onerror=()=>{if(valid()){history=[];cancelTurn();state("Clip unavailable · retry")}};
    audio.onwaiting=()=>{if(valid()){
        if(playingSince!==null)record.stalls=(record.stalls||0)+1;
        playingSince=null;
    }};
    audio.onended=()=>{if(valid()){
        record.playbackEnded=true;
        player=null;playingSince=null;state("Listening");
    }};
    audio.play().catch(()=>{if(valid()){history=[];cancelTurn();state("Playback unavailable · press Play")}});
}
function recordStart(onset){
    $("lang").disabled=true;
    const interrupted=!!player && playingSince!==null && onset>=playingSince &&
        !player.paused && !player.ended;
    const row={onset,turn:0,capture,interrupted,previousPending:!!request};
    const detected=performance.now();
    cancelTurn();
    row.turn=turn;
    row.onsetToDetectMs=detected-onset;
    row.cancelMs=performance.now()-detected;
    if(interrupted)row.onsetToStopCommandMs=performance.now()-onset;
    session.row=row;
    $("response").textContent="";
    if(records.length>=200)records.shift();
    records.push(row);
    $("span").textContent="Measuring detected sound…";
    state(interrupted?"Interruption detected · listening":"Listening to your turn");
}
async function respond(pcm,endpoint,clipped){
    const row=session?.row;
    if(!row||row.turn!==turn){pcm?.fill(0);return}
    const previous=history.at(-1)||"unknown";
    // Consume context once. Only a current, successful turn may restore it.
    // A timeout, cancellation or unrecognized correction must retire old fees.
    history=[];
    row.endpoint=endpoint;
    if(kavithaTelugu())reviewInterruption(row);
    const seconds=Math.max(0,endpoint-row.onset)/1000;
    $("span").textContent=(row.interrupted?"During playback":"Outside playback")+
        " · detected span "+seconds.toFixed(2)+" s"+
        (seconds<0.5?" · If you spoke a full sentence, check your microphone level.":"");
    row.endpointDelayMs=performance.now()-endpoint;
    if(clipped){pcm?.fill(0);row.clipped=true;$("lang").disabled=false;state("Long turn · please repeat more briefly");return}
    const controller=request=new AbortController();
    const start=performance.now();
    const timeout=setTimeout(()=>controller.abort(),15000);
    const progress=sarvamTrial?setTimeout(()=>{
        if(request===controller && session && row.turn===turn && !controller.signal.aborted)
            state("మీ ప్రశ్న అర్థం చేసుకోవడానికి కాస్త సమయం పడుతోంది.");
    },1500):null;
    try{
        if(sarvamTrial && !$("consent").checked){closeSession();return}
        state(sarvamTrial?"Recognizing with Sarvam":"Recognizing locally");
        const response=await fetch("turn",{
            method:"POST",headers:{"Content-Type":"application/octet-stream",
                ...(sarvamTrial?{"X-Trial-Consent":"saaras-te"}:{}),
                "X-Lab":location.pathname.split("/")[1],"X-Language":$("lang").value,
                "X-Topic":previous,"X-Turn":String(row.turn)},
            body:pcm,signal:controller.signal,credentials:"omit",redirect:"error"
        });
        if(!response.ok){
            row.httpStatus=response.status;
            const detail=await response.json().catch(()=>({}));
            row.failure=["memory_guard","worker_timeout","worker_error","recognition_error","no_speech","trial_limit"]
                .includes(detail?.failure)?detail.failure:"http_error";
            throw Error("Recognition failed");
        }
        const info=await response.json();
        if(row.turn!==turn||info.turn!==turn||!session||request!==controller){
            row.discarded=true;
            return;
        }
        if(controller.signal.aborted)throw Error("Expired turn");
        Object.assign(row,info.metrics,{responseMs:performance.now()-start,route:info.route});
        if(info.route==="stop")history=[];
        else if(kavithaTelugu() && info.route==="fee_unavailable" &&
                info.topic==="Java" && info.clip==="kavitha-repair")
            history=["java_fee_unavailable"];
        else if(info.route==="clarify"&&info.metrics?.clarification==="course_unresolved")
            history=["awaiting_fee_course"];
        else if(["python","python_fee","fee_unavailable","installments","ack"].includes(info.route)
                && ["Python","Java","Data Analytics"].includes(info.topic))history=[info.topic];
        $("response").textContent=info.route==="clarify" &&
            info.metrics?.clarification==="course_unresolved" && $("lang").value==="te"
            ? "ఏ కోర్సు ఫీజు కావాలండి? పైథాన్ కోర్సు లేదా జావా గురించి అడగడానికి కింద ఉదాహరణలు చూడండి."
            : "Local route · "+info.route;
        if(info.clip==="te-repeat-question"){
            $("response").textContent="క్షమించండి. మీ ప్రశ్న ఇంకోసారి చెప్తారా? "+
                "కోర్సు పేరుతో పాటు ఫీజు కూడా అడగండి. ఉదాహరణకు, “జావా ఫీజు ఎంత?” లేదా “పైథాన్ ఫీజు ఎంత?”";
        }
        let clip=info.clip;
        let manualOnly=false;
        if(kavithaTelugu() && clip){
            [clip,$("response").textContent]=kavithaPlayback(info);
            row.voice="kavitha";
            if(clip!==info.clip){
                // A short ambiguous interruption is still a miss. Do not speak
                // over the next turn or resume an old price without a request.
                const brief=row.interrupted && seconds>0 && seconds<.18 &&
                    row.route==="clarify" && row.clarification==="request_unresolved" &&
                    row.stopCue===false && row.courseCue===false && row.feeCue===false;
                if(brief){
                    row.briefInterruption=true;
                    $("response").textContent="మీ మాట స్పష్టంగా వినిపించలేదండి. మళ్లీ చెప్తారా?";
                }
                const offerExamples=!brief && info.route==="clarify" && !row.stopCue &&
                    (row.feeCue===true || row.courseCue===true ||
                     previous==="awaiting_fee_course" || session.lastFallback);
                if(offerExamples && history.length===0){
                    manualOnly=true;
                    $("response").textContent=row.courseCue && !row.feeCue
                        ? "కోర్సు పేరు వినిపించింది. ఫీజు తెలుసుకోవాలంటే కింద కోర్సు ఎంచుకోండి లేదా పూర్తి ప్రశ్న అడగండి."
                        : "మీ ప్రశ్న అర్థం కాలేదండి. మళ్లీ అడగండి. ఫీజు తెలుసుకోవాలంటే కింద కోర్సు ఎంచుకోండి.";
                }
                if(info.route==="clarify" && (brief || session.lastFallback)){
                    row.visualFallback=true;
                    delete row.voice;
                    clip=null;
                }else row.spokenFallback=true;
            }
        }
        if(!row.spokenFallback && !row.visualFallback)session.lastFallback=false;
        if((history[0]==="awaiting_fee_course" && $("lang").value==="te")||manualOnly)
            offerChoice(row,manualOnly);
        if(clip)play(clip,row);
        else if(row.visualFallback)state("Listening · see the question below");
        else state("Listening · no action taken");
    }catch{
        if(row.turn===turn){
            row.failed=true;
            row.responseMs=performance.now()-start;
            row.failure??=controller.signal.aborted?"client_timeout":"request_error";
            if(sarvamTrial && row.failure!=="no_speech"){
                closeSession(row.failure==="trial_limit"?"Trial ended · save numeric results":
                    "Test stopped · "+row.failure);
                return;
            }
            state(row.failure==="no_speech"?"No clear words detected · please repeat the full question":
                row.failure==="memory_guard"?"Low memory · close unused apps before retrying":
                "Recognition unavailable · "+row.failure);
        }else row.discarded=true;
    }finally{
        pcm.fill(0);clearTimeout(timeout);clearTimeout(progress);
        if(request===controller){
            request=null;
            if(session&&row.turn===turn)$("lang").disabled=false;
        }
    }
}
const worklet=`
class Frames extends AudioWorkletProcessor {
 constructor(){super();this.block=new Float32Array(320);this.i=0;this.credit=8;
 this.port.onmessage=()=>{this.credit=Math.min(8,this.credit+1)}}
 process(inputs){
  const input=inputs[0][0];
  if(input)for(let j=0;j<input.length;j++){
   this.block[this.i++]=input[j];
   if(this.i===320){
    if(this.credit>0){
     this.credit--;this.port.postMessage([this.block,currentTime+(j+1)/sampleRate]);
    }
    this.i=0;
   }
  }
  return true;
 }
}
registerProcessor("frames",Frames)`;
$("prepare").onclick=async()=>{
    if(sarvamTrial)return;
    if(session||preparing)return;
    const controller=preparing=new AbortController();
    const timer=setTimeout(()=>controller.abort(),15000);
    const lang=$("lang").value;
    $("prepare").disabled=$("start").disabled=$("lang").disabled=true;
    const began=performance.now();
    state("Preparing local recognizer · microphone off");
    try{
        const opts={signal:controller.signal,credentials:"omit",redirect:"error"};
        const clip=await fetch("clip/"+lang+"-fee-100",opts);
        if(!clip.ok)throw Error();
        const wav=await clip.arrayBuffer();
        const view=new DataView(wav);
        // Accept only the lab's canonical PCM fixtures, never arbitrary media.
        if(view.getUint32(0)!==0x52494646||view.getUint32(8)!==0x57415645||
           view.getUint32(12)!==0x666d7420||view.getUint32(16,true)!==16||
           view.getUint16(20,true)!==1||view.getUint16(22,true)!==1||
           view.getUint32(24,true)!==16000||view.getUint16(34,true)!==16||
           view.getUint32(36)!==0x64617461||view.getUint32(40,true)!==wav.byteLength-44)
            throw Error();
        const response=await fetch("turn",{...opts,method:"POST",body:wav.slice(44),
            headers:{"Content-Type":"application/octet-stream","X-Lab":location.pathname.split("/")[1],
                "X-Language":lang,"X-Topic":"unknown","X-Turn":"1"}});
        const info=await response.json();
        if(preparing!==controller)return;
        if(!response.ok||info.turn!==1||!info.metrics)throw Error();
        preparation.push({elapsedMs:performance.now()-began,cold:info.metrics.cold});
        if(preparation.length>20)preparation.shift();
        state("Ready · start microphone now");
    }catch{
        if(preparing===controller)state("Preparation unavailable · microphone off");
    }finally{
        clearTimeout(timer);
        if(preparing===controller){
            preparing=null;
            $("prepare").disabled=$("start").disabled=$("lang").disabled=false;
        }
    }
};
async function prepareTrial(s){
    const controller=preparing=new AbortController();
    const timer=setTimeout(()=>controller.abort(),15000);
    const began=performance.now();
    state("Preparing on this laptop · microphone off");
    try{
        const response=await fetch("prepare",{method:"POST",body:new Uint8Array(0),
            signal:controller.signal,credentials:"omit",redirect:"error",
            headers:{"X-Lab":location.pathname.split("/")[1],"X-Trial-Consent":"saaras-te",
                "Content-Type":"application/octet-stream"}});
        if(!response.ok || (await response.json()).ready!==true)throw Error();
        if(session!==s || preparing!==controller || controller.signal.aborted || !$("consent").checked)
            throw Error();
        preparation.push({elapsedMs:performance.now()-began,localSetup:true});
        if(preparation.length>20)preparation.shift();
        return true;
    }catch{
        if(session===s)closeSession("Trial setup unavailable · microphone off");
        return false;
    }finally{
        clearTimeout(timer);
        if(preparing===controller)preparing=null;
    }
}
$("start").onclick=async()=>{
    if(session||preparing)return;
    if(sarvamTrial){
        if(!$("consent").checked){state("Check the Sarvam consent box first");return}
        $("consent").onchange=()=>{if(!$("consent").checked)closeSession()};
    }
    $("prepare").disabled=true;
    const s=session={};$("start").disabled=true;$("lang").disabled=true;
    try{
        const ctx=s.context=new AudioContext({sampleRate:16000});
        if(ctx.sampleRate!==16000)throw Error("Unsupported rate");
        await ctx.resume();
        if(session!==s)return;
        if(sarvamTrial && !await prepareTrial(s))return;
        if(session!==s)return;
        const src=URL.createObjectURL(new Blob([worklet],{type:"application/javascript"}));
        try{await ctx.audioWorklet.addModule(src)}finally{URL.revokeObjectURL(src)}
        if(session!==s)return;
        const stream=await navigator.mediaDevices.getUserMedia({video:false,
            audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:false}});
        if(session!==s){stream.getTracks().forEach(t=>t.stop());return}
        s.stream=stream;
        capture++;
        stream.getTracks().forEach(t=>t.onended=()=>{if(session===s)closeSession("Microphone disconnected")});
        s.source=ctx.createMediaStreamSource(stream);
        s.node=new AudioWorkletNode(ctx,"frames",{numberOfOutputs:0});
        started=performance.now();
        state("Stay quiet for one second");
        const detector=segmenter(recordStart,respond,level=>{
            if(level>.06){closeSession("Too noisy · use headphones");return}
            $("speak").disabled=false;
            $("lang").disabled=false;
            state("Ready · press Play introduction");
        });
        s.detector=detector;
        let last,peak=0,frames=0;
        s.node.port.onmessage=event=>{
            if(s!==session)return;
            const [block,at]=event.data;
            s.node.port.postMessage(1);
            if(last!==undefined && at-last>.03){
                closeSession("Audio gap · restart to avoid an incomplete turn");return;
            }
            last=at;
            detector.push(block,performance.now()-(ctx.currentTime-at)*1000);
            if(session!==s)return;
            for(const sample of block)peak=Math.max(peak,Math.abs(sample));
            if(++frames===5){
                $("level").value=Math.min(100,Math.round(100*Math.sqrt(peak)));
                peak=frames=0;
            }
        };
        s.source.connect(s.node);
        s.timer=setTimeout(()=>closeSession("Time limit reached"),300000);
    }catch{if(session===s)closeSession("Microphone or audio unavailable")}
};
$("lang").onchange=()=>{
    if(!session||$("lang").disabled||request||!session.detector)return;
    if(!["te","hi","en"].includes($("lang").value)){
        closeSession("Unsupported language");return;
    }
    cancelTurn();
    session.detector.boundary();
    session.lastFallback=false;
    session.row=null;
    history=[];
    $("response").textContent="";
    state("Language changed · ask your full question");
};
$("speak").onclick=()=>{
    if(!session)return;
    cancelTurn();
    session.detector?.boundary();
    session.lastFallback=false;
    session.row=null;
    $("lang").disabled=false;
    history=[];
    $("response").textContent="";
    const intro={capture,turn,observation:null,playbackEnded:false};
    introductions.push(intro);
    if(introductions.length>200)introductions.shift();
    review(introductions.length-1);
    play($("lang").value+"-welcome-100",intro);
};
$("observed").onchange=()=>{
    const intro=introductions[reviewIndex];
    const value=$("observed").value;
    if(intro)intro.observation=["correct","wrong","missed","false","silent"].includes(value)?value:null;
    showProgress();
};
$("stop").onclick=()=>closeSession();
window.addEventListener("pagehide",()=>closeSession());
document.addEventListener("visibilitychange",()=>{if(document.hidden)closeSession()});
document.addEventListener("keydown",e=>{if(e.key==="Escape")closeSession()});
$("download").onclick=()=>{
    const a=document.createElement("a");
    const incompleteTurns=records.filter(r=>r.endpoint===undefined ||
        (!r.failed&&!r.discarded&&!r.clipped&&r.route===undefined)).map(r=>r.turn);
    $("saved").textContent=incompleteTurns.length?
        "Snapshot contains unfinished turns. Wait for a reply before ending and saving again.":
        "Exported "+records.length+" detected turns.";
    const unrated=introductions.filter(item=>!item.observation).length;
    if(unrated)$("saved").textContent+=" Unrated introductions: "+unrated+". Review them above and save again if you remember.";
    a.href=URL.createObjectURL(new Blob([JSON.stringify({session:exportId,records,incompleteTurns,preparation,introductions})],{type:"application/json"}));
    a.download=sarvamTrial?"maya-saaras-metrics.json":"maya-live-metrics.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
};
