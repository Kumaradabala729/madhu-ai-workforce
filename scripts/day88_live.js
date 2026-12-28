"use strict";
const $=id=>document.getElementById(id);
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
    showProgress();
}
$("earlier").onclick=()=>review(reviewIndex-1);
$("later").onclick=()=>review(reviewIndex+1);
function state(text){$("status").textContent=text}
function cancelTurn(){
    turn++;
    playingSince=null;
    request?.abort();request=null;
    if(player){
        player.onended=player.onplaying=player.onerror=null;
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
        record.playEventMs=now-begin;
        if(record.endpoint!==undefined)record.endToPlaybackMs=now-record.endpoint;
        if(record.onset!==undefined)record.onsetToPlaybackMs=now-record.onset;
        state("Maya speaking · interrupt now");
    };
    audio.onerror=()=>{if(valid()){cancelTurn();state("Clip unavailable · retry")}};
    audio.onwaiting=()=>{if(valid())playingSince=null};
    audio.onended=()=>{if(valid()){
        record.playbackEnded=true;
        player=null;playingSince=null;state("Listening");
    }};
    audio.play().catch(()=>{if(valid()){cancelTurn();state("Playback unavailable · press Play")}});
}
function recordStart(onset){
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
    const row=session.row;
    if(!row||row.turn!==turn){pcm?.fill(0);return}
    const previous=history.at(-1)||"unknown";
    // Consume context once. Only a current, successful turn may restore it.
    // A timeout, cancellation or unrecognized correction must retire old fees.
    history=[];
    row.endpoint=endpoint;
    const seconds=Math.max(0,endpoint-row.onset)/1000;
    $("span").textContent=(row.interrupted?"During playback":"Outside playback")+
        " · detected span "+seconds.toFixed(2)+" s"+
        (seconds<0.5?" · If you spoke a full sentence, check your microphone level.":"");
    row.endpointDelayMs=performance.now()-endpoint;
    if(clipped){pcm?.fill(0);row.clipped=true;state("Long turn · please repeat more briefly");return}
    const controller=request=new AbortController();
    const start=performance.now();
    const timeout=setTimeout(()=>controller.abort(),15000);
    try{
        state("Recognizing locally");
        const response=await fetch("turn",{
            method:"POST",headers:{"Content-Type":"application/octet-stream",
                "X-Lab":location.pathname.split("/")[1],"X-Language":$("lang").value,
                "X-Topic":previous,"X-Turn":String(row.turn)},
            body:pcm,signal:controller.signal,credentials:"omit",redirect:"error"
        });
        if(!response.ok){
            row.httpStatus=response.status;
            const detail=await response.json().catch(()=>({}));
            row.failure=["memory_guard","worker_timeout","worker_error","recognition_error","no_speech"]
                .includes(detail?.failure)?detail.failure:"http_error";
            throw Error("Recognition failed");
        }
        const info=await response.json();
        if(row.turn!==turn||info.turn!==turn||!session)return;
        Object.assign(row,info.metrics,{responseMs:performance.now()-start,route:info.route});
        if(info.route==="stop")history=[];
        else if(info.route==="clarify"&&info.metrics?.clarification==="course_unresolved")
            history=["awaiting_fee_course"];
        else if(["python","python_fee","fee_unavailable","ack"].includes(info.route)
                && ["Python","Java","Data Analytics"].includes(info.topic))history=[info.topic];
        $("response").textContent=info.route==="clarify" &&
            info.metrics?.clarification==="course_unresolved" && $("lang").value==="te"
            ? "ఏ కోర్సు ఫీజు కావాలండి? ఉదాహరణకు పైథాన్ కోర్సు లేదా జావా అని చెప్పండి."
            : "Local route · "+info.route;
        if(info.clip)play(info.clip,row);
        else state("Listening · no action taken");
    }catch{
        if(row.turn===turn){
            row.failed=true;
            row.responseMs=performance.now()-start;
            row.failure??=controller.signal.aborted?"client_timeout":"request_error";
            state(row.failure==="no_speech"?"No clear words detected · please repeat the full question":
                row.failure==="memory_guard"?"Low memory · close unused apps before retrying":
                "Recognition unavailable · "+row.failure);
        }else row.discarded=true;
    }finally{
        pcm.fill(0);clearTimeout(timeout);
        if(request===controller)request=null;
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
$("start").onclick=async()=>{
    if(session||preparing)return;
    $("prepare").disabled=true;
    const s=session={};$("start").disabled=true;$("lang").disabled=true;
    try{
        const ctx=s.context=new AudioContext({sampleRate:16000});
        if(ctx.sampleRate!==16000)throw Error("Unsupported rate");
        await ctx.resume();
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
            state("Ready · press Play introduction");
        });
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
$("speak").onclick=()=>{
    if(!session)return;
    cancelTurn();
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
    a.download="maya-live-metrics.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
};
