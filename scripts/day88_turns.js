"use strict";

// Pure, bounded PCM segmentation at 16 kHz. One 20 ms frame per push.
function segmenter(onStart, onEnd, onNoise) {
    const frameSize=320, lead=15, maxFrames=400;
    let history=[], speech=null, onset=0, quiet=0, floor=.0015, calibration=50, discarding=false;
    let soft=[],speechFrames=0;
    function clear() {
        history=[]; speech=null; onset=0; quiet=0; discarding=false; soft=[]; speechFrames=0;
    }
    function push(input, time) {
        if (input.length!==frameSize || !Number.isFinite(time)) throw Error("Invalid frame");
        let power=0;
        for (const sample of input) {
            if (!Number.isFinite(sample)) throw Error("Invalid PCM");
            power+=sample*sample;
        }
        const rms=Math.sqrt(power/frameSize);
        if (calibration>0) {
            floor=.9*floor+.1*rms;
            if (--calibration===0) onNoise(floor);
            return;
        }
        // Once a turn starts, keep low-energy syllables above the calibrated
        // noise floor without making them sufficient to interrupt playback.
        const audible=rms>Math.max(.0016, floor*1.85);
        if (discarding) {
            quiet=audible ? 0 : quiet+1;
            if (quiet>=22) clear();
            return;
        }
        const frame=new Int16Array(frameSize);
        for (let j=0;j<input.length;j++) frame[j]=Math.round(Math.max(-1,Math.min(1,input[j]))*32767);
        if (!speech) {
            history.push(frame);
            if(history.length>lead) history.shift();
            if(rms<=Math.max(.0025, floor*3.1)){
                // Allow one brief voiced dip, but never bridge silence or
                // join clicks across a gap. Still require six strong frames.
                const dip=audible && soft.length>=2 && soft.length<=5 && !soft.includes(0);
                if(dip)soft.push(0);else soft=[];
                onset=0;floor=.985*floor+.015*rms;return;
            }
            onset=rms>Math.max(.007,floor*3.1)?onset+1:0;
            soft.push(rms);
            if(soft.length>7)soft.shift();
            // Require modulation over 120 ms for quiet onsets. A constant
            // hum just above the quiet threshold must not start a turn.
            const window=soft.slice(-6).includes(0)?soft:soft.slice(-6);
            const voiced=window.filter(x=>x>0);
            const low=Math.min(...voiced);
            const quietStart=voiced.length===6 && voiced.filter(x=>x>1.4*low && x<10*low).length>=2;
            if(onset<4 && !quietStart)return;
            speech=history;history=[];
            speechFrames=onset>=4?4:window.length;
            onStart(time-speechFrames*20);
            return;
        }
        speech.push(frame);
        speechFrames++;
        quiet=audible?0:quiet+1;
        // Give longer phrases 600 ms for a clause break. Keep short replies
        // at 440 ms. Count from detected onset, excluding the pre-roll.
        const endFrames=speechFrames-quiet>=29?30:22;
        if(quiet>=endFrames || speech.length>=maxFrames) {
            const frames=speech;
            const clipped=frames.length>=maxFrames && quiet<endFrames;
            const last=time-20*quiet;
            clear();
            if(clipped){discarding=true;onEnd(null,last,true);return;}
            const pcm=new Int16Array(frames.length*frameSize);
            frames.forEach((chunk,i)=>pcm.set(chunk,i*frameSize));
            onEnd(pcm,last,false);
        }
    }
    function boundary(){
        // Never interpret the end of a discarded or unfinished sentence
        // as a new request after a language change or introduction.
        const unfinished=discarding||speech!==null||soft.length>0;
        clear();
        discarding=unfinished;
    }
    return {push,clear,boundary};
}
