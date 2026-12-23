"use strict";

// Offline energy detector. It cannot distinguish a voice from loud background noise.
function makeOnsetDetector(threshold) {
    let start, last;
    return (level, time) => {
        if (!Number.isFinite(level) || level < threshold || time < last || time - last > 65) {
            start = undefined;
        }
        last = time;
        if (!Number.isFinite(level) || level < threshold) return null;
        start ??= time;
        if (time - start < 90) return null;
        const elapsed = time - start;
        start = undefined;
        return elapsed;
    };
}

function createMicTest({openStream, makeContext, frame, cancel, now, stopAudio, status}) {
    let current = null;
    function disable(message = "Microphone off") {
        const old = current;
        current = null;
        if (old) {
            if (old.frame !== undefined) cancel(old.frame);
            old.stream?.getTracks().forEach(track => track.stop());
            old.context?.close().catch(() => {});
        }
        status(message);
    }
    async function enable() {
        if (current) return;
        const session = {};
        current = session;
        status("Waiting for microphone permission");
        try {
            const context = session.context = makeContext();
            await context.resume();
            if (current !== session) return;
            const stream = await openStream();
            if (current !== session) {
                stream.getTracks().forEach(track => track.stop());
                return;
            }
            session.stream = stream;
            for (const track of stream.getTracks()) {
                track.onended = () => {
                    if (current === session) disable("Microphone disconnected");
                };
            }
            const input = context.createMediaStreamSource(stream);
            const meter = context.createAnalyser();
            meter.fftSize = 1024;
            input.connect(meter);
            const data = new Float32Array(meter.fftSize);
            const began = now();
            let peak = 0, detect;
            status("Stay quiet for one second");
            function sample() {
                if (current !== session) return;
                try {
                    const time = now();
                    if (time - began >= 60000) return disable("Microphone off Â· time limit");
                    meter.getFloatTimeDomainData(data);
                    let sum = 0;
                    for (const value of data) sum += value * value;
                    const level = Math.sqrt(sum / data.length);
                    if (time - began < 1000) {
                        peak = Math.max(peak, level);
                    } else {
                        if (!detect) {
                            if (peak > 0.08) return disable("Too noisy Â· retry in a quiet room");
                            detect = makeOnsetDetector(Math.max(0.025, peak * 3));
                            status("Ready Â· play a clip, then speak");
                        }
                        if (session.reset) {
                            detect(0, time);
                            session.reset = false;
                        }
                        if (session.playing) {
                            const delay = detect(level, time);
                            if (delay !== null) {
                                stopAudio();
                                return disable("Mic off Â· first loud frame to Stop command " +
                                    Math.round(delay + now() - time) + " ms");
                            }
                        } else detect(0, time);
                    }
                    session.frame = frame(sample);
                } catch {
                    disable("Microphone test stopped");
                }
            }
            session.frame = frame(sample);
        } catch {
            if (current === session) disable("Microphone unavailable or permission declined");
        }
    }
    return {
        enable, disable,
        playback(state) {
            if (current) {
                current.reset = true;
                current.playing = state === "playing";
            }
        }
    };
}
