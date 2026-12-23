"use strict";

// Each turn owns its audio element. Late work from an older turn cannot play.
function createTurnPlayer(makeAudio, report, now = () => performance.now()) {
    let current = null;

    function release() {
        const old = current;
        current = null;
        if (!old || !old.audio) return;
        const audio = old.audio;
        audio.onended = audio.onerror = audio.onplaying = null;
        audio.pause();
        audio.removeAttribute("src");
        audio.load();
    }

    function interrupt() {
        const start = now();
        release();
        report("stopped", now() - start);
    }

    async function play(resolveSource) {
        release();
        const turn = {audio: null};
        current = turn;
        const start = now();
        report("loading");
        function finish(state) {
            if (current !== turn) return;
            release();
            report(state);
        }
        try {
            const src = await resolveSource();
            if (turn !== current) return;
            const audio = makeAudio();
            turn.audio = audio;
            audio.onplaying = () => {
                if (turn === current) report("playing", now() - start);
            };
            audio.onended = () => finish("finished");
            audio.onerror = () => finish("unavailable");
            audio.src = src;
            await audio.play();
        } catch {
            finish("unavailable");
        }
    }
    return {play, interrupt};
}

if (typeof module !== "undefined") module.exports = {createTurnPlayer};
