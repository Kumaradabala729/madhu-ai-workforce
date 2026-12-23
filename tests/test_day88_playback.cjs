const {test} = require("node:test");
const assert = require("node:assert/strict");
const source = require("node:fs").readFileSync(
    require("node:path").join(__dirname, "../scripts/day88_playback.js"), "utf8"
);
const createTurnPlayer = require("node:vm").runInNewContext(
    source + "\ncreateTurnPlayer", {performance}
);

function setup() {
    const clips = [], states = [];
    function create() {
        const el = {
            play() { this.onplaying(); },
            pause() { this.paused = true; },
            removeAttribute(key) { delete this[key]; },
            load() { this.unloaded = true; }
        };
        clips.push(el);
        return el;
    }
    return {clips, states, ...createTurnPlayer(create, state => states.push(state))};
}

test("interrupt while waiting suppresses late audio", async () => {
    const p = setup(), delayed = Promise.withResolvers();
    const turn = p.play(() => delayed.promise);
    p.interrupt();
    delayed.resolve("late.wav");
    await turn;
    assert.equal(p.clips.length, 0);
    assert.deepEqual(p.states, ["loading", "stopped"]);
});

test("correction takes precedence over pending generation", async () => {
    const p = setup(), delayed = Promise.withResolvers();
    const old = p.play(() => delayed.promise);
    await p.play(() => "java.wav");
    delayed.resolve("python.wav");
    await old;
    assert.deepEqual(p.clips.map(c => c.src), ["java.wav"]);
});

test("replacement stops the old clip and ignores queued events", async () => {
    const p = setup();
    await p.play(() => "python.wav");
    const first = p.clips[0], callbacks = [first.onplaying, first.onerror, first.onended];
    await p.play(() => "java.wav");
    for (const callback of callbacks) callback();
    assert.ok(first.paused && first.unloaded && !first.src);
    assert.equal(p.states.at(-1), "playing");
    assert.equal(p.clips[1].src, "java.wav");
    p.clips[1].onended();
    assert.equal(p.states.at(-1), "finished");
});

test("stopping twice is safe and a fresh turn works", async () => {
    const p = setup();
    await p.play(() => "one.wav");
    p.interrupt();
    p.interrupt();
    assert.ok(p.clips[0].paused && p.clips[0].unloaded);
    await p.play(() => "next.wav");
    assert.equal(p.states.at(-1), "playing");
});

test("no private details from errors and no stale failures", async () => {
    const p = setup(), delayed = Promise.withResolvers();
    await p.play(() => { throw Error("private"); });
    assert.equal(p.states.at(-1), "unavailable");
    const old = p.play(() => delayed.promise);
    await p.play(() => "next.wav");
    delayed.reject(Error("private"));
    await old;
    assert.equal(p.states.at(-1), "playing");
});

test("late rejection from play cannot clear a new turn", async () => {
    const pending = Promise.withResolvers(), states = [];
    let calls = 0;
    const p = createTurnPlayer(() => ({
        play() { if (++calls === 1) return pending.promise; this.onplaying(); },
        pause() {}, load() {}, removeAttribute() {}
    }), state => states.push(state));
    const first = p.play(() => "old.wav");
    await Promise.resolve();
    await p.play(() => "new.wav");
    pending.reject(Error("aborted"));
    await first;
    assert.equal(calls, 2);
    assert.equal(states.at(-1), "playing");
});
