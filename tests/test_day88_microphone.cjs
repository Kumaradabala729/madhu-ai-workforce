const {test} = require("node:test");
const assert = require("node:assert/strict");
const source = require("node:fs").readFileSync(
    require("node:path").join(__dirname, "../scripts/day88_microphone.js"), "utf8");
const {makeOnsetDetector, createMicTest} = require("node:vm").runInNewContext(
    source + "\n({makeOnsetDetector,createMicTest})");

function setup() {
    const state = {time: 0, level: 0, calls: 0, stopped: 0, closed: 0, statuses: []};
    state.track = {stop() { state.stopped++; }};
    state.stream = {getTracks: () => [state.track]};
    state.mic = createMicTest({
        openStream: () => { state.calls++; return state.pending || state.stream; },
        makeContext: () => ({
            resume: async () => {}, close: async () => { state.closed++; },
            createMediaStreamSource: () => ({connect() {}}),
            createAnalyser: () => ({getFloatTimeDomainData(data) { data.fill(state.level); }})
        }),
        now: () => state.time,
        frame: fn => { state.next = fn; return 1; },
        cancel: () => { state.next = null; },
        stopAudio: () => { state.delay = state.time; },
        status: s => state.statuses.push(s)
    });
    state.tick = (time, level = 0) => {
        state.time = time;
        state.level = level;
        state.next();
    };
    return state;
}

test("no automatic microphone access, clean shutdown", async () => {
    const s = setup();
    assert.equal(s.calls, 0);
    await s.mic.enable();
    await s.mic.enable();
    assert.equal(s.calls, 1);
    s.mic.disable();
    s.mic.disable();
    assert.equal(s.stopped, 1);
    assert.equal(s.closed, 1);
    assert.equal(s.next, null);
});

test("brief peaks and long gaps cannot accumulate", () => {
    const detect = makeOnsetDetector(.02);
    for (const t of [0, 50, 160, 180]) assert.equal(detect(.1,t), null);
    assert.equal(detect(.01,200), null);
    assert.equal(detect(.1,220), null);
    assert.equal(detect(.1,270), null);
    assert.equal(detect(.1,310), 90);
});

test("only sustained input while playing interrupts", async () => {
    const s = setup();
    await s.mic.enable();
    s.tick(400,.002);
    for(let t=1000;t<=1120;t+=20) s.tick(t,.2);
    assert.equal(s.delay,undefined);
    s.mic.playback("playing");
    for(let t=1140;t<=1240;t+=20) s.tick(t,.12);
    assert.equal(s.delay,1240);
    assert.equal(s.stopped,1);
    assert.match(s.statuses.at(-1), /100 ms/);
});

test("new turn resets the previous onset", async () => {
    const s = setup();
    await s.mic.enable();
    s.mic.playback("playing");
    s.tick(1000,.3);
    s.tick(1060,.3);
    s.mic.playback("loading");
    s.mic.playback("playing");
    s.tick(1110,.3);
    assert.equal(s.delay,undefined);
    s.track.onended();
    assert.equal(s.stopped,1);
});

test("permission granted after disable releases tracks", async () => {
    const s = setup(), delayed = Promise.withResolvers();
    s.pending = delayed.promise;
    const start = s.mic.enable();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(s.calls,1);
    s.mic.disable();
    delayed.resolve(s.stream);
    await start;
    assert.equal(s.stopped,1);
    assert.equal(s.closed,1);
    assert.equal(s.next,undefined);
});

test("permission rejection is sanitized", async () => {
    const s = setup();
    s.pending = Promise.reject(Error("private"));
    await s.mic.enable();
    assert.equal(s.closed,1);
    assert.match(s.statuses.at(-1),/unavailable/);
    assert.doesNotMatch(s.statuses.join(" "),/private/);
});

test("noisy calibration aborts and timeout releases the microphone", async () => {
    const s = setup();
    await s.mic.enable();
    s.tick(100,.2);
    s.tick(1000);
    assert.equal(s.stopped,1);
    assert.match(s.statuses.at(-1),/noisy/);
    await s.mic.enable();
    s.tick(61000);
    assert.equal(s.stopped,2);
    assert.equal(s.closed,2);
});
