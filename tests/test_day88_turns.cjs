const {test} = require("node:test");
const assert = require("node:assert/strict");
const source = require("node:fs").readFileSync(
    require("node:path").join(__dirname, "../scripts/day88_turns.js"), "utf8");
const segmenter = require("node:vm").runInNewContext(source+"\nsegmenter");
function fixture(){
 const starts=[],ends=[],floors=[];
 const detector=segmenter(t=>starts.push(t),(...args)=>ends.push(args),v=>floors.push(v));
 let t=0;
 function send(n,value=0){
  for(let i=0;i<n;i++)detector.push(new Float32Array(320).fill(value),t+=20);
 }
 send(50);
 return {send,starts,ends,floors,detector};
}
test("quiet interrupted onset tolerates one soft syllable dip, not a silent gap",()=>{
 for (const [dip,count] of [[.002,1],[0,0],[.001,0]]){
  const s=fixture();s.send(15);
  for(const level of [.003,.005,.003,dip,.005,.003,.005])s.send(1,level);
  s.send(25);
  assert.equal(s.starts.length,count);
  assert.equal(s.ends.length,count);
  if(count)assert.equal(s.starts[0],1300);
 }
});
test("continuous 20 minute calibrated background session with 200 interruptions",()=>{
 const s=fixture();
 for(let i=0;i<200;i++){
  s.send(100,.0007);s.send(2,.02);s.send(30,.0008);
  for(let n=0;n<7;n++)s.send(1,n===3?.002:n%2?.005:.003);
  s.send(22,.015);s.send(139,.0008);
  assert.equal(s.starts.length,i+1);
  assert.equal(s.ends.length,i+1);
  assert.equal(s.ends[i][2],false);
 }
});
test("a new introduction cannot turn the remaining syllables into a new command",()=>{
 const s=fixture();s.send(12,.03);s.detector.boundary();s.detector.boundary();
 s.send(30,.03);s.send(22);assert.equal(s.ends.length,0);
 s.send(9,.02);s.send(22);assert.equal(s.ends.length,1);
});
test("full pre-roll retained, endpoint includes bounded quiet tail",()=>{
 const s=fixture();s.send(15);s.send(6,.04);s.send(21);
 assert.equal(s.ends.length,0);s.send(1);
 assert.equal(s.starts[0],1300);
 const [pcm,end,cut]=s.ends[0];assert.equal(end,1420);
 assert.equal(cut,false);assert.equal(pcm.length,39*320);
 assert.equal(pcm[11*320],1311);
});
test("silence and short peaks do not produce turns",()=>{
 const s=fixture();s.send(300);s.send(3,.7);s.send(50);
 assert.equal(s.starts.length,0);
});
test("sustained quiet and loud speech, repeated interruptions",()=>{
 const s=fixture();
 for(let i=0;i<50;i++){s.send(15);s.send(10,i%2?.01:.9);s.send(22)}
 assert.equal(s.starts.length,50);assert.equal(s.ends.length,50);
 for(const [pcm,,cut] of s.ends){assert(pcm.length<=128000);assert.equal(cut,false)}
});
test("overlong turns discarded instead of interpreted as a partial command",()=>{
 const s=fixture();s.send(15);s.send(389,.04);assert.equal(s.ends[0][0],null);assert(s.ends[0][2]);
 s.send(100,.04);s.send(21);s.send(5,.04);s.send(22);
 assert.equal(s.starts.length,1);assert.equal(s.ends.length,1);
 s.send(10,.04);s.send(22);
 assert.equal(s.ends.length,2);assert.equal(s.ends[1][2],false);
});
test("reject invalid PCM",()=>{
 const s=fixture();assert.throws(()=>s.send(1,NaN));assert.throws(()=>s.detector.push([1],1));
});
test("quiet modulated onset and softer ending remain one turn",()=>{
 const s=fixture();s.send(15);
 for(let i=0;i<6;i++)s.send(1,i%2?.003:.006);
 s.send(25,.002);s.send(30);
 assert.deepEqual(s.starts,[1300]);
 assert.equal(s.ends.length,1);assert.equal(s.ends[0][1],1920);
});
test("steady quiet hum and brief clicks cannot trigger soft onset",()=>{
 const s=fixture();s.send(300,.004);s.send(40);s.send(3,.5);s.send(40);
 s.send(100,.004);s.send(1,.01);s.send(80,.004);s.send(3,.5);s.send(60,.004);
 assert.equal(s.starts.length,0);
});
test("a half-second clause break stays inside a longer sentence",()=>{
 const s=fixture();s.send(32,.03);s.send(25);s.send(12,.005);s.send(29);
 assert.equal(s.ends.length,0);s.send(1);
 assert.equal(s.starts.length,1);assert.equal(s.ends.length,1);
 assert.equal(s.ends[0][1],2380);
});
