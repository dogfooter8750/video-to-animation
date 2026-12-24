// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
import test from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {preferred, screenFor, rangeInfo, shorterRange, fit, move, sampleFrames, canSave, awaitingFirstFrame} from "../web/stage.mjs";
import {boxHit, foundPeople, groupNeed, groupOf, groupShort, groupStep, inBox, maxPeople, nearest,
  palette, personFiles, personWarnings, picks, request, savedName, unseen} from "../web/stage.mjs";
import {longest, onFrame, pulled, sameRange, ticks, windowAt} from "../web/part.mjs";
import {doing, filmRows, picture, share, stepNow, tail} from "../web/steps.mjs";
import {clockTime, estimate, lasting, moment, roughly, takes, timeLeft} from "../web/times.mjs";

const languages = ["ko", "en", "ja", "zh-Hant"];
const words = Object.fromEntries(await Promise.all(languages.map(async code =>
  [code, JSON.parse(await readFile(new URL("../web/locales/" + code + ".json", import.meta.url), "utf8"))])));
const speaker = code => (key, values = {}) => words[code][key].replace(/\{(\w+)\}/g, (_, name) => values[name]);
const ko = speaker("ko"), en = speaker("en");

test("language matching covers Taiwan and simplified browser preferences", () => {
  for (const code of ["zh-CN","zh-Hans","zh-TW","zh-Hant-HK"]) assert.equal(preferred([code]),"zh-Hant");
  assert.equal(preferred(["fr","ja-JP"]),"ja");
  assert.equal(preferred(["ko-KR"]),"ko");
  assert.equal(preferred(["de-DE"]),"en");
});

test("only a completed job opens results", () => {
  assert.equal(screenFor(null),"opening");
  for (const state of ["queued","running","canceling"]) assert.equal(screenFor({state}),"progress");
  for (const state of ["failed","interrupted","canceled"]) assert.equal(screenFor({state}),"recover");
  assert.equal(screenFor({state:"needs_user"}),"selection");
  assert.equal(screenFor({state:"done"}),"results");
});

test("range edits share the 20 second and 600 frame limits", () => {
  const job = {range:{start:1,end:6},seconds:30,source_rate:"120"};
  assert.equal(rangeInfo(job,"1","6").changed,false);
  assert.equal(rangeInfo(job,"1","11").frames,600);
  for (const [a,b] of [["",1],[0,10.1],[1,1],[20,31],[-1,2]]) assert.equal(rangeInfo(job,a,b).valid,false);
  job.source_rate = "24";
  assert.equal(rangeInfo(job,0,20).valid,true);
  assert.equal(rangeInfo(job,0,20.1).valid,false);
});

test("the shown count follows the exact source rate, not rounded seconds", () => {
  const count = (source_rate, seconds) => rangeInfo({range:{start:0,end:1},seconds,source_rate},0,seconds).frames;
  assert.equal(count("60",2.666667),160);
  assert.equal(count("60",3.016667),181);
  assert.equal(count("30000/1001",20),599);
  assert.equal(count("30000/1001",3.236567),97);
  assert.equal(count("25",2.75),69);
  // 10.01 to 30.01 is 20.000000000000004 in floating point.
  assert.equal(rangeInfo({range:{start:0,end:1},seconds:31,source_rate:"30"},10.01,30.01).valid,true);
});

test("shortening skips a bad first frame and preserves the source offset", () => {
  const job = {range:{start:7,end:12},frames:150,fps:30};
  assert.deepEqual(shorterRange(job),{start:7,end:9.5});
  assert.deepEqual(shorterRange({...job,issue:{frame:12}}),{start:7,end:7.4});
  assert.deepEqual(shorterRange({...job,issue:{frame:0}}),{start:7.04,end:12});
});

test("a shortened range fits its two-decimal boxes and still ends before the lost frame", () => {
  const job = {range:{start:0,end:5},seconds:5,source_rate:"30",frames:150,fps:30};
  assert.deepEqual(shorterRange({...job,issue:{frame:142}}),{start:0,end:4.73});
  assert.equal(rangeInfo(job,"0","4.73").frames,142);                    // frames 0..141, the lost one stays out
  assert.deepEqual(shorterRange({...job,issue:{frame:141}}),{start:0,end:4.7});
  for (const fps of [24,30,60]) {
    for (let frame = 1; frame < 5 * fps; frame++) {
      const cut = shorterRange({range:{start:0,end:5},frames:5*fps,fps,issue:{frame}});
      const info = rangeInfo({range:{start:0,end:5},seconds:5,source_rate:String(fps)},String(cut.start),String(cut.end));
      assert.ok(String(cut.end).length <= 4 && info.frames <= frame && info.valid, `${fps} fps, frame ${frame}`);
    }
  }
});

test("the model loading note covers only the wait for the first frame", () => {
  const job = phase => ({state:"running",stage:"convert",phase,done:0,total:90});
  for (const phase of ["people","track","convert"]) {
    assert.equal(awaitingFirstFrame(job(phase)),true,phase);
    assert.equal(awaitingFirstFrame({...job(phase),total:0}),true,phase);        // before the worker has started
    assert.equal(awaitingFirstFrame({...job(phase),done:1}),false,phase);
  }
  for (const phase of ["prepare","smooth","verify","preview","stage","export"]) assert.equal(awaitingFirstFrame(job(phase)),false,phase);
  for (const state of ["queued","canceling","failed","done"]) assert.equal(awaitingFirstFrame({...job("track"),state}),false,state);
  assert.equal(awaitingFirstFrame(null),false);
});

test("a part is at most 20 seconds and 600 frames, and as long as the video allows", () => {
  const most = source_rate => +longest({source_rate}).toFixed(4);
  assert.deepEqual(["24","25","30000/1001","30","60000/1001","60","120"].map(most),[20,20,20,20,10.01,10,10]);
  const job = {seconds:30,source_rate:"60"};
  // The end that is moved goes where it was put, and the other one comes along.
  assert.deepEqual(pulled(job,2,15,"r"),{start:5,end:15,over:true});
  assert.deepEqual(pulled(job,2,15,"l"),{start:2,end:12,over:true});
  assert.deepEqual(pulled(job,2,12,"r"),{start:2,end:12,over:false});
  // It cannot get shorter than a fifth of a second either, nor leave the video.
  assert.deepEqual(pulled(job,5,5.01,"r"),{start:5,end:5.2,over:false});
  assert.deepEqual(pulled(job,4.99,5,"l"),{start:4.8,end:5,over:false});
  assert.deepEqual(pulled(job,-3,4,"l"),{start:0,end:4,over:false});
  assert.deepEqual(pulled(job,28,33,"r"),{start:28,end:30,over:false});
});

test("both ends of a part are on frames of the video", () => {
  for (const [source_rate,length] of [["24000/1001",1001/24000],["25",.04],["60000/1001",1001/60000],["240",1/60]]) {
    const job = {seconds:23.977,source_rate};
    for (let at = 0; at < 20; at += .737) {
      const {start,end} = pulled(job,at,at + 3.3333,"r");
      for (const time of [start,end]) if (time !== job.seconds) assert.ok(Math.abs(time / length - Math.round(time / length)) < 1e-6);
    }
  }
  assert.equal(onFrame({seconds:2.301,source_rate:"30"},9),2.301);        // the last picture ends with the video
});

test("parts that differ by less than half a frame are the same", () => {
  const job = {source_rate:"30"}, part = {start:1,end:3};
  assert.ok(sameRange(job,part,{start:1.01,end:2.99}));
  assert.ok(!sameRange(job,part,{start:1.02,end:3}));
  assert.ok(!sameRange(job,part,{start:1,end:3.034}));
});

test("a video over 40 seconds moves under the time line", () => {
  assert.deepEqual(windowAt(24.4,20),[0,24.4]);
  assert.deepEqual(windowAt(40,20),[0,40]);
  assert.deepEqual(windowAt(300,5),[0,40]);
  assert.deepEqual(windowAt(300,150),[130,170]);
  assert.deepEqual(windowAt(300,299),[260,300]);
  assert.deepEqual(ticks([0,24.433],24.433),[0,5,10,15,20,24.433]);
  assert.deepEqual(ticks([0,6],6),[0,1,2,3,4,5,6]);
  assert.deepEqual(ticks([13.2,53.2],300),[15,20,25,30,35,40,45,50]);
  assert.deepEqual(ticks([0,10.1],10.1),[0,2,4,6,8,10.1]);                     // 10 would touch the end of the video
});

test("times are written as people say them", () => {
  assert.equal(moment(ko,1.5833,24),"1.58초");
  assert.equal(moment(ko,65.25,300),"1:05.25");
  assert.equal(moment(en,59.996,300),"1:00.00");
  assert.equal(moment(ko,125,300,0),"2:05");
  assert.equal(lasting(ko,475),"7분 55초");
  assert.equal(lasting(en,475),"7 min 55 s");
  assert.equal(lasting(ko,3600),"1시간");
  assert.equal(lasting(ko,59.6),"1분");
  assert.equal(lasting(ko,8040),"2시간 14분");
  assert.equal(roughly(ko,20),"1분");
  assert.equal(roughly(ko,640),"11분");
  assert.equal(timeLeft(ko,640),"약 11분 남음");
  assert.equal(timeLeft(ko,49),"곧 끝나요");
  assert.equal(timeLeft(en,50),"About 1 min left");
  const time = new Date(2026,11,24,17,5), early = new Date(2026,11,24,0,40);
  assert.deepEqual(languages.map(code => clockTime(speaker(code),code,time)),["오후 5시 5분","5:05 PM","午後5時5分","下午 5:05"]);
  assert.equal(clockTime(ko,"ko",early),"오전 12시 40분");
});

test("how long it takes is told from what earlier conversions took", () => {
  const rate = {one:{fixed:[400,500],frame:[2,2.5]}, group:{fixed:[100,120],frame:[1,1.2]}, person:{fixed:[300,350],frame:[2,2.2]}};
  assert.deepEqual(takes(rate,100),[600,750]);
  assert.deepEqual(takes(rate,100,3),[200 + 3 * 500,240 + 3 * 570]);
  assert.equal(takes(null,100),null);
  assert.equal(estimate(ko,[640,660]),"이 PC에서 약 11분");                      // close together: one time
  assert.equal(estimate(ko,[600,750]),"이 PC에서 약 11분");
  assert.equal(estimate(ko,[600,1200]),"약 10분~20분");
  assert.equal(estimate(en,[600,1200]),"About 10 min to 20 min");
  assert.equal(estimate(ko,null),"이 PC에서는 처음이라 변환하면서 시간을 재요");
});

// The steps of one person, up to the one that runs.
const ONE = ["look","open_track","follow","recheck","joints","open_body","pose","smooth","export","preview"];
const COUNTED = {look:69,follow:69,recheck:69,joints:69,pose:69,preview:138};
function steps(running, done, keys = ONE, extra = {}) {
  const at = running === null ? keys.length : keys.indexOf(running);
  return keys.map((key,i) => {
    const total = COUNTED[key], own = extra[key] || {};
    if (i > at) return {key,state:"waiting",expected:60,...own};
    if (i < at) return {key,state:"done",seconds:60,...(total ? {done:total,total} : {}),...own};
    return {key,state:"running",seconds:30,...(total ? {done,total} : {expected:60}),...own};
  });
}
const single = (running, done, more = {}, extra) => ({state:"running",stage:"convert",frames:69,picked:{frame:3,points:[[.4,.5]]},
  progress:{percent:40,remaining:300,elapsed:200,steps:steps(running,done,ONE,extra),now:null,...more}});
const places = [0,17,34,51,68], line = [[.1,.1],[.3,.1],[.3,.9],[.1,.9]];
const known = (...upTo) => Object.fromEntries(["outline","marks","joints"].map((kind,i) =>
  [kind,Object.fromEntries(places.filter(at => at < (upTo[i] || 0)).map(at => [at,line]))]));

test("a step counts by its frames, or else by its time", () => {
  assert.equal(share({state:"waiting"}),0);
  assert.equal(share({state:"skipped"}),1);
  assert.equal(share({state:"running",done:23,total:69}),1 / 3);
  assert.equal(share({state:"running",seconds:30,expected:60}),.5);
  assert.equal(share({state:"running",seconds:90,expected:60}),.95);           // it is not over because it takes long
  assert.equal(share({state:"running",seconds:30}),0);
  assert.equal(stepNow(single("pose",3).progress).key,"pose");
  assert.equal(stepNow({steps:[{key:"look",state:"done"},{key:"open_track",state:"waiting"}]}).key,"open_track");
  assert.equal(stepNow({steps:[{key:"look",state:"done"}]}),undefined);
  assert.deepEqual(["people_look","people_open","stage_export","pose",undefined].map(doing),["look","open_track","export","pose","packing"]);
});

test("the film fills up with each step", () => {
  const rows = (running, done, film, more, extra) => filmRows(single(running,done,more,extra),[film || {}])[0];
  const near = (a, b) => assert.ok(Math.abs(a - b) < .001, `${a} is not ${b}`);
  let row = rows("look",23);
  near(row.looked,1 / 3);
  near(row.at,1 / 3);
  assert.deepEqual([row.color,row.marks,row.joints,row.again,row.failed],[null,null,null,0,false]);
  // Following shows the colour up to the frame that was sent last.
  row = rows("follow",24,known(24),{now:{frame:23,people:[{n:1,outline:line}]}});
  near(row.color[0],0);
  near(row.color[1],23.5 / 69);
  near(row.at,23.5 / 69);
  assert.equal(row.looked,1);
  // The second look comes back from the end.
  row = rows("recheck",23,known(69),{now:{frame:45,people:[]}});
  assert.deepEqual(row.color,[0,1]);
  near(row.again,1 / 3);
  near(row.at,45.5 / 69);
  // Joints over it, and then the bones.
  row = rows("pose",31,known(69,69,31),{now:{frame:30,people:[]}});
  assert.deepEqual([row.color,row.marks],[[0,1],[0,1]]);
  near(row.joints[1],30.5 / 69);
  // The same when someone was picked in the middle and followed both ways from there.
  row = rows("follow",30,{outline:{17:line,34:line}},{now:{frame:44,people:[]}});
  near(row.color[0],17.5 / 69);
  near(row.color[1],44.5 / 69);
});

test("a second look that was not needed is left out", () => {
  const job = single("joints",5,{},{recheck:{state:"skipped"}});
  assert.equal(filmRows(job,[known(69)])[0].again,null);
});

test("a job without anything for the film is a grey strip", () => {
  assert.deepEqual(filmRows({state:"queued",frames:69,progress:null,group:null}),
    [{looked:0,color:null,marks:null,joints:null,again:null,at:null,failed:false}]);
  // An old one says how far its steps are and nothing about its frames.
  const [row] = filmRows(single("pose",20));
  assert.deepEqual([row.looked,row.color,row.marks,row.joints,row.at],[1,null,null,null,null]);
});

const PERSON = ["look","open_track","follow","recheck","joints","open_body","pose","smooth","export"];
function crowd(running, person, done, states) {
  const all = ["people_look","people_open","people_follow","people_crop"], together = all.includes(running);
  const own = n => steps(!together && n === person ? running : null,done,PERSON).map(step =>
    ({...step,person:n,...(together || n > person ? {state:"waiting"} : {})}));
  return {state:"running",stage:"convert",frames:69,picked:{frame:0,points:[[.2,.5],[.8,.5]]},
    group:{count:2,people:states.map((state,i) => ({n:i + 1,state}))},
    progress:{percent:40,remaining:300,elapsed:200,now:null,
      steps:[...steps(together ? running : null,done,all),...[1,2].flatMap(own),
        ...["stage","stage_export","stage_preview"].map(key => ({key,state:"waiting",expected:20}))]}};
}

test("several people have a row each, and only the one being worked on moves", () => {
  const job = crowd("pose",1,31,["running","waiting"]);
  job.progress.now = {frame:30,people:[{n:1,joints:line}]};
  const [first,second] = filmRows(job,[known(69,69,31),known(69)]);
  assert.ok(first.at > 0 && second.at === null);
  assert.ok(first.joints[1] > .4 && second.joints === null);
  assert.deepEqual(second.color,[0,1]);
  assert.deepEqual([first.again,second.again],[1,0]);
});

test("the line under someone in a crowd fills with their own two looks", () => {
  const again = (...at) => filmRows(crowd(...at,["running","waiting"]),[known(69),known(69)]).map(row => row.again);
  assert.deepEqual(again("people_follow",null,40),[0,0]);                      // everyone is still followed together
  const [half,none] = again("follow",1,23);
  assert.ok(Math.abs(half - 1 / 6) < .001 && none === 0);
  assert.deepEqual(again("joints",1,3),[1,0]);
});

test("someone who failed is marked and the others go on", () => {
  const job = crowd("follow",2,10,["failed","running"]);
  assert.deepEqual(filmRows(job,[known(69),known(69)]).map(row => row.failed),[true,false]);
});

test("behind the film stand the steps that have no frames", () => {
  const cells = (job, key) => tail(job).map(cell => cell[key]);
  assert.deepEqual(cells(single("pose",3),"name"),["smoothing","making","drawing"]);
  assert.deepEqual(cells(single("pose",3),"state"),["waiting","waiting","waiting"]);
  assert.deepEqual(cells(single("export",0),"state"),["done","running","waiting"]);
  assert.deepEqual(cells(single("export",0),"fill"),[1,.5,0]);
  assert.deepEqual(cells({...single(null,0),state:"done"},"state"),["done","done","done"]);
  assert.deepEqual(cells(crowd("pose",1,3,["running","waiting"]),"name"),["staging","packing"]);
  const packed = crowd("pose",2,3,["done","running"]);
  for (const step of packed.progress.steps) step.state = "done";
  assert.deepEqual(cells(packed,"state"),["done","running"]);                  // the ZIP is still being written
});

test("the large picture shows the frame being worked on", () => {
  const film = {places,people:[{n:1,...known(69,69,0)}]};
  const now = {frame:12,people:[{n:1,outline:line}]};
  assert.equal(picture(single("follow",13,{now}),film),now);
  // Before anyone was found: the place that was clicked, and the frames that are looked through.
  const pins = {frame:3,people:[{n:1,point:[.4,.5]}]};
  assert.deepEqual(picture({...single("look",0),progress:null},film),pins);
  assert.deepEqual(picture(single("open_track",0),film),pins);
  assert.deepEqual(picture(single("look",20),film),{frame:19,people:[]});
  // Nothing new is known between two steps, so the last picture stays.
  assert.equal(picture(single("follow",0),film),null);
  assert.equal(picture(single("open_body",0),film).frame,0);
  // What was found moves while the files are made and after it.
  for (const key of ["smooth","export","preview"]) assert.equal(picture(single(key,0),film),"motion");
  assert.equal(picture({...single(null,0),state:"done"},film),"motion");
  const later = crowd("open_track",2,0,["done","running"]);
  assert.deepEqual(picture(later,{places,people:[]}).people.map(person => person.n),[2]);
});

test("a step and its person have words in every language", () => {
  const all = ["look","open_track","follow","recheck","crop","joints","open_body","pose","smooth","export","preview","stage","packing"];
  const keys = [...all.map(key => "doing_" + key),"doing_look_people","doing_follow_people",...PERSON.map(key => "short_" + key),
    ...["following","posing","smoothing","making","drawing","gathering","staging","packing"].map(key => "part_" + key),
    ...["smoothing","making","drawing","staging","packing"].map(key => "tail_" + key)];
  for (const code of languages) for (const key of keys) assert.ok(words[code][key]?.trim(),code + " " + key);
});

test("the picker fits the displayed video inside the letterbox", () => {
  assert.deepEqual(fit(390,260,1920,1080),[390,219.375]);
  assert.deepEqual(fit(1200,640,1080,1920),[360,640]);
  assert.deepEqual(move([.99,.02],"ArrowRight",true),[1,.02]);
  assert.deepEqual(move([0,.005],"ArrowUp"),[0,0]);
});

test("timeline includes the true first and last frames", () => {
  assert.deepEqual(sampleFrames(3,14),[0,1,2]);
  assert.deepEqual(sampleFrames(1,7),[0]);
  assert.equal(sampleFrames(600,14).at(-1),599);
});

test("download eligibility is specific to a verified file", () => {
  const job = {state:"done",confirmed:true,files:["motion"]};
  assert(canSave(job,"motion"));
  assert(!canSave(job,"inplace"));
  assert(!canSave({...job,confirmed:false},"motion"));
  assert(!canSave({...job,state:"running"},"motion"));
});

test("fractional scene boundaries retain the exact frame count", () => {
  const start = 286/60, end = 456/60;
  const job = {range:{start,end},seconds:1197/60,source_rate:"60"};
  const selection = rangeInfo(job,String(start),String(end));
  assert.equal(selection.changed,false);
  assert.equal(selection.frames,170);
  assert.equal(selection.valid,true);
  assert.equal(rangeInfo(job,0,601/60).valid,false);
});

test("all languages include the same scene, memory and warning tokens", async () => {
  const keys = ["scene","scenes","manual","fullRange","measure","risk","trial","measureError",
                "stageMemory","slow","review_floor","review_turn","shorter","bounds"];
  const tokens = strings => keys.map(key => {
    assert.ok(strings[key]?.trim(),key);
    return (strings[key].match(/\{\w+\}/g) || []).sort();
  });
  let reference;
  for (const code of ["en","ko","ja","zh-Hant"]) {
    const file = new URL("../web/locales/" + code + ".json",import.meta.url);
    const list = tokens(JSON.parse(await readFile(file,"utf8")));
    reference ??= list;
    assert.deepEqual(list,reference);
  }
});

const size = [800, 450];

test("one person keeps the original request and several people send their points", () => {
  const one = {frame:3, points:[[.4,.5]], exclude:[[.41,.5]]};
  assert.deepEqual(request(one), {frame:3, point:[.4,.5], exclude:[[.41,.5]]});
  assert.deepEqual(request(one, true), {frame:3, point:[.4,.5], exclude:[[.41,.5]], trial:true});
  const many = {frame:3, points:[[.2,.5],[.6,.5],[.8,.5]], exclude:[]};
  assert.deepEqual(request(many), {frame:3, points:[[.2,.5],[.6,.5],[.8,.5]]});
  assert.equal(maxPeople, 9);
  assert.equal(palette.length, maxPeople);
});

test("a click adds a person, a click on a pin removes it, and the limit is nine", () => {
  let points = [];
  let result = picks(points, [.2,.5], {size});
  assert.deepEqual(result, {points:[[.2,.5]], change:"add"});
  points = result.points;
  // 10 px away on a 800 px picture still hits the pin. 40 px away is a new person.
  assert.equal(nearest(points, [.2125,.5], size), 0);
  assert.equal(nearest(points, [.25,.5], size), -1);
  result = picks(points, [.2125,.5], {size});
  assert.deepEqual(result, {points:[], change:"remove"});
  points = result.points;
  for (let i = 0; i < 9; i++) points = picks(points, [+(.05 + i * .1).toFixed(2),.5], {size}).points;
  assert.equal(points.length, 9);
  assert.equal(picks(points, [.97,.1], {size}).change, "full");
  assert.equal(picks(points, [.97,.1], {size}).points.length, 9);
  // Removing frees a slot, and the order of the remaining people is kept.
  const less = picks(points, [.05,.5], {size});
  assert.equal(less.points.length, 8);
  assert.deepEqual(less.points[0], [.15,.5]);
});

test("boxes from the search toggle the same list, and the smaller box wins", () => {
  const people = [{box:[.1,.1,.5,.9], point:[.3,.5]}, {box:[.2,.3,.4,.7], point:[.3,.55]}];
  assert.equal(boxHit(people, [.3,.5]), 1);
  assert.equal(boxHit(people, [.12,.2]), 0);
  assert.equal(boxHit(people, [.9,.9]), -1);
  assert(inBox([0,0,1,1], [1,1]));
  // A click in a box adds that box's own point.
  let result = picks([], [.22,.32], {size, people});
  assert.deepEqual(result, {points:[[.3,.55]], change:"add"});
  // The same box again removes the pick that lies inside it, even when the click is elsewhere in the box.
  result = picks(result.points, [.39,.68], {size, people});
  assert.deepEqual(result, {points:[], change:"remove"});
  // Picks made by hand count as "on" for the box that contains them, so the box click removes them.
  assert.deepEqual(picks([[.15,.2]], [.3,.8], {size, people}), {points:[], change:"remove"});
  // A box without a pick inside adds its point next to the existing ones.
  assert.deepEqual(picks([[.9,.5]], [.3,.8], {size, people}), {points:[[.9,.5],[.3,.5]], change:"add"});
});

test("found people are sanitized and capped", () => {
  const data = {frame:2, people:[{box:[.1,.1,.4,.9], point:[.2,.5], score:.9}, {box:[.5,.5,.4,.4], point:[.5,.5]},
    {box:[.1,.1], point:[0,0]}, {box:[-1,0,2,1], point:[.5,.5]}, null, {box:["a",0,1,1], point:[0,0]}]};
  const clean = foundPeople(data, 0);
  assert.equal(clean.frame, 2);
  assert.deepEqual(clean.people.map(p => p.box), [[.1,.1,.4,.9], [0,0,1,1]]);
  assert.deepEqual(foundPeople({}, 5), {frame:5, people:[]});
  const many = foundPeople({people:Array.from({length:40}, () => ({box:[0,0,1,1], point:[.5,.5]}))}, 0);
  assert.equal(many.people.length, 24);
});

test("space for several people adds the smaller per-person need", () => {
  const space = {need:16 * 1024 ** 3, per_person:512 * 1024 ** 2, free:17 * 1024 ** 3};
  assert.equal(groupNeed(space, 1), space.need);
  assert.equal(groupNeed(space, 5), space.need + 4 * space.per_person);
  assert.equal(groupShort(space, 2), false);
  assert.equal(groupShort(space, 4), true);
  assert.equal(groupNeed({need:10, free:99}, 9), 10);
  assert.equal(groupShort(null, 3), false);
});

test("group progress, files, warnings and download names", () => {
  assert.equal(groupOf({group:{count:1}}), null);
  assert.equal(groupOf({group:null}), null);
  const group = {count:3, step:"persons", warnings:[{kind:"swap", person:2, start:1, end:4}, {kind:"filled", person:3, start:5, end:6}]};
  assert.equal(groupOf({group}), group);
  assert.equal(groupStep(group), 1);
  assert.equal(groupStep({step:"people"}), 0);
  assert.equal(groupStep({step:"done"}), 4);
  assert.deepEqual(personWarnings(group, 2).map(row => row.kind), ["swap"]);
  assert.deepEqual(personFiles({files:["p1-motion", "p1-contacts", "p2-inplace", "all"]}, 1), ["p1-motion", "p1-contacts"]);
  assert.equal(savedName("attachment; filename=\"_motion.fbx\"; filename*=UTF-8''%EA%B3%B5%EC%9B%90%20(1)_motion.fbx"),
    "공원 (1)_motion.fbx");
  assert.equal(savedName(null), "");
});

test("a group job with some failed people still opens the results, and none done opens recovery", () => {
  assert.equal(screenFor({state:"done", group:{count:3, failed:[2]}}), "results");
  assert.equal(screenFor({state:"failed", group:{count:3, failed:[1,2,3]}}), "recover");
  const job = {state:"done", confirmed:true, files:["all", "stage", "p1-motion"]};
  assert(canSave(job, "all") && canSave(job, "p1-motion") && !canSave(job, "p2-motion"));
});

test("people strings share tokens in every language", async () => {
  const keys = ["pickedPeople", "peopleSet", "convertPeople", "removePerson", "findDone", "groupSpace", "groupLowSpace",
    "groupProgress", "groupFinding", "personRun", "personFailed", "personFailAlert", "personTag", "personFrame",
    "groupPartial", "groupPartialHelp", "stageTag", "peopleWarn", "downloadStage", "retryFailed"];
  const all = {};
  for (const code of ["ko", "en", "ja", "zh-Hant"]) {
    all[code] = JSON.parse(await readFile(new URL("../web/locales/" + code + ".json", import.meta.url), "utf8"));
  }
  for (const key of keys) {
    const tokens = code => (all[code][key].match(/\{\w+\}/g) || []).sort();
    for (const code of ["en", "ja", "zh-Hant"]) assert.deepEqual(tokens(code), tokens("ko"), key + " " + code);
    assert.ok(tokens("ko").length > 0, key);
  }
  for (const code of Object.keys(all)) {
    for (const key of ["peopleMax", "rangeHelp"]) assert.match(all[code][key], /9/, key + " " + code);
  }
});

test("only a picked spot with no one around it is asked about", () => {
  const people = [{box:[.1,.1,.3,.9], point:[.2,.4]}];
  // The same 8% margin the conversion uses to decide that a click is on a person: .016 beside this box.
  assert.deepEqual(unseen([[.2,.5],[.6,.5],[.315,.5],[.318,.5]], people), [1,3]);
  assert.deepEqual(unseen([[.2,.96]], people), []);
  assert.deepEqual(unseen([[.2,.5]], []), [0]);
});

test("a conversion of spots without a person says which ones", () => {
  const one = {frame:3, points:[[.6,.5]], exclude:[]};
  assert.deepEqual(request(one), {frame:3, point:[.6,.5], exclude:[]});
  assert.deepEqual(request(one,false,[1]), {frame:3, point:[.6,.5], exclude:[], unfound:[1]});
  assert.deepEqual(request(one,true,[1]), {frame:3, point:[.6,.5], exclude:[], trial:true, unfound:[1]});
  assert.deepEqual(request({frame:0, points:[[.2,.5],[.6,.5]], exclude:[]},false,[2]),
    {frame:0, points:[[.2,.5],[.6,.5]], unfound:[2]});
});

test("the question about an empty spot and its warning are written in every language", async () => {
  for (const code of ["ko", "en", "ja", "zh-Hant"]) {
    const words = JSON.parse(await readFile(new URL("../web/locales/" + code + ".json", import.meta.url), "utf8"));
    for (const key of ["askNobody", "askNobodyPeople", "pickAgain", "convertAnyway", "unfoundResult",
      "unfoundResultPeople", "listSeparator", "connect"]) assert.ok(words[key], code + " " + key);
    for (const key of ["askNobodyPeople", "unfoundResultPeople"]) assert.match(words[key], /\{list\}/, code + " " + key);
  }
});

test("running out of GPU memory is answered with closing other apps, not with a shorter clip", async () => {
  // The pose step takes the same memory however short the clip is.
  const words = {ko:[/닫/, /구간|짧/], en:[/close/i, /short|clip|range/i], ja:[/閉じ/, /区間|範囲|短/],
    "zh-Hant":[/關閉/, /片段|範圍|縮短/]};
  for (const [code, [close, shorten]] of Object.entries(words)) {
    const copy = JSON.parse(await readFile(new URL("../web/locales/" + code + ".json", import.meta.url), "utf8"));
    for (const key of ["memoryError", "slow"]) {
      assert.match(copy[key], close, code + " " + key);
      assert.doesNotMatch(copy[key], shorten, code + " " + key);
    }
  }
});
