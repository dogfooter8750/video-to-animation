// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
import test from "node:test";
import assert from "node:assert/strict";
import {preferred, screenFor, rangeInfo, shorterRange, fit, move, sampleFrames, canSave, awaitingFirstFrame} from "../web/stage.mjs";
import {boxHit, downloadName, foundPeople, groupNeed, groupOf, groupShort, groupStep, inBox, maxPeople, nearest,
  palette, personFiles, personWarnings, picks, request, unseen} from "../web/stage.mjs";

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
  const {readFile} = await import("node:fs/promises");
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
  assert.equal(downloadName("all"), "people.zip");
  assert.equal(downloadName("stage"), "stage.fbx");
  assert.equal(downloadName("p3-contacts"), "p3-contacts.json");
  assert.equal(downloadName("contacts"), "contacts.json");
  assert.equal(downloadName("motion"), "motion.fbx");
});

test("a group job with some failed people still opens the results, and none done opens recovery", () => {
  assert.equal(screenFor({state:"done", group:{count:3, failed:[2]}}), "results");
  assert.equal(screenFor({state:"failed", group:{count:3, failed:[1,2,3]}}), "recover");
  const job = {state:"done", confirmed:true, files:["all", "stage", "p1-motion"]};
  assert(canSave(job, "all") && canSave(job, "p1-motion") && !canSave(job, "p2-motion"));
});

test("people strings share tokens in every language", async () => {
  const {readFile} = await import("node:fs/promises");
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
  const {readFile} = await import("node:fs/promises");
  for (const code of ["ko", "en", "ja", "zh-Hant"]) {
    const words = JSON.parse(await readFile(new URL("../web/locales/" + code + ".json", import.meta.url), "utf8"));
    for (const key of ["askNobody", "askNobodyPeople", "pickAgain", "convertAnyway", "unfoundResult",
      "unfoundResultPeople", "listSeparator", "connect"]) assert.ok(words[key], code + " " + key);
    for (const key of ["askNobodyPeople", "unfoundResultPeople"]) assert.match(words[key], /\{list\}/, code + " " + key);
  }
});

test("running out of GPU memory is answered with closing other apps, not with a shorter clip", async () => {
  const {readFile} = await import("node:fs/promises");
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
