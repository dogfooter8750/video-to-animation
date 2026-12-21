// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
import test from "node:test";
import assert from "node:assert/strict";
import {preferred, screenFor, rangeInfo, shorterRange, fit, move, sampleFrames, canSave} from "../web/stage.mjs";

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
  assert.deepEqual(shorterRange({...job,issue:{frame:0}}),{start:7.033333,end:12});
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
