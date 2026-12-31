// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
import {Follower} from "./follow.js";
import {createJob, download, example, jobs, jobPath, json, proxy} from "./intake.js";
import {Opening} from "./opening.js";
import {sameRange, shorterRange} from "./part.mjs";
import {Player} from "./player.js";
import {RangePicker} from "./range.js";
import {active, canSave, converting, foundPeople, groupNeed, groupOf, groupShort, maxPeople, modes, nearest, palette,
  personFiles, personRead, personWarnings, picks, preferred, request, resultRead, screenFor, unseen} from "./stage.mjs";
import {estimate, lasting, moment, takes} from "./times.mjs";
import {Waiting} from "./waiting.js";

const $ = id => document.getElementById(id);
const text = (id, value) => { $(id).textContent = value };
const write = (id, value) => { if ($(id).textContent !== value) text(id,value) };      // read out only when it is new
const visible = (id, show) => { $(id).hidden = !show };
const pressed = (id, value) => $(id).setAttribute("aria-pressed",String(value));
const keys = ["motion","inplace","contacts"];       // every result has these. A face is there only when one was read
const panels = ["selection","progress","recover","results"];
let copy, diagnostics, status, job, selection, pendingDelete, timer, found, tableKey;
let screen = "opening", view = "", excluding = false, busy = false, generation = 0, errorKey, misses = 0, finding = false;
let settled = false;      // the part of the video is chosen, and who to follow comes next
let fingers = false;      // whether the fingers are taken as well. It stays for the next video
let since = 0;            // when the job got in line
let sending = null;       // the file being copied: how far it got and the way to stop it
let asking = null;        // the question before converting: nobody was found at some of the picked spots
let checking = null;      // the button that is waiting for that look
const searched = new WeakSet();       // picked points that the search supplied, so someone is there
const FIND_WAIT = 20000;       // 4 to 9 seconds on a GTX 1660 SUPER PC, more when it is busy
let ui;
function t(key, values = {}) {
  const template = ui?.[key] ?? copy?.en?.[key] ?? copy?.ko?.[key];
  if (typeof template !== "string") throw Error("translation");
  return template.replace(/\{(\w+)\}/g, (_, name) => values[name]);
}
const decimal = value => Number(value.toFixed(3)).toLocaleString($("lang").value,{maximumFractionDigits:3});
const span = (seconds,frames) => t("selected",{seconds:decimal(seconds), frames});
const listed = numbers => numbers.join(t("listSeparator"));
const issueText = issue => t("problemTime",{time:decimal(issue.frame / job.fps), n:issue.frame+1});
const demo = () => screen === "results" && !job;
// The graphics processor of a Mac shares the memory of the computer. It has no free memory of its own to show.
const mac = () => status.os === "macos";
const own = key => mac() ? `${key}_mac` : key;            // these words are other ones on a Mac
// The conversion has a screen of its own. It also says that it is done, before the results.
const waits = () => screen === "progress" && !!job && job.stage !== "prepare";
const place = () => waits() ? "waiting" : screen;
// The server measures the space for the prepared clip on every job read.
const short = () => !!job?.space && job.frames > job.space.max_frames;
const player = new Player(t, choose, fail);
const waiting = new Waiting(t, movie, failReason);
const picker = new RangePicker(t, decimal);
const opening = new Opening(t, decimal, openJob);
const follower = new Follower(t, followed, openJob);

// What the server made for the screen, kept for as long as it is the same.
const movies = new Map();
function movie(name) {
  if (!movies.has(name)) {
    const made = proxy(job,name);
    movies.set(name,made);
    made.catch(() => {if (movies.get(name) === made) movies.delete(name)});
  }
  return movies.get(name);
}

function fail(err) {
  showError(({range:"shorter",expired:"again",disk:"space",too_large:"limits",duration:"limits",
    tools:"tools",url:"direct",address:"direct",playlist:"direct",timeout:"again",network:"direct",
    rate:"rate",busy:"busy",state:"busy",preview:"previewError",unverified:"unverified",missing:"missing",connect:"connect",
    backend_unavailable:"unavailable",fullscreen:"fullError",
    unavailable:"unverified",format:"format",video:"format",codec:"codec",dimensions:"dimensions",
    fps:"fps",still:"still",page:"page",offline:"offline",
    find:"findError"
  })[err.message] || "failed");
}
function showError(key) {
  errorKey = key;
  visible("error",!!key);
  text("error",key ? t(key) : "");
}

const gib = (bytes, round) => decimal(round(bytes / 1024 ** 3 * 100) / 100);

function spaceText() {
  const s = job.space;
  // The work folder is reported first. Otherwise the temporary folder is the short one.
  const temp = s.free >= s.need;
  const values = {place:t(temp ? "tempFolder" : "workFolder"),
    need:gib(temp ? s.temp_need : s.need, Math.ceil), free:gib(temp ? s.temp_free : s.free, Math.floor)};
  return s.max_frames ? t("lowSpace",{...values, max:decimal(Math.floor(s.max_frames / job.fps * 100) / 100)}) :
    t("noSpace",values);
}

// Each extra person needs a little more room, and finished people free their temporary files.
function peopleSpaceText(count) {
  const s = job.space;
  return t(groupShort(s,count) ? "groupLowSpace" : "groupSpace",
    {n:count, need:gib(groupNeed(s,count),Math.ceil), free:gib(s.free,Math.floor), place:t("workFolder")});
}

function diagnosticPanel() {
  const s = status;
  const g = s.gpu || {};
  const p = s.os === "windows" ? "powershell -NoProfile -ExecutionPolicy Bypass -File .\\run.ps1 " : "sh run.sh ";
  for (const name of ["models","doctor"]) text(name,p+name);
  for (const name of ["terms","snapshot"]) text(name,t(own(name)));
  text("paste-file",t(own("pasteFile")));
  visible("remeasure",!mac());
  const items = [g.name, g.driver, g.macos && `macOS ${g.macos}`, g.vram && t("memory",{free:g.free,total:g.vram}),
    s.ram && t("ram",{value:s.ram}), s.required_gib && t("disk",{free:s.work_gib,required:s.required_gib})];
  text("hardware",items.filter(Boolean).join(" · "));
  visible("not-ready",s.available === false);
  const ready = t(s.available ? "pcReady" : s.available === false ? "pcNotReady" : "local");
  text("system-words",ready);
  $("system").setAttribute("aria-label",ready);              // a small window shows only the dot
  $("system").dataset.ready = String(s.available);
  // A copy of the source without the videos has neither the film nor the example.
  visible("sample",s.example !== false);
  $("rail").classList.toggle("bare",s.example === false);
  // What needs fixing comes first: required items, then the recommended memory sizes.
  const rank = ([key,ok]) => ok === false ? (["vram","free_vram"].includes(key) ? 1 : 0) : ok === null ? 2 : 3;
  $("checks").replaceChildren();
  for (const [key,ok] of Object.entries(s.checks || {}).sort((a,b) => rank(a) - rank(b))) {
    if (!Object.hasOwn(ui.names,key)) continue;
    const row = document.createElement("div");
    const title = document.createElement("dt"), value = document.createElement("dd");
    title.textContent = ui.names[key];
    let help = ui.help[key];
    if (key === "models" && Object.values(s.models || {}).includes("damaged")) help = t("damaged");
    if (key === "access" && Object.hasOwn(ui.access,s.access)) help = ui.access[s.access];
    value.className = ok ? "ok" : ok === false ? "bad" : "";
    if (ok === false) title.className = "bad";
    value.textContent = ok ? t("pass") : ok === null ? t("skip") : help;
    row.append(title,value);
    $("checks").append(row);
  }
}

function language() {
  const code = $("lang").value;
  ui = {...diagnostics[code], ...copy[code]};
  document.documentElement.lang = code;
  visible("brand-en",t("brand") !== $("brand-en").textContent);
  document.querySelectorAll("[data-t]").forEach(el => {el.textContent = t(el.dataset.t)});
  document.querySelectorAll("[data-label]").forEach(el => el.setAttribute("aria-label",t(el.dataset.label)));
  $("link").placeholder = t("paste");
  diagnosticPanel();
  showError(errorKey);
  player.labels();
  picker.labels();
  render();
}

function title(name, hint, values) {
  text("title",t(name,values));
  text("hint",t(hint,values));
}

function deck() {
  const step = screen === "opening" ? 0 : screen === "range" ? 1 : screen === "selection" ? 2 :
    screen === "results" || job?.state === "done" ? 4 : screen === "progress" ? (waits() ? 3 : 1) : job?.frames ? 2 : 1;
  [...$("deck").children].forEach((button,i) => {
    button.classList.toggle("past", i < step);
    button.querySelector("b").textContent = i < step ? "✓" : "0" + (i+1);
    if (i === step) button.setAttribute("aria-current","step");
    else button.removeAttribute("aria-current");
    const usable = [true,screen === "range" || canEdit(),screen === "range" || canEdit(),
      screen === "selection" && !$("convert").disabled,job?.state === "done" || demo()];
    button.disabled = busy || !usable[i];
  });
  const percent = step === 3 && job.progress ? " " + job.progress.percent + "%" : "";
  text("convert-label",t("convert") + percent);
}
function canEdit() {
  return !!job?.frames && !active(job);
}

async function measure() {
  $("measure").disabled = $("remeasure").disabled = true;
  try {
    const next = await json("/api/memory",{});
    status = {...status, gpu:next.gpu, checks:{...status.checks,...next.checks}};
    diagnosticPanel();
    showError(null);
    render();
  } catch {
    text("hardware",t("measureError"));
    showError("measureError");
  } finally {
    $("measure").disabled = $("remeasure").disabled = false;
  }
}

function showSelection() {
  const {start, end} = job.range;
  const selectable = player.loaded;
  title("peopleTitle", excluding ? "excludeHint" : "rangeHelp");
  visible("chosen",true);
  text("chosen-range",job.seconds < 60 ? t("rangeLine",{start:decimal(start), end:decimal(end), frames:job.frames}) :
    t("fromTo",{start:moment(t,start,job.seconds), end:moment(t,end,job.seconds)}) + " · " + t("framesOnly",{n:job.frames}));
  $("change-range").disabled = busy;
  visible("halved",!!job.halved);
  if (job.halved) text("halved",t("halved",{fps:decimal(job.fps)}));
  visible("target",selectable);
  const picked = !!selection;
  const count = picked ? selection.points.length : 0;
  text("picked",!picked ? "" : count > 1 ? t("pickedPeople",{n:selection.frame+1,count,max:maxPeople}) :
    t("picked",{n:selection.frame+1,count:selection.exclude.length}));
  text("left-tag",count > 1 ? t("peopleSet",{count}) : t(picked ? "personSet" : "original"));
  visible("undo",picked);
  $("undo").disabled = busy;
  pressed("exclude",excluding);
  // Exclusion points belong to a single pick. With several people, remove or add people instead.
  $("exclude").disabled = busy || !picked || count > 1 || selection.exclude.length >= 8;
  const crowd = count > 1 && !!job.space;
  visible("space-row",job.available && (short() || crowd));
  text("space",short() ? spaceText() : crowd ? peopleSpaceText(count) : "");
  $("space-check").disabled = busy;
  const ready = !busy && picked && selectable && job.available;
  $("convert").disabled = !ready || short() || (crowd && groupShort(job.space,count));
  text("convert",count > 1 ? t("convertPeople",{n:count}) : t("next"));
  // Each choice says how long it takes, once a conversion on this PC has told.
  const people = Math.max(1,count), hands = job.estimate?.hands, spent = takes(job.rate,job.frames,people);
  text("estimate",job.available && !spent ? estimate(t,null) : "");
  text("body-time",spent ? estimate(t,spent,"estimateShort") : "");
  text("fingers-time",spent && hands ? estimate(t,takes(job.rate,job.frames,people,hands),"estimateShort") : t("fingersLonger"));
  $(fingers ? "fingers" : "body-only").checked = true;
  $("fingers").disabled = $("body-only").disabled = busy;
  showPeople(picked,selectable);
  // Memory that a running conversion holds says nothing about this one. It waits until that one is over.
  const next = !!follower.job && follower.job.id !== job.id;
  const low = status.checks?.free_vram === false || status.checks?.vram === false;
  const gpu = status.gpu || {}, tried = end - start > 2 && count < 2;
  visible("memory-row",job.available && (tried || !next && !mac()));
  $("risk").classList.toggle("warn",low);
  text("risk",Number.isFinite(gpu.free) && !next ? t(low ? "risk" : "memory",{free:gpu.free,total:gpu.vram}) : "");
  visible("measure",!next && !mac());
  // The test converts two seconds, so it can fit when the whole range does not.
  $("trial").disabled = !ready || Math.round(2 * job.fps) > job.space?.max_frames;
  visible("trial",tried);
  visible("unavailable",!job.available);
  player.pins(selection);
  player.boxes(selectable ? found : null,selection);
  const asked = asking = question();      // any change of the pick answers it
  visible("ask",!!asked);
  visible("pick-row",!asked);
  visible("fingers-row",!asked && selectable && job.available);
  if (asked) {
    visible("trial",false);
    text("ask-text",selection.points.length > 1 ? t("askNobodyPeople",{list:listed(asked.missing)}) : t("askNobody"));
  }
  if (checking === "convert") text("convert",t("finding"));
  text("trial",t(checking === "trial" ? "finding" : "trial"));
}

const askKey = () => JSON.stringify([selection?.frame, selection?.points, selection?.exclude]);
const question = () => asking && screen === "selection" && asking.key === askKey() ? asking : null;

// "Pick again" takes back only the spots nobody was found at.
function pickAgain() {
  const asked = question();
  asking = null;
  if (!asked) return;
  selection.points = selection.points.filter((_,i) => !asked.missing.includes(i + 1));
  excluding = false;
  if (!selection.points.length) clearChoice(true);
  showError(null);
}

// Chips and the automatic search share one list of people.
function showPeople(picked, selectable) {
  const list = picked ? selection.points : [];
  visible("chips",list.length > 0);
  $("chips").replaceChildren(...list.map((_,i) => {
    const chip = document.createElement("button");
    chip.className = "chip small";
    chip.style.setProperty("--c",palette[i % palette.length]);
    chip.setAttribute("aria-label",t("removePerson",{n:i+1}));
    chip.disabled = busy;
    const dot = document.createElement("s"), number = document.createElement("b"), cross = document.createElement("i");
    cross.textContent = "✕";
    chip.append(dot,number,cross);
    number.textContent = String(i + 1);
    chip.onclick = () => {
      selection.points.splice(i,1);
      if (!selection.points.length) clearChoice(true);
      showError(null);
      render();
      $("target").focus();
    };
    return chip;
  }));
  visible("find-row",job.available && selectable);
  $("find").disabled = busy || !selectable || !job.available;
  text("find",t(finding ? "finding" : "find"));
  visible("hide-boxes",!!found);
  $("hide-boxes").disabled = busy;
  text("find-note",!found ? t("findHelp") : found.people.length ? t("findDone",{count:found.people.length}) : t("findNone"));
}

const phaseKeys = {convert:"pose", people:"findingPeople", stage:"stagePlace", export:"exporting"};
// A phase name this page does not know reads as "In progress" instead of stopping the screen.
const phaseName = phase => {
  const key = phaseKeys[phase] || phase;
  return typeof (ui?.[key] ?? copy?.en?.[key]) === "string" ? t(key) : t("processing");
};

function failReason(person) {
  if (person.error === "nobody") return t("personNobody");      // no frame number: there was no one to lose
  const key = ({lost:"personLost",occluded:"personOccluded",cut:"personCut",memory:own("memoryError"),
    disk:"space"})[person.error] || "personProcessing";
  const frame = Number.isInteger(person.frame) ? t("personFrame",{n:person.frame + 1}) : "";
  return t(key) + frame;
}

// The people who failed, each with the reason.
function showFailed(group) {
  const failed = (group?.people || []).filter(person => person.state === "failed");
  $("people-fail").replaceChildren(...failed.map(person => {
    const row = document.createElement("li");
    const label = document.createElement("b");
    const mark = document.createElement("span");
    const note = document.createElement("span");
    const dot = document.createElement("s");
    row.className = "person failed";
    row.style.setProperty("--c",palette[(person.n - 1) % palette.length]);
    label.textContent = String(person.n);
    mark.textContent = "!";
    note.className = "note";
    note.textContent = t("personFailed",{reason:failReason(person)});
    row.append(dot,label,mark,note);
    return row;
  }));
  visible("people-fail",failed.length > 0);
}

// The part is being cut out of the video, or the video is on its way here.
function showProgress() {
  const stopping = job?.state === "canceling";
  // Its turn comes at once when nothing else is cut, so "after the current one" waits a moment.
  const queued = job?.state === "queued" && performance.now() - since > 1200;
  title(stopping ? "stopping" : queued ? "queued" : "preparing",job ? "progressHelp" : "intakeHint");
  text("left-tag",t("prepare"));
  text("phase",t("prepare"));
  text("amount",job?.total ? t("amount",{done:job.done,total:job.total}) : "");
  if (job?.total) {
    $("meter").max = job.total;
    $("meter").value = job.done;
  } else $("meter").removeAttribute("value");
  $("meter").setAttribute("aria-label",t("prepare"));
  visible("stop-cutting",!!job);
  visible("stop-info",!!job);
  $("stop-cutting").disabled = busy || stopping;
}

function showWaiting() {
  const over = job.state === "done", stopping = job.state === "canceling";
  waiting.show(job);
  visible("bell",follower.offered && !over);
  pressed("bell",follower.on);
  text("bell-text",t(follower.on ? "bellOn" : "bell"));
  visible("bell-blocked",follower.blocked && !over);
  visible("stop",!over);
  visible("look",over);
  $("bell").disabled = stopping;
  $("stop").disabled = busy || stopping;
}

function followed() {
  showFollowed();
  showOpening();
}

function showOpening() {
  const home = screen === "opening" && !document.hidden;
  opening.rest(!home || !!follower.job);
  if (home) opening.show(follower.rows,follower.job,busy);
  follower.watch(home);
}

// What an address means is said there from its first letter.
function showNote() {
  const address = $("link").value !== "";
  write("note-first",t(address ? "remote" : "permission"));
  write("note-then",t(address ? "permission" : "stays"));
}

// At the top of the page and in the title of the tab.
function showFollowed() {
  const note = follower.note(job?.id), name = follower.title() || t("brand");
  visible("running",!!note);
  if (note) {
    text("running-words",note.words);
    text("running-short",note.short);
    $("running").dataset.id = note.id;
    $("running").setAttribute("aria-label",note.words);
  }
  $("running").disabled = busy;
  if (document.title !== name) document.title = name;
}

function recovery() {
  const interrupted = ["canceled","interrupted"].includes(job.state);
  const reason = job.issue?.kind;
  const nobody = (reason || job.error) === "nobody";          // several people who all fail carry only the error
  title(interrupted ? "stopped" : nobody ? "nobodyTitle" : reason ? "lostTitle" : "failedTitle",
        interrupted ? "stopInfo" : nobody ? "nobody" : reason || ({disk:"space",tools:"tools",unverified:"unverified",
          backend_unavailable:"unavailable",memory:own("memoryError"),damaged:"damaged",
          busy:"busy"})[job.error] || "retryHint");
  text("left-tag",reason ? issueText(job.issue) : t("original"));
  visible("issue",!!reason && !nobody);                       // cutting a frame out would not help here
  if (reason) text("issue",issueText(job.issue)+" · "+t("issueHelp"));
  showFailed(groupOf(job));
  visible("resume",!reason && (!job.frames || job.available));
  visible("shorten",!!job.seconds);
  visible("reselect",!!job.frames);
  if (short()) text("hint",spaceText());
  else if (job.error === "disk" && job.space) text("hint",t("spaceReady"));
  visible("recheck",short());
  const failed = job.state === "failed";
  visible("fail-info",failed);
  if (failed) text("stopped-at",t("stoppedAt",{phase:phaseName(job.phase || job.stage)}));
  // One main button: starting again where that is possible, otherwise choosing again.
  $("reselect").classList.toggle("primary",$("resume").hidden);
  $("log").disabled = busy;
  // perform() drops clicks while it works, so these wait until it has finished.
  text("resume",t(busy ? "readying" : "resume"));
  $("resume").disabled = busy || short();
  $("shorten").disabled = $("reselect").disabled = $("recheck").disabled = busy;
}

const crowdKinds = new Set(["swap","cross","filled","lost"]);

function review() {
  const group = groupOf(job);
  const rows = [...(group?.warnings || []),...(job?.warnings || [])];
  visible("review",rows.length > 0);
  text("review-count",t("reviewCount",{n:rows.length}));
  $("review-list").replaceChildren(...rows.map(({kind,start,end,person,whole}) => {
    const button = document.createElement("button");
    button.className = "small";
    const named = Number.isInteger(person) && crowdKinds.has(kind);
    const key = "review_" + (named || !crowdKinds.has(kind) ? kind : "tracking");
    button.textContent = (named ? t("personTag",{n:person}) + " · " : "") +
      (whole ? t("wholeVideo") : t("reviewSpan",{start:start+1,end:end+1})) + " · " + t(Object.hasOwn(ui,key) ? key : "review_pose");
    button.onclick = () => { player.pause(); player.seek(start) };
    return button;
  }));
  const fallback = ["sticks","missing"].includes(job?.preview);
  visible("preview-recovery",fallback);
  if (fallback) {
    text("preview-notice",t(job.stage === "preview" && job.error ? "renderFailed" :
        job.preview === "sticks" ? "sticksHelp" : "renderHelp"));
    $("render").disabled = busy || !job.available;
  }
}

function results() {
  const sample = demo();
  const compare = view === "compare" || sample, side = view === "side";
  const beside = compare || (busy && !view && !!job?.views.includes("compare"));      // it is there, or on its way
  player.single = !compare;
  player.labels();
  const sticks = beside && job?.preview === "sticks";
  const group = groupOf(job);
  const made = group ? group.people.filter(person => person.state === "done").length : 0;
  if (group && !side && beside) {
    title(group.failed.length ? "groupPartial" : "groupDone", group.failed.length ? "groupPartialHelp" : "groupResultHelp",
          {count:group.count, done:made, failed:group.failed.length});
  } else title("resultTitle", sample ? "sampleHelp" : side ? "sideHelp" : sticks ? "sticksTitle" : beside ? "resultHelp" : "noCompare");
  text("left-tag",t(side ? "estimated" : "original"));
  visible("right-tag",compare);
  text("right-tag",group ? t("stageTag",{count:made}) : t(sticks ? "sticks" : "estimated"));
  review();
  const unfound = (job?.unfound || []).filter(n => !group || group.people.some(p => p.n === n && p.state === "done"));
  visible("unfound",!sample && unfound.length > 0);
  if (unfound.length) text("unfound",group ? t("unfoundResultPeople",{list:listed(unfound)}) : t("unfoundResult"));
  visible("side",!!job?.views.includes("side") && job.views.includes("compare"));
  $("side").disabled = busy;
  pressed("side",side);
  pressed("keys",!$("frames").hidden);
  visible("warning",!sample);
  $("warning").disabled = !job?.issue;
  text("warning",job?.issue ? issueText(job.issue)+" · "+t(job.issue.kind) : t("warn"));
  visible("downloads",!sample && !group);
  visible("group-table",!sample && !!group);
  visible("group-downloads",!sample && !!group);
  visible("save-help",!sample);
  visible("mannequin",sample);
  const read = sample ? [] : resultRead(group ? group.people : [job],!!group);
  visible("fingers-read",read.length > 0);
  // Japanese and Chinese have no space between two sentences.
  write("fingers-read",read.map(([key,values]) => t(key,values)).join(/^(ja|zh)/.test($("lang").value) ? "" : " "));
  if (sample) return;
  const everything = group ? job.files.some(name => /^p\d+-/.test(name)) && job.files.includes("all") :
    keys.every(k => canSave(job,k));
  text("save-help",t(everything ? "permission" : "unverified"));
  for (const name of [...keys,"face"]) $(name).disabled = busy || !canSave(job,name);
  visible("face",canSave(job,"face"));
  if (group) crowdResults(group,made);
}

// The table is rebuilt only when its content changes, so a focused download button stays focused.
function crowdResults(group, made) {
  const key = JSON.stringify([$("lang").value,job.id,job.files,group.people,group.warnings]);
  if (key !== tableKey) {
    tableKey = key;
    const rows = group.people.map(person => {
      const row = document.createElement("tr");
      const chip = document.createElement("td"), state = document.createElement("td"), save = document.createElement("td");
      chip.className = "chip-cell";
      chip.style.setProperty("--c",palette[(person.n - 1) % palette.length]);
      chip.innerHTML = "<s></s><b></b>";
      chip.querySelector("b").textContent = String(person.n);
      const marks = personWarnings(group,person.n).length;
      state.textContent = person.state === "failed" ? t("personFailed",{reason:failReason(person)}) :
        person.state !== "done" ? t("personWait") : marks ? t("peopleWarn",{n:marks}) : t("peopleOk");
      if (person.state === "failed") state.className = "bad";
      for (const [key,values] of personRead(person)) {
        const read = document.createElement("small");
        read.textContent = t(key,values);
        state.append(read);
      }
      if (person.state === "done") {
        const saves = document.createElement("div");
        saves.className = "saves";
        for (const {name,label,file} of personFiles(job,person.n)) {
          const button = document.createElement("button");
          button.className = ["contacts","face"].includes(name) ? "small ghost" : "small";
          button.dataset.file = file;
          button.textContent = t(label);
          button.onclick = () => saveFile(button.dataset.file);
          saves.append(button);
        }
        save.append(saves);
      }
      row.append(chip,state,save);
      return row;
    });
    $("group-table").tBodies[0].replaceChildren(...rows);
    $("download-stage").textContent = t("downloadStage",{count:made});
    $("retry-people").textContent = t("retryFailed",{n:group.failed.length});
    $("download-stage").dataset.file = "stage";
    $("download-all").dataset.file = "all";
  }
  const names = new Set(job.files);
  for (const button of [...$("group-table").querySelectorAll("button[data-file]"),$("download-all"),$("download-stage")]) {
    button.disabled = busy || !canSave(job,button.dataset.file);
  }
  visible("download-stage",names.has("stage"));
  visible("retry-people",group.failed.length > 0 && job.available);
  $("retry-people").disabled = busy;
}

function saveFile(name) {
  if (canSave(job,name)) perform(() => download(job,name));
}

function render() {
  const home = screen === "opening", cutting = screen === "progress" && !waits();
  visible("opening",home);
  visible("range",screen === "range");
  visible("waiting",waits());
  visible("workspace",cutting || ["selection","recover","results"].includes(screen));
  for (const name of panels) visible(name,name === "progress" ? cutting : name === screen);
  $("app").classList.toggle("problem",screen === "recover");
  $("home").disabled = $("recent").disabled = busy;
  for (const id of ["pick","sample","fetchLink","link"]) $(id).disabled = busy;
  for (const button of $("jobs").querySelectorAll("button:not(.danger)")) button.disabled = busy;
  const people = groupOf(job)?.count;
  text("summary",screen === "range" ? "" : job?.frames ? span(job.frames/job.fps,job.frames) +
    (people ? " · " + t("peopleCount",{n:people}) : "") : demo() ? t("sampleTitle") : "");
  if (screen !== "selection") visible("target",false);
  visible("chosen",false);
  visible("right-tag",false);
  if (screen === "selection") showSelection();
  if (cutting) showProgress();
  if (waits()) showWaiting();
  else if (waiting.job) waiting.leave();
  if (screen === "recover") recovery();
  if (screen === "results") results();
  if (screen === "range") $("choose-people").disabled = busy;
  else picker.close();
  if (!home) {
    visible("frames",player.loaded && (["selection","recover"].includes(screen) ||
      (screen === "results" && $("keys").getAttribute("aria-pressed") === "true")));
    visible("left-tag",player.loaded);
    visible("buffer",!player.loaded && !errorKey && screen !== "recover");
  }
  if (home) showNote();
  showOpening();
  showCopy();
  deck();
  // What ended counts as seen once it was on the screen of a tab in front.
  if (job && ["results","recover"].includes(screen) && !document.hidden) follower.looked(job);
  showFollowed();
}

function choose(frame, point) {
  if (busy || screen !== "selection") return;
  const asked = question();
  if (asked) {                             // a click on the picture is already picking again
    const pin = frame === selection.frame ? nearest(selection.points,point,player.size()) : -1;
    pickAgain();
    if (asked.missing.includes(pin + 1)) return render();
  }
  if (excluding) {
    if (frame !== selection.frame) {
      player.seek(selection.frame);
      showError("sameFrame");
      return;
    }
    if (selection.exclude.length < 8) selection.exclude.push(point);
    excluding = false;
  } else {
    if (selection && frame !== selection.frame) {
      // All people are picked in one frame. One pick may move to another frame, as before.
      if (selection.points.length > 1) {
        player.seek(selection.frame);
        showError("peopleFrame");
        return;
      }
      selection = null;
    }
    const next = picks(selection?.points || [],point,
      {size:player.size(),people:found?.frame === frame ? found.people : []});
    if (next.change === "full") {
      showError("peopleMax");
      return;
    }
    if (next.change === "add" && found?.frame === frame) {
      const added = next.points.at(-1);
      if (found.people.some(person => person.point === added)) searched.add(added);
    }
    selection = next.points.length ? {frame, points:next.points, exclude:[]} : null;
  }
  showError(null);
  render();
}

function clearChoice(keepFound = false) {
  selection = null;
  excluding = false;
  if (!keepFound) found = null;
  player.pins(null);
}

// Backspace removes the most recent person, a keyboard path next to the chips.
player.dropped = () => {
  if (busy || screen !== "selection" || !selection) return;
  selection.points.pop();
  if (!selection.points.length) clearChoice(true);
  showError(null);
  render();
};

async function findPeople() {
  await perform(async () => {
    finding = true;
    render();
    try {
      const frame = player.frame;
      found = foundPeople(await json(jobPath(job,"find"),{frame}),frame);
    } catch (err) {
      throw Error(["busy","state","missing","backend_unavailable"].includes(err.message) ? err.message : "find");
    } finally {finding = false}
  });
}

// A reload keeps the open job (in the address), whether its part was chosen, and the language (in a cookie, because the
// port, and with it the page's own storage, changes at every start).
function remember() {
  history.replaceState({settled},"",job ? "#job=" + job.id : location.pathname);
}
const savedLanguage = () => document.cookie.match(/(?:^|; )vta-lang=([A-Za-z-]+)/)?.[1];

function clearJob() {
  generation++;
  clearTimeout(timer);
  player.reset();
  picker.forget();
  job = null;
  settled = false;
  remember();
  movies.clear();
  view = "";
  misses = 0;
  clearChoice();
  $("link").value = $("file").value = "";
  $("advanced").open = false;
  $("speed").value = "1";
  showError(null);
}

function home() {
  clearJob();
  screen = "opening";
  render();
  $("pick").focus();
  follower.find();
}

async function media(nextView, frame = 0) {
  const token = generation;
  const body = await movie(nextView);
  if (generation !== token) return;
  await player.load(body,job,["recover","selection"].includes(screen));
  if (generation !== token) return;
  view = nextView;
  player.seek(frame);
}

async function accept(data) {
  const before = place();
  // It ended in front of someone. That screen says so, and the results wait behind its button.
  const watched = waits() && active(job) && data.state === "done" && data.stage !== "preview" && data.views.includes("compare");
  if (data.state === "queued" && job?.state !== "queued") since = performance.now();
  job = data;
  if (job.picked) fingers = !!job.picked.fingers;
  screen = watched ? "progress" : screenFor(job,settled);
  remember();
  follower.see(job);
  if (screen === "range") picker.open(job,job.trial || job.range);
  if (screen === "selection" && job.available && status.gpu?.name && !mac()) await measure();
  if (screen === "results") visible("frames",false);
  if (waits() && player.loaded) {            // its video is shown by the waiting screen
    player.reset();
    view = "";
  }
  render();
  if (watched) return onto("look");
  if (place() !== before) onto({range:"", waiting:"waiting-title"}[place()] ?? "headline");
  if (active(job) || screen === "range" || !job.frames) return;
  const requested = screen === "results" && job.views.includes("compare") ? "compare" : "clip";
  const frame = job.issue?.frame || 0;
  if (!player.loaded || view !== requested) {
    try {await media(requested,frame)}
    catch (err) {
      if (requested !== "compare") throw err;
      await media("clip",frame);
      showError("unverified");
    }
  } else player.seek(frame);
  if (screen === "selection") {
    showSelection();
    onto("target");
  }
}

// The keyboard goes along to the new screen, unless a window is open over it.
function onto(id) {
  if (document.querySelector("dialog[open]")) return;
  if (id) $(id).focus({preventScroll:true});
  else picker.focus();
}

// All user mutations run serially. Discard polls from a previous job or before cancellation.
function watch() {
  clearTimeout(timer);
  const token = generation;
  timer = setTimeout(async () => {
    try {
      const next = await json(jobPath(job));
      if (generation !== token || busy) return;
      misses = 0;
      if (errorKey === "pollError" || errorKey === "offline") showError(null);
      if (!active(next) || waits() !== converting(next)) return perform(() => accept(next));
      job = next;
      follower.see(job);
      render();
      watch();
    } catch (err) {
      if (generation !== token) return;
      if (err.message === "missing") return fail(err);
      // The job keeps running on the server. One failed read says nothing about it. Only an app that does not answer
      // the next one either is gone.
      misses++;
      if (err.message === "offline" && misses > 1) showError("offline");
      else if (misses >= 8) showError("pollError");
      watch();
    }
  },250);
}

// The job is not what this tab shows: another tab has changed it, or it ended just now. While it runs, the words
// say to wait. Otherwise waiting would not help, so it is opened again as it is now, like a recent job.
async function reopened(err) {
  if (err.message !== "state" || !job) return false;
  const next = await json(jobPath(job));
  if (active(next)) return false;
  clearJob();
  await accept(next);
  return true;
}

async function perform(action) {
  if (busy) return;
  const held = document.activeElement;
  busy = true;
  generation++;
  clearTimeout(timer);
  showError(null);
  render();
  try {await action()}
  catch (err) {
    if (!job && !demo()) screen = "opening";
    try {if (!await reopened(err)) fail(err)}
    catch (again) {fail(again)}
  } finally {
    busy = false;
    render();
    // A button loses the keyboard when it is disabled. In a window that is still open it gets it back.
    if (held?.closest("dialog[open]") && document.activeElement !== held) held.focus();
    if (active(job)) watch();
  }
}

// The words say how far the copy got only after a second, so a short copy does not flash.
function follow(controller) {
  const state = sending = {percent:0, shown:false, controller};
  setTimeout(() => {
    state.shown = true;
    if (sending === state) render();
  },1000);
  return {signal:controller.signal, progress(sent, total) {
    if (sending !== state) return;
    const percent = Math.floor(sent * 100 / total);
    if (sent >= total) sending = null;
    else if (percent === state.percent) return;
    else state.percent = percent;
    if (state.shown) render();
  }};
}

function showCopy() {
  const words = sending?.shown ? t("copying",{percent:sending.percent}) : "";
  const note = words || t("preparing");
  write("buffer-text",note);
  if (words) text("title",words);
  visible("cancel",!!words);
}

function start(input) {
  if (!input || screen !== "opening") return;
  const controller = new AbortController();
  perform(async () => {
    clearJob();
    screen = "progress";
    const options = input instanceof File ? follow(controller) : undefined;
    render();
    try {
      await accept(await createJob(input,options));
    } catch (err) {
      // The cancel button ends the copy. That is not a failure to report.
      if (!controller.signal.aborted) throw err;
      screen = "opening";
    } finally {sending = null}
  }).then(() => {if (controller.signal.aborted) $("pick").focus()});
}

async function send(name, payload = {}) {
  const next = await json(jobPath(job,name),payload);
  player.pause();
  if (name === "range" || payload.trial) {             // another clip
    clearChoice();
    movies.clear();
    player.reset();
    view = "";
  } else if (name !== "cancel") {                      // another result
    for (const old of ["compare","side"]) movies.delete(old);
    if (name === "render") player.reset();
  }
  await accept(next);
}

const action = (name, payload) => perform(() => send(name,payload));

// The numbers of the picks nobody is found at. It looks once, with the search behind "find people". A search that
// fails or takes long says nothing, and the conversion starts as it did before there was a question.
async function unfoundPicks() {
  const {frame, points} = selection;
  const clicked = points.map((point,i) => searched.has(point) ? null : i).filter(i => i !== null);
  if (!clicked.length) return [];
  let people = found?.frame === frame ? found.people : null;
  if (!people) {
    const search = json(jobPath(job,"find"),{frame, points:clicked.map(i => points[i])})   // there first, to be quick
      .then(data => foundPeople(data,frame).people).catch(() => null);
    people = await Promise.race([search,new Promise(done => setTimeout(done,FIND_WAIT,null))]);
  }
  return people ? unseen(clicked.map(i => points[i]),people).map(k => clicked[k] + 1) : [];
}

// Asked, not refused: the search can miss someone in an unusual pose.
function convert(trial) {
  return perform(async () => {
    checking = trial ? "trial" : "convert";
    render();
    let missing;
    try {missing = await unfoundPicks()} finally {checking = null}
    if (missing.length) asking = {key:askKey(), missing, trial};
    else await send("select",request(selection,trial,[],fingers));
  }).then(() => {if (question()) $("ask-again").focus()});
}

// The part of the video, once more. Who was picked stays until another part is cut.
function openRange(range, moved) {
  if (!job?.seconds || busy || active(job)) return;
  player.pause();
  showError(null);
  screen = "range";
  settled = false;
  remember();
  picker.open(job,range || job.trial || job.range,moved);
  render();
  picker.focus();
}

function shorten() {
  const range = shorterRange(job);
  openRange(range,range.start !== job.range.start ? "l" : "r");
}

// On to the people of the part that is cut out already, or of another one after it was cut.
async function pickPeople() {
  if (screen !== "range") return openPeople(true);
  if (job.frames && sameRange(job,picker.range,job.range)) return openPeople();
  settled = true;
  await perform(() => send("range",picker.range));
  if (screen === "range") settled = false;             // refused: the words above say why
}

async function openPeople(fresh = false) {
  if (!canEdit() || busy) return;
  await perform(async () => {
    screen = "selection";
    settled = true;
    remember();
    // A conversion of several people restores its pins, so one can change who is picked.
    const group = groupOf(job);
    if (fresh || !selection) clearChoice();
    if (!selection && group?.points?.length > 1) {
      selection = {frame:Number.isInteger(group.frame) ? group.frame : 0,points:group.points.map(p => [...p]),exclude:[]};
    }
    render();
    const at = selection ? selection.frame : job.issue?.frame || 0;
    const measured = job.available && status.gpu?.name && !mac() ? measure() : null;
    if (!player.loaded || view !== "clip") await media("clip",at);
    else player.seek(at);
    await measured;
  });
  onto("target");
}

async function recheck() {
  await perform(async () => {
    const next = await json(jobPath(job));
    if (active(next) || (screen === "recover" && screenFor(next) !== screen)) return accept(next);
    job = next;
  });
  if (screen === "selection") (short() ? $("space-check") : $("target")).focus();
  else if (screen === "recover") (short() ? $("recheck") : $("resume")).focus();
}

function openJob(id) {
  for (const dialog of document.querySelectorAll("dialog[open]")) dialog.close();
  // It ended on this screen. Its video may still be in the making, and the server does not make it twice at a time.
  if (waits() && job.id === id && job.state === "done") return perform(() => accept(job));
  return perform(async () => {
    const next = await json(jobPath({id})).catch(err => {
      if (err.message === "missing") follower.gone(id);        // another tab has deleted it
      throw err;
    });
    clearJob();
    await accept(next);
  });
}

function jobRow(item) {
  const row = document.createElement("div");
  row.className = "row";
  const open = document.createElement("button");
  const words = document.createElement("span"), name = document.createElement("b"), about = document.createElement("small");
  const when = new Date(item.created * 1000).toLocaleString($("lang").value,{dateStyle:"short",timeStyle:"short"});
  const state = item.percent !== null ? t("converting",{n:item.percent}) : item.took !== null ? t("took",{t:lasting(t,item.took)}) :
    t(active(item) ? "processing" : ({needs_user:"person",done:"done",failed:"failedTitle"})[item.state] || "stopped");
  name.textContent = item.name || t("unnamed");
  about.textContent = [t("secondsOnly",{s:decimal(Math.round((item.range.end - item.range.start) * 100) / 100)}),
    ...(item.people > 1 ? [t("peopleCount",{n:item.people})] : []),state,when].join(" · ");
  words.append(name,about);
  open.append(words);
  if (item.thumb) {
    const picture = new Image();
    picture.loading = "lazy";
    picture.alt = "";                        // the words beside it name the job
    picture.src = jobPath(item,"files/thumb");
    picture.onerror = () => picture.remove();
    open.prepend(picture);
  }
  open.disabled = busy;
  open.onclick = () => openJob(item.id);
  const remove = document.createElement("button");
  remove.className = "small danger";
  remove.disabled = active(item);
  remove.textContent = t("remove");
  remove.onclick = () => {
    pendingDelete = item.id;
    text("delete-error","");
    $("deletion").showModal();
  };
  row.append(open,remove);
  return row;
}

async function historyList() {
  text("jobs",t("loading"));
  if (!$("history").open) $("history").showModal();
  try {
    const recent = (await json(jobs)).jobs;
    $("jobs").replaceChildren(...recent.map(jobRow));
    if (!recent.length) text("jobs",t("empty"));
    follower.list(recent);
  } catch {text("jobs",t("listError"))}
}

function bind() {
  $("file").onchange = () => start($("file").files[0]);
  $("pick").onclick = () => $("file").click();
  $("cancel").onclick = () => sending?.controller.abort();
  $("url-form").onsubmit = e => {e.preventDefault(); start($("link").value.trim())};
  $("link").oninput = showNote;
  // A file or link let go anywhere would make the browser open it in place of this screen, so the
  // window takes them all: the first screen starts with a file and the other screens leave it alone.
  // Text dragged into a field keeps its normal behaviour.
  const opens = e => {
    const types = e.dataTransfer?.types || [];
    return types.includes("Files") || (types.includes("text/uri-list") && !e.target.closest?.("input"));
  };
  const takes = () => screen === "opening" && !busy && !document.querySelector("dialog[open]");
  const bring = files => files.length === 1 ? start(files[0]) : showError("oneFile");
  const over = yes => $("drop").classList.toggle("over",yes);
  window.ondragover = e => {
    if (!opens(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = takes() ? "copy" : "none";
    over(takes() && e.dataTransfer.types.includes("Files"));
  };
  window.ondragleave = e => {if (!e.relatedTarget) over(false)};          // out of the window
  window.ondrop = e => {
    over(false);
    if (!opens(e)) return;
    e.preventDefault();
    if (takes()) bring(e.dataTransfer.files);
  };
  // A file copied elsewhere comes with Ctrl+V, or ⌘V. Words pasted into a field are left to the field.
  document.onpaste = e => {                 // a window has no onpaste in Chrome
    const {files, types} = e.clipboardData;
    if (!files.length || !takes() || (types.includes("text/plain") && e.target.closest?.("input"))) return;
    e.preventDefault();
    bring(files);
  };
  $("sample").onclick = () => perform(async () => {
    const video = await example();
    clearJob();
    await player.load(video,{fps:60000 / 1001, frames:300},false,true);           // docs/media/tricking.mp4
    screen = "results";
    render();
    $("headline").focus();
    if (!matchMedia("(prefers-reduced-motion:reduce)").matches) await player.toggle();
  });
  $("lang").onchange = () => {
    document.cookie = "vta-lang=" + $("lang").value + ";path=/;max-age=31536000;SameSite=Strict";
    language();
  };
  $("new").onclick = $("home").onclick = home;
  $("recent").onclick = historyList;
  $("system").onclick = $("not-ready").onclick = () => $("diagnostics").showModal();
  $("remove").onclick = async () => {
    const id = pendingDelete;
    $("remove").disabled = true;
    try {
      await json(jobPath({id},"delete"),{confirm:true});
      follower.gone(id);
      if (job?.id === id) home();
      $("deletion").close();
      await historyList();
    } catch {text("delete-error",t("deleteError"))}
    finally {$("remove").disabled = false}
  };

  $("measure").onclick = $("remeasure").onclick = measure;
  $("space-check").onclick = $("recheck").onclick = recheck;
  $("trial").onclick = () => convert(true);
  $("ask-again").onclick = () => {pickAgain(); render(); $("target").focus()};
  $("ask-anyway").onclick = () => {
    const asked = question();
    if (!asked) return;
    asking = null;
    action("select",request(selection,asked.trial,asked.missing,fingers));
  };
  $("fingers-row").onchange = () => {fingers = $("fingers").checked; render()};
  $("find").onclick = findPeople;
  $("hide-boxes").onclick = () => {found = null; render(); $("target").focus()};
  $("undo").onclick = () => {clearChoice(true); render(); $("target").focus()};
  $("exclude").onclick = () => {
    excluding = !excluding;
    player.seek(selection.frame);
    render();
    $("target").focus();
  };
  $("convert").onclick = () => convert(false);
  $("stop").onclick = $("stop-cutting").onclick = () => action("cancel");
  $("look").onclick = () => perform(() => accept(job));
  $("bell").onclick = () => follower.ask().then(render);
  $("running").onclick = () => openJob($("running").dataset.id);
  $("resume").onclick = () => action("resume");
  $("log").onclick = () => perform(() => download(job,"log"));
  $("retry-people").onclick = () => action("retry");
  $("download-all").onclick = $("download-stage").onclick = e => saveFile(e.currentTarget.dataset.file);
  $("render").onclick = () => action("render");
  $("reselect").onclick = () => openPeople(true);
  $("shorten").onclick = shorten;
  $("range-step").onclick = () => screen === "range" ? picker.focus() : openRange();
  $("change-range").onclick = () => openRange();
  $("choose-people").onclick = pickPeople;
  $("person-step").onclick = () => screen === "selection" ? $("target").focus() : pickPeople();
  $("convert-step").onclick = () => $(question() ? "ask-again" : "convert").focus();
  $("result-step").onclick = () => {
    if (screen === "results") $("sync").focus();
    else perform(() => accept(job));
  };
  $("warning").onclick = () => player.seek(job.issue.frame);
  $("keys").onclick = () => {
    const show = $("frames").hidden;
    visible("frames",show);
    pressed("keys",show);
    if (show) $("frames").querySelector("[aria-current]")?.focus();
  };
  $("side").onclick = () => perform(async () => {
    player.pause();
    await media(view === "side" ? "compare" : "side",player.frame);
  });
  for (const name of [...keys,"face"]) {
    $(name).onclick = () => {
      if (!canSave(job,name)) return;
      perform(() => download(job,name));
    };
  }
}

async function main() {
  const read = async code => [code,await json("/locales/"+code+".json")];
  copy = Object.fromEntries((await Promise.allSettled(modes.map(read)))
    .filter(item => item.status === "fulfilled").map(item => item.value));
  const available = modes.filter(code => copy[code]);
  const fallback = copy.en || copy.ko || copy[available[0]];
  diagnostics = await json("/copy.json");
  status = {};
  for (const code of available) $("lang").add(new Option(copy[code].languageName,code));
  const browser = savedLanguage() || preferred(navigator.languages);
  $("lang").value = copy[browser] ? browser : available.find(code => copy[code] === fallback);
  bind();
  language();
  const told = json("/status.json").then(data => {status = data; diagnosticPanel()}).catch(() => showError("statusError"));
  const looked = follower.start();
  // Both answers change what stands on the first screen, so it waits for them, but not for long.
  await Promise.race([Promise.all([told,looked]),new Promise(done => setTimeout(done,500))]);
  visible("app",true);
  document.addEventListener("visibilitychange",() => {
    if (document.hidden) return showOpening();
    render();
    if (screen === "opening") follower.find();
  });
  await told;
  const id = location.hash.match(/^#job=([0-9a-f]{32})$/)?.[1];
  settled = !!id && history.state?.settled === true;
  if (id) await perform(async () => {
    try {await accept(await json(jobPath({id})))}
    catch (err) {remember(); throw err}       // deleted since: drop it from the address
  });
  else if (history.state === null) {          // a tab opened anew goes to the conversion that runs. A reload stays
    await looked;
    if (follower.job && screen === "opening" && !busy) await openJob(follower.job.id);
  }
}
main().catch(() => {
  const locale = copy?.[preferred(navigator.languages)] || copy?.en || copy?.ko;
  visible("app",true);
  visible("opening",false);
  visible("deck",false);
  text("error",locale?.statusError || "video-to-animation");
  visible("error",true);
});
