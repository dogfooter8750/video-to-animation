// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
import {active, awaitingFirstFrame, canSave, downloadName, foundPeople, groupNeed, groupOf, groupPhases, groupShort, groupStep, maxPeople,
  modes, nearest, palette, personFiles, personWarnings, phases, picks, preferred, rangeInfo, request, screenFor,
  shorterRange, unseen} from "./stage.mjs";
import {createJob, download, jobs, jobPath, json, proxy} from "./intake.js";
import {Player} from "./player.js";
import {studio} from "./sample.js";

const $ = id => document.getElementById(id);
const text = (id, value) => { $(id).textContent = value };
const visible = (id, show) => { $(id).hidden = !show };
const pressed = (id, value) => $(id).setAttribute("aria-pressed",String(value));
const keys = ["motion","inplace","contacts"];
const panels = ["selection","progress","recover","results"];
let copy, diagnostics, status, job, selection, pendingDelete, timer, found, tableKey, alerted = "";
let screen = "opening", view = "", excluding = false, busy = false, generation = 0, errorKey, misses = 0, finding = false;
let showing = false, noClip = false;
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
const activeRange = () => rangeInfo(job,$("from").value,$("to").value);
const changing = () => screen === "selection" && activeRange().changed;
const demo = () => screen === "results" && !job;
// The server measures the space for the prepared clip on every job read.
const short = () => !!job?.space && job.frames > job.space.max_frames;
const player = new Player(t, choose, fail);

function fail(err) {
  showError(({range:"shorter",expired:"again",disk:"space",too_large:"limits",duration:"limits",
    tools:"tools",url:"direct",address:"direct",playlist:"direct",timeout:"again",network:"direct",
    rate:"rate",busy:"busy",state:"busy",preview:"previewError",unverified:"unverified",missing:"missing",connect:"connect",
    backend_unavailable:"unavailable",fullscreen:"fullError",rights:"rightsHelp",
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
  const items = [g.name, g.driver, g.vram && t("memory",{free:g.free,total:g.vram}),
    s.ram && t("ram",{value:s.ram}), s.required_gib && t("disk",{free:s.work_gib,required:s.required_gib})];
  text("hardware",items.filter(Boolean).join(" · "));
  visible("not-ready",s.available === false);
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
  document.title = t("brand");
  visible("brand-en",t("brand") !== $("brand-en").textContent);
  document.querySelectorAll("[data-t]").forEach(el => {el.textContent = t(el.dataset.t)});
  document.querySelectorAll("[data-label]").forEach(el => el.setAttribute("aria-label",t(el.dataset.label)));
  $("link").placeholder = t("paste");
  diagnosticPanel();
  showError(errorKey);
  player.labels();
  render();
}

function title(name, hint, values) {
  text("title",t(name,values));
  text("hint",t(hint,values));
}

function deck() {
  const step = screen === "opening" ? 0 :
    screen === "selection" ? (selection && !changing() ? 2 : 1) :
    screen === "progress" ? (job?.stage === "prepare" || !job ? 1 : 3) :
    screen === "results" ? 4 : job?.frames ? 2 : 1;
  [...$("deck").children].forEach((button,i) => {
    button.classList.toggle("past", i < step);
    button.querySelector("b").textContent = i < step ? "✓" : "0" + (i+1);
    if (i === step) button.setAttribute("aria-current","step");
    else button.removeAttribute("aria-current");
    const usable = [true,screen === "selection" || canEdit(),canEdit() && player.loaded && !changing(),
      screen === "selection" && !$("convert").disabled,job?.state === "done" || demo()];
    button.disabled = busy || !usable[i];
  });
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

function showScenes(info) {
  const ranges = job.scenes || [];
  visible("scene-row",ranges.length > 0 || !!job.trial);
  const options = [new Option(t("manual"),"")];
  ranges.forEach(({start,end},i) => options.push(new Option(
    t("scene",{n:i+1,start:decimal(start),end:decimal(end)}),String(i))));
  if (job.trial) options.push(new Option(t("fullRange"),"full"));
  const which = ranges.findIndex(r => r.start === info.start && r.end === info.end);
  $("scenes").replaceChildren(...options);
  $("scenes").value = which < 0 ? "" : String(which);
  $("scenes").disabled = busy;
}

function showSelection() {
  const info = activeRange();
  showScenes(info);
  const edited = info.changed || !info.valid;
  const selectable = player.loaded && !edited;
  title("rangeTitle", edited ? "applyHint" : excluding ? "excludeHint" : "rangeHelp");
  text("count", info.valid ? span(info.length,info.frames) : t("shorter"));
  text("bounds",t("bounds",{total:decimal(job.seconds),fps:decimal(Math.min(60,job.source_fps))}));
  visible("cut",edited);
  $("cut").disabled = busy || !info.valid;
  $("from").disabled = $("to").disabled = busy;
  visible("target",selectable);
  const picked = !edited && selection;
  const count = picked ? selection.points.length : 0;
  text("picked",!picked ? "" : count > 1 ? t("pickedPeople",{n:selection.frame+1,count,max:maxPeople}) :
    t("picked",{n:selection.frame+1,count:selection.exclude.length}));
  text("left-tag",count > 1 ? t("peopleSet",{count}) : t(picked ? "personSet" : "original"));
  visible("undo",!!picked);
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
  showPeople(!!picked,selectable);
  visible("memory-row",job.available);
  const low = status.checks?.free_vram === false || status.checks?.vram === false;
  $("risk").classList.toggle("warn",low);
  const gpu = status.gpu || {};
  text("risk",Number.isFinite(gpu.free) ? t(low ? "risk" : "memory",{free:gpu.free,total:gpu.vram}) : "");
  // The test converts two seconds, so it can fit when the whole range does not.
  $("trial").disabled = !ready || Math.round(2 * job.fps) > job.space?.max_frames;
  visible("trial",info.length > 2 && count < 2);
  visible("unavailable",!job.available);
  player.pins(picked || null);
  player.boxes(selectable ? found : null,picked || null);
  const asked = asking = question();      // any change of the pick or the range answers it
  visible("ask",!!asked);
  visible("pick-row",!asked);
  if (asked) {
    visible("trial",false);
    text("ask-text",selection.points.length > 1 ? t("askNobodyPeople",{list:listed(asked.missing)}) : t("askNobody"));
  }
  if (checking === "convert") text("convert",t("finding"));
  text("trial",t(checking === "trial" ? "finding" : "trial"));
}

const askKey = () => JSON.stringify([selection?.frame, selection?.points, selection?.exclude]);
const question = () => asking && screen === "selection" && !changing() && asking.key === askKey() ? asking : null;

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

function groupHeadline(group) {
  const values = {count:group.count, current:group.current || 1};
  return t(["groupFinding","groupProgress","groupStaging","groupExporting"][Math.min(groupStep(group),3)],values);
}

function failReason(person) {
  if (person.error === "nobody") return t("personNobody");      // no frame number: there was no one to lose
  const key = ({lost:"personLost",occluded:"personOccluded",cut:"personCut",memory:"memoryError",
    disk:"space"})[person.error] || "personProcessing";
  const frame = Number.isInteger(person.frame) ? t("personFrame",{n:person.frame + 1}) : "";
  return t(key) + frame;
}

// One row per person: waiting, running with its own meter, done, or failed with the reason.
function showPeopleRows(list, group, failedOnly = false) {
  const rows = group.people.filter(person => !failedOnly || person.state === "failed").map(person => {
    const row = document.createElement("li");
    const label = document.createElement("b");
    const mark = document.createElement("span");
    const note = document.createElement("span");
    const dot = document.createElement("s");
    row.className = "person " + person.state;
    row.style.setProperty("--c",palette[(person.n - 1) % palette.length]);
    label.textContent = String(person.n);
    note.className = "note";
    row.append(dot,label,mark,note);
    if (person.state === "running") {
      mark.textContent = "◉";
      const phase = job?.phase || "track";
      note.textContent = t("personRun",{n:person.n,phase:phaseName(phase)});
      const meter = document.createElement("progress");
      meter.setAttribute("aria-label",note.textContent);
      if (job?.total) {
        meter.max = job.total;
        meter.value = job.done;
        if (!awaitingFirstFrame(job)) note.textContent += " · " + t("amount",{done:job.done,total:job.total});
      }
      row.append(meter);
    } else if (person.state === "done") {
      mark.textContent = "✓";
      note.textContent = t("personDone");
    } else if (person.state === "failed") {
      mark.textContent = "!";
      note.textContent = t("personFailed",{reason:failReason(person)});
    } else {
      mark.textContent = "○";
      note.textContent = t("personWait");
    }
    return row;
  });
  list.replaceChildren(...rows);
  list.hidden = !rows.length;
}

function showProgress() {
  const phase = job?.phase || job?.stage || "prepare";
  const stopping = job?.state === "canceling";
  const queued = job?.state === "queued";
  const group = groupOf(job);
  const steady = group && !stopping && !queued && phase !== "prepare";
  if (steady) {
    text("title",groupHeadline(group));
    text("hint",t("progressHelp"));
  } else title(stopping ? "stopping" : queued ? "queued" : phase === "prepare" ? "preparing" : "progressTitle",
               job ? "progressHelp" : "intakeHint");
  const label = phaseKeys[phase] || phase;
  const running = group?.people.find(person => person.state === "running");
  const name = group && running && !["people","stage","export"].includes(phase) ?
    t("personRun",{n:running.n,phase:phaseName(phase)}) : group ? phaseName(phase) : t(label);
  text("left-tag",name);
  text("phase",name);
  showPeopleRows($("people-list"),group || {people:[]});
  const failed = group ? group.people.filter(person => person.state === "failed") : [];
  visible("people-alert",failed.length > 0);
  // An alert region is rebuilt only when its words change, so it is announced once per failure.
  const lines = failed.map(person => t("personFailAlert",{n:person.n,reason:failReason(person)}));
  if (failed.length) lines.push(t("personFailKeep"));
  if (lines.join("\n") !== alerted) {
    alerted = lines.join("\n");
    $("people-alert").replaceChildren(...lines.map(line => {
      const row = document.createElement("div");
      row.textContent = line;
      return row;
    }));
  }
  const sample = job?.memory;
  visible("usage",!!sample && (sample.stage === "body" ? phase === "convert" : phase === "track"));
  if (sample) text("usage",Number.isFinite(sample.free) ?
    t("stageMemory",{phase:t(sample.stage === "body" ? "pose" : "track"),free:sample.free}) : t("measureError"));
  visible("slow",!!job?.slow);
  text("amount",awaitingFirstFrame(job) ? t("loadingModel") :
    job?.total ? t("amount",{done:job.done,total:job.total}) : "");
  if (job?.total) {
    $("meter").max = job.total;
    $("meter").value = job.done;
  } else $("meter").removeAttribute("value");
  $("meter").setAttribute("aria-label", group ? phaseName(phase) : t(label));
  visible("stop",!!job);
  visible("stop-info",!!job);
  $("stop").disabled = busy || stopping;
  const names = group ? groupPhases : phases;
  const current = group ? groupStep(group) : phases.indexOf(phase);
  $("phases").replaceChildren(...names.map((name,i) => {
    const el = document.createElement("li");
    el.textContent = group ? t("groupStep_" + name) : t(name === "convert" ? "pose" : name);
    if (i === current) el.setAttribute("aria-current","step");
    else if (i < current) el.className = "past";
    return el;
  }));
}

function recovery() {
  const interrupted = ["canceled","interrupted"].includes(job.state);
  const reason = job.issue?.kind;
  const nobody = (reason || job.error) === "nobody";          // several people who all fail carry only the error
  title(interrupted ? "stopped" : nobody ? "nobodyTitle" : reason ? "lostTitle" : "failedTitle",
        interrupted ? "stopInfo" : nobody ? "nobody" : reason || ({disk:"space",tools:"tools",unverified:"unverified",
          backend_unavailable:"unavailable",memory:"memoryError",damaged:"damaged",
          busy:"busy"})[job.error] || "retryHint");
  text("left-tag",reason ? issueText(job.issue) : t("original"));
  visible("issue",!!reason && !nobody);                       // cutting a frame out would not help here
  if (reason) text("issue",issueText(job.issue)+" · "+t("issueHelp"));
  const group = groupOf(job);
  showPeopleRows($("people-fail"),group || {people:[]},true);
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
  $("review-list").replaceChildren(...rows.map(({kind,start,end,person}) => {
    const button = document.createElement("button");
    button.className = "small";
    const named = Number.isInteger(person) && crowdKinds.has(kind);
    const key = "review_" + (named || !crowdKinds.has(kind) ? kind : "tracking");
    button.textContent = (named ? t("personTag",{n:person}) + " · " : "") +
      t("reviewSpan",{start:start+1,end:end+1}) + " · " + t(Object.hasOwn(ui,key) ? key : "review_pose");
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
  player.single = !compare;
  player.labels();
  const sticks = compare && job?.preview === "sticks";
  const group = groupOf(job);
  const made = group ? group.people.filter(person => person.state === "done").length : 0;
  if (group && !side && compare) {
    title(group.failed.length ? "groupPartial" : "groupDone", group.failed.length ? "groupPartialHelp" : "groupResultHelp",
          {count:group.count, done:made, failed:group.failed.length});
  } else title("resultTitle", sample ? "sampleHelp" : side ? "sideHelp" : sticks ? "sticksTitle" : compare ? "resultHelp" : "noCompare");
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
  visible("keys",!sample);
  pressed("keys",!$("frames").hidden);
  visible("warning",!sample);
  $("warning").disabled = !job?.issue;
  text("warning",job?.issue ? issueText(job.issue)+" · "+t(job.issue.kind) : t("warn"));
  visible("rights",!sample);
  visible("downloads",!sample && !group);
  visible("group-table",!sample && !!group);
  visible("group-downloads",!sample && !!group);
  visible("save-help",!sample);
  visible("mannequin",sample);
  if (sample) return;
  $("kind").disabled = busy;
  $("confirmed").disabled = busy || !$("kind").value;
  const everything = group ? job.files.some(name => /^p\d+-/.test(name)) && job.files.includes("all") :
    keys.every(k => canSave(job,k));
  text("save-help", !job.confirmed ? t("rightsHelp") : everything ? t("ready") : t("unverified"));
  for (const name of keys) $(name).disabled = busy || !canSave(job,name);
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
      if (person.state === "done") {
        const saves = document.createElement("div");
        saves.className = "saves";
        for (const [name,label] of [["motion","motion"],["inplace","inplace"],["contacts","contactsShort"]]) {
          const button = document.createElement("button");
          button.className = name === "contacts" ? "small ghost" : "small";
          button.dataset.file = `p${person.n}-${name}`;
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
  const home = screen === "opening";
  visible("opening",home);
  visible("workspace",!home);
  for (const name of panels) visible(name,name === screen);
  $("app").classList.toggle("problem",screen === "recover");
  $("home").disabled = $("recent").disabled = busy;
  for (const id of ["pick","sample","fetchLink","link"]) $(id).disabled = busy;
  for (const button of $("jobs").querySelectorAll("button:not(.danger)")) button.disabled = busy;
  text("summary",job?.frames ? span(job.frames/job.fps,job.frames) : demo() ? t("sampleTitle") : "");
  if (screen !== "selection") visible("target",false);
  visible("right-tag",false);
  if (screen === "selection") showSelection();
  if (screen === "progress") showProgress();
  if (screen === "recover") recovery();
  if (screen === "results") results();
  if (!home) {
    visible("frames",player.loaded && (["selection","recover"].includes(screen) ||
      (screen === "results" && $("keys").getAttribute("aria-pressed") === "true")));
    visible("left-tag",player.loaded);
    visible("buffer",!player.loaded && !errorKey && screen !== "recover" && !(noClip && screen === "progress"));
  }
  showCopy();
  deck();
}

function choose(frame, point) {
  if (busy || screen !== "selection" || changing()) return;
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
  if (busy || screen !== "selection" || changing() || !selection) return;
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

// A reload keeps the open job (in the address) and the chosen language (in a cookie, because the
// port, and with it the page's own storage, changes at every start).
function remember() {
  history.replaceState(null,"",job ? "#job=" + job.id : location.pathname);
}
const savedLanguage = () => document.cookie.match(/(?:^|; )vta-lang=([A-Za-z-]+)/)?.[1];

function clearJob() {
  generation++;
  clearTimeout(timer);
  player.reset();
  job = null;
  remember();
  view = "";
  misses = 0;
  noClip = false;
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
}

async function media(nextView, frame = 0) {
  const token = generation;
  const body = await proxy(job,nextView);
  if (generation !== token) return;
  await player.load(body,job,["recover","selection"].includes(screen));
  if (generation !== token) return;
  view = nextView;
  player.seek(frame);
}

function rangeValues() {
  $("from").value = job.range.start;
  $("to").value = job.range.end;
  $("from").max = $("to").max = job.seconds;
}

// A running job can already have its clip: one opened again, or a trial whose clip was just cut.
// If it cannot be shown, the conversion goes on without a preview.
async function showRunning() {
  if (showing || noClip || !active(job) || !job.frames || player.loaded) return;
  showing = true;
  try {await media("clip",job.issue?.frame || 0)}
  catch {noClip = true}
  finally {showing = false; render()}
}

async function accept(data) {
  const before = screen;
  job = data;
  remember();
  screen = screenFor(job);
  if (screen === "selection") {
    rangeValues();
    if (job.available && status.gpu?.name) await measure();
  }
  if (screen === "results") {
    $("kind").value = job.kind || "";
    $("confirmed").checked = job.confirmed;
    visible("frames",false);
  }
  render();
  if (screen !== before) $("headline").focus({preventScroll:true});
  if (active(job)) {
    showRunning();      // not awaited, so that the stop button does not wait for the clip
    return;
  }
  if (job.frames) {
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
      if (!$("history").open && !$("diagnostics").open) $("target").focus();
    }
  }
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
      if (!active(next)) return perform(() => accept(next));
      job = next;
      render();
      showRunning();
      watch();
    } catch (err) {
      if (generation !== token) return;
      if (err.message === "missing") return fail(err);
      // The job keeps running on the server. One failed read says nothing about it, unless the app is gone.
      if (err.message === "offline") showError("offline");
      else if (++misses >= 8) showError("pollError");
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
  // The note is announced by screen readers, so it is only written when it changes.
  if ($("buffer-text").textContent !== note) text("buffer-text",note);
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
  if (name === "range" || name === "render" || payload.trial) {
    if (name === "range" || payload.trial) clearChoice();
    player.reset();
    view = "";
    noClip = false;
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
    else await send("select",request(selection,trial));
  }).then(() => {if (question()) $("ask-again").focus()});
}

async function edit(shorten = false) {
  if (!job || busy || active(job)) return;
  await perform(async () => {
    screen = "selection";
    rangeValues();
    clearChoice();
    // A conversion of several people restores its pins, so one can change who is picked.
    const group = groupOf(job);
    if (group?.points?.length > 1 && !shorten) {
      selection = {frame:Number.isInteger(group.frame) ? group.frame : 0,points:group.points.map(p => [...p]),exclude:[]};
    }
    if (shorten) {
      const {start,end} = shorterRange(job);
      $("from").value = start;
      $("to").value = end;
    }
    const at = selection ? selection.frame : job.issue?.frame || 0;
    if (job.frames && (!player.loaded || view !== "clip")) await media("clip",at);
    else player.seek(at);
  });
  if (shorten || !job.frames) $(Number($("from").value) !== job.range.start ? "from" : "to").focus();
  else $("target").focus();
}

async function recheck() {
  await perform(async () => {
    const next = await json(jobPath(job));
    if (screenFor(next) !== screen) return accept(next);
    job = next;
  });
  if (screen === "selection") (short() ? $("space-check") : $("target")).focus();
  else if (screen === "recover") (short() ? $("recheck") : $("resume")).focus();
}

async function rights() {
  await perform(async () => {
    const kind = $("kind").value;
    const confirmed = !!kind && $("confirmed").checked;
    try {
      if (kind || job.confirmed) job = await json(jobPath(job,"rights"),{kind:kind || job.kind,confirmed});
      $("confirmed").checked = job.confirmed;
    } catch (err) {
      job.confirmed = false;
      $("confirmed").checked = false;
      throw err;
    }
  });
}

function jobRow(item) {
  const row = document.createElement("div");
  row.className = "row";
  const open = document.createElement("button");
  const date = new Date(item.created * 1000);
  const when = date.toLocaleString($("lang").value,{dateStyle:"short",timeStyle:"medium"});
  const state = active(item) ? "processing" :
    ({needs_user:"person",done:"done",failed:"failedTitle"})[item.state] || "stopped";
  open.textContent = t("job",{when,start:decimal(item.range.start),end:decimal(item.range.end),state:t(state)});
  if (item.thumb) {
    const picture = new Image();
    picture.loading = "lazy";
    picture.alt = "";                        // the words beside it name the job
    picture.src = jobPath(item,"files/thumb");
    picture.onerror = () => picture.remove();
    open.prepend(picture);
  }
  open.disabled = busy;
  open.onclick = () => {
    $("history").close();
    perform(async () => {
      const next = await json(jobPath(item));
      clearJob();
      await accept(next);
    });
  };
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
    const recent = await json(jobs);
    $("jobs").replaceChildren(...recent.jobs.map(jobRow));
    if (!recent.jobs.length) text("jobs",t("empty"));
  } catch {text("jobs",t("listError"))}
}

function bind() {
  $("file").onchange = () => start($("file").files[0]);
  $("pick").onclick = () => $("file").click();
  $("cancel").onclick = () => sending?.controller.abort();
  $("url-form").onsubmit = e => {e.preventDefault(); start($("link").value.trim())};
  const drop = $("drop");
  drop.ondragover = () => drop.classList.add("over");
  drop.ondragleave = () => drop.classList.remove("over");
  // A file or link let go anywhere would make the browser open it in place of this screen, so the
  // window takes them all: the first screen starts with a file and the other screens leave it alone.
  // Text dragged into a field keeps its normal behaviour.
  const opens = e => {
    const types = e.dataTransfer?.types || [];
    return types.includes("Files") || (types.includes("text/uri-list") && !e.target.closest?.("input"));
  };
  const takes = () => screen === "opening" && !busy && !document.querySelector("dialog[open]");
  window.ondragover = e => {
    if (!opens(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = takes() ? "copy" : "none";
  };
  window.ondrop = e => {
    drop.classList.remove("over");
    if (!opens(e)) return;
    e.preventDefault();
    if (!takes()) return;
    if (e.dataTransfer.files.length === 1) start(e.dataTransfer.files[0]);
    else showError("oneFile");
  };
  $("sample").onclick = () => perform(async () => {
    clearJob();
    screen = "results";
    await player.load(null,null);
    render();
    $("headline").focus();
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
      if (job?.id === id) home();
      $("deletion").close();
      await historyList();
    } catch {text("delete-error",t("deleteError"))}
    finally {$("remove").disabled = false}
  };

  $("from").oninput = $("to").oninput = () => {
    showError(null);
    excluding = false;
    render();
  };
  $("measure").onclick = $("remeasure").onclick = measure;
  $("space-check").onclick = $("recheck").onclick = recheck;
  $("trial").onclick = () => convert(true);
  $("ask-again").onclick = () => {pickAgain(); render(); $("target").focus()};
  $("ask-anyway").onclick = () => {
    const asked = question();
    if (!asked) return;
    asking = null;
    action("select",request(selection,asked.trial,asked.missing));
  };
  $("find").onclick = findPeople;
  $("hide-boxes").onclick = () => {found = null; render(); $("target").focus()};
  $("scenes").onchange = () => {
    const index = $("scenes").value;
    if (index === "") return $("from").focus();
    action("range",index === "full" ? job.trial : job.scenes[Number(index)]);
  };
  $("cut").onclick = () => {
    const {start,end,valid} = activeRange();
    if (valid) action("range",{start,end});
  };
  $("undo").onclick = () => {clearChoice(true); render(); $("target").focus()};
  $("exclude").onclick = () => {
    excluding = !excluding;
    player.seek(selection.frame);
    render();
    $("target").focus();
  };
  $("convert").onclick = () => convert(false);
  $("stop").onclick = () => action("cancel");
  $("resume").onclick = () => action("resume");
  $("log").onclick = () => perform(() => download(job,"log"));
  $("retry-people").onclick = () => action("retry");
  $("download-all").onclick = $("download-stage").onclick = e => saveFile(e.currentTarget.dataset.file);
  $("render").onclick = () => action("render");
  $("reselect").onclick = () => edit();
  $("shorten").onclick = () => edit(true);
  $("range-step").onclick = async () => {
    if (screen !== "selection") await edit();
    $("from").focus();
  };
  $("person-step").onclick = () => screen === "selection" && !changing() ? $("target").focus() : edit();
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
  $("kind").onchange = () => {$("confirmed").checked = false; rights()};
  $("confirmed").onchange = rights;
  for (const name of keys) {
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
  studio();
  bind();
  language();
  visible("app",true);
  try {
    status = await json("/status.json");
    diagnosticPanel();
  } catch {showError("statusError")}
  const id = location.hash.match(/^#job=([0-9a-f]{32})$/)?.[1];
  if (id) await perform(async () => {
    try {await accept(await json(jobPath({id})))}
    catch (err) {remember(); throw err}       // deleted since: drop it from the address
  });
}
main().catch(() => {
  const locale = copy?.[preferred(navigator.languages)] || copy?.en || copy?.ko;
  visible("app",true);
  visible("opening",false);
  visible("deck",false);
  text("error",locale?.statusError || "video-to-animation");
  visible("error",true);
});
