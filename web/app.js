// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
import {active, canSave, modes, phases, preferred, rangeInfo, screenFor, shorterRange} from "./stage.mjs";
import {createJob, download, jobs, jobPath, json, proxy} from "./intake.js";
import {Player} from "./player.js";
import {studio} from "./sample.js";

const $ = id => document.getElementById(id);
const text = (id, value) => { $(id).textContent = value };
const visible = (id, show) => { $(id).hidden = !show };
const pressed = (id, value) => $(id).setAttribute("aria-pressed",String(value));
const keys = ["motion","inplace","contacts"];
const panels = ["selection","progress","recover","results"];
let copy, diagnostics, status, job, selection, pendingDelete, timer;
let screen = "opening", view = "", excluding = false, busy = false, generation = 0, errorKey, misses = 0;
let ui;
function t(key, values = {}) {
  const template = ui?.[key] ?? copy?.en?.[key] ?? copy?.ko?.[key];
  if (typeof template !== "string") throw Error("translation");
  return template.replace(/\{(\w+)\}/g, (_, name) => values[name]);
}
const decimal = value => Number(value.toFixed(3)).toLocaleString($("lang").value,{maximumFractionDigits:3});
const span = (seconds,frames) => t("selected",{seconds:decimal(seconds), frames});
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
    rate:"rate",busy:"busy",preview:"previewError",unverified:"unverified",missing:"missing",
    backend_unavailable:"unavailable",fullscreen:"fullError",rights:"rightsHelp",
    unavailable:"unverified",format:"format",video:"format",codec:"format",dimensions:"format"
  })[err.message] || "failed");
}
function showError(key) {
  errorKey = key;
  visible("error",!!key);
  text("error",key ? t(key) : "");
}

function spaceText() {
  const s = job.space;
  // The work folder is reported first. Otherwise the temporary folder is the short one.
  const temp = s.free >= s.need;
  const gib = (bytes, round) => decimal(round(bytes / 1024 ** 3 * 100) / 100);
  const values = {place:t(temp ? "tempFolder" : "workFolder"),
    need:gib(temp ? s.temp_need : s.need, Math.ceil), free:gib(temp ? s.temp_free : s.free, Math.floor)};
  return s.max_frames ? t("lowSpace",{...values, max:decimal(Math.floor(s.max_frames / job.fps * 100) / 100)}) :
    t("noSpace",values);
}

function diagnosticPanel() {
  const s = status;
  const g = s.gpu || {};
  const p = s.os === "windows" ? "powershell -NoProfile -ExecutionPolicy Bypass -File .\\run.ps1 " : "sh run.sh ";
  for (const name of ["models","doctor"]) text(name,p+name);
  const items = [g.name, g.driver, g.vram && t("memory",{free:g.free,total:g.vram}),
    s.ram && t("ram",{value:s.ram}), s.required_gib && t("disk",{free:s.work_gib,required:s.required_gib})];
  text("hardware",items.filter(Boolean).join(" · "));
  $("checks").replaceChildren();
  for (const [key,ok] of Object.entries(s.checks || {})) {
    if (!Object.hasOwn(ui.names,key)) continue;
    const row = document.createElement("div");
    const title = document.createElement("dt"), value = document.createElement("dd");
    title.textContent = ui.names[key];
    let help = ui.help[key];
    if (key === "models" && Object.values(s.models || {}).includes("damaged")) help = t("damaged");
    if (key === "access" && Object.hasOwn(ui.access,s.access)) help = ui.access[s.access];
    value.className = ok ? "ok" : "";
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
  document.querySelectorAll("[data-t]").forEach(el => {el.textContent = t(el.dataset.t)});
  document.querySelectorAll("[data-label]").forEach(el => el.setAttribute("aria-label",t(el.dataset.label)));
  $("link").placeholder = t("paste");
  diagnosticPanel();
  showError(errorKey);
  player.labels();
  render();
}

function title(name, hint) {
  text("title",t(name));
  text("hint",t(hint));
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
  text("picked",picked ? t("picked",{n:selection.frame+1,count:selection.exclude.length}) : "");
  text("left-tag",t(picked ? "personSet" : "original"));
  visible("undo",!!picked);
  pressed("exclude",excluding);
  $("exclude").disabled = busy || !picked || selection.exclude.length >= 8;
  visible("space-row",job.available && short());
  text("space",short() ? spaceText() : "");
  $("space-check").disabled = busy;
  const ready = !busy && picked && selectable && job.available;
  $("convert").disabled = !ready || short();
  visible("memory-row",job.available);
  const low = status.checks?.free_vram === false || status.checks?.vram === false;
  $("risk").classList.toggle("warn",low);
  const gpu = status.gpu || {};
  text("risk",Number.isFinite(gpu.free) ? t(low ? "risk" : "memory",{free:gpu.free,total:gpu.vram}) : "");
  // The test converts two seconds, so it can fit when the whole range does not.
  $("trial").disabled = !ready || Math.round(2 * job.fps) > job.space?.max_frames;
  visible("trial",info.length > 2);
  visible("unavailable",!job.available);
  player.pins(picked);
}

function showProgress() {
  const phase = job?.phase || job?.stage || "prepare";
  const stopping = job?.state === "canceling";
  const queued = job?.state === "queued";
  title(stopping ? "stopping" : queued ? "queued" : phase === "prepare" ? "preparing" : "progressTitle",
        job ? "progressHelp" : "intakeHint");
  const label = phase === "convert" ? "pose" : phase;
  text("left-tag",t(label));
  text("phase",t(label));
  const sample = job?.memory;
  visible("usage",!!sample && (sample.stage === "body" ? phase === "convert" : phase === "track"));
  if (sample) text("usage",Number.isFinite(sample.free) ?
    t("stageMemory",{phase:t(sample.stage === "body" ? "pose" : "track"),free:sample.free}) : t("measureError"));
  visible("slow",!!job?.slow);
  text("amount",job?.total ? t("amount",{done:job.done,total:job.total}) : "");
  if (job?.total) {
    $("meter").max = job.total;
    $("meter").value = job.done;
  } else $("meter").removeAttribute("value");
  $("meter").setAttribute("aria-label", t(label));
  visible("stop",!!job);
  visible("stop-info",!!job);
  $("stop").disabled = busy || stopping;
  const current = phases.indexOf(phase);
  $("phases").replaceChildren(...phases.map((name,i) => {
    const el = document.createElement("li");
    el.textContent = t(name === "convert" ? "pose" : name);
    if (i === current) el.setAttribute("aria-current","step");
    else if (i < current) el.className = "past";
    return el;
  }));
}

function recovery() {
  const interrupted = ["canceled","interrupted"].includes(job.state);
  const reason = job.issue?.kind;
  title(interrupted ? "stopped" : reason ? "lostTitle" : "failedTitle",
        interrupted ? "stopInfo" : reason || ({disk:"space",tools:"tools",unverified:"unverified",
          backend_unavailable:"unavailable",memory:"memoryError",damaged:"damaged",
          busy:"busy"})[job.error] || "retryHint");
  text("left-tag",reason ? issueText(job.issue) : t("original"));
  visible("issue",!!reason);
  if (reason) text("issue",issueText(job.issue)+" · "+t("issueHelp"));
  visible("resume",!reason && (!job.frames || job.available));
  visible("shorten",!!job.seconds);
  visible("reselect",!!job.frames);
  if (short()) text("hint",spaceText());
  else if (job.error === "disk" && job.space) text("hint",t("spaceReady"));
  visible("recheck",short());
  // perform() drops clicks while it works, so these wait until it has finished.
  text("resume",t(busy ? "readying" : "resume"));
  $("resume").disabled = busy || short();
  $("shorten").disabled = $("reselect").disabled = $("recheck").disabled = busy;
}

function review() {
  const rows = job?.warnings || [];
  visible("review",rows.length > 0);
  text("review-count",t("reviewCount",{n:rows.length}));
  $("review-list").replaceChildren(...rows.map(({kind,start,end}) => {
    const button = document.createElement("button");
    button.className = "small";
    button.textContent = t("reviewSpan",{start:start+1,end:end+1})+" · "+t("review_"+kind);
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
  title("resultTitle", sample ? "sampleHelp" : side ? "sideHelp" : sticks ? "sticksTitle" : compare ? "resultHelp" : "noCompare");
  text("left-tag",t(side ? "estimated" : "original"));
  visible("right-tag",compare);
  text("right-tag",t(sticks ? "sticks" : "estimated"));
  review();
  visible("side",!!job?.views.includes("side") && job.views.includes("compare"));
  $("side").disabled = busy;
  pressed("side",side);
  visible("keys",!sample);
  pressed("keys",!$("frames").hidden);
  visible("warning",!sample);
  $("warning").disabled = !job?.issue;
  text("warning",job?.issue ? issueText(job.issue)+" · "+t(job.issue.kind) : t("warn"));
  visible("rights",!sample);
  visible("downloads",!sample);
  visible("save-help",!sample);
  visible("mannequin",sample);
  if (sample) return;
  $("kind").disabled = busy;
  $("confirmed").disabled = busy || !$("kind").value;
  text("save-help", !job.confirmed ? t("rightsHelp") : keys.every(k => canSave(job,k)) ? t("ready") : t("unverified"));
  for (const name of keys) $(name).disabled = busy || !canSave(job,name);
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
    visible("buffer",!player.loaded && !errorKey && screen !== "recover");
  }
  deck();
}

function choose(frame, point) {
  if (busy || screen !== "selection" || changing()) return;
  if (excluding) {
    if (frame !== selection.frame) {
      player.seek(selection.frame);
      showError("sameFrame");
      return;
    }
    if (selection.exclude.length < 8) selection.exclude.push(point);
    excluding = false;
  } else selection = {point, frame, exclude:[]};
  showError(null);
  render();
}

function clearChoice() {
  selection = null;
  excluding = false;
  player.pins(null);
}

function clearJob() {
  generation++;
  clearTimeout(timer);
  player.reset();
  job = null;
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

async function accept(data) {
  const before = screen;
  job = data;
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
  if (active(job)) return;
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
      if (errorKey === "pollError") showError(null);
      if (!active(next)) return perform(() => accept(next));
      job = next;
      render();
      watch();
    } catch (err) {
      if (generation !== token) return;
      if (err.message === "missing") return fail(err);
      // The job keeps running on the server. One failed read says nothing about it.
      if (++misses >= 8) showError("pollError");
      watch();
    }
  },250);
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
    fail(err);
  } finally {
    busy = false;
    render();
    if (active(job)) watch();
  }
}

function start(input) {
  if (!input || screen !== "opening") return;
  perform(async () => {
    clearJob();
    screen = "progress";
    render();
    await accept(await createJob(input));
  });
}

function action(name, payload = {}) {
  return perform(async () => {
    const next = await json(jobPath(job,name),payload);
    player.pause();
    if (name === "range" || name === "render" || payload.trial) {
      if (name === "range" || payload.trial) clearChoice();
      player.reset();
      view = "";
    }
    await accept(next);
  });
}

async function edit(shorten = false) {
  if (!job || busy || active(job)) return;
  await perform(async () => {
    screen = "selection";
    rangeValues();
    clearChoice();
    if (shorten) {
      const {start,end} = shorterRange(job);
      $("from").value = start;
      $("to").value = end;
    }
    if (job.frames && (!player.loaded || view !== "clip")) await media("clip",job.issue?.frame || 0);
    else player.seek(job.issue?.frame || 0);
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
  $("url-form").onsubmit = e => {e.preventDefault(); start($("link").value.trim())};
  const drop = $("drop");
  drop.ondragover = e => {e.preventDefault(); drop.classList.add("over")};
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => {
    e.preventDefault();
    drop.classList.remove("over");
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
  $("lang").onchange = language;
  $("new").onclick = $("home").onclick = home;
  $("recent").onclick = historyList;
  $("system").onclick = () => $("diagnostics").showModal();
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
  $("trial").onclick = () => action("select",{...selection,trial:true});
  $("scenes").onchange = () => {
    const index = $("scenes").value;
    if (index === "") return $("from").focus();
    action("range",index === "full" ? job.trial : job.scenes[Number(index)]);
  };
  $("cut").onclick = () => {
    const {start,end,valid} = activeRange();
    if (valid) action("range",{start,end});
  };
  $("undo").onclick = () => {clearChoice(); render(); $("target").focus()};
  $("exclude").onclick = () => {
    excluding = !excluding;
    player.seek(selection.frame);
    render();
    $("target").focus();
  };
  $("convert").onclick = () => action("select",selection);
  $("stop").onclick = () => action("cancel");
  $("resume").onclick = () => action("resume");
  $("render").onclick = () => action("render");
  $("reselect").onclick = () => edit();
  $("shorten").onclick = () => edit(true);
  $("range-step").onclick = async () => {
    if (screen !== "selection") await edit();
    $("from").focus();
  };
  $("person-step").onclick = () => screen === "selection" && !changing() ? $("target").focus() : edit();
  $("convert-step").onclick = () => $("convert").focus();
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
  const browser = preferred(navigator.languages);
  $("lang").value = copy[browser] ? browser : available.find(code => copy[code] === fallback);
  studio();
  bind();
  language();
  visible("app",true);
  try {
    status = await json("/status.json");
    diagnosticPanel();
  } catch {showError("statusError")}
}
main().catch(() => {
  const locale = copy?.[preferred(navigator.languages)] || copy?.en || copy?.ko;
  visible("app",true);
  visible("opening",false);
  visible("deck",false);
  text("error",locale?.statusError || "video-to-animation");
  visible("error",true);
});
