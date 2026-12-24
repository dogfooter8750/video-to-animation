// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
// The screen of a conversion that runs: the frame being worked on, the clip as a strip of film that fills up, and how
// long it still takes. Everything comes from the `progress` of the job (docs/local-api.md).
import {fitted, inside, pen, scene} from "./draw.js";
import {Film} from "./film.js";
import {json, jobPath} from "./intake.js";
import {groupOf, palette, sampleFrames} from "./stage.mjs";
import {closest, doing, filmRows, parts, picture, stepNow, tail} from "./steps.mjs";
import {clockTime, lasting, timeLeft} from "./times.mjs";

const $ = id => document.getElementById(id);
const PLACES = 40;               // of the film, as in motion/shapes.py
const LONG = 640;                // pixels kept of its pictures
const RETRY = 5000;
// Text that is announced or animated is only written when it changes.
const put = (el, words) => {if (el.textContent !== words) el.textContent = words};

function copy(video, longest = Infinity, canvas = document.createElement("canvas")) {
  const {videoWidth:w, videoHeight:h} = video, scale = Math.min(1,longest / Math.max(w,h));
  canvas.width = Math.round(w * scale);
  canvas.height = Math.round(h * scale);
  pen(canvas).drawImage(video,0,0,canvas.width,canvas.height);
  return canvas;
}

// Any frame of a clip, for a canvas. Nothing of it is on the page.
class Reel {
  constructor() {
    this.video = document.createElement("video");
    this.video.muted = this.video.playsInline = true;
    this.video.preload = "auto";
    this.video.onerror = () => this.told?.(false);
  }

  answer(event) {
    return new Promise(resolve => {
      this.told = ok => {this.video[event] = this.told = null; resolve(ok)};
      this.video[event] = () => this.told?.(true);
    });
  }

  open(blob, fps) {
    this.close();
    this.fps = fps;
    this.url = URL.createObjectURL(blob);
    this.video.src = this.url;
    return this.answer("onloadeddata");
  }

  // True once the frame is there.
  seek(frame) {
    const there = this.answer("onseeked");
    this.video.currentTime = Math.min((frame + .25) / this.fps,this.video.duration - .001);
    return there;
  }

  close() {
    this.told?.(false);
    if (!this.url) return;
    this.video.removeAttribute("src");
    this.video.load();
    URL.revokeObjectURL(this.url);
    this.url = null;
  }
}

export class Waiting {
  // `movie(view)`: the file of the clip or the comparison of the open job. `reason(person)`: why someone failed.
  constructor(t, movie, reason) {
    this.t = t;
    this.movie = movie;
    this.reason = reason;
    this.film = new Film($("film"));
    this.reel = new Reel();                  // the large picture
    this.cutter = new Reel();                // the pictures of the film
    this.still = matchMedia("(prefers-reduced-motion:reduce)");
    this.turn = 0;                           // of the open job, so that late answers for another one are dropped
    const resized = new ResizeObserver(() => {this.paint(); this.strip()});
    for (const id of ["now-picture","film"]) resized.observe($(id));
    document.addEventListener("visibilitychange",() => {if (!document.hidden && this.job) this.show(this.job)});
    // While the disk hangs, the server says nothing for many seconds. The conversion goes on, and so does its clock.
    setInterval(() => {if (this.job?.state === "running" && performance.now() - this.read > 1500) this.words()},1000);
    this.leave();
  }

  leave() {
    this.turn++;
    this.job = this.key = null;
    this.blob = null;                        // false when the clip cannot be shown
    this.shown = this.wish = this.asked = this.drawn = null;
    this.ends = this.told = this.failed = null;
    this.after = 0;
    this.reading = this.moving = this.cutting = false;
    this.rest();
    this.reel.close();
    this.cutter.close();
    this.film.clear();
    const video = $("outcome");
    video.hidden = true;
    $("now-picture").style.visibility = "";
    if (this.url) {
      video.removeAttribute("src");
      video.load();
      URL.revokeObjectURL(this.url);
      this.url = null;
    }
  }

  // Called whenever the job was read.
  show(job) {
    if (job !== this.job) this.read = performance.now();
    const {range, picked} = job, key = [job.id,range.start,range.end,job.frames,JSON.stringify(picked)].join();
    if (key !== this.key) {
      this.leave();
      this.key = key;
      this.job = job;
      this.since = performance.now();
      this.film.clear(job.width / job.height,groupOf(job) ? null : picked?.points[0]);
      this.film.know(sampleFrames(job.frames,PLACES),[]);
      const turn = this.turn, seen = this.learn();
      const ask = () => this.movie("clip").then(async blob => {
        if (turn !== this.turn || !await this.reel.open(blob,job.fps) || turn !== this.turn) return;
        this.blob = blob;
        this.asked = null;
        this.stage();
        await seen;
        this.fill();
      }).catch(err => {                      // the conversion goes on without its picture
        if (turn !== this.turn) return;
        this.blob = false;
        this.stage();
        // It is still being made, for another tab or for this one before it was loaded again.
        if (err.message === "busy") setTimeout(() => {if (turn === this.turn) ask()},RETRY);
      });
      ask();
    }
    this.job = job;
    this.words();
    this.learn();
    this.strip();
    this.stage();
    if (job.state === "done") this.outcome();
  }

  // ---- the film ----
  // What was found so far, read again only when there is more of it.
  async learn() {
    const {turn, job} = this, {film} = job.progress || {};
    const told = film ? [film.followed,film.marked,film.posed].join() : "";
    if (this.reading || told === this.told || performance.now() < this.after) return;
    this.reading = true;
    try {
      const {frames, people} = await json(jobPath(job,"film"));
      if (turn !== this.turn) return;
      this.told = told;
      this.film.know(frames,people);
      this.fill();
      this.strip();
      this.stage();
    } catch {
      if (turn === this.turn) this.after = performance.now() + RETRY;
    } finally {if (turn === this.turn) this.reading = false}
  }

  async fill() {
    const {turn, film} = this;
    if (this.cutting || !this.blob || film.wanted() === undefined) return;
    this.cutting = true;
    if (await this.cutter.open(this.blob,this.job.fps)) {
      for (let at; turn === this.turn && (at = film.wanted()) !== undefined;) {
        if (!await this.cutter.seek(at) || turn !== this.turn) break;
        film.pictures.set(at,copy(this.cutter.video,LONG));
        this.strip();
      }
    }
    if (turn !== this.turn) return;
    this.cutter.close();
    this.cutting = false;
    this.stage();
  }

  strip() {
    const {job, film} = this;
    if (!job || document.hidden) return;
    const rows = filmRows(job,film.people), {clientWidth, clientHeight} = film.canvas;
    const now = JSON.stringify([rows,this.told,film.pictures.size,clientWidth,clientHeight]);
    if (now === this.drawn) return;
    this.drawn = now;
    film.draw(rows);
  }

  // ---- the large picture ----
  stage() {
    const {job, film} = this;
    if (document.hidden || !$("outcome").hidden) return;
    let wish = picture(job,film);
    if (wish !== "motion") this.rest();
    if (wish === null && this.asked === null) wish = {frame:job.picked?.frame || 0, people:[]};      // nothing is shown yet
    if (this.still.matches && film.places.length && wish !== null) {
      const at = closest(film.places,job.picked?.frame || 0);         // one place, and only what is found there changes
      return wish.people?.some(row => row.point) ? this.look(wish) : this.keep(at);
    }
    if (wish === "motion") this.play();
    else if (wish) this.look(wish);
  }

  // Only the last frame asked for counts.
  async look(wish) {
    const {turn} = this, asked = JSON.stringify(wish);
    if (this.blob === null || asked === this.asked) return;
    this.asked = asked;
    if (!this.blob) {
      this.shown = {picture:null, people:wish.people};
      return this.paint();
    }
    this.wish = wish;
    if (this.moving) return;
    this.moving = true;
    while ((wish = this.wish)) {
      this.wish = null;
      const there = await this.reel.seek(wish.frame);
      if (turn !== this.turn) return;
      if (there && !this.playing) {
        this.shown = {picture:copy(this.reel.video,Infinity,this.large ??= document.createElement("canvas")), people:wish.people};
        this.paint();
      }
    }
    this.moving = false;
  }

  // A place of the film with all that is known there.
  keep(at) {
    const picture = this.film.pictures.get(at);
    if (!picture) return;
    const people = this.film.people.map(({n,outline,marks,joints}) =>
      ({n, outline:outline[at], ...(joints[at] ? {joints:joints[at]} : {marks:marks[at]})}));
    this.asked = "";
    this.shown = {picture, people};
    this.paint();
  }

  play() {
    const {film, job} = this, {places} = film;
    if (this.playing || !places.length || film.wanted() !== undefined) return;
    const pace = Math.max(60,Math.min(160,1000 * job.frames / job.fps / places.length));
    let i = 0;
    const next = () => {if (!document.hidden) this.keep(places[i++ % places.length])};
    this.playing = setInterval(next,pace);
    next();
  }
  rest() {
    clearInterval(this.playing);
    this.playing = 0;
  }

  paint() {
    const canvas = $("now-picture"), {job, shown} = this;
    if (!job || !shown || !canvas.clientWidth) return;
    fitted(canvas);
    const ctx = pen(canvas);
    ctx.clearRect(0,0,canvas.width,canvas.height);
    scene(ctx,inside(canvas,job.width,job.height),shown.picture,shown.people,!!groupOf(job));
  }

  // It is done: the original and the mannequin side by side. Until they are there, the motion goes on over the clip.
  async outcome() {
    const {turn} = this, video = $("outcome");
    if (this.url || this.ending === turn) return;
    this.ending = turn;
    try {
      const blob = await this.movie("compare");
      if (turn !== this.turn) return;
      this.url = URL.createObjectURL(blob);
      video.onloadeddata = () => {
        if (turn !== this.turn) return;
        this.rest();
        video.hidden = false;
        $("now-picture").style.visibility = "hidden";
        if (!this.still.matches) video.play().catch(() => {});
      };
      video.src = this.url;
    } catch {}
  }

  // ---- the words ----
  words() {
    const {t, job} = this, {progress} = job, group = groupOf(job), done = job.state === "done";
    const stopping = job.state === "canceling", step = stepNow(progress), say = (id, words) => put($(id),words);
    // Its turn comes at once when nothing else runs, so "after the current one" waits a moment.
    const queued = !progress && !stopping && performance.now() - this.since > 1200;
    const percent = done ? 100 : progress?.percent || 0, left = done || stopping ? null : progress?.remaining ?? null;
    $("percent").hidden = queued;
    $("percent").setAttribute("aria-valuenow",percent);
    say("percent-number",String(percent));
    say("time-left",left !== null ? timeLeft(t,left) : t(done ? "allDone" : stopping ? "stopping" : queued ? "queued" : "timing"));
    say("doing",done ? t("compareReady") : stopping || queued ? "" : this.sentence(step));
    say("frame-count",!done && !stopping && step?.total ? t("amount",{done:step.done, total:step.total}) : "");

    // The time it ends is only written again when it has moved by more than a minute.
    const at = left === null ? null : Date.now() + 1000 * left;
    if (at === null || !this.ends || Math.abs(at - this.ends) > 60000 || this.ends < Date.now()) this.ends = at;
    const silent = job.state === "running" ? (performance.now() - this.read) / 1000 : 0;
    const spent = progress ? lasting(t,Math.floor(progress.elapsed + silent)) : "";
    const soFar = spent && !done ? t("soFar",{t:spent}) : "";
    const first = done ? t("took",{t:spent}) : stopping ? "" : at === null ? t("keepGoing") :
      t("endsAround",{time:clockTime(t,document.documentElement.lang,new Date(Math.round(this.ends / 60000) * 60000))});
    say("ends",first || soFar);
    say("spent",first && soFar);
    $("slow").hidden = !job.slow || done;

    say("now-tag",step?.person ? t("personRun",{n:step.person, phase:t("short_" + doing(step.key))}) :
      t(!progress ? "original" : "part_" + (step ? parts[step.key] : group ? "packing" : "drawing")));
    $("now-tag").hidden = done;
    this.people(group,done);
    this.cells(tail(job));
  }

  sentence(step) {
    const {t, job} = this, group = groupOf(job), kind = job.progress ? doing(step?.key) : "look";
    const many = group && !step?.person && ["look","follow"].includes(kind) ? "_people" : "";
    const words = t("doing_" + kind + many,{n:group?.people.filter(person => person.state !== "failed").length});
    return step?.person ? t("personRun",{n:step.person, phase:words}) : words;
  }

  // Behind the film: what is left once every frame has been worked on.
  cells(cells) {
    const list = $("tail");
    if (list.dataset.of !== cells[0].name) {
      list.dataset.of = cells[0].name;
      list.replaceChildren(...cells.map(() => {
        const li = document.createElement("li");
        li.append(...["i","span","b"].map(tag => document.createElement(tag)));
        return li;
      }));
    }
    cells.forEach(({name, state, fill},i) => {
      const li = list.children[i], [bar,mark,title] = li.children;
      li.className = state;
      bar.style.height = fill * 100 + "%";
      put(mark,state === "done" ? "✓" : "");
      put(title,this.t("tail_" + name));
    });
  }

  // A number for each row of the film, and the reason over the row of someone who failed.
  people(group, done) {
    const {t} = this, rows = group?.people || [], failed = rows.filter(person => person.state === "failed");
    $("waiting").classList.toggle("crowd",rows.length > 0);
    $("who").hidden = !rows.length;
    if ($("who").children.length !== rows.length) {
      $("who").replaceChildren(...rows.map(({n}) => {
        const li = document.createElement("li");
        li.style.setProperty("--c",palette[(n - 1) % palette.length]);
        li.textContent = n;
        return li;
      }));
    }
    // An alert is announced when it is written, so that is done once for each person who fails.
    const now = JSON.stringify([document.documentElement.lang,rows.length,failed,done]);
    if (now === this.failed) return;
    this.failed = now;
    $("failures").hidden = !failed.length;
    $("failures").replaceChildren(...rows.map(person => {
      const li = document.createElement("li"), words = document.createElement("span");
      if (person.state === "failed") {
        words.textContent = t("personFailed",{reason:this.reason(person)});
        li.append(words);
      }
      return li;
    }));
    $("people-alert").hidden = !failed.length || done;
    put($("people-alert-list"),failed.map(person => t("personFailAlert",{n:person.n, reason:this.reason(person)})).join(" "));
  }
}
