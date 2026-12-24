// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
// The screen where the part to convert is chosen: the whole video as a row of pictures, with a handle at each end of
// that part. A small copy of the video plays the part and shows the frame a handle is moved to.
import {fitted, pen} from "./draw.js";
import {jobFile, jobPath} from "./intake.js";
import {frameLength, framesIn, longest, pulled, sameRange, SHORTEST, ticks, WINDOW, windowAt} from "./part.mjs";
import {estimate, moment, takes} from "./times.mjs";

const $ = id => document.getElementById(id);
const between = (n, low, high) => Math.max(low,Math.min(high,n));
const place = (el, left, right) => {
  el.style.left = left * 100 + "%";
  if (right !== undefined) el.style.width = Math.max(0,right - left) * 100 + "%";
};
const EDGE = 24;                 // pixels at both ends of the line, where a long video moves on under a held handle
const SPEED = 10;                // seconds of the video that then pass in one second

export class RangePicker {
  // `number`: a number as the chosen language writes it.
  constructor(t, number) {
    this.t = t;
    this.number = number;
    this.video = $("whole");
    this.still = matchMedia("(prefers-reduced-motion:reduce)");
    this.view = [0,1];
    this.start = this.end = this.at = 0;
    new ResizeObserver(() => this.pictures()).observe($("strip"));
    new ResizeObserver(() => this.large()).observe($("whole-strip"));
    this.video.onseeked = () => {
      if (this.next === null) return;
      const at = this.next;
      this.next = null;
      this.video.currentTime = at;
    };
    this.drag($("range-start"),at => this.grip("l",at));
    this.drag($("range-end"),at => this.grip("r",at));
    this.drag($("range-part"),at => {
      const {start} = this, length = this.end - start;
      return to => {
        const from = between(start + to - at,0,this.job.seconds - length);
        this.set(from,from + length);
        this.look(this.start);
      };
    });
    // Beside the part: it begins where the line was clicked.
    $("track").onpointerdown = e => {
      if (e.button || e.target.closest("button,.sel")) return;
      const at = this.time(e.clientX);
      this.set(at,at + (this.end - this.start));
      this.play(this.start);
    };
    const thin = $("thin");
    thin.onpointerdown = e => {
      if (e.button) return;
      const box = thin.getBoundingClientRect();
      const go = e => this.show(between((e.clientX - box.left) / box.width,0,1) * this.job.seconds);
      thin.setPointerCapture(e.pointerId);
      thin.onpointermove = go;
      thin.onpointerup = thin.onpointercancel = () => {thin.onpointermove = null};
      go(e);
    };
    for (const [id,end] of [["range-start","l"],["range-end","r"]]) $(id).onkeydown = e => this.key(e,end);
    $("range-play").onclick = () => this.toggle();
    for (const [id,by] of [["range-back",-1],["range-on",1]]) $(id).onclick = () => {
      const {start, end} = this, last = end - frameLength(this.job);
      this.look(between(this.now() + by * Math.max(frameLength(this.job),1 / 30),start,Math.max(start,last)));
    };
  }

  get range() {return {start:this.start, end:this.end}}

  // `moved`: the end that differs from the part that was chosen before, which is where the keyboard goes.
  open(job, {start, end}, moved = "l") {
    const other = this.job?.id !== job.id;
    if (other) this.forget();
    this.job = job;
    this.moved = moved;
    this.held = null;
    this.next = null;
    this.over = false;
    this.start = start;
    this.end = end;
    this.at = start;
    this.view = windowAt(job.seconds,(start + end) / 2);
    if (other || this.failed) this.fetch();
    this.labels();
    this.running ||= requestAnimationFrame(this.tick);
    if (this.url) this.begin();
  }

  focus() {$(this.moved === "l" ? "range-start" : "range-end").focus({preventScroll:true})}

  // Another screen is shown. The copy of the video stays, for coming back.
  close() {
    cancelAnimationFrame(this.running);
    this.running = 0;
    this.held = null;
    this.video.pause();
  }

  forget() {
    this.close();
    this.job = this.sheet = null;
    if (this.url) {
      this.video.removeAttribute("src");
      this.video.load();
      URL.revokeObjectURL(this.url);
      this.url = null;
    }
  }

  // The row of pictures and the small copy. A video over a minute has its copy made now, which takes a while.
  async fetch() {
    const {job} = this;
    this.ready = this.failed = false;
    if (job.strip) {
      const sheet = new Image();
      sheet.onload = () => {
        if (this.job?.id !== job.id) return;
        this.sheet = sheet;
        this.pictures();
        this.large();
      };
      sheet.src = jobPath(job,"files/strip");
    }
    try {
      const blob = await jobFile(job,"overview");
      if (this.job?.id !== job.id) return;
      this.url = URL.createObjectURL(blob);
      this.video.onloadeddata = () => {
        if (this.ready) return;
        this.ready = true;
        this.large();
        if (this.running) this.begin();
      };
      this.video.src = this.url;
    } catch {
      if (this.job?.id !== job.id) return;
      this.failed = true;                    // the row of pictures does without it
      this.large();
    }
  }

  begin() {
    if (this.ready && !this.held) this.play(this.start);
  }

  // ---- choosing ----
  // `along`: the line goes with the moved end when that leaves what it shows. A handle that is hidden, if only for a
  // moment, loses the keyboard.
  set(start, end, moved = "l", along = false) {
    Object.assign(this,pulled(this.job,start,end,moved));
    const at = moved === "l" ? this.start : this.end, [low, high] = this.view;
    if (along && (at < low || at > high)) this.show(at);
    else this.draw();
  }

  grip(end, from) {
    const off = (end === "l" ? this.start : this.end) - from;        // the handle does not jump to the pointer
    return at => {
      const [low, high] = this.view, to = between(at + off,low,high);
      if (end === "l") this.set(Math.min(to,this.end - SHORTEST),this.end,"l");
      else this.set(this.start,Math.max(to,this.start + SHORTEST),"r");
      this.look(end === "l" ? this.start : this.last());
    };
  }

  drag(el, begin) {
    el.onpointerdown = e => {
      if (e.button) return;
      e.preventDefault();
      el.setPointerCapture(e.pointerId);
      if (el.tabIndex >= 0) el.focus({preventScroll:true});
      this.held = begin(this.time(e.clientX));
      this.pointer = e.clientX;
      el.onpointermove = e => {
        this.pointer = e.clientX;
        this.held?.(this.time(e.clientX));
      };
      el.onpointerup = el.onpointercancel = () => {
        el.onpointermove = el.onpointerup = el.onpointercancel = null;
        if (!this.held) return;
        this.held = null;
        this.over = false;
        this.draw();
        this.play(this.start);
      };
    };
  }

  // A frame with the arrow keys, ten with Shift, five seconds with Page Up and Page Down.
  key(e, end) {
    const frame = frameLength(this.job), value = end === "l" ? this.start : this.end;
    const by = {ArrowLeft:-1, ArrowDown:-1, ArrowRight:1, ArrowUp:1}[e.key];
    const to = by ? value + by * (e.shiftKey ? 10 : 1) * frame : {PageDown:value - 5, PageUp:value + 5,
      Home:end === "l" ? 0 : this.start + SHORTEST, End:end === "l" ? this.end - SHORTEST : this.job.seconds}[e.key];
    if (to === undefined) return;
    e.preventDefault();
    if (end === "l") this.set(Math.min(to,this.end - SHORTEST),this.end,"l",true);
    else this.set(this.start,Math.max(to,this.start + SHORTEST),"r",true);
    this.look(end === "l" ? this.start : this.last());
  }

  last() {return Math.max(this.start,this.end - frameLength(this.job))}

  // ---- the video ----
  // A time falls between two frames of the copy, so it is asked for a little later.
  look(at) {
    this.at = at;
    this.video.pause();
    if (!this.ready) return this.large();
    const to = Math.min(at + frameLength(this.job) / 4,this.video.duration - .02);
    if (this.video.seeking) this.next = to;
    else this.video.currentTime = to;
  }
  play(at) {
    this.at = at ?? this.at;
    if (!this.ready) return this.large();
    if (at !== undefined && this.still.matches) return this.look(at);       // it only moves when it is asked to
    this.next = null;
    if (at !== undefined) this.video.currentTime = at;
    this.video.play().catch(() => {});
  }
  toggle() {
    if (!this.ready) return;
    if (!this.video.paused) return this.video.pause();
    const now = this.video.currentTime;
    if (now < this.start || now >= this.end - .05) this.video.currentTime = this.start;
    this.play();
  }
  now() {return this.ready ? this.video.currentTime : this.at}

  tick = () => {
    this.running = requestAnimationFrame(this.tick);
    const {video, view:[low, high]} = this;
    if (this.held && this.job.seconds > WINDOW) this.push();
    if (this.ready && !video.paused && !video.seeking &&
        (video.currentTime >= this.end - .045 || video.currentTime < this.start - .1)) video.currentTime = this.start;
    const now = this.now(), playing = this.ready && !video.paused;
    place($("range-now"),between((now - low) / (high - low),0,1));
    $("range-now").hidden = now < low - .1 || now > high + .1;
    place($("thin-now"),between(now / this.job.seconds,0,1));
    if (playing !== this.playing) {
      this.playing = playing;
      $("range-play").textContent = playing ? "❚❚ " + this.t("pauseShort") : "▶ " + this.t("play");
    }
  };

  // A handle is held at the end of the line: the video moves on under it, faster the further out.
  push() {
    const box = $("track").getBoundingClientRect(), x = this.pointer - box.left, now = performance.now();
    const by = x < EDGE ? (x - EDGE) / EDGE : x > box.width - EDGE ? (x - box.width + EDGE) / EDGE : 0;
    const spent = Math.min(.1,(now - (this.pushed || now)) / 1000), [low] = this.view;
    this.pushed = by ? now : 0;
    if (!by) return;
    const from = between(low + between(by,-1,1) * SPEED * spent,0,this.job.seconds - WINDOW);
    if (from === low) return;
    this.view = [from,from + WINDOW];
    this.held(this.time(this.pointer));
    this.labels();
  }

  // ---- drawing ----
  time(x) {
    const box = $("track").getBoundingClientRect(), [low, high] = this.view;
    return low + (x - box.left) / box.width * (high - low);
  }
  show(at) {
    this.view = windowAt(this.job.seconds,at);
    this.labels();
  }

  // The picture of the row that belongs to a time.
  cell(at) {
    const {count, columns, width, height} = this.job.strip;
    const i = between(Math.floor(at / this.job.seconds * count),0,count - 1);
    return [i % columns * width,Math.floor(i / columns) * height,width,height];
  }
  // As much of it as fills the box.
  put(ctx, at, x, y, w, h) {
    const [left, top, width, height] = this.cell(at), scale = Math.max(w / width,h / height), sw = w / scale, sh = h / scale;
    ctx.drawImage(this.sheet,left + (width - sw) / 2,top + (height - sh) / 2,sw,sh,x,y,w,h);
  }

  pictures() {
    const canvas = $("strip");
    if (!this.job || !canvas.clientWidth) return;
    fitted(canvas);
    const ctx = pen(canvas), {width:W, height:H} = canvas, [low, high] = this.view;
    ctx.fillStyle = "#25282e";
    ctx.fillRect(0,0,W,H);
    if (!this.sheet) return;
    const {width, height} = this.job.strip, n = Math.max(3,Math.round(W / (H * width / height))), w = W / n;
    ctx.imageSmoothingQuality = "high";
    for (let i = 0; i < n; i++) this.put(ctx,low + (i + .5) / n * (high - low),i * w,0,w - 1,H);
  }

  // Until the copy of the video is there, the row has a picture of every moment as well.
  large() {
    const canvas = $("whole-strip"), waits = !this.ready;
    canvas.hidden = !waits;
    this.video.hidden = waits;
    $("whole-note").hidden = !waits || this.failed;
    if (!waits || !this.job || !canvas.clientWidth) return;
    fitted(canvas);
    const ctx = pen(canvas), {width:W, height:H} = canvas;
    ctx.clearRect(0,0,W,H);
    if (!this.sheet) return;
    const {width, height} = this.job.strip, scale = Math.min(W / width,H / height), w = width * scale, h = height * scale;
    ctx.imageSmoothingQuality = "high";
    this.put(ctx,this.at,(W - w) / 2,(H - h) / 2,w,h);
  }

  // Everything that has words in it, or that depends on which part of a long video the line shows.
  labels() {
    if (!this.job) return;
    const {t, job, view} = this, [low, high] = view, scenes = job.scenes || [];
    this.playing = null;
    $("thin").hidden = job.seconds <= WINDOW;
    place($("thin-view"),low / job.seconds,high / job.seconds);
    const at = time => between((time - low) / (high - low),0,1);
    $("scene-marks").hidden = scenes.length < 2;
    $("scene-marks").replaceChildren(...scenes.flatMap((scene,i) => {
      if (scene.end <= low || scene.start >= high) return [];
      const button = document.createElement("button"), word = document.createElement("i"), n = String(i + 1);
      const name = t("sceneNumber",{n});
      button.type = "button";
      button.dataset.scene = i;
      button.setAttribute("aria-label",name + " · " + this.span(scene));
      word.textContent = name.replace(n,"");        // a narrow window shows only the number
      button.append(word,n);
      place(button,at(scene.start),at(scene.end));
      button.onclick = () => {
        this.set(scene.start,scene.end);
        this.over = false;
        this.draw();
        this.play(this.start);
      };
      return [button];
    }));
    $("ruler").replaceChildren(...ticks(view,job.seconds).map(time => {
      const span = document.createElement("span"), whole = Math.abs(time - Math.round(time)) < .05;
      span.textContent = moment(t,time,job.seconds,whole ? 0 : 1);
      place(span,at(time));
      return span;
    }));
    this.pictures();
    this.draw();
  }

  span({start, end}) {
    const {t, job:{seconds}} = this;
    return t("fromTo",{start:moment(t,start,seconds), end:moment(t,end,seconds)});
  }

  draw() {
    const {t, job, start, end, view:[low, high]} = this, at = time => between((time - low) / (high - low),0,1);
    const frames = framesIn(job,start,end,job.halved), from = at(start), to = at(end);
    place($("dim-before"),0,from);
    place($("dim-after"),to,1);
    place($("range-part"),from,to);
    place($("thin-part"),start / job.seconds,end / job.seconds);
    for (const [id,time] of [["range-start",start],["range-end",end]]) {
      const el = $(id);
      place(el,at(time));
      el.hidden = time < low - 1e-6 || time > high + 1e-6;
      el.setAttribute("aria-valuemin","0");
      el.setAttribute("aria-valuemax",job.seconds.toFixed(2));
      el.setAttribute("aria-valuenow",time.toFixed(2));
      el.setAttribute("aria-valuetext",moment(t,time,job.seconds));
    }
    for (const button of $("scene-marks").children) {
      const scene = job.scenes[button.dataset.scene];
      button.setAttribute("aria-pressed",String(sameRange(job,this.range,pulled(job,scene.start,scene.end,"l"))));
    }
    $("range-times").textContent = this.span(this);
    const words = $("range-about"), took = takes(job.rate,frames), time = document.createElement(took ? "em" : "span");
    words.classList.toggle("warnline",this.over);
    if (this.over) return words.replaceChildren(t("tooLong",{s:this.number(Math.floor(longest(job) * 10) / 10)}));
    time.textContent = estimate(t,took);
    words.replaceChildren(t("selected",{seconds:this.number(Math.round((end - start) * 10) / 10), frames}),
      ...(job.available ? [" · ",time] : []));
  }
}
