// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
import {example} from "./sample.js";
import {clamp, fit, move, palette, sampleFrames} from "./stage.mjs";

const $ = id => document.getElementById(id);
const position = (el, point) => {
  el.style.left = point[0] * 100 + "%";
  el.style.top = point[1] * 100 + "%";
};
const clock = seconds => {
  const tenths = Math.floor((seconds + 1e-6) * 10);
  return String(Math.floor(tenths / 600)).padStart(2,"0") + ":" +
    String(Math.floor(tenths / 10) % 60).padStart(2,"0") + "." + tenths % 10;
};
const arrowKeys = ["ArrowUp","ArrowDown","ArrowLeft","ArrowRight"];

function ready(video, event) {
  return new Promise((resolve, reject) => {
    const controller = new AbortController();
    const listen = (type, fn) => video.addEventListener(type, () => {
      controller.abort();
      fn();
    }, {signal:controller.signal});
    listen(event, resolve);
    listen("error", () => reject(Error("preview")));
    // Assigning a new source also emits "emptied". Only a cleared player was abandoned.
    video.addEventListener("emptied", () => {
      if (!video.hasAttribute("src")) {
        controller.abort();
        reject(Error("replaced"));
      }
    }, {signal:controller.signal});
  });
}

export class Player {
  constructor(t, chosen, fail) {
    this.t = t;
    this.chosen = chosen;
    this.fail = fail;
    this.video = $("video");
    this.time = 0;
    this.frame = 0;
    this.pointer = [.5,.5];
    this.generation = 0;
    this.resize = new ResizeObserver(() => this.fit());
    this.resize.observe($("screen"));
    $("seek").oninput = () => this.seek($("seek").valueAsNumber);
    $("previous").onclick = () => this.seek(this.frame - 1);
    $("next").onclick = () => this.seek(this.frame + 1);
    $("frames").onkeydown = e => {
      if (!["ArrowLeft","ArrowRight","Home","End"].includes(e.key)) return;
      e.preventDefault();
      const button = e.key === "Home" ? $("frames").firstElementChild :
        e.key === "End" ? $("frames").lastElementChild :
        e.key === "ArrowLeft" ? e.target.previousElementSibling : e.target.nextElementSibling;
      if (button) {
        this.seek(Number(button.dataset.frame));
        button.focus();
      }
    };
    $("speed").onchange = () => {this.video.playbackRate = Number($("speed").value)};
    $("play").onclick = $("sync").onclick = () => this.toggle();
    $("expand").onclick = async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await $("visual").requestFullscreen();
      } catch {this.fail(Error("fullscreen"))}
    };
    $("expand").hidden = !document.fullscreenEnabled;
    this.video.onended = () => this.pause();
    this.video.onpause = () => {if (this.playing && !this.demo) this.pause()};
    $("target").onkeydown = e => {
      if (["Backspace","Delete"].includes(e.key) && this.dropped) {
        e.preventDefault();
        this.dropped();
        return;
      }
      if (!arrowKeys.includes(e.key)) return;
      e.preventDefault();
      this.pause();
      this.pointer = move(this.pointer, e.key, e.shiftKey);
      position($("cursor"), this.pointer);
    };
    $("target").onclick = e => {
      this.pause();
      if (e.detail) {
        const r = $("target").getBoundingClientRect();
        this.pointer = [clamp((e.clientX - r.left) / r.width),clamp((e.clientY - r.top) / r.height)];
      }
      position($("cursor"), this.pointer);
      this.chosen(this.frame, this.pointer.slice());
      if (!e.detail) $("target").focus();
    };
  }

  // Displayed size of the picture, so pins can be hit by distance in pixels.
  size() {
    return [$("target").clientWidth || 1,$("target").clientHeight || 1];
  }

  fit() {
    const {videoWidth, videoHeight} = this.video;
    if (!videoWidth || !videoHeight) return;
    const [width,height] = fit($("screen").clientWidth,$("screen").clientHeight,videoWidth,videoHeight);
    $("target").style.width = width + "px";
    $("target").style.height = height + "px";
  }

  pause() {
    this.playing = false;
    cancelAnimationFrame(this.animation);
    this.video.pause();
    this.labels();
  }

  reset() {
    ++this.generation;
    this.pause();
    this.demo = null;
    this.frame = this.time = 0;
    this.pointer = [.5,.5];
    position($("cursor"), this.pointer);
    this.pins(null);
    this.boxes(null);
    if (this.url) URL.revokeObjectURL(this.url);
    this.url = null;
    for (const media of [this.video,this.scanner]) {
      if (!media?.hasAttribute("src")) continue;
      media.removeAttribute("src");
      media.load();
    }
    $("demo").replaceChildren();
    $("frames").replaceChildren();
    for (const id of ["frames","video","demo","transport","target"]) $(id).hidden = true;
    $("buffer").hidden = false;
    this.loaded = false;
  }

  async load(blob, job, strip = false) {
    this.reset();
    const generation = this.generation;
    this.fps = job?.fps || 30;
    this.frames = job?.frames || 150;
    if (blob) {
      this.url = URL.createObjectURL(blob);
      this.video.src = this.url;
      this.video.playbackRate = Number($("speed").value);
      await ready(this.video, "loadeddata");
      if (generation !== this.generation) return;
      this.video.hidden = false;
      this.fit();
      this.thumbnails(generation).catch(() => {
        // Keep time-based buttons if this browser cannot decode a second stream.
      });
    } else {
      $("demo").hidden = false;
      this.demo = example($("demo"));
    }
    this.loaded = true;
    $("buffer").hidden = true;
    $("transport").hidden = false;
    $("frames").hidden = !strip;
    $("seek").max = this.frames - 1;
    $("duration").textContent = clock(this.frames / this.fps);
    this.seek(0);
  }

  async thumbnails(generation) {
    const frames = sampleFrames(this.frames, matchMedia("(max-width:760px)").matches ? 7 : 14);
    const slots = frames.map(n => {
      const button = document.createElement("button");
      const label = document.createElement("span");
      label.textContent = clock(n / this.fps);
      button.dataset.frame = n;
      button.onclick = () => this.seek(n);
      button.append(label);
      $("frames").append(button);
      return button;
    });
    this.labels();
    const video = this.scanner = document.createElement("video");
    video.muted = video.playsInline = true;
    video.src = this.url;
    await ready(video, "loadeddata");
    for (const slot of slots) {
      if (generation !== this.generation) return;
      const n = Number(slot.dataset.frame);
      const wait = ready(video, "seeked");
      video.currentTime = Math.min((n + .25) / this.fps, video.duration - .001);
      await wait;
      if (generation !== this.generation) return;
      const canvas = document.createElement("canvas");
      canvas.width = 160;
      canvas.height = 90;
      const width = Math.round(Math.min(160,90 * video.videoWidth / video.videoHeight));
      const height = Math.round(Math.min(90,160 * video.videoHeight / video.videoWidth));
      canvas.getContext("2d").drawImage(video,(160-width)/2,(90-height)/2,width,height);
      slot.prepend(canvas);
    }
    video.removeAttribute("src");
    video.load();
  }

  labels() {
    $("seek").setAttribute("aria-valuetext",this.t("frame",{n:this.frame+1}));
    $("play").textContent = this.playing ? "Ⅱ" : "▷";
    $("play").setAttribute("aria-label",this.t(this.playing ? "pause" : "play"));
    $("sync").textContent = this.t(this.playing ? "pause" : this.single ? "play" : "sync");
    for (const slot of $("frames").children) {
      slot.setAttribute("aria-label", this.t("frame", {n:Number(slot.dataset.frame)+1}));
    }
  }

  pins(selection) {
    this.selection = selection;
    $("pins").replaceChildren();
    if (!selection) return;
    selection.points.forEach((point,i) => {
      const pin = document.createElement("span");
      pin.className = "pin num";
      pin.style.setProperty("--c",palette[i % palette.length]);
      pin.textContent = String(i + 1);
      position(pin,point);
      $("pins").append(pin);
    });
    selection.exclude.forEach(point => {
      const pin = document.createElement("span");
      pin.className = "pin negative";
      position(pin,point);
      $("pins").append(pin);
    });
    $("pins").hidden = this.frame !== selection.frame;
  }

  // Boxes from the automatic search. A box is "on" while a pick lies inside it.
  boxes(found, selection) {
    this.found = found;
    $("boxes").replaceChildren();
    if (!found) return;
    for (const {box,point} of found.people) {
      const el = document.createElement("span");
      const at = selection ? selection.points.findIndex(p =>
        p[0] >= box[0] && p[0] <= box[2] && p[1] >= box[1] && p[1] <= box[3]) : -1;
      el.className = at < 0 ? "box off" : "box";
      el.dataset.on = String(at >= 0);
      if (at >= 0) el.style.setProperty("--c",palette[at % palette.length]);
      const badge = document.createElement("em");
      badge.textContent = at < 0 ? "+" : String(at + 1);
      el.append(badge);
      el.style.left = box[0] * 100 + "%";
      el.style.top = box[1] * 100 + "%";
      el.style.width = (box[2] - box[0]) * 100 + "%";
      el.style.height = (box[3] - box[1]) * 100 + "%";
      $("boxes").append(el);
    }
    $("boxes").hidden = this.frame !== found.frame;
  }

  draw(seconds) {
    this.time = seconds;
    this.frame = Math.min(this.frames-1,Math.floor(seconds*this.fps + 1e-6));
    if (this.demo) this.demo(seconds);
    $("seek").value = this.frame;
    $("seek").setAttribute("aria-valuetext",this.t("frame",{n:this.frame+1}));
    $("now").textContent = clock(seconds);
    $("pins").hidden = this.frame !== this.selection?.frame;
    $("boxes").hidden = this.frame !== this.found?.frame;
    const slots = [...$("frames").children];
    const nearest = Math.round(this.frame * (slots.length-1) / Math.max(1,this.frames-1));
    slots.forEach((el,i) => {
      el.tabIndex = i === nearest ? 0 : -1;
      if (i === nearest) el.setAttribute("aria-current","true");
      else el.removeAttribute("aria-current");
    });
  }

  seek(n) {
    if (!this.loaded) return;
    this.pause();
    const index = Math.min(this.frames-1, Math.max(0, Math.round(n)));
    if (!this.demo) this.video.currentTime = (index + .25) / this.fps;
    this.draw(index / this.fps);
  }

  async toggle() {
    if (!this.loaded) return;
    if (this.playing) return this.pause();
    if (this.frame === this.frames-1) this.seek(0);
    const generation = this.generation;
    const start = performance.now() - 1000 * this.time;
    try {
      if (!this.demo) await this.video.play();
    } catch {
      if (generation === this.generation) this.fail(Error("preview"));
      return;
    }
    if (generation !== this.generation) return;
    this.playing = true;
    this.labels();
    const tick = now => {
      if (!this.playing || generation !== this.generation) return;
      const seconds = this.demo ? Math.max(0,(now-start)/1000) : this.video.currentTime;
      this.draw(Math.min(this.frames / this.fps,seconds));
      if (seconds >= this.frames/this.fps) this.pause();
      else this.animation = requestAnimationFrame(tick);
    };
    this.animation = requestAnimationFrame(tick);
  }
}
