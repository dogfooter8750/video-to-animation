// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
// Keeps an eye on the conversion that runs, whatever is on the screen. How far it is stands at the top of the page and
// in the title of the tab, and a note of the system can say when it is over.
import {jobPath, jobs, json} from "./intake.js";
import {active, converting} from "./stage.mjs";
import {lasting, timeLeft} from "./times.mjs";

const EVERY = 2000;              // milliseconds between two looks at a conversion that the page does not show
const CUTTING = 3000;            // and between two at the list, while the first screen shows a video that is being cut
const KEY = "vta-tell";
const known = "Notification" in window;

export class Follower {
  // `changed()`: something to show is different. `open(id)`: the note of the system was clicked.
  constructor(t, changed, open) {
    this.t = t;
    this.changed = changed;
    this.open = open;
    this.job = null;             // the conversion that runs
    this.over = null;            // the last one that ended and was not looked at yet
    this.rows = null;            // the recent jobs as they were last listed
    this.tabs = new BroadcastChannel("vta-jobs");           // tells the other tabs that a conversion has started
    this.blocked = false;
    try {this.on = known && Notification.permission === "granted" && sessionStorage.getItem(KEY) === "1"}
    catch {this.on = false}
  }

  // Resolves when it has looked for the first time.
  start() {
    this.tabs.onmessage = () => this.find();
    let asking = false;                      // one question at a time, however long the answer takes
    setInterval(async () => {
      const {job} = this;
      if (asking || !job || performance.now() - this.read < EVERY * .75) return;      // the page has just read it
      asking = true;
      try {this.see(await json(jobPath(job)))}
      catch (err) {if (err.message === "missing") this.gone(job.id)}
      finally {asking = false}
    },EVERY);
    return this.find();
  }

  // Reads the recent jobs. The one that has its turn is followed, or else the next of those that wait for it.
  async find() {
    clearTimeout(this.later);
    try {
      this.list((await json(jobs)).jobs);
      const rows = this.rows.filter(converting).sort((a,b) => a.created - b.created);
      const next = rows.find(row => row.state !== "queued") || rows[0];
      if (next && !this.job) this.see(await json(jobPath(next)));
    } catch {this.list(this.rows || [])}     // the next conversion of this page is seen without it
  }

  list(rows) {
    this.rows = rows;
    this.changed();
  }

  // Nothing follows a video that is being cut, so the list is read again while someone looks at it.
  watch(shown) {
    clearTimeout(this.later);
    if (shown && this.rows?.some(row => active(row) && !converting(row))) this.later = setTimeout(() => this.find(),CUTTING);
  }

  // Every state of a job that the page has read.
  see(job) {
    const before = this.job?.id;
    if (this.job?.id === job.id && !converting(job)) {
      this.job = null;
      if (["done","failed","interrupted"].includes(job.state)) {
        this.over = job;
        this.tell(job);
      }
      this.find();
    } else if (converting(job) && (!this.job || this.job.id === job.id || this.job.state === "queued")) {
      this.job = job;
      if (this.over?.id === job.id) this.over = null;
      if (before !== job.id) this.tabs.postMessage(null);
    }
    if (this.job?.id === job.id) this.read = performance.now();
    this.changed();
  }

  // It was deleted, so nothing is said about it any more.
  gone(id) {
    if (this.over?.id === id) this.over = null;
    if (this.rows) this.rows = this.rows.filter(row => row.id !== id);
    if (this.job?.id === id) {
      this.job = null;
      this.find();
    }
    this.changed();
  }

  // Its result, or what went wrong, is on the screen.
  looked(job) {
    if (this.over?.id === job.id) this.over = null;
  }

  // For the top of the page: a conversion that is not the one on the screen.
  note(shown) {
    const {t, over, job} = this;
    if (over && over.id !== shown) {
      const done = over.state === "done";
      return {id:over.id, words:t(done ? "allDone" : "stoppedShort"), short:done ? "✓" : "!"};
    }
    if (!job?.progress || job.id === shown) return null;
    return {id:job.id, words:t("converting",{n:job.progress.percent}), short:job.progress.percent + "%"};
  }

  title() {
    const {t, over, job} = this;
    if (over) return t(over.state === "done" ? "allDone" : "stoppedShort") + " · " + (over.name || t("unnamed"));
    if (!job?.progress) return "";
    const {percent, remaining} = job.progress;
    return percent + "%" + (remaining === null ? "" : " · " + timeLeft(t,remaining));
  }

  // ---- the note of the system ----
  get offered() {return known}

  async ask() {
    if (this.on) this.on = false;
    else {
      const answer = await Notification.requestPermission();
      this.on = answer === "granted";
      this.blocked = answer === "denied";
    }
    try {sessionStorage.setItem(KEY,this.on ? "1" : "")} catch {}
    this.changed();
  }

  tell(job) {
    if (!this.on || Notification.permission !== "granted" || (!document.hidden && document.hasFocus())) return;
    const {t} = this, name = job.name || t("unnamed");
    const note = new Notification(t("brand"),{tag:job.id, body:job.state === "done" ?
      t("noticeDone",{name, t:lasting(t,job.progress.elapsed)}) : t("noticeStopped",{name})});
    note.onclick = () => {
      window.focus();
      note.close();
      this.open(job.id);
    };
  }
}
