// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
// The small steps of a conversion (`progress` in docs/local-api.md) as the waiting screen shows them.
import {groupOf} from "./stage.mjs";

// The words for what is being done now. Everything of several people is done, and only the ZIP is left: "packing".
export const doing = step => ({people_look: "look", people_open: "open_track", people_follow: "follow", people_crop: "crop",
  stage_export: "export", stage_preview: "preview"})[step] || step || "packing";
// Steps that belong together under one name.
export const parts = {look: "following", open_track: "following", follow: "following", recheck: "following",
  joints: "posing", open_body: "posing", pose: "posing", hands: "hands",
  smooth: "smoothing", face: "face", export: "making", preview: "drawing",
  people_look: "gathering", people_open: "gathering", people_follow: "gathering", people_crop: "gathering",
  stage: "staging", stage_export: "packing", stage_preview: "packing"};

export const stepOf = (progress, key, person) =>
  progress?.steps.find(s => s.key === key && (person === undefined || (s.person ?? null) === person));
// The one that runs, or the next while none does. Undefined once all of them are over.
export const stepNow = progress =>
  progress?.steps.find(s => s.state === "running") || progress?.steps.find(s => s.state === "waiting");

// How far a step is, 0 to 1. One without frames to count goes by its time, and is not full before it has ended.
export function share(step) {
  if (!step || step.state === "waiting") return 0;
  if (["done", "skipped"].includes(step.state)) return 1;
  if (step.total) return Math.min(1, step.done / step.total);
  return step.expected ? Math.min(.95, step.seconds / step.expected) : 0;
}

// How many frames are done, in frames of the clip: a few steps go through it twice (`per` in motion/steps.py).
export function counted(step, frames) {
  const turns = Math.max(1, Math.round(step.total / frames));
  return {done: Math.floor(step.done / turns), total: Math.round(step.total / turns)};
}

const middle = (frame, frames) => (frame + .5) / frames;

// Which frames of the clip are done: from the first to the last of `known`, which holds the places that were passed. The
// frame being worked on (`now`) is the edge. In shares of the clip, or null when there is nothing yet.
export function reached(known, now, frames) {
  const all = now === undefined ? known : [...known, now];
  if (!all.length) return null;
  const low = Math.min(...all), high = Math.max(...all);
  return [low === 0 ? 0 : middle(low, frames), high === frames - 1 ? 1 : middle(high, frames)];
}

// What the film shows of each person, in shares of the clip (see Film.draw). `seen` has what was found of them at the
// places of the film. Without it, as for a job of an older version, the film stays grey.
export function filmRows(job, seen = []) {
  const {progress, frames} = job, group = groupOf(job), now = progress?.now;
  const step = progress?.steps.find(s => s.state === "running");
  // Several people are looked for and followed together, and then each of them is converted.
  const [look, first] = ["look", "follow"].map(key => stepOf(progress, (group ? "people_" : "") + key));
  return Array.from({length: group?.count || 1}, (_, i) => {
    const person = group ? i + 1 : undefined, own = key => stepOf(progress, key, person);
    const part = (kind, of) => {
      const known = Object.keys(seen[i]?.[kind] || {}).map(Number);
      if (share(of) === 1) return known.length ? [0, 1] : null;
      return reached(known, of?.state === "running" ? now?.frame : undefined, frames);
    };
    const again = own("recheck"), mine = step && (step.person ?? person) === person;
    return {
      looked: share(look),
      color: part("outline", first),
      marks: part("marks", own("joints")),
      joints: part("joints", own("pose")),
      // A second look that was not needed is left out. Of several people the line has their own first one in it as well.
      again: group ? (share(own("follow")) + share(again)) / 2 : !again || again.state === "skipped" ? null : share(again),
      at: !mine ? null : doing(step.key) === "look" ? share(step) : now ? middle(now.frame, frames) : null,
      failed: group?.people[i].state === "failed"
    };
  });
}

// The cells behind the film: what is left once every frame has been worked on.
export function tail(job) {
  const cells = groupOf(job) ? {staging: ["stage"], packing: ["stage_export", "stage_preview"]} :
    {smoothing: ["smooth"], making: ["export"], drawing: ["preview"]};
  return Object.entries(cells).map(([name, keys]) => {
    const steps = keys.map(key => stepOf(job.progress, key));
    const full = steps.reduce((sum, step) => sum + share(step), 0) / steps.length;
    const fill = job.state === "done" ? 1 : name === "packing" ? Math.min(.95, full) : full;      // the ZIP comes last
    return {name, fill, state: fill === 1 ? "done" : fill || steps.some(s => s?.state === "running") ? "running" : "waiting"};
  });
}

// The place of the film that is closest to a frame.
export const closest = (places, frame) => places.reduce((best, at) => Math.abs(at - frame) < Math.abs(best - frame) ? at : best);

// What to show large: `{frame, people}`, "motion" for the finished motion over and over, or null to leave the picture as
// it is until there is something new. `film` has the places of the film and what was seen of everyone there.
export function picture(job, film) {
  const {progress, picked} = job, step = stepNow(progress);
  const mine = rows => rows.filter(({n}) => !step?.person || n === step.person);
  const pins = () => ({frame: picked?.frame || 0, people: mine((picked?.points || []).map((point, i) => ({n: i + 1, point})))});
  if (progress?.now) return progress.now;
  if (!progress) return pins();
  switch (step?.state === "waiting" ? "between" : doing(step?.key)) {
    case "look": return {frame: Math.max(0, (step.done || 1) - 1), people: []};
    case "open_track": return pins();
    case "crop": case "open_body": {                 // nothing is said about a frame here, so what is known is shown
      if (!film.places.length) return null;
      const frame = closest(film.places, (step.total ? step.done / step.total : 0) * job.frames);
      const people = mine(film.people).map(({n, outline, marks}) => ({n, outline: outline[frame], marks: marks[frame]}));
      return people.some(({outline, marks}) => outline || marks) ? {frame, people} : null;
    }
    case "between": case "follow": case "recheck": case "joints": case "pose": case "hands": case "face": return null;
    default: return "motion";
  }
}
