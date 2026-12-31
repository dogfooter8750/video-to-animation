// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
export const active = job => ["queued", "running", "canceling"].includes(job?.state);
export const converting = job => active(job) && job.stage !== "prepare";       // not only cut out of its video
export const modes = ["ko", "en", "ja", "zh-Hant"];
export const maxPeople = 9;
export const palette = ["#e04d52", "#57b866", "#f5d147", "#9e70db", "#47c2db", "#f58fc2", "#9aa0a6", "#f0933b", "#a3b341"];

export function preferred(languages) {
  for (const code of languages) {
    const base = code.toLowerCase().split("-")[0];
    if (base === "zh") return "zh-Hant";
    if (modes.includes(base)) return base;
  }
  return "en";
}

// `settled`: the part of the video to convert was chosen, and what is left is who to follow.
export function screenFor(job, settled = false) {
  if (!job) return "opening";
  if (active(job)) return "progress";
  if (job.state === "needs_user") return settled ? "selection" : "range";
  return job.state === "done" ? "results" : "recover";
}

export function fit(width, height, imageWidth, imageHeight) {
  const scale = Math.min(width / imageWidth, height / imageHeight);
  return [imageWidth * scale, imageHeight * scale];
}

export const clamp = n => Math.max(0, Math.min(1, n));

export function move(point, direction, fast = false) {
  const step = fast ? .1 : .01;
  const [dx, dy] = {ArrowLeft: [-1,0], ArrowRight: [1,0], ArrowUp: [0,-1], ArrowDown: [0,1]}[direction];
  return [clamp(point[0] + dx * step), clamp(point[1] + dy * step)].map(x => +x.toFixed(4));
}

export function sampleFrames(count, slots) {
  const n = Math.min(count, slots);
  return Array.from({length:n}, (_, i) => Math.round(i * (count - 1) / Math.max(1, n - 1)));
}

export function canSave(job, name) {
  return job?.state === "done" && job.files.includes(name);
}

// Several people. A single pick keeps the original request, so older servers and tests see no change.
export const groupOf = job => (job?.group && job.group.count > 1 ? job.group : null);

export function request(selection, trial = false, unfound = [], fingers = false) {
  const {frame, points, exclude} = selection;
  // Picks converted although nobody was found there, and the fingers only when they are asked for.
  const marked = {...(unfound.length ? {unfound} : {}), ...(fingers ? {fingers} : {})};
  if (points.length > 1) return {frame, points, ...marked};
  const single = {frame, point: points[0], exclude, ...marked};
  return trial ? {...single, trial: true} : single;
}

// Distance in screen pixels, so a pin is as easy to hit on a phone as on a desktop.
export function nearest(points, point, size, radius = 18) {
  let best = -1, close = radius * radius;
  points.forEach((p, i) => {
    const d = ((p[0] - point[0]) * size[0]) ** 2 + ((p[1] - point[1]) * size[1]) ** 2;
    if (d <= close) [best, close] = [i, d];
  });
  return best;
}

export const inBox = (box, point) => point[0] >= box[0] && point[0] <= box[2] && point[1] >= box[1] && point[1] <= box[3];

// The picks with no found person around them. The margin is the one the conversion itself uses to decide that a click
// is on a person (CLICK_PAD in motion/m2/person_prompt.py).
export const unseen = (points, people) => points.flatMap((point, i) => people.some(({box: [left, top, right, bottom]}) => {
  const x = .08 * (right - left), y = .08 * (bottom - top);
  return inBox([left - x, top - y, right + x, bottom + y], point);
}) ? [] : [i]);

// The smallest box wins where boxes overlap, so a person in front stays reachable.
export function boxHit(people, point) {
  let best = -1, area = Infinity;
  people.forEach(({box}, i) => {
    const size = (box[2] - box[0]) * (box[3] - box[1]);
    if (inBox(box, point) && size < area) [best, area] = [i, size];
  });
  return best;
}

export function picks(points, point, {size, people = [], max = maxPeople}) {
  const pin = nearest(points, point, size);
  if (pin >= 0) return {points: points.filter((_, i) => i !== pin), change: "remove"};
  const box = boxHit(people, point);
  if (box >= 0) {
    const inside = points.findIndex(p => inBox(people[box].box, p));
    if (inside >= 0) return {points: points.filter((_, i) => i !== inside), change: "remove"};
    point = people[box].point;
  }
  return points.length >= max ? {points, change: "full"} : {points: [...points, point], change: "add"};
}

export function foundPeople(data, frame) {
  const unit = n => Number.isFinite(n) ? clamp(n) : null;
  const people = (Array.isArray(data?.people) ? data.people : []).slice(0, 24).flatMap(row => {
    const box = Array.isArray(row?.box) ? row.box.map(unit) : [];
    const point = Array.isArray(row?.point) ? row.point.map(unit) : [];
    return box.length === 4 && point.length === 2 && !box.includes(null) && !point.includes(null) &&
      box[2] > box[0] && box[3] > box[1] ? [{box, point}] : [];
  });
  return {frame: Number.isInteger(data?.frame) ? data.frame : frame, people};
}

// Free space is compared with the first person's need plus a smaller amount for each extra one.
export const groupNeed = (space, count) => space.need + Math.max(0, count - 1) * (space.per_person || 0);
export const groupShort = (space, count) => !!space && groupNeed(space, count) > space.free;

export function personWarnings(group, n) {
  return (group.warnings || []).filter(row => row.person === n);
}

// In how much of the clip a hand or the face was read. Only all of it is 100%, and only nothing is 0%.
export const readPercent = share => share <= 0 ? 0 : share >= 1 ? 100 : Math.max(1, Math.min(99, Math.round(share * 100)));
const readHands = ([left, right]) => ({left: readPercent(left), right: readPercent(right)});

// What a person's row in the table says of it: the keys of the words, and their numbers.
export const personRead = ({fingers, face}) => [...(fingers ? [["fingersShort", readHands(fingers)]] : []),
  ...(Number.isFinite(face) ? [["faceShort", {n: readPercent(face)}]] : [])];

// What stands over the files. Several people have their own shares in the table, so only the rest is said there.
export function resultRead(people, many) {
  const hands = people.map(person => person.fingers).filter(Boolean).map(readHands);
  const faces = people.map(person => person.face).filter(Number.isFinite).map(readPercent), said = [];
  if (hands.length && !many) said.push(["fingersRead", hands[0]]);
  if (hands.some(({left, right}) => left < 100 || right < 100)) said.push(["fingersFilled"]);
  if (faces.length && !faces.some(Boolean)) said.push(["faceNone"]);
  else {
    if (faces.length && !many) said.push(["faceRead", {n: faces[0]}]);
    if (faces.some(n => n > 0 && n < 100)) said.push(["faceFilled"]);
  }
  return said;
}

// The files of one of several people and the words on their buttons. There is a face only where one was read.
export const personFiles = (job, n) => [["motion", "motion"], ["inplace", "inplace"], ["contacts", "contactsShort"], ["face", "faceFile"]]
  .map(([name, label]) => ({name, label, file: `p${n}-${name}`})).filter(({name, file}) => name !== "face" || job.files.includes(file));

// The server names every file it gives: the video first, then what it is.
export function savedName(disposition) {
  return decodeURIComponent(/filename\*=UTF-8''([^;\s]+)/.exec(disposition)?.[1] || "");
}
