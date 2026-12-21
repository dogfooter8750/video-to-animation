// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
export const phases = ["prepare", "track", "convert", "smooth", "verify", "preview"];
export const active = job => ["queued", "running", "canceling"].includes(job?.state);
export const modes = ["ko", "en", "ja", "zh-Hant"];

export function preferred(languages) {
  for (const code of languages) {
    const base = code.toLowerCase().split("-")[0];
    if (base === "zh") return "zh-Hant";
    if (modes.includes(base)) return base;
  }
  return "en";
}

export function screenFor(job) {
  if (!job) return "opening";
  if (active(job)) return "progress";
  if (job.state === "needs_user") return "selection";
  return job.state === "done" ? "results" : "recover";
}

export function rangeInfo(job, from, to) {
  const start = Number(from), end = Number(to);
  const length = end - start;
  // The same expression as frame_count in motion/web_media.py, at the exact source rate.
  const [top, bottom = 1] = job.source_rate.split("/").map(Number);
  const [num, den] = top > 60 * bottom ? [60, 1] : [top, bottom];
  const frames = Math.floor(length * num / den + .501);
  const valid = from !== "" && to !== "" && Number.isFinite(frames) &&
    start >= 0 && end <= job.seconds + .001 && length > 0 && length <= 20 + 1e-6 && frames >= 1 && frames <= 600;
  return {valid, start, end, frames, length, changed: start !== job.range.start || end !== job.range.end};
}

export function shorterRange(job) {
  let {start, end} = job.range;
  const frame = job.issue?.frame;
  if (frame === 0 && job.frames > 1) start += 1 / job.fps;
  else end = start + (frame ? frame / job.fps : (end - start) / 2);
  return {start:+start.toFixed(6), end:+end.toFixed(6)};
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
  return job?.state === "done" && job.confirmed === true && job.files.includes(name);
}
