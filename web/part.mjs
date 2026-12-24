// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
// The part of the video that is converted: where its two ends can be, and the time line they are moved on.
const LONGEST = 20, MOST = 600;            // seconds and frames of one conversion
export const SHORTEST = .2;
export const WINDOW = 40;                  // seconds on the time line. Longer videos move under it

const between = (n, low, high) => Math.max(low, Math.min(high, n));
function rateOf(job) {
  const [top, bottom = 1] = job.source_rate.split("/").map(Number);
  return top > 60 * bottom ? [60, 1] : [top, bottom];
}
// The same expression as frame_count in motion/web_media.py, at the exact source rate. `half`: every second frame is
// left out, as prepare() does for a video that has each of them twice.
export function framesIn(job, start, end, half = false) {
  const [num, den] = rateOf(job);
  return Math.floor((end - start) * num / den / (half ? 2 : 1) + .501);
}
export const frameLength = job => {
  const [num, den] = rateOf(job);
  return den / num;
};
export const longest = job => Math.min(LONGEST, MOST * frameLength(job));

// The time of the nearest frame, and never past the end of the video.
export function onFrame(job, seconds, round = Math.round) {
  const [num, den] = rateOf(job);
  return between(round(seconds * num / den) * den / num, 0, job.seconds);
}

// A new range after one of its ends was moved to `to` or `start`. `moved` is that end: "l" or "r". Pulled too far apart,
// the other end comes along, so that the range stays as long as one conversion can be.
export function pulled(job, start, end, moved) {
  const least = Math.min(Math.max(SHORTEST, frameLength(job)), job.seconds);
  const most = longest(job), over = end - start > most + 1e-6;
  if (over) [start, end] = moved === "l" ? [start, start + most] : [end - most, end];
  if (end - start < least) [start, end] = moved === "l" ? [end - least, end] : [start, start + least];
  start = onFrame(job, between(start, 0, job.seconds - least));
  end = onFrame(job, between(end, least, job.seconds));
  if (end - start > most + 1e-6) {                              // both were rounded, away from each other
    if (moved === "l") end = onFrame(job, end - frameLength(job));
    else start = onFrame(job, start + frameLength(job));
  }
  return {start, end, over};
}

// The same part of the video, though the two were worked out in different ways.
export const sameRange = (job, a, b) => ["start", "end"].every(key => Math.abs(a[key] - b[key]) < frameLength(job) / 2);

export function shorterRange(job) {
  const {start, end} = job.range, frame = job.issue?.frame;
  // Inwards to the nearest frame, so that the one where tracking stopped stays out.
  if (frame === 0 && job.frames > 1) return {start: onFrame(job, start + 1 / job.fps, n => Math.ceil(n - 1e-4)), end};
  return {start, end: onFrame(job, start + (frame ? frame / job.fps : (end - start) / 2), n => Math.floor(n + 1e-4))};
}

// The seconds the time line shows: all of the video, or a part of a long one that holds `at`.
export function windowAt(total, at) {
  if (total <= WINDOW) return [0, total];
  const from = between(at - WINDOW / 2, 0, total - WINDOW);
  return [from, from + WINDOW];
}

// Where the time line has its numbers. One right beside the end of the video is left out.
export function ticks([from, to], total) {
  const step = [1, 2, 5, 10].find(s => (to - from) / s <= 8.5);
  const found = [];
  for (let t = Math.max(0, Math.ceil(from / step - 1e-6) * step); t <= to + 1e-6; t += step) found.push(t);
  const last = to > total - 1e-6;
  return [...found.filter(t => !last || (total - t) / (to - from) > .07), ...(last ? [total] : [])];
}
