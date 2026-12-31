// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
// Times in words. `t` is the text of the chosen language.

// A place in a video of `total` seconds. A longer one is counted in minutes as well: 1:05.25.
export function moment(t, seconds, total, digits = 2) {
  const one = 10 ** digits, units = Math.round(seconds * one), rest = units % (60 * one) / one;
  if (total < 60) return t("secondsOnly", {s: (units / one).toFixed(digits)});
  return Math.floor(units / one / 60) + ":" + rest.toFixed(digits).padStart(digits ? digits + 3 : 2, "0");
}

// 7 min 55 s.
export function lasting(t, seconds) {
  const s = Math.round(seconds), m = Math.floor(s / 60), h = Math.floor(m / 60);
  if (h) return m % 60 ? t("hoursMinutes", {h, m: m % 60}) : t("hours", {h});
  return !m ? t("secondsOnly", {s}) : s % 60 ? t("minutesSeconds", {m, s: s % 60}) : t("minutes", {m});
}
export const roughly = (t, seconds) => lasting(t, Math.max(1, Math.round(seconds / 60)) * 60);
export const timeLeft = (t, seconds) => seconds < 50 ? t("almostDone") : t("timeLeft", {t: roughly(t, seconds)});

// 5:05 PM and 下午 5:05, but 오후 5시 5분 and 午後5時5分.
export function clockTime(t, language, date) {
  const parts = new Intl.DateTimeFormat(language, {hour: "numeric", minute: "numeric", hour12: true}).formatToParts(date);
  const m = date.getMinutes(), worded = ["ko", "ja"].includes(language);
  return t("clockTime", {period: parts.find(p => p.type === "dayPeriod")?.value ?? "", h: date.getHours() % 12 || 12,
    m: worded ? m : String(m).padStart(2, "0")});
}

// Quick and slow seconds of a conversion on this PC. `rate` in docs/local-api.md. null while it is not known.
// `hands`: what the fingers of each person take on top, also quick and slow.
export function takes(rate, frames, people = 1, hands = null) {
  if (!rate) return null;
  if (hands) return takes(rate, frames, people).map((seconds, i) => seconds + people * hands[i]);
  const part = ({fixed, frame}) => [0, 1].map(i => fixed[i] + frame[i] * frames);
  if (people < 2) return part(rate.one);
  const [group, person] = [part(rate.group), part(rate.person)];
  return group.map((seconds, i) => seconds + people * person[i]);
}
export function estimate(t, seconds, one = "estimateOne") {
  if (!seconds) return t("firstTime");
  const [quick, slow] = seconds, [a, b] = seconds.map(s => roughly(t, s));
  return slow - quick <= .2 * slow || a === b ? t(one, {t: roughly(t, (quick + slow) / 2)}) : t("estimateRange", {a, b});
}
