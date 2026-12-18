// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
"use strict";
const byId = id => document.getElementById(id);
const video = byId("video");
const language = byId("lang");
let url, copy, state;
function showClip() {
  const txt = copy[language.value];
  byId("clip").textContent = video.error ? txt.invalid : video.videoWidth && Number.isFinite(video.duration)
    ? video.videoWidth + " × " + video.videoHeight + " · " + video.duration.toFixed(2) + " s　" + txt.local : txt.local;
}
function draw() {
  const t = copy[language.value];
  document.documentElement.lang = language.value;
  document.querySelectorAll("[data-key]").forEach(el => { el.textContent = t[el.dataset.key]; });
  const prefix = state.os === "windows" ? "powershell -NoProfile -ExecutionPolicy Bypass -File .\\run.ps1 " : "sh run.sh ";
  for (const name of ["models", "doctor"]) byId(name).textContent = prefix + name;
  const g = state.gpu;
  byId("hardware").textContent = (g.name ? g.name + " · " + g.driver + " · CC " + g.capability +
    " · VRAM " + g.free + " / " + g.vram + " MiB · " : "") + "RAM " + state.ram + " GiB · " +
    t.names.disk + " " + state.work_gib + " / " + state.required_gib + " GiB";
  const list = byId("checks");
  list.replaceChildren();
  for (const [key, ok] of Object.entries(state.checks)) {
    const row = document.createElement("div");
    const title = document.createElement("dt");
    const description = document.createElement("dd");
    title.textContent = t.names[key];
    let help = t.help[key];
    if (key === "models" && Object.values(state.models).includes("damaged")) help = t.damaged;
    if (key === "access" && state.access in t.access) help = t.access[state.access];
    description.className = ok ? "ok" : ok === null ? "skip" : "";
    description.textContent = ok ? t.pass : ok === null ? t.skip : help;
    row.append(title, description);
    list.append(row);
  }
  showClip();
  document.dispatchEvent(new CustomEvent("language", {detail: t}));
}
async function main() {
  [copy, state] = await Promise.all(["copy", "status"].map(async key => {
    const response = await fetch("/" + key + ".json", {cache: "no-store"});
    if (!response.ok) throw Error();
    return response.json();
  }));
  const preferred = navigator.language.split("-")[0];
  language.value = preferred === "zh" ? "zh-Hant" : preferred in copy ? preferred : "en";
  language.addEventListener("change", draw);
  byId("link").addEventListener("input", () => {
    if (url) URL.revokeObjectURL(url);
    url = null;
  });
  byId("file").addEventListener("change", event => {
    const file = event.target.files[0];
    if (!file) return;
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(file);
    video.hidden = false;
    video.src = url;
    video.load();
  });
  for (const type of ["loadedmetadata", "error"]) video.addEventListener(type, showClip);
  window.addEventListener("pagehide", () => { if (url) URL.revokeObjectURL(url); });
  draw();
}
main().catch(() => { byId("clip").textContent = "Restart the local launcher and reload this page."; });
