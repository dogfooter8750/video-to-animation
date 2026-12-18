// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
"use strict";
(() => {
  const el = id => document.getElementById(id);
  let text, upload, job, busy = false, label, detail = "";
  function render() {
    if (!text) return;
    el("upload").disabled = busy || !el("file").files.length;
    el("file").disabled = el("link").disabled = el("fetchLink").disabled = el("cut").disabled = busy;
    el("from").disabled = el("to").disabled = busy;
    el("interval").hidden = !upload;
    el("stop").hidden = !(job && busy);
    el("resume").hidden = !(job && !busy && ["failed", "interrupted", "canceled"].includes(job.state));
    el("message").textContent = label ? text[label] + detail : "";
  }
  function clear() {
    upload = job = label = null;
    detail = "";
    render();
  }
  document.addEventListener("language", event => { text = event.detail; render(); });
  el("file").addEventListener("change", () => { clear(); el("link").value = ""; });
  el("link").addEventListener("input", () => {
    el("file").value = "";
    el("video").hidden = true;
    el("video").removeAttribute("src");
    el("video").load();
    el("clip").textContent = "";
    clear();
  });
  async function call(path, data) {
    const file = data instanceof File;
    const options = data === undefined ? {} : {
      method: "POST",
      headers: {"X-VTA-Request": "1", "Content-Type": file ? "application/octet-stream" : "application/json"},
      body: file ? data : JSON.stringify(data)
    };
    const response = await fetch("/api/" + path, {...options, cache: "no-store"});
    const result = await response.json();
    if (!response.ok) throw Error(result.error);
    return result;
  }
  async function act(fn) {
    if (busy) return;
    busy = true;
    label = "preparing";
    detail = "";
    render();
    try {
      await fn();
    } catch (err) {
      label = ({"range":"shorter", "expired":"again", "disk":"space", "too_large":"limits",
                "duration":"limits", "tools":"tools", "url":"direct", "address":"direct",
                "playlist":"direct", "timeout":"again"})[err.message] || "failed";
    } finally {
      busy = false;
      render();
    }
  }
  function receive(remote) {
    clear();
    act(async () => {
      upload = remote ? await call("links", {url: el("link").value.trim()}) :
        await call("uploads", el("file").files[0]);
      el("from").value = 0;
      el("to").value = Math.min(upload.seconds, 5);
      el("to").max = upload.seconds;
      label = "segment";
      detail = "  " + upload.seconds.toFixed(2) + " s · " + upload.fps.toFixed(2) + " fps";
    });
  }
  async function monitor() {
    render();
    while (["running", "queued", "canceling"].includes(job.state)) {
      await new Promise(resolve => setTimeout(resolve, 400));
      job = await call("jobs/" + job.id);
    }
    label = job.state === "needs_user" ? "readyClip" : job.state === "canceled" ? "stopped" : "failed";
  }
  el("upload").onclick = () => receive(false);
  el("fetchLink").onclick = () => receive(true);
  el("cut").onclick = () => act(async () => {
    job = await call("jobs", {upload: upload.upload, start: el("from").valueAsNumber, end: el("to").valueAsNumber});
    upload = null;
    await monitor();
  });
  el("stop").onclick = async () => {
    try { await call("jobs/" + job.id + "/cancel", {}); } catch { /* The next poll reads the final state. */ }
  };
  el("resume").onclick = () => act(async () => {
    job = await call("jobs/" + job.id + "/resume", {});
    await monitor();
  });
})();
