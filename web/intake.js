// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
import {savedName} from "./stage.mjs";

// Only this module sends user input. The browser never fetches pasted links.
// A refused upload can also break the connection. Only a server that does not answer at all is gone.
async function broken() {
  await fetch("/status.json", {cache:"no-store"}).catch(() => {throw Error("offline")});
  throw Error("request");
}

// fetch cannot say how far a copy has gone, so a file goes with XMLHttpRequest.
function upload(file, {progress, signal} = {}) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/api/uploads");
    request.setRequestHeader("X-VTA-Request", "1");
    request.setRequestHeader("Content-Type", "application/octet-stream");
    // A header holds only ASCII. Windows allows half a character in a name, and that cannot be written this way.
    try {request.setRequestHeader("X-VTA-Name", encodeURIComponent(file.name))} catch {}
    request.upload.onprogress = e => {if (e.lengthComputable) progress?.(e.loaded, e.total)};
    request.upload.onload = () => progress?.(file.size, file.size);
    request.onload = () => {
      try {
        const body = JSON.parse(request.responseText);
        if (request.status >= 200 && request.status < 300) resolve(body);
        else reject(Error(body.error || "request"));
      } catch {reject(Error("request"))}
    };
    request.onerror = () => broken().catch(reject);
    request.onabort = () => reject(Error("aborted"));
    signal?.addEventListener("abort", () => request.abort(), {once:true});
    request.send(file);
  });
}

async function response(path, data) {
  const options = data === undefined ? {} : {
    method: "POST",
    headers: {"X-VTA-Request":"1", "Content-Type":"application/json"},
    body: JSON.stringify(data)
  };
  const res = await fetch(path, {...options, cache:"no-store"}).catch(broken);
  if (!res.ok) {
    const reason = await res.json().catch(() => ({}));
    throw Error(reason.error || "request");
  }
  return res;
}

export const json = async (path, data) => (await response(path, data)).json();
export const jobs = "/api/jobs";
export const jobPath = (job, route) => jobs + "/" + job.id + (route ? "/" + route : "");
export const jobFile = async (job, name) => (await response(jobPath(job, "files/" + name))).blob();
export const example = async () => (await response("/example.mp4")).blob();

// options: progress(sent, total) and an abort signal, both for the copy of a file.
export async function createJob(input, options) {
  const file = input instanceof File;
  if (file && input.size > 512 * 1024 ** 2) throw Error("too_large");
  const info = file ? await upload(input, options) : await json("/api/links", {url:input});
  // A picture can start after its sound. The boxes for the range have two decimals.
  const start = Math.ceil(info.begins * 100) / 100;
  const range = info.scenes?.[0] || {start, end:Math.min(start + 5, info.seconds)};
  return json(jobs, {upload:info.upload, ...range});
}

export async function proxy(job, view) {
  const res = await response(jobPath(job, "preview"), {view});
  if (res.headers.get("Content-Type") !== "video/mp4") throw Error("preview");
  return res.blob();
}

export async function download(job, name) {
  const res = await response(jobPath(job, "files/" + name));
  const url = URL.createObjectURL(await res.blob());
  const link = document.createElement("a");
  link.download = savedName(res.headers.get("Content-Disposition"));
  link.href = url;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
