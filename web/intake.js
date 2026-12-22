// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
import {downloadName} from "./stage.mjs";

// Only this module sends user input. The browser never fetches pasted links.
async function response(path, data) {
  const file = data instanceof File;
  const options = data === undefined ? {} : {
    method: "POST",
    headers: {"X-VTA-Request":"1", "Content-Type": file ? "application/octet-stream" : "application/json"},
    body: file ? data : JSON.stringify(data)
  };
  const res = await fetch(path, {...options, cache:"no-store"}).catch(async () => {
    // A refused upload can also break the connection. Only a server that does not answer at all is gone.
    await fetch("/status.json", {cache:"no-store"}).catch(() => {throw Error("offline")});
    throw Error("request");
  });
  if (!res.ok) {
    const reason = await res.json().catch(() => ({}));
    throw Error(reason.error || "request");
  }
  return res;
}

export const json = async (path, data) => (await response(path, data)).json();
export const jobs = "/api/jobs";
export const jobPath = (job, route) => jobs + "/" + job.id + (route ? "/" + route : "");

export async function createJob(input) {
  const file = input instanceof File;
  if (file && input.size > 512 * 1024 ** 2) throw Error("too_large");
  const info = await json(file ? "/api/uploads" : "/api/links", file ? input : {url:input});
  const range = info.scenes?.[0] || {start:0, end:Math.min(5, info.seconds)};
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
  link.download = downloadName(name);
  link.href = url;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
