# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Durable, single-consumer queue with an optional local conversion backend."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path
import queue
import re
import secrets
import shutil
import tempfile
import threading
import time
from typing import Protocol

from .models import atomic_json, digest
from .paths import FRAME_BYTES, ROOT, job_bytes, remaining, work_root
from .transfer import Downloader, Limits, Problem, transfer
from .web_media import inspect_video, interval, number, prepare, preview_video, read, regular

# Load OpenCV and NumPy on startup. Their first native import can stall on
# Windows when it happens inside an HTTP thread while the launcher reads stdin.
try:
    from .scenes import scan
except (ImportError, OSError):
    scan = None

ID = re.compile(r"[0-9a-f]{32}")
KINDS = {"self_shot", "live_action", "game_capture", "other"}
OUTPUTS = {
    "motion": ("motion.fbx", "application/octet-stream"),
    "inplace": ("inplace.fbx", "application/octet-stream"),
    "contacts": ("contacts.json", "application/json"),
    "compare": ("compare.mp4", "video/mp4"),
}
ACTIVE = {"queued", "running", "canceling"}
ISSUES = {"cut", "occluded", "lost"}
WARNING_GROUPS = {
    "camera": {"camera_unreliable", "camera_moving", "root_path_unreliable", "depth_adjust_large"},
    "contact": {"contact_doubt", "no_ground_contact", "floor_degenerate", "ground_uneven"},
    "limb": {"ik_unreachable", "ik_skipped", "limb_unobserved"},
    "sides": {"lr_ambiguous", "lr_swap"},
    "tracking": {"outlier_span", "mask_suspect"},
    "turn": {"turn_jump", "turn_repaired"},
    "floor": {"floor_view"},
}


def space(root, frames):
    """Free and needed bytes for a clip, and the longest clip that fits right now."""
    free, temp = remaining(root), remaining(Path(tempfile.gettempdir()))
    fit = min((free - job_bytes(0)) // FRAME_BYTES, temp // FRAME_BYTES)
    return {"need": job_bytes(frames), "free": free, "temp_need": frames * FRAME_BYTES, "temp_free": temp,
            "max_frames": max(0, min(600, fit))}


def review_ranges(rows, n):
    """Expose bounded frame ranges, never arbitrary solver text or paths."""
    result = []
    rows = [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    # Keep camera and turn warnings visible even on very noisy clips.
    for row in sorted(rows, key=lambda item: item.get("code") not in ("turn_jump", "floor_view", "turn_repaired")):
        if not isinstance(row.get("code"), str):
            continue
        span = row.get("range")
        if not (isinstance(span, list) and len(span) == 2 and all(type(i) is int for i in span)
                and 0 <= span[0] <= span[1] < n):
            continue
        kind = next((k for k, codes in WARNING_GROUPS.items() if row["code"] in codes), "pose")
        item = {"kind": kind, "start": span[0], "end": span[1]}
        if item not in result:
            result.append(item)
            if len(result) == 32:
                break
    return result


def output_name(root, name):
    if name == "compare" and read(root, "verified.json").get("preview") == "sticks":
        return "sticks.mp4"
    return OUTPUTS[name][0]


class TrackingIssue(Problem):
    """A recoverable point in the prepared clip, indexed from zero."""

    def __init__(self, reason, frame):
        super().__init__(reason if reason in ISSUES else "lost", 422)
        self.frame = frame


def issue(reason, frame, frames):
    if isinstance(reason, str) and reason in ISSUES and type(frame) is int and 0 <= frame < frames:
        return {"kind": reason, "frame": frame}
    return None


class Backend(Protocol):
    """Trusted local implementation supplied at startup, never chosen by an HTTP request."""
    def process(self, stage: str, folder: Path, run: str, selection: dict, progress, cancel: threading.Event):
        """Track first, then produce results, draft.json, terms.txt and verified.json for this run."""


def fields(doc, required, optional=()):
    if not isinstance(doc, dict) or not set(required) <= doc.keys() <= set(required) | set(optional):
        raise Problem("fields")


def coordinates(pair):
    if not isinstance(pair, list) or len(pair) != 2 or not all(0 <= number(v) <= 1 for v in pair):
        raise Problem("point")
    return pair


def folder(parent, key):
    if not isinstance(key, str) or not ID.fullmatch(key):
        raise Problem("missing", 404)
    path = parent / key
    if path.is_symlink() or path.resolve() != path or not path.is_dir():
        raise Problem("missing", 404)
    return path


def owned_directory(path):
    path.mkdir(mode=0o700, exist_ok=True, parents=True)
    if not path.is_dir() or path.is_symlink() or path.resolve() != path:
        raise Problem("storage", 503)
    return path


def acquire(root):
    # Two launchers must never recover or dispatch the same queue concurrently.
    path = root / "dispatcher.lock"
    if path.is_symlink():
        raise Problem("storage", 503)
    lock = path.open("a+b")
    try:
        if not path.stat().st_size:
            lock.write(b"1")
            lock.flush()
        lock.seek(0)
        try:
            import msvcrt
        except ImportError:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        lock.close()
        raise OSError("queue busy") from None
    return lock


def erase_upload(path):
    # Dedicated staging names only. No traversal through user-supplied paths.
    for name in ("stream.part", "source.bin", "upload.json", "session.json"):
        (path / name).unlink(missing_ok=True)
    path.rmdir()


def rights_ok(root):
    try:
        data = read(root, "rights.json")
        return data["kind"] in KINDS and data["confirmed"] is True
    except (OSError, ValueError, KeyError, TypeError, Problem):
        return False


def verified(root, doc):
    from .m2.engine import export_gate

    clip = read(root, "clip.json")
    report = read(root, "verified.json")
    draft = read(root, "draft.json")
    if not (clip["sha256"] == doc["clip_hash"] == report["clip"] == digest(regular(root, "clip.mp4"))
            and report["run"] == doc["run"] and report["ok"] is True
            and draft["engine"]["license_snapshot"] == "terms.txt"
            and report["terms"] == digest(regular(root, "terms.txt"))
            and report["draft"] == digest(regular(root, "draft.json"))
            and export_gate(draft, root)[0]):
        raise Problem("unverified", 403)
    files = report["files"]
    if not isinstance(files, dict) or not files or not files.keys() <= OUTPUTS.keys():
        raise Problem("unverified", 403)
    return files


def verified_export(root, doc):
    """A renderer can be interrupted after both FBX files were published."""
    if doc.get("stage") != "preview" and doc.get("phase") != "preview":
        return False
    try:
        files = verified(root, doc)
        return all(digest(regular(root, OUTPUTS[key][0])) == files[key]
                   for key in ("motion", "inplace", "contacts"))
    except (ValueError, OSError, Problem, TypeError, KeyError):
        return False


class Sessions:
    def __init__(self, *, root=None, backend: Backend | None = None, limits=Limits()):
        root = (Path(root) if root else work_root() / "web-v1").resolve()
        if root.is_relative_to(ROOT):
            raise Problem("storage", 503)
        self.uploads = owned_directory(root / "incoming")
        self.jobs = owned_directory(root / "jobs")
        self.lease = acquire(root)
        self.backend, self.limits = backend, limits
        self.downloader = Downloader(limits)
        self.lock = threading.RLock()
        self.receiving = set()
        self.previewing = set()
        self.stop = threading.Event()
        self.pending = queue.Queue()
        self.active = {}
        self.clean(startup=True)
        for key in self.ids():
            try:
                data = self.get(key)
                if data["state"] in ACTIVE:
                    state = "done" if verified_export(folder(self.jobs, key), data) else "interrupted"
                    self.save(key, data, state=state, error="restart")
            except (Problem, KeyError, OSError, ValueError):
                continue
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def ids(self):
        return [p.name for p in self.jobs.iterdir() if ID.fullmatch(p.name)]

    def close(self):
        self.stop.set()
        with self.lock:
            for event in self.active.values():
                event.set()
        self.pending.put(None)
        self.worker.join()
        self.lease.close()

    def clean(self, startup=False):
        with self.lock:
            for p in self.uploads.iterdir():
                if not ID.fullmatch(p.name) or p.name in self.receiving:
                    continue
                try:
                    checked = folder(self.uploads, p.name)
                    stale = time.time() - checked.stat().st_mtime >= self.limits.expiry
                    if (checked / "upload.json").is_file():
                        try:
                            stale = stale or read(checked, "upload.json")["expires"] <= time.time()
                        except (ValueError, KeyError, TypeError, Problem):
                            stale = True
                    if stale or (startup and not (checked / "upload.json").is_file()):
                        erase_upload(checked)
                except (Problem, OSError):
                    continue

    def ingest(self, *, url=None, reader=None, length=None, deadline=None):
        with self.lock:
            if self.stop.is_set() or len(self.receiving) >= 2:
                raise Problem("busy", 429)
            key = secrets.token_hex(16)
            path = self.uploads / key
            path.mkdir(mode=0o700)
            self.receiving.add(key)
        ok = False
        try:
            temp = path / "stream.part"
            if reader is None:
                count = self.downloader.fetch(url, temp, self.stop)
            else:
                count = transfer(reader, temp, length, self.limits, deadline, self.stop)
            meta = inspect_video(temp, self.limits, self.stop)
            try:
                meta["scenes"] = scan(temp, meta, self.limits, self.stop) if scan is not None else []
            except (OSError, ValueError):
                meta["scenes"] = []
            except Problem as exc:
                if exc.code == "cancelled":
                    raise
                meta["scenes"] = []
            temp.replace(path / "source.bin")
            meta.update(bytes=count, expires=time.time() + self.limits.expiry)
            atomic_json(path / "upload.json", meta)
            ok = True
            return {"upload": key, **{k: meta[k] for k in ("bytes", "seconds", "width", "height", "fps", "expires", "scenes")}}
        finally:
            with self.lock:
                self.receiving.discard(key)
                if not ok:
                    erase_upload(path)

    def create(self, payload):
        fields(payload, ("upload", "start", "end"))
        with self.lock:
            key = payload["upload"]
            path = folder(self.uploads, key)
            if key in self.receiving:
                raise Problem("busy", 409)
            meta = read(path, "upload.json")
            if time.time() >= meta["expires"]:
                erase_upload(path)
                raise Problem("expired", 410)
            span = interval(meta, payload["start"], payload["end"])
            job_id = secrets.token_hex(16)
            doc = {"id": job_id, "state": "queued", "range": span, "stage": "prepare",
                   "done": 0, "total": 0, "created": time.time(), "error": None}
            atomic_json(path / "session.json", doc)
            path.rename(self.jobs / job_id)
            self.enqueue(job_id, doc, "prepare")
            return self.view(job_id)

    def get(self, key):
        data = read(folder(self.jobs, key), "session.json")
        if data.get("id") != key:
            raise Problem("missing", 404)
        return data

    def save(self, key, data, **changes):
        data.update(changes)
        atomic_json(folder(self.jobs, key) / "session.json", data)

    def view(self, key):
        with self.lock:
            data = self.get(key)
            root = folder(self.jobs, key)
            safe = {field: data.get(field) for field in ("id", "state", "stage", "range", "done", "total",
                                                         "error", "created", "frames", "fps", "width", "height")}
            meta = read(root, "upload.json")
            safe.update(seconds=meta["seconds"], source_fps=meta["fps"], source_rate=meta["rate"],
                        phase=data.get("phase"),
                        scenes=meta.get("scenes", []), memory=data.get("memory"), slow=data.get("slow", False),
                        trial=data.get("trial"),
                        issue=data.get("issue"), kind=None, views=[])
            safe["confirmed"] = rights_ok(root)
            if safe["confirmed"]:
                safe["kind"] = read(root, "rights.json")["kind"]
            safe["available"] = self.backend is not None
            if safe["frames"]:
                safe["space"] = space(root, safe["frames"])
            safe.update(files=[], warnings=[], preview=None)
            if data["state"] == "done":
                try:
                    files = verified(root, data)
                    report = read(root, "verified.json")
                    if report.get("preview") in ("rendered", "sticks", "missing"):
                        safe["preview"] = report["preview"]
                    safe["warnings"] = review_ranges(report.get("warnings"), data["frames"])
                    if "compare" in files:
                        safe["views"].append("compare")
                    if report.get("side"):
                        safe["views"].append("side")
                    warning = report.get("warning")
                    if isinstance(warning, dict):
                        safe["issue"] = issue(warning.get("kind"), warning.get("frame"), data["frames"])
                    if safe["confirmed"]:
                        safe["files"] = [name for name, sha in files.items()
                                         if digest(regular(root, output_name(root, name))) == sha]
                except (OSError, ValueError, TypeError, KeyError, Problem):
                    pass
            return safe

    def recent(self):
        items = []
        for key in self.ids():
            try:
                doc = self.get(key)
                items.append({k: doc[k] for k in ("id", "stage", "created", "state", "range")})
            except (Problem, ValueError, KeyError, OSError):
                continue
        return sorted(items, key=lambda item: item["created"], reverse=True)[:50]

    def enqueue(self, key, doc, stage):
        if self.stop.is_set() or key in self.active:
            raise Problem("busy", 409)
        if stage in ("track", "preview") and self.backend is None:
            raise Problem("backend_unavailable", 503)
        run = doc["run"] if stage == "preview" else secrets.token_hex(16)
        self.save(key, doc, state="queued", stage=stage, run=run,
                  error=None, done=0, total=0, phase=stage, issue=None, memory=None, slow=False)
        self.active[key] = threading.Event()
        self.pending.put((key, self.active[key]))

    def action(self, key, name, payload):
        with self.lock:
            doc = self.get(key)
            state, root = doc["state"], folder(self.jobs, key)
            if name == "delete":
                fields(payload, ("confirm",))
                if payload["confirm"] is not True:
                    raise Problem("confirm")
                if state in ACTIVE or key in self.active or key in self.previewing:
                    raise Problem("busy", 409)
                # folder() and get() verified the local directory, ID and session record.
                if root.parent != self.jobs or root.resolve() != root or root.is_symlink():
                    raise Problem("missing", 404)
                shutil.rmtree(root)
                return {"deleted": True}
            if name == "range":
                fields(payload, ("start", "end"))
                if state in ACTIVE or key in self.active or key in self.previewing:
                    raise Problem("busy", 409)
                span = interval(read(root, "upload.json"), **payload)
                for field in ("selection", "frames", "fps", "width", "height", "clip_hash", "trial", "trial_pending"):
                    doc.pop(field, None)
                doc["range"] = span
                (root / "rights.json").unlink(missing_ok=True)
                self.enqueue(key, doc, "prepare")
            elif name == "rights":
                fields(payload, ("kind", "confirmed"), ("note",))
                note = payload.get("note", "")
                if (not isinstance(payload["kind"], str) or payload["kind"] not in KINDS
                        or type(payload["confirmed"]) is not bool or not isinstance(note, str) or len(note) > 500):
                    raise Problem("rights")
                atomic_json(root / "rights.json", payload)
            elif name == "select":
                fields(payload, ("frame", "point"), ("exclude", "trial"))
                if type(payload.get("trial", False)) is not bool:
                    raise Problem("fields")
                if state not in {"needs_user", "failed", "canceled", "interrupted", "done"} or "frames" not in doc:
                    raise Problem("state", 409)
                n, excluded = payload["frame"], payload.get("exclude", [])
                if type(n) is not int or not 0 <= n < doc["frames"] or not isinstance(excluded, list) or len(excluded) > 8:
                    raise Problem("point")
                doc["selection"] = {"point": coordinates(payload["point"]), "frame": n,
                                    "exclude": [coordinates(x) for x in excluded]}
                stage = "track"
                if payload.get("trial") and doc["range"]["end"] - doc["range"]["start"] > 2:
                    if self.backend is None or key in self.previewing:
                        raise Problem("busy", 409)
                    # Align to source time, keeping the picked frame inside the test clip.
                    rate = doc["fps"]
                    offset = min(max(0, n - round(rate)), max(0, doc["frames"] - round(2 * rate)))
                    start = doc["range"]["start"] + offset / rate
                    doc["trial"] = doc["range"]
                    doc["trial_pending"] = True
                    doc["range"] = {"start": start, "end": min(start + 2, doc["range"]["end"])}
                    doc["selection"]["frame"] -= offset
                    for field in ("frames", "clip_hash"):
                        doc.pop(field, None)
                    (root / "rights.json").unlink(missing_ok=True)
                    stage = "prepare"
                self.enqueue(key, doc, stage)
            elif name == "render":
                fields(payload, ())
                if state != "done" or key in self.previewing:
                    raise Problem("state", 409)
                verified(root, doc)
                if read(root, "verified.json").get("preview") not in ("sticks", "missing"):
                    raise Problem("state", 409)
                self.enqueue(key, doc, "preview")
            elif name == "cancel":
                fields(payload, ())
                if state not in ("queued", "running") or key not in self.active:
                    raise Problem("state", 409)
                self.active[key].set()
                if state == "queued":
                    del self.active[key]
                stopped = "done" if doc["stage"] == "preview" else "canceled"
                self.save(key, doc, state=stopped if state == "queued" else "canceling")
            elif name == "resume":
                fields(payload, ())
                if state not in ("failed", "canceled", "interrupted"):
                    raise Problem("state", 409)
                self.enqueue(key, doc, "track" if "selection" in doc and doc.get("frames") else "prepare")
            else:
                raise Problem("missing", 404)
            return self.view(key)

    def _work(self):
        while (item := self.pending.get()) is not None:
            key, cancel = item
            try:
                # Claim the exact queued run before cancel/resume can replace its token.
                with self.lock:
                    if self.active.get(key) is not cancel:
                        continue
                    doc = self.get(key)
                    self.save(key, doc, state="running")
                result = self._run(key, doc, cancel) if not cancel.is_set() else {}
            except Exception as exc:
                reason = exc.code if isinstance(exc, Problem) else "processing"
                result = {"state": "failed", "error": reason}
                if isinstance(exc, TrackingIssue):
                    result["issue"] = issue(reason, exc.frame, doc.get("frames", 0))
            with self.lock:
                # Publish a terminal state and release its slot in the same transaction.
                self.active.pop(key, None)
                if cancel.is_set():
                    result = {"state": "interrupted" if self.stop.is_set() else "canceled", "error": None}
                try:
                    current = self.get(key)
                    if result.get("state") != "done" and verified_export(folder(self.jobs, key), current):
                        result["state"] = "done"
                    self.save(key, current, **result)
                except (ValueError, OSError, Problem, TypeError, KeyError):
                    pass

    def _run(self, key, doc, cancel):
        root = folder(self.jobs, key)
        if doc["stage"] == "prepare":
            clip = prepare(root, doc["range"], self.limits, cancel)
            prepared = {"clip_hash": clip["sha256"], **{k: clip[k] for k in ("width", "height", "fps", "frames")}}
            if not doc.get("trial_pending") or doc["selection"]["frame"] >= clip["frames"]:
                return {"state": "needs_user", "stage": "select", "trial_pending": False, **prepared}
            with self.lock:
                if cancel.is_set():
                    return {}
                self.save(key, doc, trial_pending=False, **prepared)
        if space(root, doc["frames"])["max_frames"] < doc["frames"]:
            raise Problem("disk", 507)
        if digest(regular(root, "clip.mp4")) != doc["clip_hash"]:
            raise Problem("clip_changed", 409)

        def progress(done, total, phase=None, *, memory=None, slow=False):
            with self.lock:
                if cancel.is_set():
                    raise Problem("cancelled", 409)
                phases = ("convert", "smooth", "verify", "preview") if stage == "convert" else (stage,)
                if phase is not None and phase not in phases:
                    raise Problem("progress")
                if type(done) is not int or type(total) is not int or not 0 <= done <= total <= doc["frames"]:
                    raise Problem("progress")
                if memory is not None:
                    doc["memory"] = memory
                self.save(key, doc, phase=phase or stage, done=done, total=total, slow=doc.get("slow", False) or slow)

        stages = ("preview",) if doc["stage"] == "preview" else ("track", "convert")
        for stage in stages:
            with self.lock:
                if cancel.is_set():
                    return {}
                self.save(key, doc, stage=stage, phase=stage, done=0, total=doc["frames"])
            self.backend.process(stage, root, doc["run"], doc["selection"], progress, cancel)
        if cancel.is_set():
            return {}
        files = verified(root, doc)
        for name, sha in files.items():
            if digest(regular(root, output_name(root, name))) != sha:
                raise Problem("unverified", 403)
        return {"state": "done", "done": doc["frames"], "total": doc["frames"]}

    def preview(self, key, payload):
        fields(payload, ("view",))
        view = payload["view"]
        if view not in ("clip", "compare", "side"):
            raise Problem("missing", 404)
        with self.lock:
            root, doc = folder(self.jobs, key), self.get(key)
            if key in self.previewing or len(self.previewing) >= 2:
                raise Problem("busy", 409)
            if "clip_hash" not in doc or (view != "clip" and doc["state"] != "done"):
                raise Problem("state", 409)
            try:
                if view == "clip":
                    wanted = doc["clip_hash"]
                    if read(root, "clip.json")["sha256"] != wanted:
                        raise Problem("unverified", 403)
                else:
                    outputs = verified(root, doc)
                    wanted = outputs["compare"] if view == "compare" else read(root, "verified.json")["side"]
                source = regular(root, output_name(root, view) if view == "compare" else view + ".mp4")
                if digest(source) != wanted:
                    raise Problem("unverified", 403)
            except (KeyError, TypeError, ValueError, OSError, Problem):
                raise Problem("unverified", 403) from None
            self.previewing.add(key)
        try:
            body = preview_video(source, self.limits, self.stop)
            with self.lock:
                if self.get(key)["run"] != doc["run"] or digest(source) != wanted:
                    raise Problem("state", 409)
            return body
        finally:
            with self.lock:
                self.previewing.discard(key)

    @contextmanager
    def download(self, key, name):
        # Verify on each request and send from the same file handle that was hashed.
        with self.lock:
            root, doc = folder(self.jobs, key), self.get(key)
            if not rights_ok(root):
                raise Problem("rights", 403)
            try:
                if name == "clip" and "clip_hash" in doc:
                    filename, mime = "clip.mp4", "video/mp4"
                    wanted = doc["clip_hash"]
                    if read(root, "clip.json")["sha256"] != wanted:
                        raise Problem("unverified", 403)
                elif name in OUTPUTS and doc["state"] == "done":
                    filename, mime = output_name(root, name), OUTPUTS[name][1]
                    wanted = verified(root, doc)[name]
                else:
                    raise Problem("missing", 404)
                stream = regular(root, filename).open("rb")
            except (KeyError, TypeError, ValueError, OSError, Problem):
                raise Problem("unavailable", 403) from None
        with stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != wanted:
                raise Problem("unverified", 403)
            # Hashing a large file allows other requests to revoke rights or start another run.
            with self.lock:
                current = self.get(key)
                if not rights_ok(root) or current.get("run") != doc["run"]:
                    raise Problem("unavailable", 403)
            size = stream.seek(0, 2)
            stream.seek(0)
            yield stream, size, mime, OUTPUTS[name][0] if name in OUTPUTS else filename
