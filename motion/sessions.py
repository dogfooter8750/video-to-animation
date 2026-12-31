# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Durable, single-consumer queue with an optional local conversion backend."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import io
import json
from pathlib import Path
import platform
import queue
import re
import secrets
import shutil
import tempfile
import threading
import time
from typing import Protocol

from . import awake, names, shapes, steps
from .doctor import gpu_info
from .models import atomic_json, digest
from .group import MAX_PEOPLE
from .paths import (FRAME_BYTES, ROOT, VERSION, AlreadyRunning, job_bytes, person_bytes, remaining, replace_file,
                    work_root)
from .transfer import Downloader, Limits, Problem, transfer
from .web_media import (OVERVIEW, STRIP, inspect_video, interval, number, overview, prepare, preview_video, read,
                        regular, strip, strip_shape, thumbnail)

# Load OpenCV and NumPy on startup. Their first native import can stall on
# Windows when it happens inside an HTTP thread while the launcher reads stdin.
try:
    from .scenes import scan
except (ImportError, OSError):
    scan = None

ID = re.compile(r"[0-9a-f]{32}")
OUTPUTS = {
    "motion": ("motion.fbx", "application/octet-stream"),
    "inplace": ("inplace.fbx", "application/octet-stream"),
    "contacts": ("contacts.json", "application/json"),
    "face": ("face.csv", "text/csv"),                # only when a face was read
    "compare": ("compare.mp4", "video/mp4"),
}
# Several people: one FBX with everyone, and one ZIP of every file. A one person job never has these.
STAGE_OUTPUTS = {
    "stage": ("stage.fbx", "application/octet-stream"),
    "all": ("all.zip", "application/zip"),
}
KNOWN = {**OUTPUTS, **STAGE_OUTPUTS}
SAVED = {"compare": "compare.mp4", "all": "people.zip"}      # what the user gets, where that is not the file's own name
PERSON_FILE = re.compile(r"p([1-9])-(motion|inplace|contacts|face)")
MIN_GAP = 0.02   # picked points closer than this (share of the frame) are one person clicked twice
ACTIVE = {"queued", "running", "canceling"}
FILMED = {"joints": "marked", "pose": "posed"}       # steps that go through one person at a time, and what they count
HANDED_OVER = object()   # the preparing thread passed the job on to the conversions; it is not finished
NEAR, WHOLE = 3, .8                                # see joined
ISSUES = {"cut", "occluded", "lost", "nobody"}     # nobody: lost or hidden, and the click never found a person
# "Nobody was there" is only said when tracking lost the spot this close to the picked frame. In the check of
# 2026-12-22 the clips with no one on them lost it 0 and 4 frames away; a person who was followed first, 106 away.
NOBODY_NEAR = 10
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
            "max_frames": max(0, min(600, fit)), "per_person": person_bytes(frames)}


def joined(rows, n):
    """`(what, start, end)` rows with those of one sort put together when they overlap or are NEAR frames apart.

    Five places to look at that all lie inside each other are one place. `whole` marks one that is most of the clip."""
    found = {}
    for what, start, end in sorted(rows, key=lambda row: row[1:]):
        spans = found.setdefault(what, [])
        if spans and start - spans[-1]["end"] <= NEAR:
            spans[-1]["end"] = max(spans[-1]["end"], end)
        else:
            spans.append({"start": start, "end": end})
    return [(what, {**span, **({"whole": True} if span["end"] - span["start"] + 1 > WHOLE * n else {})})
            for what, spans in found.items() for span in spans]


def review_ranges(rows, n):
    """Expose bounded frame ranges, never arbitrary solver text or paths."""
    spans = []
    for row in rows if isinstance(rows, list) else []:
        span = row.get("range") if isinstance(row, dict) and isinstance(row.get("code"), str) else None
        if (isinstance(span, list) and len(span) == 2 and all(type(i) is int for i in span)
                and 0 <= span[0] <= span[1] < n):
            spans.append((next((k for k, codes in WARNING_GROUPS.items() if row["code"] in codes), "pose"), *span))
    # Keep camera and turn warnings visible even on very noisy clips.
    result = [{"kind": kind, **span} for kind, span in joined(spans, n)]
    return sorted(result, key=lambda row: (row["kind"] not in ("turn", "floor"), row["start"], row["end"]))[:32]


def output_name(root, name):
    if name == "compare" and read(root, "verified.json").get("preview") == "sticks":
        return "sticks.mp4"
    return KNOWN[name][0]


class TrackingIssue(Problem):
    """A recoverable point in the prepared clip, indexed from zero."""

    def __init__(self, reason, frame, near=None):
        super().__init__(reason if reason in ISSUES else "lost", 422)
        self.frame, self.near = frame, near


def hands_of(doc):
    """How many frames of each person have their hands read in this job."""
    return len(steps.hand_frames(doc["frames"], doc["fps"])) if doc["selection"].get("fingers") else 0


def missed_at_once(near, frame, picked):
    """Did tracking lose the spot close to the picked frame? `near` is the distance it reports, when it does."""
    return (near if near is not None else abs(frame - picked)) <= NOBODY_NEAR


def unfound_numbers(value, count):
    """The picks nobody was found at, when the user converts them all the same: numbers from 1."""
    if (not isinstance(value, list) or not all(type(n) is int and 1 <= n <= count for n in value)
            or len(set(value)) != len(value)):
        raise Problem("point")
    return sorted(value)


# The fields of a stage record that go into the log. The worker keeps no messages or paths in them.
REPORTED = ("error", "exit", "failure", "trace", "frame", "wall_s", "compute_s", "precision", "torch",
            "allocated_mib", "reserved_mib", "peak_ram_mib", "free_before_mib", "free_after_mib", "shared_slow",
            "hands_read", "face_read")


def issue(reason, frame, frames):
    if isinstance(reason, str) and reason in ISSUES and type(frame) is int and 0 <= frame < frames:
        return {"kind": reason, "frame": frame}
    return None


class Backend(Protocol):
    """Trusted local implementation supplied at startup, never chosen by an HTTP request."""
    def process(self, stage: str, folder: Path, run: str, selection: dict, progress, cancel: threading.Event):
        """Track first, then produce results, draft.json, terms.txt and verified.json for this run.

        A backend may also have `ahead`: a conversion is likely to follow, so it can read what its models need. `rest` ends
        that, and `with quiet():` holds it during a step that someone waits for."""


def fields(doc, required, optional=()):
    if not isinstance(doc, dict) or not set(required) <= doc.keys() <= set(required) | set(optional):
        raise Problem("fields")


def with_fingers(selection, payload):
    """The selection, which has the field only when fingers are on: tracking and the poses are the same without."""
    if type(payload.get("fingers", False)) is not bool:
        raise Problem("fields")
    return {**selection, "fingers": True} if payload.get("fingers") else selection


def share(value):
    return value if type(value) in (int, float) and 0 <= value <= 1 else None


def hand_shares(value):
    """In how much of a clip the left and the right hand were read, or None."""
    return value if isinstance(value, list) and len(value) == 2 and None not in map(share, value) else None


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


ADDRESS = "address.txt"          # where the running server answers, for the next start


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
        try:
            address = (root / ADDRESS).read_text(encoding="ascii")
        except (OSError, ValueError):
            address = ""
        # Only a local address is shown or opened, whatever the file says.
        raise AlreadyRunning(address if re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}/", address) else None) from None
    return lock


def erase_upload(path):
    # Dedicated staging names only. No traversal through user-supplied paths.
    for name in ("stream.part", "source.bin", "upload.json", "session.json", STRIP, OVERVIEW, "strip.part"):
        (path / name).unlink(missing_ok=True)
    for scene in path.glob("scene-*"):            # of a scan that ended with the program, before it could tidy up
        for name in ("frames.gray", STRIP, OVERVIEW):
            (scene / name).unlink(missing_ok=True)
        scene.rmdir()
    path.rmdir()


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
    if not isinstance(files, dict) or not files or not files.keys() <= KNOWN.keys():
        raise Problem("unverified", 403)
    return files


def verified_export(root, doc):
    """A renderer can be interrupted after both FBX files were published."""
    if doc.get("stage") != "preview" and doc.get("phase") != "preview":
        return False
    try:
        files = verified(root, doc)
        return all(digest(regular(root, OUTPUTS[key][0])) == files[key]
                   for key in ("motion", "inplace", "contacts", *(["face"] if "face" in files else [])))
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
        self.address_file = root / ADDRESS
        self.address_file.unlink(missing_ok=True)      # left by a server that did not close
        self.backend, self.limits = backend, limits
        self.ahead, self.rest = (getattr(backend, name, lambda: None) for name in ("ahead", "rest"))
        self.quiet = getattr(backend, "quiet", nullcontext)
        self.downloader = Downloader(limits)
        self.lock = threading.RLock()
        self.receiving = set()
        self.previewing = set()
        self.finding = {}                         # job -> what ends its search
        self.surveying = {}                       # job -> what ends the making of its overview, and what says it is over
        self.showing = {}                         # job -> its step and what is seen in the frame being worked on
        self.unwritten = {}                       # job -> how it ended, while the disk has no room for that
        self.digests = {}
        self.thumbing = threading.Lock()          # one small picture at a time, and none while a job is deleted
        self.stop = threading.Event()
        # Cutting a range needs only FFmpeg, so it has its own queue and never waits behind a conversion.
        # Tracking, conversion and previews stay in one queue: they share the GPU, one job at a time.
        self.pending = queue.Queue()
        self.preparing = queue.Queue()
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
        self.workers = [threading.Thread(target=self._work, args=(jobs,), daemon=True)
                        for jobs in (self.pending, self.preparing)]
        for worker in self.workers:
            worker.start()

    def announce(self, url):
        self.address_file.write_text(url, encoding="ascii")

    def ids(self):
        return [p.name for p in self.jobs.iterdir() if ID.fullmatch(p.name)]

    def halt(self):
        """Take no more work and end what runs, a search too: its request stays open until it is over."""
        self.stop.set()
        with self.lock:
            for event in (*self.active.values(), *self.finding.values(), *(end for end, _ in self.surveying.values())):
                event.set()
        self.rest()

    def close(self):
        self.halt()
        for jobs in (self.preparing, self.pending):
            jobs.put(None)
        for worker in self.workers:
            worker.join()
        self.address_file.unlink(missing_ok=True)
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

    def ingest(self, *, url=None, reader=None, length=None, deadline=None, name=None):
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
                name = names.from_url(url)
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
            if not (path / STRIP).is_file():      # the scan ran out of time, or OpenCV cannot be loaded
                try:
                    strip(temp, path / STRIP, meta, self.limits, self.stop)
                except (OSError, Problem):
                    pass                          # the time line works without pictures
            temp.replace(path / "source.bin")
            meta.update(bytes=count, expires=time.time() + self.limits.expiry, name=name)
            atomic_json(path / "upload.json", meta)
            ok = True
            return {"upload": key, "name": name, "begins": meta.get("begins", 0), "rate": steps.rate(steps.runs()),
                    **{k: meta[k] for k in ("bytes", "seconds", "width", "height", "fps", "expires", "scenes")}}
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
            doc = {"id": job_id, "name": meta.get("name"), "state": "queued", "range": span, "stage": "prepare",
                   "done": 0, "total": 0, "created": time.time(), "error": None}
            atomic_json(path / "session.json", doc)
            replace_file(path, self.jobs / job_id)    # a virus scanner may still read the new video
            self.enqueue(job_id, doc, "prepare")
            return self.view(job_id)

    def get(self, key):
        data = read(folder(self.jobs, key), "session.json")
        if data.get("id") != key:
            raise Problem("missing", 404)
        return data | self.unwritten.get(key, {})

    def save(self, key, data, **changes):
        data.update(changes)
        atomic_json(folder(self.jobs, key) / "session.json", data)
        self.unwritten.pop(key, None)

    def view(self, key):
        with self.lock:
            data = self.get(key)
            root = folder(self.jobs, key)
            safe = {field: data.get(field) for field in ("id", "name", "state", "stage", "range", "done", "total",
                                                         "error", "created", "frames", "fps", "width", "height")}
            meta = read(root, "upload.json")
            safe.update(seconds=meta["seconds"], source_fps=meta["fps"], source_rate=meta["rate"],
                        phase=data.get("phase"), halved=data.get("halved", False),
                        scenes=meta.get("scenes", []), strip=strip_shape(meta), overview=(root / OVERVIEW).is_file(),
                        memory=data.get("memory"), slow=data.get("slow", False),
                        trial=data.get("trial"), progress=steps.show(data, awake.now()),
                        issue=data.get("issue"), unfound=data.get("unfound") or [], views=[])
            picked = data.get("selection")
            safe["picked"] = picked and {"frame": picked["frame"], "points": picked.get("points") or [picked["point"]],
                                         **({"fingers": True} if picked.get("fingers") else {})}
            if safe["progress"]:
                step, now = self.showing.get(key, (None, None))
                film = data.get("film") or {}
                safe["progress"].update(now=now if step == safe["progress"]["step"] else None, film={
                    "followed": film.get("followed", 0), **{k: sum(film.get(k, {}).values()) for k in FILMED.values()}})
            safe["available"] = self.backend is not None
            known = [] if data["state"] in ACTIVE else steps.runs()
            safe.update(rate=steps.rate(known), estimate=None)
            if safe["frames"]:
                safe["space"] = space(root, safe["frames"])
                safe["estimate"] = steps.estimate(safe["frames"], known, len(steps.hand_frames(safe["frames"], safe["fps"])))
            safe.update(files=[], warnings=[], preview=None, group=None, fingers=None, face=None)
            group = data.get("group")
            if group:
                safe["group"] = self.group_view(root, data, group)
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
                    safe["fingers"], safe["face"] = hand_shares(report.get("fingers")), share(report.get("face"))
                    warning = report.get("warning")
                    if isinstance(warning, dict):
                        safe["issue"] = issue(warning.get("kind"), warning.get("frame"), data["frames"])
                    safe["files"] = [name for name, sha in files.items()
                                     if self.hashed(regular(root, output_name(root, name))) == sha]
                    if group and isinstance(report.get("group"), dict):
                        names = self.person_files(root, report["group"])
                        safe["files"] += [f"p{n}-{key}" for n, key in names]
                        hands, faces = (report["group"].get(name) for name in ("fingers", "face"))
                        for row in safe["group"]["people"]:
                            row["files"] = [key for n, key in names if n == row["n"]]
                            row["fingers"] = isinstance(hands, dict) and hand_shares(hands.get(str(row["n"]))) or None
                            row["face"] = share(faces.get(str(row["n"]))) if isinstance(faces, dict) else None
                except (OSError, ValueError, TypeError, KeyError, Problem):
                    pass
            return safe

    def hashed(self, path):
        """A file's digest, reused while its size and modification time are unchanged (a ZIP is hashed on every poll otherwise)."""
        info = path.stat()
        mark = (str(path), info.st_size, info.st_mtime_ns)
        if mark not in self.digests:
            if len(self.digests) > 256:
                self.digests.clear()
            self.digests[mark] = digest(path)
        return self.digests[mark]

    def person_files(self, root, report):
        """`(person number, kind)` of every per-person file that still matches the record that was verified."""
        from .group import flow, layout
        found = []
        for number, row in report["people"].items():
            for key, name in flow.files_of(row).items():
                folder = layout.person_dir(root, int(number) - 1)
                if self.hashed(regular(folder, name)) == row[key]:
                    found.append((int(number), key))
        return found

    def group_view(self, root, data, group):
        from .group import flow
        return {"count": group["count"], "step": group["step"], "current": group["current"], "points": group["points"],
                "frame": data["selection"]["frame"],
                "people": [{"n": p["n"], "state": p["state"], "error": p["error"], "frame": p["frame"], "files": [],
                            "fingers": None, "face": None}
                           for p in group["people"]],
                "warnings": [{"kind": kind, "person": person, **span} for (kind, person), span in joined(
                    [((w["kind"], w["person"]), w["start"], w["end"]) for w in group.get("warnings", [])], data["frames"])][:64],
                "failed": [p["n"] for p in group["people"] if p["state"] == "failed"],
                "retryable": flow.retryable(root, group)}

    def recent(self):
        items = []
        for key in self.ids():
            try:
                doc = self.get(key)
                shown, done = steps.show(doc, awake.now()), doc["state"] == "done"
                items.append({**{k: doc[k] for k in ("id", "stage", "created", "state", "range")},
                              "name": doc.get("name"), "thumb": "clip_hash" in doc,
                              "mannequin": bool(self.rendered(folder(self.jobs, key), doc)),
                              "people": (doc.get("group") or {}).get("count", 1) if "selection" in doc else 0,
                              "percent": shown["percent"] if shown and doc["state"] in ACTIVE else None,
                              "took": shown["elapsed"] if shown and done else None})
            except (Problem, ValueError, KeyError, OSError):
                continue
        return sorted(items, key=lambda item: item["created"], reverse=True)[:50]

    def rendered(self, root, doc):
        """The digest of the comparison video when the mannequin is on it. A preview of stick figures has none."""
        try:
            report = read(root, "verified.json") if doc["state"] == "done" else {}
            return report["files"]["compare"] if report.get("preview") == "rendered" else None
        except (Problem, ValueError, KeyError, TypeError, OSError):
            return None

    def enqueue(self, key, doc, stage, goes_on=False):
        if self.stop.is_set() or key in self.active:
            raise Problem("busy", 409)
        if stage in ("track", "preview") and self.backend is None:
            raise Problem("backend_unavailable", 503)
        if key in self.finding:
            self.finding[key].set()               # the page waits a few seconds for a search, then starts without it
        run = doc["run"] if stage == "preview" else secrets.token_hex(16)
        if stage != "preview":
            before = doc.get("steps") or doc.get("before")       # without a turn since, it is the run before that one
            for field in ("steps", "before", "began", "ended", "took"):
                doc.pop(field, None)
            if goes_on and before:
                doc["before"] = before
        self.save(key, doc, state="queued", stage=stage, run=run,
                  error=None, done=0, total=0, phase=stage, issue=None, memory=None, slow=False)
        if stage == "prepare" and not self.active:
            self.ahead()                          # a conversion is likely to follow
        self.active[key] = threading.Event()
        (self.preparing if stage == "prepare" else self.pending).put((key, self.active[key]))

    def action(self, key, name, payload):
        with self.lock:
            doc = self.get(key)
            state, root = doc["state"], folder(self.jobs, key)
            if name == "delete":
                fields(payload, ("confirm",))
                if payload["confirm"] is not True:
                    raise Problem("confirm")
                if state in ACTIVE or key in self.active or key in self.previewing or key in self.finding:
                    raise Problem("busy", 409)
                # folder() and get() verified the local directory, ID and session record.
                if root.parent != self.jobs or root.resolve() != root or root.is_symlink():
                    raise Problem("missing", 404)
                if key in self.surveying:
                    end, over = self.surveying[key]
                    end.set()
                    over.wait(5)
                with self.thumbing:
                    shutil.rmtree(root)
                if not self.active:
                    self.rest()
                return {"deleted": True}
            if name == "range":
                fields(payload, ("start", "end"))
                if state in ACTIVE or key in self.active or key in self.previewing or key in self.finding:
                    raise Problem("busy", 409)
                span = interval(read(root, "upload.json"), **payload)
                if doc.get("group"):
                    from .group import flow
                    flow.reset(root)
                for field in ("selection", "unfound", "group", "frames", "fps", "width", "height", "clip_hash", "halved",
                              "trial", "trial_pending", "film"):
                    doc.pop(field, None)
                (root / shapes.FILE).unlink(missing_ok=True)
                doc["range"] = span
                self.enqueue(key, doc, "prepare")
            elif name == "select":
                if isinstance(payload, dict) and "points" in payload:
                    self.select_group(key, doc, root, state, payload)
                    return self.view(key)
                fields(payload, ("frame", "point"), ("exclude", "trial", "unfound", "fingers"))
                if type(payload.get("trial", False)) is not bool:
                    raise Problem("fields")
                if state not in {"needs_user", "failed", "canceled", "interrupted", "done"} or "frames" not in doc:
                    raise Problem("state", 409)
                n, excluded = payload["frame"], payload.get("exclude", [])
                if type(n) is not int or not 0 <= n < doc["frames"] or not isinstance(excluded, list) or len(excluded) > 8:
                    raise Problem("point")
                unfound = unfound_numbers(payload.get("unfound", []), 1)
                selection = with_fingers({"point": coordinates(payload["point"]), "frame": n,
                                          "exclude": [coordinates(x) for x in excluded]}, payload)
                trial = payload.get("trial") and doc["range"]["end"] - doc["range"]["start"] > 2
                # Refuse before anything of the last result is deleted.
                if self.backend is None:
                    raise Problem("backend_unavailable", 503)
                if key in self.previewing and (trial or doc.get("group")):
                    raise Problem("busy", 409)
                if doc.pop("group", None) is not None:
                    from .group import flow
                    flow.reset(root)          # the people folders, the stage file and the ZIP are no longer this job's result
                doc["selection"] = selection
                doc["unfound"] = unfound          # kept beside the selection: it is only for the result's warning
                doc.pop("film", None)
                (root / shapes.FILE).unlink(missing_ok=True)
                stage = "track"
                if trial:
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
            elif name == "retry":
                fields(payload, ())
                from .group import flow
                group = doc.get("group")
                again = flow.retryable(root, group) if group else []
                if state not in ("done", "failed") or not again or key in self.active:
                    raise Problem("state", 409)
                for p in group["people"]:
                    if p["n"] in again:
                        p.update(state="waiting", error=None, frame=None)
                self.enqueue(key, doc, "track", goes_on=True)
            elif name == "resume":
                fields(payload, ())
                if state not in ("failed", "canceled", "interrupted"):
                    raise Problem("state", 409)
                group = doc.get("group")
                if group and all(p["state"] == "failed" for p in group["people"]):
                    # Failed people are skipped when a job goes on, so with no one left, start them over.
                    from .group import flow, layout
                    if len(flow.retryable(root, group)) < group["count"]:
                        (layout.group_dir(root) / "selection.json").unlink(missing_ok=True)      # number them again
                    for p in group["people"]:
                        p.update(state="waiting", error=None, frame=None)
                self.enqueue(key, doc, "track" if "selection" in doc and doc.get("frames") else "prepare", goes_on=True)
            else:
                raise Problem("missing", 404)
            return self.view(key)

    def select_group(self, key, doc, root, state, payload):
        """Several people on one frame: `{"frame": n, "points": [[x, y], ...]}`, two to MAX_PEOPLE points."""
        from .group import flow
        fields(payload, ("frame", "points"), ("unfound", "fingers"))
        points, n = payload["points"], payload["frame"]
        if state not in {"needs_user", "failed", "canceled", "interrupted", "done"} or "frames" not in doc:
            raise Problem("state", 409)
        if type(n) is not int or not 0 <= n < doc["frames"] or not isinstance(points, list) \
                or not 2 <= len(points) <= MAX_PEOPLE:
            raise Problem("point")
        points = [coordinates(point) for point in points]
        for i, a in enumerate(points):
            if any(max(abs(a[0] - b[0]), abs(a[1] - b[1])) < MIN_GAP for b in points[:i]):
                raise Problem("point")
        unfound = unfound_numbers(payload.get("unfound", []), len(points))
        selection = with_fingers({"frame": n, "points": points}, payload)
        if self.backend is None:
            raise Problem("backend_unavailable", 503)
        if key in self.active or key in self.previewing:     # a search still looking does not touch these folders
            raise Problem("busy", 409)
        flow.reset(root)
        doc.pop("film", None)
        doc["unfound"] = unfound
        doc["selection"] = selection
        doc["group"] = flow.new_state(doc["selection"])
        self.enqueue(key, doc, "track")

    def find(self, key, payload):
        """Suggest the people on one frame (boxes and a click point each). Nothing is stored in the job.

        The find button looks everywhere. With `points` (clicks about to be converted) it only looks who is at those."""
        fields(payload, ("frame",), ("points",))
        with self.lock:
            doc, root = self.get(key), folder(self.jobs, key)
            n, spots = payload["frame"], payload.get("points")
            if self.backend is None:
                raise Problem("backend_unavailable", 503)
            if doc["state"] not in {"needs_user", "failed", "canceled", "interrupted", "done"} or "frames" not in doc:
                raise Problem("state", 409)
            if type(n) is not int or not 0 <= n < doc["frames"]:
                raise Problem("point")
            if "points" in payload:
                if not isinstance(spots, list) or not 1 <= len(spots) <= MAX_PEOPLE:
                    raise Problem("point")
                spots = [coordinates(spot) for spot in spots]
            if key in self.active or key in self.finding or len(self.finding) >= 1 or self.stop.is_set():
                raise Problem("busy", 409)
            if digest(regular(root, "clip.mp4")) != doc["clip_hash"]:
                raise Problem("clip_changed", 409)
            cancel = self.finding[key] = threading.Event()
        try:
            (root / "find.json").unlink(missing_ok=True)
            self.backend.process("find", root, doc.get("run") or "find",
                                 {"frame": n, "points": spots} if spots else {"frame": n},
                                 lambda *args, **kwargs: None, cancel)
            data = read(root, "find.json")
            if data.get("frame") != n or data.get("clip") != doc["clip_hash"] or not isinstance(data.get("people"), list):
                raise Problem("unverified", 403)
            people = []
            for row in data["people"][:2 * MAX_PEOPLE]:
                box, point = row["box"], coordinates(row["point"])
                if len(box) != 4 or not all(0 <= number(v) <= 1 for v in box):
                    raise Problem("unverified", 403)
                people.append({"box": box, "point": point, "score": number(row["score"])})
            return {"frame": n, "people": people}
        finally:
            with self.lock:
                self.finding.pop(key, None)

    def _work(self, jobs):
        while (item := jobs.get()) is not None:
            key, cancel = item
            try:
                # Claim the exact queued run before cancel/resume can replace its token.
                with self.lock:
                    if self.active.get(key) is not cancel:
                        continue
                    doc = self.get(key)
                    self.save(key, doc, state="running")
                with awake.kept(doc["stage"] != "prepare"):
                    result = self._run(key, doc, cancel) if not cancel.is_set() else {}
            except Exception as exc:
                reason = exc.code if isinstance(exc, Problem) else "processing"
                result = {"state": "failed", "error": reason}
                if isinstance(exc, TrackingIssue):
                    result["issue"] = issue(reason, exc.frame, doc.get("frames", 0))
            if result is HANDED_OVER:
                continue              # the job keeps its place and its cancel flag until the conversion ends
            with self.lock:
                # Publish a terminal state and release its slot in the same transaction.
                self.active.pop(key, None)
                self.showing.pop(key, None)
                if cancel.is_set():
                    result = {"state": "interrupted" if self.stop.is_set() else "canceled", "error": None}
                try:
                    current = self.get(key)
                    self.settle(current, result.get("state") == "done")
                    if result.get("state") != "done" and verified_export(folder(self.jobs, key), current):
                        result["state"] = "done"
                    self.save(key, current, **result)
                except (ValueError, OSError, Problem, TypeError, KeyError):
                    self.unwritten[key] = result     # it would read as running, which nobody can stop or delete

    def turn(self, key, doc, rows, known):
        """The job has its turn on the GPU: the clock starts now. The time it stood in the queue is not counted."""
        doc.pop("ended", None)
        self.save(key, doc, steps=rows, began=awake.now(), known=bool(known))

    def report_step(self, doc, step, count, person=None, reused=False, now=None, film=None):
        """What the worker says about its small step. It can never stop a conversion, so odd values are left out."""
        if step not in steps.KINDS or not doc.get("steps"):
            return
        fine = isinstance(count, (list, tuple)) and len(count) == 2 and all(type(v) is int for v in count) and (
            0 <= count[0] <= count[1] <= 4 * doc["frames"])
        done, total = count if fine else (0, 0)
        steps.note(doc["steps"], step, awake.now(), person=person, done=done, total=total, reused=reused is True)
        if isinstance(now, dict) and isinstance(now.get("people"), list):    # not written down: a second later it is old
            people = [{"n": person or n, **row} for n, row in enumerate(now["people"], 1) if isinstance(row, dict)]
            self.showing[doc["id"]] = step, {"frame": now.get("frame"), "people": people}
        if type(film) is int:                     # how many of its places are done. The shapes are in a file
            kept = doc.setdefault("film", {"followed": 0, "marked": {}, "posed": {}})
            if step in FILMED:
                kept.setdefault(FILMED[step], {})[str(person or 1)] = film
            else:
                kept["followed"] = film

    def film(self, key):
        """The places of the clip that `progress.film` counts, and what was seen there so far."""
        from .group import layout
        with self.lock:                           # Windows deletes no file that is being read
            root, doc = folder(self.jobs, key), self.get(key)
            count = (doc.get("group") or {}).get("count", 1)
            people = [{"n": n, "outline": {}, "marks": {}, "joints": {}} for n in range(1, count + 1)]
            # Everyone was followed together, and then each of several people was converted in a folder of their own.
            for at, first in ((root, 0), *((layout.person_dir(root, k), k) for k in range(count))):
                for kind, frame, found in shapes.read(at):
                    for person, points in zip(people[first:], found):
                        if points:
                            person[kind][str(frame)] = points
        return {"frames": shapes.places(doc.get("frames") or 0), "people": people}

    def settle(self, doc, ok):
        """The turn is over. A finished conversion tells how fast this PC is, for the next one."""
        if not doc.get("steps") or doc.get("ended"):
            return
        now = awake.now()
        steps.finish(doc["steps"], now, ok=ok)
        doc["ended"] = now
        if ok and doc["stage"] != "preview":
            doc["took"] = now - doc["began"]
            try:
                steps.remember(doc["steps"], (doc.get("group") or {}).get("count", 1))
            except OSError:
                pass

    def _run(self, key, doc, cancel):
        root = folder(self.jobs, key)
        if doc["stage"] == "prepare":
            while key in self.finding and not cancel.wait(.05):
                pass                              # a search that is ending still has the clip open
            # The two seconds of a test keep the rate at which their frame was picked.
            keep = {"halve": doc.get("halved", False)} if doc.get("trial_pending") else {}
            with self.quiet():
                clip = prepare(root, doc["range"], self.limits, cancel, **keep)
            prepared = {"clip_hash": clip["sha256"], "halved": clip.get("halved", False),
                        **{k: clip[k] for k in ("width", "height", "fps", "frames")}}
            if not doc.get("trial_pending") or doc["selection"]["frame"] >= clip["frames"]:
                return {"state": "needs_user", "stage": "select", "trial_pending": False, **prepared}
            # A test conversion goes on to the GPU, so it takes its turn there. Queued, it can be canceled at once.
            with self.lock:
                if cancel.is_set():
                    return {}
                if self.stop.is_set():
                    return {"state": "interrupted", "error": None}
                self.save(key, doc, state="queued", stage="track", phase="track", done=0, total=0,
                          trial_pending=False, **prepared)
                self.pending.put((key, cancel))
            return HANDED_OVER
        if space(root, doc["frames"])["max_frames"] < doc["frames"]:
            raise Problem("disk", 507)
        if digest(regular(root, "clip.mp4")) != doc["clip_hash"]:
            raise Problem("clip_changed", 409)

        def progress(done, total, phase=None, *, memory=None, slow=False, step=None, count=None, reused=False, **seen):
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
                self.report_step(doc, step, count or (done, total), reused=reused, **seen)
                self.save(key, doc, phase=phase or stage, done=done, total=total, slow=doc.get("slow", False) or slow)

        if doc.get("group") and doc["stage"] != "preview":
            from .group.flow import Flow
            Flow(self, key, doc, cancel).run()
        else:
            known = steps.runs()
            again = doc["stage"] == "preview"
            rows = (steps.again(doc.get("steps"), doc["frames"], known) if again else
                    steps.plan(doc["frames"], known, before=doc.pop("before", ()), hands=hands_of(doc)))
            for stage in ("preview",) if again else ("track", "convert"):
                with self.lock:
                    if cancel.is_set():
                        return {}
                    if rows:
                        self.turn(key, doc, rows, known)
                        rows = None
                    self.save(key, doc, stage=stage, phase=stage, done=0, total=0)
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

    def report(self, key):
        """What to attach when asking for help: no file names, folders, addresses or pictures."""
        with self.lock:
            root, doc = folder(self.jobs, key), self.get(key)
        data = {field: doc.get(field) for field in ("state", "stage", "phase", "error", "issue", "done", "total",
                                                    "frames", "fps", "width", "height", "range")}
        data["stages"] = {}
        people = sorted(root.glob("people/p*/timings.json"))
        for path, prefix in [(root / "timings.json", ""), (root / "group/timings.json", "group/"),
                             *((path, path.parent.name + "/") for path in people)]:
            try:
                for stage, info in json.loads(path.read_bytes())["stages"].items():
                    data["stages"][prefix + stage] = {k: info[k] for k in REPORTED if k in info}
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
        data.update(version=VERSION, system=platform.system() + " " + platform.release(),
                    python=platform.python_version(), gpu=gpu_info())
        return json.dumps(data, indent=2).encode()

    def picture(self, key, name):
        """The first frame of the prepared clip, the mannequin at the same moment, or the pictures for the time line.
        Made when missing and kept."""
        with self.lock:
            root, doc = folder(self.jobs, key), self.get(key)
        source, sha = "clip.mp4", doc.get("clip_hash")
        if name == "mannequin":
            source, sha = "compare.mp4", self.rendered(root, doc)
        if name != "strip" and not sha:
            raise Problem("missing", 404)
        path = root / (STRIP if name == "strip" else f"{name}-{sha[:16]}.jpg")
        with self.thumbing:                       # never take self.lock in here: delete holds it and waits
            if name == "strip" and not path.is_file():         # an older version made none
                strip(regular(root, "source.bin"), path, read(root, "upload.json"), self.limits, self.stop)
            elif not path.is_file():
                if name == "mannequin" and self.hashed(regular(root, source)) != sha:
                    raise Problem("unverified", 403)
                thumbnail(regular(root, source), path, self.limits, self.stop, right=name == "mannequin")
                for old in root.glob(name + "-*.jpg"):
                    if old != path:
                        old.unlink(missing_ok=True)
            return path.read_bytes()

    def survey(self, key):
        """The small video of everything, to choose a range on. When there is none yet, the first request makes it."""
        with self.lock:
            root = folder(self.jobs, key)
            if (root / OVERVIEW).is_file():
                return regular(root, OVERVIEW).read_bytes()
            first = key not in self.surveying
            if first:
                self.surveying[key] = threading.Event(), threading.Event()
            end, over = self.surveying[key]
        if first:
            try:
                overview(regular(root, "source.bin"), root / OVERVIEW, read(root, "upload.json"), self.limits, end)
            finally:
                over.set()                        # before the lock: delete holds it and waits
                with self.lock:
                    del self.surveying[key]
        over.wait()
        with self.lock:
            return regular(folder(self.jobs, key), OVERVIEW).read_bytes()

    @contextmanager
    def download(self, key, name):
        if name == "log":              # a failed job has one too, and it holds nothing of the video
            body = self.report(key)
            yield io.BytesIO(body), len(body), "application/json", "vta-log.json"
            return
        if name in ("thumb", "mannequin", "strip", "overview"):         # shown on the screen, not a result to save
            body = self.survey(key) if name == "overview" else self.picture(key, name)
            yield io.BytesIO(body), len(body), "video/mp4" if name == "overview" else "image/jpeg", None
            return
        # Verify on each request and send from the same file handle that was hashed.
        with self.lock:
            root, doc = folder(self.jobs, key), self.get(key)
            shown = base = None
            try:
                if name == "clip" and "clip_hash" in doc:
                    filename, mime = "clip.mp4", "video/mp4"
                    wanted = doc["clip_hash"]
                    if read(root, "clip.json")["sha256"] != wanted:
                        raise Problem("unverified", 403)
                elif name in KNOWN and doc["state"] == "done":
                    filename, mime = output_name(root, name), KNOWN[name][1]
                    wanted = verified(root, doc)[name]
                elif (found := PERSON_FILE.fullmatch(name)) and doc["state"] == "done" and doc.get("group"):
                    from .group import layout
                    verified(root, doc)
                    number, kind = int(found[1]), found[2]
                    wanted = read(root, "verified.json")["group"]["people"][str(number)][kind]
                    filename, mime = OUTPUTS[kind]
                    base = layout.person_dir(root, number - 1)
                    shown = f"person-{number}_{filename}"
                else:
                    raise Problem("missing", 404)
                stream = regular(base or root, filename).open("rb")
            except (KeyError, TypeError, ValueError, OSError, Problem):
                raise Problem("unavailable", 403) from None
        with stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != wanted:
                raise Problem("unverified", 403)
            # Hashing a large file allows other requests to start another run.
            with self.lock:
                if self.get(key).get("run") != doc["run"]:
                    raise Problem("unavailable", 403)
            size = stream.seek(0, 2)
            stream.seek(0)
            yield stream, size, mime, names.saved(doc.get("name"), shown or SAVED.get(name, filename))
