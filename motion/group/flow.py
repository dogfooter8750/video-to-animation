# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""One job with several people: number them, convert one at a time, put them on one stage.

The people step numbers everyone together (one SAM 2 pass, so a number cannot jump to someone else on its own), then every
person goes through the ordinary single person conversion on their own crop, one after another and never at the same
time. A person who fails is recorded at once with the reason and the rest go on. When a person is done their working
files are deleted, so the disk holds one person's working set plus what finished people keep.
"""
from __future__ import annotations

from pathlib import Path
import re
import secrets
import shutil
import zipfile

from .. import awake, steps
from ..io import write_bytes_atomic
from ..models import atomic_json, digest
from ..paths import group_job_bytes
from ..transfer import Problem
from ..web_media import read, regular
from . import MAX_PEOPLE, layout

PHASES = {"people", "track", "convert", "smooth", "verify", "preview", "stage", "export"}
CODE = re.compile(r"[a-z_]{1,24}")
LIMIT = 64
ZIP_TIME = (2026, 1, 1, 0, 0, 0)
FILES = {"motion": "motion.fbx", "inplace": "inplace.fbx", "contacts": "contacts.json"}


def files_of(record):
    """The files of a finished person. The face values are only there when a face was read."""
    return {**FILES, "face": "face.csv"} if "face" in record else FILES


def new_state(selection):
    """The record kept in session.json while the job is a group. Each person's conversion gets its own run id."""
    people = [{"n": k + 1, "state": "waiting", "error": None, "frame": None, "run": secrets.token_hex(16)}
              for k in range(len(selection["points"]))]
    return {"count": len(people), "points": selection["points"], "step": "people", "current": None,
            "people": people, "warnings": []}


def code_of(exc):
    code = getattr(exc, "code", None)
    return code if isinstance(code, str) and CODE.fullmatch(code) else "processing"


def remove(path: Path):
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def tidy(child: Path):
    """Delete a finished person's working files. The FBX files, their records and the solved motion stay."""
    run = layout.run_dir(child)
    for item in child.iterdir():
        if item.name not in layout.KEEP_FILES and item.name != "pipeline":
            remove(item)
    if run is None:
        return
    for item in run.iterdir():
        if item.name != "m3":
            remove(item)
    for item in (run / "m3").iterdir():
        if f"m3/{item.name}" not in layout.KEEP_RUN:
            remove(item)


def reset(root: Path):
    """Forget everything a previous selection left, several people's or one person's (the tool's own files)."""
    for name in ("people", "group", "pipeline"):
        remove(root / name)
    for name in ("stage.fbx", "all.zip", "compare.mp4", "side.mp4", "motion.fbx", "inplace.fbx", "contacts.json", "face.csv",
                 "timings.json", "find.json", "verified.json", "draft.json", "terms.txt", "film.jsonl"):
        (root / name).unlink(missing_ok=True)


class Flow:
    def __init__(self, sessions, key, doc, cancel):
        self.s, self.key, self.doc, self.cancel = sessions, key, doc, cancel
        self.root = sessions.jobs / key
        self.g = doc["group"]
        self.frames = doc["frames"]
        self.selection = doc["selection"]

    # ---- records -------------------------------------------------------------------------------------------------
    def save(self, **changes):
        with self.s.lock:
            self.s.save(self.key, self.doc, **changes)

    def person(self, k):
        return self.g["people"][k]

    def nobody(self, k):
        """Did the click on person k find no one? The people step keeps a box only for a person it found."""
        try:
            return read(layout.group_dir(self.root), "prompts.json")["people"][k]["box"] is None
        except (Problem, OSError, ValueError, KeyError, IndexError, TypeError):
            return False

    def fail(self, k, exc, frame=None):
        from ..sessions import missed_at_once

        p = self.person(k)
        code = code_of(exc)
        frame = frame if frame is not None else getattr(exc, "frame", None)
        if code in ("lost", "occluded", "nobody"):
            # What counts is the user's own click, not the point used inside this person's cropped video.
            if not self.nobody(k):
                code = "lost" if code == "nobody" else code
            elif (code == "nobody" or frame is None
                    or missed_at_once(getattr(exc, "near", None), frame, self.selection["frame"])):
                code = "nobody"
        p.update(state="failed", error=code, frame=frame)
        steps.drop(self.doc.get("steps") or [], k + 1, awake.now())
        self.save()

    def progress(self, default, person=None):
        def report(done, total, phase=None, *, memory=None, slow=False, step=None, count=None, reused=False, **seen):
            with self.s.lock:
                if self.cancel.is_set():
                    raise Problem("cancelled", 409)
                if type(done) is not int or type(total) is not int or not 0 <= done <= total <= self.frames:
                    raise Problem("progress")
                if memory is not None:
                    self.doc["memory"] = memory
                self.s.report_step(self.doc, step, count or (done, total), person, reused, **seen)
                self.s.save(self.key, self.doc, phase=phase if phase in PHASES else default, done=done, total=total,
                            slow=self.doc.get("slow", False) or slow)
        return report

    def start(self, numbered):
        """The list of steps for this run. What an earlier one finished is in it as done."""
        from ..sessions import hands_of

        left = [p["n"] for k, p in enumerate(self.g["people"])
                if p["state"] != "failed" and not (p["state"] == "done" and self.finished(k))]
        known = steps.runs()
        with self.s.lock:
            self.s.turn(self.key, self.doc, steps.plan(self.frames, known, people=left, number=not numbered,
                                                       count=self.g["count"], before=self.doc.pop("before", ()),
                                                       hands=hands_of(self.doc)), known)

    def step(self, name, current=None):
        self.g["step"], self.g["current"] = name, current
        phase = {"people": "people", "persons": "track", "stage": "stage"}[name]
        self.save(done=0, total=0, phase=phase, stage="track" if name == "people" else "convert")

    # ---- steps ---------------------------------------------------------------------------------------------------
    def numbered(self):
        """Has this selection already been numbered and cropped for this clip?"""
        try:
            mark = read(layout.group_dir(self.root), "selection.json")
            return (mark == {"frame": self.selection["frame"], "points": self.selection["points"],
                             "clip": self.doc["clip_hash"]}
                    and (layout.group_dir(self.root) / "scene.json").is_file())
        except (Problem, OSError, ValueError, KeyError):
            return False

    def number(self):
        self.step("people")
        self.s.backend.process("people", self.root, self.doc["run"], self.selection, self.progress("people"), self.cancel)
        if self.cancel.is_set():
            return
        scene = read(layout.group_dir(self.root), "scene.json")["people"]
        for k, p in enumerate(self.g["people"]):
            row = scene.get(str(k + 1), {})
            if row.get("state") != "ok":
                p.update(state="failed", error="nobody" if self.nobody(k) else "lost",
                         frame=row.get("frame", self.selection["frame"]))
                steps.drop(self.doc.get("steps") or [], k + 1, awake.now())
        track = read(layout.group_dir(self.root), "track.json")
        self.g["warnings"] = [w for w in track.get("warnings", []) if w.get("kind") in ("swap", "cross", "lost")][:LIMIT]
        atomic_json(layout.group_dir(self.root) / "selection.json",
                    {"frame": self.selection["frame"], "points": self.selection["points"], "clip": self.doc["clip_hash"]})
        self.save()

    def finished(self, k):
        """Is person k's conversion complete and still matching its records?"""
        folder = layout.person_dir(self.root, k)
        try:
            files = self.verify_child(k)
            return all(digest(regular(folder, name)) == files[key] for key, name in files_of(files).items())
        except (Problem, OSError, ValueError, KeyError, TypeError):
            return False

    def verify_child(self, k):
        from ..sessions import verified
        folder = layout.person_dir(self.root, k)
        info = read(folder, "clip.json")
        return verified(folder, {"clip_hash": info["sha256"], "run": self.person(k)["run"]})

    def convert(self, k):
        """The single person conversion of person k, on their own crop."""
        folder = layout.person_dir(self.root, k)
        scene = read(layout.group_dir(self.root), "scene.json")["people"][str(k + 1)]
        selection = {"frame": self.selection["frame"], "point": scene["click"], "exclude": [], "preview": False}
        if self.selection.get("fingers"):
            selection["fingers"] = True
        run = self.person(k)["run"]
        for stage in ("track", "convert"):
            if self.cancel.is_set():
                return False
            self.s.backend.process(stage, folder, run, selection, self.progress(stage, k + 1), self.cancel)
        if self.cancel.is_set():
            return False
        files = self.verify_child(k)
        for key, name in files_of(files).items():
            if digest(regular(folder, name)) != files[key]:
                raise Problem("unverified", 403)
        tidy(folder)
        return True

    def persons(self):
        for k in range(self.g["count"]):
            p = self.person(k)
            if self.cancel.is_set():
                return
            if p["state"] == "failed":
                continue
            if p["state"] == "done" and self.finished(k):
                continue
            p.update(state="running", error=None, frame=None)
            self.step("persons", k + 1)
            try:
                if not self.convert(k):
                    return
            except Exception as exc:  # noqa: BLE001 - one person's failure must not stop the others
                if self.cancel.is_set():
                    return
                self.fail(k, exc)
                continue
            p.update(state="done")
            self.save()
        self.g["current"] = None

    def stage(self):
        done = [k for k in range(self.g["count"]) if self.person(k)["state"] == "done"]
        self.step("stage")
        self.s.backend.process("stage", self.root, self.doc["run"], {"done": done}, self.progress("stage"), self.cancel)
        if self.cancel.is_set():
            return None
        return done

    def pack(self, done):
        """The one ZIP with every person's files and the stage file, written the same way every time."""
        target = self.root / "all.zip"
        part = self.root / "all.zip.part"
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as bundle:
            names = [(self.root / "stage.fbx", "stage.fbx")]
            for k in done:
                folder = layout.person_dir(self.root, k)
                names += [(folder / name, f"p{k + 1}-{name}") for name in files_of(self.verify_child(k)).values()]
            for source, name in names:
                info = zipfile.ZipInfo(name, ZIP_TIME)
                info.compress_type = zipfile.ZIP_STORED
                with regular(source.parent, source.name).open("rb") as stream, bundle.open(info, "w") as out:
                    shutil.copyfileobj(stream, out, 1024 * 1024)
        part.replace(target)

    def publish(self, done):
        self.g["step"] = "export"
        self.save(phase="export", done=0, total=0)
        first = layout.person_dir(self.root, done[0])
        for name in ("terms.txt", "draft.json"):
            write_bytes_atomic(self.root / name, regular(first, name).read_bytes())
        self.pack(done)
        report = read(layout.group_dir(self.root), "stage.json")
        files = {"stage": digest(regular(self.root, "stage.fbx")), "all": digest(regular(self.root, "all.zip"))}
        preview = report.get("preview", "missing")
        if preview == "rendered":
            files["compare"] = digest(regular(self.root, "compare.mp4"))
        people, fingers, faces = {}, {}, {}
        for k in done:
            files_k = self.verify_child(k)
            people[str(k + 1)] = {key: files_k[key] for key in files_of(files_k)}
            record = read(layout.person_dir(self.root, k), "verified.json")
            if shares := record.get("fingers"):
                fingers[str(k + 1)] = shares
            if record.get("face") is not None:         # 0 as well: it was looked for
                faces[str(k + 1)] = record["face"]
        filled = [{"kind": "filled", "person": int(n), "start": a, "end": b}
                  for n, row in report.get("people", {}).items() for a, b in row.get("filled", [])]
        self.g["warnings"] = ([w for w in self.g["warnings"] if w["kind"] != "filled"] + filled)[:LIMIT]
        atomic_json(self.root / "verified.json", {
            "run": self.doc["run"], "ok": True, "clip": self.doc["clip_hash"], "files": files,
            "terms": digest(self.root / "terms.txt"), "draft": digest(self.root / "draft.json"),
            "error_mm": [round(report["verify"]["max_head_err_m"] * 1000, 6)], "preview": preview, "warnings": [],
            "group": {"people": people, "failed": [k + 1 for k in range(self.g["count"]) if self.person(k)["state"] == "failed"],
                      **({"fingers": fingers} if fingers else {}), **({"face": faces} if faces else {})}})
        self.g["step"] = "done"
        self.g["current"] = None
        self.save(done=self.frames, total=self.frames)

    def run(self):
        from .. import sessions as host   # looked up now so the free space is measured the same way for every job
        if host.remaining(self.root) < group_job_bytes(self.frames, self.g["count"]):
            raise Problem("disk", 507)
        numbered = self.numbered()
        self.start(numbered)
        if not numbered:
            reset_numbers = self.root / "group"
            for name in ("tracks.npz", "masks.npz", "scene.json", "selection.json"):
                (reset_numbers / name).unlink(missing_ok=True)
            self.number()
            if self.cancel.is_set():
                return
        self.persons()
        if self.cancel.is_set():
            return
        if not any(self.person(k)["state"] == "done" for k in range(self.g["count"])):
            first = next((p for p in self.g["people"] if p["state"] == "failed"), None)
            raise Problem(first["error"] if first else "processing")
        done = self.stage()
        if done is None:
            return
        self.publish(done)


def retryable(root: Path, g):
    """Failed people whose crop exists, so converting them again can help."""
    return [p["n"] for p in g["people"] if p["state"] == "failed" and (layout.person_dir(root, p["n"] - 1) / "clip.json").is_file()]
