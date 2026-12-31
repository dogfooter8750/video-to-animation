# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Install pinned inputs into a user cache. Inventory never uses the network."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from . import mhr_table
from .paths import PINS, ROOT, VERSION, child_env, env_python, face_file, model_root, remaining, replace_file, rig_file

HF = "huggingface.co"
BODY = "sam-3d-body-dinov3"
MHR = BODY + "/assets/mhr_model.pt"
FACE_TABLE = ROOT / "mappings" / "face.json"
BLOCK = 1024 ** 2
READ = 16 * BLOCK         # in one go: a hard drive that other programs use too then gives twice as much a second as with 1 MiB
RESERVE = 256 * BLOCK
HOSTS = {"storage.googleapis.com", "codeload.github.com", "dl.fbaipublicfiles.com", HF}


class PreparationError(Exception):
    """Only a stable code. Never expose HTTP bodies, signed URLs or credentials."""


def atomic_json(path: Path, data: dict, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(data, indent=indent, allow_nan=False) + "\n", encoding="utf-8")
        replace_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        block = memoryview(bytearray(min(READ, os.fstat(stream.fileno()).st_size + 1)))
        while count := stream.readinto(block):
            result.update(block[:count])
    return result.hexdigest()


def state(path: Path, pin: dict) -> str:
    try:
        if path.is_symlink():
            return "damaged"
        if not path.is_file():
            return "missing"
        if path.stat().st_size == pin["bytes"] and digest(path) == pin["sha256"]:
            return "ready"
    except OSError:
        pass
    return "damaged"


def source_dir(key: str) -> Path:
    return model_root() / "sources" / key


def source_state(path: Path, spec: dict) -> str:
    if path.is_symlink():
        return "damaged"
    if not path.is_dir():
        return "missing"
    try:
        files = {}
        for p in path.rglob("*"):
            if p.is_symlink() or getattr(p, "is_junction", lambda: False)():
                return "damaged"
            if p.is_file():
                relative = p.relative_to(path).as_posix()
                if relative not in spec["files"]:
                    return "damaged"
                files[relative] = digest(p)
        return "ready" if files == spec["files"] else "damaged"
    except OSError:
        return "damaged"


def rig_state() -> str:
    if not rig_file().is_file():
        return "missing"
    try:
        data = json.loads(rig_file().read_text(encoding="utf-8"))
        if (data["status"] == "ok" and data["schema"] == "mhr-rig/1"
                and data["source"]["mhr_model_sha256"] == PINS["files"][MHR]["sha256"]
                and (data["names"], data["parents"]) == mhr_table.load()
                and data["n_joints"] == len(data["rest_pos_m"]) == len(data["rest_rot"]) == mhr_table.JOINT_COUNT
                and data["checks"] and all(c["ok"] is True for c in data["checks"])):
            return "ready"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return "damaged"


def face_state() -> str:
    """The face of the body model (`build_face.py`). It also goes stale with our table of its points and shapes."""
    if not face_file().is_file():
        return "missing"
    try:
        data = json.loads(face_file().read_text(encoding="utf-8"))
        if (data["schema"] == "mhr-face/1"
                and data["source"] == {"mhr_model_sha256": PINS["files"][MHR]["sha256"], "table_sha256": digest(FACE_TABLE)}
                and len(data["rest"]) == len(data["normal"]) == 478
                and [len(rows) for rows in data["move"]] == [478] * 72
                and [len(rows) for rows in data["form"]] == [478] * 20):
            return "ready"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return "damaged"


CHECKED = "checked.json"          # size and time of the model files whose hash has been confirmed


def checked_record() -> dict:
    try:
        data = json.loads((model_root() / CHECKED).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def stamp(path: Path, pin: dict):
    """Size, time and expected hash of a model file, or None when there is no plain file."""
    try:
        if path.is_symlink():
            return None
        info = path.stat()
        return [info.st_size, info.st_mtime_ns, pin["sha256"]]
    except OSError:
        return None


def inventory(*, public_only=False, quick=False, on_hash=None) -> dict[str, str]:
    """State of every pinned input.

    `quick` takes a model file as ready when its size and time are the same as when its hash was
    last confirmed. Only the start of the tool asks for that: `models`, `doctor` and the worker
    that loads a file always read all of it. `on_hash` is called once before the first read.
    """
    record, result = checked_record(), {}
    before = dict(record)
    for name, pin in PINS["files"].items():
        if public_only and "revision" in pin:
            continue
        path = model_root() / name
        now = stamp(path, pin)
        if quick and now and record.get(name) == now:
            result[name] = "ready"
            continue
        if on_hash and now:
            on_hash()
            on_hash = None
        result[name] = state(path, pin)
        if result[name] == "ready" and now:
            record[name] = now
        else:
            record.pop(name, None)
    if record != before:
        try:
            atomic_json(model_root() / CHECKED, record)
        except OSError:
            pass                        # the next start reads the files again
    for key, spec in PINS["sources"].items():
        if not public_only or key == "sam2":
            result[key] = source_state(source_dir(key), spec)
    if not public_only:
        result["rig"] = rig_state()
        result["face"] = face_state()
    return result


def bytes_needed(status: dict[str, str]) -> int:
    size = sum(r["bytes"] for k, r in PINS["files"].items() if status.get(k) in ("missing", "damaged"))
    sources = [s for k, s in PINS["sources"].items() if status.get(k) in ("missing", "damaged")]
    return size + sum(s["unpacked"] for s in sources) + max((s["bytes"] for s in sources), default=0)


def login_token() -> str:
    # Read the active local Hugging Face CLI login in this downloader only.
    default = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface"
    folder = Path(os.getenv("HF_HOME") or default).expanduser()
    file = Path(os.getenv("HF_TOKEN_PATH") or folder / "token").expanduser()
    try:
        if file.resolve().is_relative_to(ROOT) or file.stat().st_size > 4096:
            raise PreparationError("login")
        value = file.read_text(encoding="utf-8").strip()
    except (ValueError, OSError):
        raise PreparationError("login") from None
    if not value or not value.isascii() or not value.isprintable():
        raise PreparationError("login")
    return value


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urlsplit(newurl)
        if dest.scheme != "https" or dest.username or dest.password:
            raise PreparationError("redirect")
        if req.get_method() == "HEAD" and dest.netloc != HF:
            # A signed storage redirect already proves access. It can be GET-only.
            return None
        # The Authorization header is unredirected, even for a signed CDN URL.
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result and req.get_method() == "HEAD":
            result.method = "HEAD"
        return result


def remote(url: str, *, token=None, method="GET"):
    target = urlsplit(url)
    if (target.scheme != "https" or target.netloc not in HOSTS or
            (token and (target.netloc != HF or not target.path.startswith("/facebook/" + BODY + "/resolve/")))):
        raise PreparationError("source")
    req = urllib.request.Request(url, method=method)
    if token:
        req.add_unredirected_header("Authorization", "Bearer " + token)
    try:
        return urllib.request.build_opener(SecureRedirect()).open(req, timeout=60)
    except urllib.error.HTTPError as err:
        if method == "HEAD" and target.netloc == HF and err.code in (301, 302, 303, 307, 308):
            if urlsplit(err.headers.get("Location", "")).scheme == "https":
                return err
        gated = (err.headers or {}).get("X-Error-Code") == "GatedRepo"
        err.close()
        if target.netloc == HF and err.code in (401, 403):
            raise PreparationError("access" if err.code == 403 or gated else "login") from None
        raise PreparationError("network") from None
    except (OSError, http.client.HTTPException, ValueError):
        raise PreparationError("network") from None


def check_access() -> str:
    try:
        value = login_token()
        # Probe the actual gated checkpoint, not the publicly readable model card.
        with remote(PINS["files"][BODY + "/model.ckpt"]["url"], token=value, method="HEAD"):
            pass
    except PreparationError as exc:
        remember(str(exc))
        raise
    remember("approved")
    return value


def remember(code: str) -> None:
    atomic_json(model_root() / "access.json", {"status": code, "checked": datetime.now(timezone.utc).isoformat()})


def last_access() -> str:
    try:
        value = json.loads((model_root() / "access.json").read_text(encoding="utf-8"))["status"]
        if value in ("approved", "access", "login", "network"):
            return value
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return "unknown"


def download(dest: Path, spec: dict, token=None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if remaining(dest.parent) < spec["bytes"] + RESERVE:
        raise PreparationError("disk")
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as temp:
        pending = Path(temp.name)
    try:
        hasher = hashlib.sha256()
        count = 0
        with remote(spec["url"], token=token) as response, pending.open("wb") as output:
            while True:
                try:
                    chunk = response.read(BLOCK)
                except (OSError, http.client.HTTPException):
                    raise PreparationError("network") from None
                if not chunk:
                    break
                count += len(chunk)
                if count > spec["bytes"]:
                    raise PreparationError("damaged")
                output.write(chunk)
                hasher.update(chunk)
        if count != spec["bytes"] or hasher.hexdigest() != spec["sha256"]:
            raise PreparationError("damaged")
        pending.replace(dest)
    finally:
        pending.unlink(missing_ok=True)


def unpack(path: Path, root: Path, key: str, spec: dict) -> None:
    # Extract only runtime files enumerated in the release manifest.
    with zipfile.ZipFile(path) as archive:
        if archive.comment != spec["commit"].encode("ascii"):
            raise PreparationError("source")
        left = spec["unpacked"]
        for name, expected in spec["files"].items():
            output = root / name
            if not output.resolve().is_relative_to(root.resolve()):
                raise PreparationError("source")
            info = archive.getinfo(key + "-" + spec["commit"] + "/" + name)
            left -= info.file_size
            if left < 0:
                raise PreparationError("source")
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, output.open("xb") as dst:
                shutil.copyfileobj(source, dst)
            if digest(output) != expected:
                raise PreparationError("source")
        if left != 0:
            raise PreparationError("source")


def install_source(key: str, spec: dict) -> None:
    dest = source_dir(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / "pinned.zip"
        stage = Path(tmp) / "files"
        download(archive, spec)
        try:
            unpack(archive, stage, key, spec)
        except (KeyError, zipfile.BadZipFile):
            raise PreparationError("source") from None
        previous = Path(tmp) / "old"
        if dest.exists() or dest.is_symlink():
            dest.rename(previous)
        try:
            stage.rename(dest)
        except OSError:
            if previous.exists():
                previous.rename(dest)
            raise


def generate_rig() -> None:
    """The skeleton and the face of the body model, both from one opening of it."""
    python = env_python("body")
    if not python.is_file():
        raise PreparationError("setup")
    result = subprocess.run([str(python), "-B", "-m", "motion.build_rig"], cwd=ROOT,
                            env=child_env(), stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
    if result.returncode == mhr_table.COUNT_ERROR_EXIT:
        raise PreparationError("rig_count")
    if rig_state() != "ready":
        raise PreparationError("rig")
    if face_state() != "ready":
        raise PreparationError("face")
    if result.returncode:
        raise PreparationError("rig")


def prepare(*, offline=False, public_only=False, on_inventory=None) -> dict[str, str]:
    status = inventory(public_only=public_only)
    if on_inventory is not None:
        on_inventory(status)
    todo = [key for key, s in status.items() if s != "ready"]
    if offline or not todo:
        return status
    if remaining(model_root()) < bytes_needed(status) + RESERVE:
        raise PreparationError("disk")
    token = check_access() if any(name.startswith(BODY + "/") for name in todo) else None
    for name in todo:
        if name in ("rig", "face"):
            continue
        print(f"  {name}", flush=True)
        if name in PINS["sources"]:
            install_source(name, PINS["sources"][name])
        else:
            spec = PINS["files"][name]
            try:
                download(model_root() / name, spec, token if "revision" in spec else None)
            except PreparationError as exc:
                if "revision" in spec and str(exc) in ("access", "login"):
                    remember(str(exc))
                raise
    del token
    if not public_only and any(name in todo for name in ("rig", "face", MHR)):
        generate_rig()
    final = inventory(public_only=public_only)
    if all(v == "ready" for v in final.values()):
        atomic_json(model_root() / ("public.json" if public_only else "verified.json"), {
            "version": VERSION, "verified": datetime.now(timezone.utc).isoformat(),
            "licenses": {name: pin["sha256"] for name, pin in PINS["files"].items()
                         if name in final and name.endswith("/LICENSE")},
        })
    return final
