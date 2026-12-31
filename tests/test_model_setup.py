# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Small synthetic artifacts. No model, login or Internet connection is needed."""
import hashlib
import io
import json
import os
from pathlib import Path
import urllib.error
import urllib.request
import zipfile

import pytest

from motion import cli, models, paths


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "login"))
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.setenv("HF_TOKEN", "ignored")
    monkeypatch.setattr(models, "remaining", lambda _: 16 * paths.GIB)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: pytest.fail("unexpected network access"))


def pin(data, url="stub"):
    return {"url": url, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def test_missing_login_and_offline(tmp_path, capsys):
    assert cli.main(["models", "--check-access"]) == 2
    assert models.last_access() == "login"
    assert "hf auth login" in capsys.readouterr().err
    assert cli.main(["models", "--offline"]) == 2
    assert all(s == "missing" for s in models.inventory().values())
    assert not (tmp_path / "login").exists()


@pytest.mark.parametrize(("code", "reason", "expected"), [
    (401, "", "login"), (401, "GatedRepo", "access"), (403, "", "access"), (503, "", "network")
])
def test_access_does_not_log_secrets(tmp_path, monkeypatch, capsys, code, reason, expected):
    login = tmp_path / "login"
    login.mkdir()
    value = "demo" + str(id(login))
    (login / "token").write_text(value, encoding="utf-8")

    class Response:
        def open(self, request, timeout):
            assert request.get_method() == "HEAD"
            assert request.get_header("Authorization") == "Bearer " + value
            assert request.full_url.endswith("/model.ckpt")
            raise urllib.error.HTTPError(request.full_url, code, value, {"X-Error-Code": reason}, io.BytesIO())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: Response())
    assert cli.main(["models", "--check-access"]) == 2
    assert models.last_access() == expected
    saved = (models.model_root() / "access.json").read_text()
    assert set(json.loads(saved)) == {"status", "checked"}
    assert value not in saved + str(capsys.readouterr())
    assert "HF_TOKEN" not in paths.child_env()
    assert "HF_TOKEN" not in paths.child_env(install=True)


def test_only_hf_receives_login(monkeypatch):
    url = models.PINS["files"][models.BODY + "/model.ckpt"]["url"]
    value = "fixture"

    class Response:
        def open(self, request, timeout):
            assert request.get_header("Authorization") == "Bearer " + value
            to_cdn = models.SecureRedirect().redirect_request(
                request, None, 302, "", {}, "https://cdn.example.org/asset")
            assert not to_cdn.has_header("Authorization")
            with pytest.raises(models.PreparationError, match="redirect"):
                models.SecureRedirect().redirect_request(request, None, 302, "", {}, "http://example.org/path")
            return io.BytesIO()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: Response())
    models.remote(url, token=value).close()
    with pytest.raises(models.PreparationError, match="source"):
        models.remote("https://storage.googleapis.com/example", token=value)


def test_approved_check_does_not_download(tmp_path, monkeypatch):
    path = tmp_path / "active"
    path.write_text("test", encoding="utf-8")
    monkeypatch.setenv("HF_TOKEN_PATH", str(path))
    calls = []
    monkeypatch.setattr(models, "remote", lambda url, **kw: calls.append(kw) or io.BytesIO())
    assert cli.main(["models", "--check-access"]) == 0
    assert calls == [{"token": "test", "method": "HEAD"}]
    assert models.last_access() == "approved"
    assert not (models.model_root() / models.BODY).exists()


def test_disk_before_access(monkeypatch):
    monkeypatch.setattr(models, "remaining", lambda _: 1)
    assert cli.main(["models"]) == 2
    assert models.last_access() == "unknown"
    assert not models.model_root().exists()


@pytest.mark.parametrize("received", [b"miss", b"shorter", b""])
def test_hash_and_size_failure_keep_previous(tmp_path, monkeypatch, received):
    dest = tmp_path / "current"
    dest.write_bytes(b"old")
    monkeypatch.setattr(models, "remote", lambda *a, **kw: io.BytesIO(received))
    with pytest.raises(models.PreparationError, match="damaged"):
        models.download(dest, pin(b"good"))
    assert dest.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.part"))


def test_interrupted_download_is_retryable(tmp_path, monkeypatch):
    class Interrupted(io.BytesIO):
        def read(self, n):
            if self.tell():
                raise OSError()
            return super().read(1)

    dest = tmp_path / "new"
    monkeypatch.setattr(models, "remote", lambda *a, **kw: Interrupted(b"demo"))
    with pytest.raises(models.PreparationError, match="network"):
        models.download(dest, pin(b"demo"))
    assert not dest.exists() and not list(tmp_path.glob("*.part"))


def test_public_recheck_and_selective_repair(monkeypatch):
    files = {"one": pin(b"one", "one"), "two": pin(b"two", "two"), "restricted": {"revision": "a"}}
    monkeypatch.setattr(models, "PINS", {"files": files, "sources": {}})
    calls = []

    def get(url, token=None):
        assert token is None
        calls.append(url)
        return io.BytesIO(url.encode())

    monkeypatch.setattr(models, "remote", get)
    assert models.prepare(public_only=True) == {"one": "ready", "two": "ready"}
    assert calls == ["one", "two"]
    assert cli.main(["models", "--offline", "--public-only"]) == 0
    assert cli.main(["models", "--public-only"]) == 0
    assert len(calls) == 2
    (models.model_root() / "one").write_bytes(b"bad")
    assert models.prepare(public_only=True, offline=True)["one"] == "damaged"
    assert cli.main(["models", "--public-only"]) == 0
    assert calls == ["one", "two", "one"]


def test_selective_source_archive_and_recovery(tmp_path, monkeypatch):
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as bundle:
        bundle.comment = b"rev"
        bundle.writestr("sample-rev/nested/required", b"data")
        bundle.writestr("sample-rev/outside", b"unused")
    data = blob.getvalue()
    spec = {**pin(data), "commit": "rev", "unpacked": 4, "files": {"nested/required": pin(b"data")["sha256"]}}
    monkeypatch.setattr(models, "remote", lambda *a, **kw: io.BytesIO(data))
    models.install_source("sample", spec)
    dest = models.source_dir("sample")
    assert models.source_state(dest, spec) == "ready"
    assert not (dest / "outside").exists()
    for invalid in ({"commit": "other"}, {"unpacked": 2}, {"files": {"nested/required": "0" * 64}},
                    {"files": {"../escape": "0" * 64}}):
        with pytest.raises(models.PreparationError, match="source"):
            models.install_source("sample", {**spec, **invalid})
        assert models.source_state(dest, spec) == "ready"
    (dest / "extra").write_bytes(b"x")
    assert models.source_state(dest, spec) == "damaged"
    models.install_source("sample", spec)
    assert models.source_state(dest, spec) == "ready"


def test_rig_preflight_refuses_unverified_file():
    from motion import build_rig

    with pytest.raises(models.PreparationError, match="damaged"):
        build_rig.build()
    models.atomic_json(models.rig_file(), {"status": "ok"})
    assert models.rig_state() == "damaged"


def test_published_skeleton_and_cached_rest_match(monkeypatch):
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace
    import numpy as np
    from motion import build_rig, mhr_table, rig
    from motion.backends import compat

    names, parents = mhr_table.load()
    assert len(names) == len(parents) == 127
    rows = "".join(f"{n} {p}\n" for n, p in zip(names, parents, strict=True))
    assert hashlib.sha256(rows.encode()).hexdigest() == "2627de1382478f0c0d81fcebb56025e3a3306549505f2d663eba826bb92d0b36"
    pos = np.zeros((127, 3))
    pos[names.index("l_wrist"), 0] = 1
    pos[names.index("r_wrist"), 0] = -1
    pos[names.index("c_head"), 1] = 1
    # The model exposes no skeleton attributes. Only the rest output is needed.
    model = SimpleNamespace(eval=lambda: object())
    torch = SimpleNamespace(jit=SimpleNamespace(load=lambda *args, **kw: model))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(compat, "torchscript", lambda _: nullcontext())
    monkeypatch.setattr(build_rig, "state", lambda *args: "ready")
    monkeypatch.setattr(rig, "zero_rest", lambda *args: (pos, np.tile(np.eye(3), (127, 1, 1))))
    build_rig.build()
    record = json.loads(models.rig_file().read_bytes())
    assert record["names"] == names and record["parents"] == parents
    assert models.rig_state() == "ready"
    for field in ("names", "parents"):
        altered = record[field].copy()
        altered[1], altered[2] = altered[2], altered[1]
        models.atomic_json(models.rig_file(), {**record, field: altered})
        assert models.rig_state() == "damaged"


@pytest.mark.parametrize("count", [126, 128])
def test_mhr_output_count_must_match_table(count):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import numpy as np
    from motion import mhr_table, rig

    torch = SimpleNamespace(zeros=lambda *args, **kw: None, no_grad=nullcontext)
    with pytest.raises(mhr_table.JointCountError, match=f"{count} joints, expected 127"):
        rig.zero_rest(lambda *args: (None, np.zeros((1, count, 8))), torch, "cpu")
    with pytest.raises(mhr_table.JointCountError, match="127 joints"):
        rig.build_rig_record(np.zeros((127, 3)), np.zeros((count, 3, 3)), {})


def test_count_mismatch_reaches_launcher(monkeypatch, capsys):
    monkeypatch.setattr(paths, "korean", lambda: True)
    from types import SimpleNamespace
    from motion import mhr_table

    monkeypatch.setattr(models, "env_python", lambda group: Path(__file__))
    monkeypatch.setattr(models.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=mhr_table.COUNT_ERROR_EXIT))
    monkeypatch.setattr(models, "prepare", lambda **kw: models.generate_rig())
    assert cli.main(["models"]) == 2
    assert "관절 수" in capsys.readouterr().err
    assert not models.rig_file().exists()


# ---- the model that came later, and the face of the body model --------------------------------------------------------
FACE_MODEL = "mediapipe/face_landmarker.task"


def test_a_later_model_does_not_move_the_folder_of_the_others():
    manifest = json.loads(paths.MANIFEST.read_text(encoding="utf-8"))["files"]
    added = json.loads((paths.ROOT / "models" / "added.json").read_text(encoding="utf-8"))
    assert paths.VERSION == "d514e277fbbc1aef" == paths.model_root().name       # another one, and everyone downloads 3.5 GB again
    assert set(added) == {"files"} and set(added["files"]) == {FACE_MODEL} and FACE_MODEL not in manifest
    assert paths.PINS["files"] == manifest | added["files"]
    spec = added["files"][FACE_MODEL]
    assert spec["bytes"] == 3758596 and spec["license"] == "Apache-2.0" and set(spec) == set(manifest["mediapipe/hand_landmarker.task"])
    assert spec["sha256"] == "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


@pytest.fixture
def opened(monkeypatch):
    """MHR as `build_rig` opens it: `opened.module` has what a test needs of the buffers, `opened.times` how often."""
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace
    import numpy as np
    from motion import build_face, build_rig, mhr_table, rig
    from motion.backends import compat

    rng, state = np.random.default_rng(0), SimpleNamespace(times=0)
    table = json.loads(models.FACE_TABLE.read_text(encoding="utf-8"))
    corners = 1 + np.max(table["points"]["corners"])
    faces = np.stack([np.arange(corners - 2), np.arange(1, corners - 1), np.arange(2, corners)], 1)
    values = {"rest": rng.normal(size=(corners, 3)), "faces": faces, "form": rng.normal(size=(45, corners, 3)),
              "move": rng.normal(size=(72, corners, 3))}

    class Tensor:
        def __init__(self, a):
            self.a = a

        detach = cpu = lambda self: self

        def numpy(self):
            return self.a

    def module(names=build_face.BUFFERS):
        root = SimpleNamespace()
        for key, name in names.items():
            *folders, last = name.split(".")
            at = root
            for folder in folders:
                if not hasattr(at, folder):
                    setattr(at, folder, SimpleNamespace())
                at = getattr(at, folder)
            setattr(at, last, Tensor(values[key]))
        return root

    def load(*args, **options):
        state.times += 1
        return SimpleNamespace(eval=lambda: state.module)

    pos, names = np.zeros((127, 3)), mhr_table.load()[0]
    pos[names.index("l_wrist"), 0], pos[names.index("r_wrist"), 0], pos[names.index("c_head"), 1] = 1, -1, 1
    state.module, state.make = module(), module
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(jit=SimpleNamespace(load=load)))
    monkeypatch.setattr(compat, "torchscript", lambda _: nullcontext())
    monkeypatch.setattr(build_rig, "state", lambda *args: "ready")
    monkeypatch.setattr(rig, "zero_rest", lambda *args: (pos, np.tile(np.eye(3), (127, 1, 1))))
    return state


def test_the_face_is_made_with_the_skeleton(tmp_path, monkeypatch, opened):
    from motion import build_face, build_rig

    assert models.face_state() == "missing"
    build_rig.build()
    assert opened.times == 1 and models.rig_state() == models.face_state() == "ready"
    data = paths.face_file().read_bytes()
    record = json.loads(data)
    assert data.strip().count(b"\n") == 0 and list(record) == ["schema", "source", "rest", "move", "form", "normal"]
    assert record["source"] == {"mhr_model_sha256": models.PINS["files"][models.MHR]["sha256"],
                                "table_sha256": hashlib.sha256(models.FACE_TABLE.read_bytes()).hexdigest()}
    assert set(json.loads(models.rig_file().read_bytes())["source"]) == {"mhr_model_sha256", "revision"}
    for name, value in (("schema", "mhr-face/2"), ("rest", record["rest"][1:]), ("move", record["move"][1:]),
                        ("form", record["form"][:-1]), ("normal", []), ("rest", None)):
        models.atomic_json(paths.face_file(), record | {name: value})
        assert models.face_state() == "damaged", name
    paths.face_file().write_bytes(data)
    assert models.face_state() == "ready"
    # Another table makes the face old, and only the face.
    table = tmp_path / "face.json"
    table.write_bytes(models.FACE_TABLE.read_bytes() + b"\n")
    monkeypatch.setattr(models, "FACE_TABLE", table)
    assert models.face_state() == "damaged" and models.rig_state() == "ready"
    # A body model without the buffers of the face still gives the skeleton.
    paths.face_file().unlink()
    models.rig_file().unlink()
    opened.module = opened.make({k: v for k, v in build_face.BUFFERS.items() if k != "move"})
    build_rig.build()
    assert models.rig_state() == "ready" and models.face_state() == "missing"


def installed(monkeypatch):
    """What someone has who installed before the face came: every file but the face model, and the skeleton."""
    files = {name: spec | pin(name.encode(), "https://example.org/" + name) for name, spec in models.PINS["files"].items()}
    monkeypatch.setitem(models.PINS, "files", files)
    monkeypatch.setitem(models.PINS, "sources", {})
    for name in files:
        if name != FACE_MODEL:
            path = models.model_root() / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
    return files


def test_an_older_installation_gets_the_small_file_and_no_question(monkeypatch, capsys, opened):
    from motion import build_rig

    installed(monkeypatch)
    build_rig.build()
    paths.face_file().unlink()
    asked, made = [], []

    def get(url, token=None, method="GET"):
        assert token is None and method == "GET"
        asked.append(url)
        return io.BytesIO(url.removeprefix("https://example.org/").encode())

    def generate():
        made.append(1)
        build_rig.build()

    monkeypatch.setattr(models, "remote", get)
    monkeypatch.setattr(models, "check_access", lambda *a, **k: pytest.fail("asked for a login"))
    monkeypatch.setattr(models, "generate_rig", generate)
    before = models.inventory()
    assert {name for name, state in before.items() if state != "ready"} == {FACE_MODEL, "face"}
    assert cli.main(["models"]) == 0
    assert asked == ["https://example.org/" + FACE_MODEL] and made == [1]
    assert set(models.inventory().values()) == {"ready"}
    assert cli.main(["models"]) == 0 and len(asked) == len(made) == 1            # and nothing is left to do
    for lost in (paths.face_file(), models.rig_file()):
        lost.unlink()
        assert cli.main(["models"]) == 0
    assert len(asked) == 1 and made == [1] * 3 and set(models.inventory().values()) == {"ready"}


@pytest.mark.parametrize("korean,words", [(True, "인체 모델의 얼굴을 읽지 못했어요"), (False, "Could not read the face of the body model")])
def test_a_face_that_cannot_be_made_is_said(monkeypatch, capsys, opened, korean, words):
    from types import SimpleNamespace
    from motion import build_rig

    installed(monkeypatch)
    (models.model_root() / FACE_MODEL).write_bytes(FACE_MODEL.encode())
    opened.module = opened.make({})
    monkeypatch.setattr(paths, "korean", lambda: korean)
    monkeypatch.setattr(models, "env_python", lambda group: Path(__file__))
    monkeypatch.setattr(models.subprocess, "run", lambda *a, **kw: build_rig.build() or SimpleNamespace(returncode=0))
    assert cli.main(["models"]) == 2
    assert words in capsys.readouterr().err and models.rig_state() == "ready"


def test_source_cache_is_outside_checkout(monkeypatch):
    monkeypatch.setenv("VTA_HOME", str(paths.ROOT / "local"))
    assert cli.main(["models", "--offline"]) == 2
    assert not Path(paths.ROOT / "local").exists()


@pytest.mark.parametrize("size", [0, 1, 9, 10, 11, 25])
def test_a_hash_reads_in_large_pieces_and_stays_the_same(tmp_path, monkeypatch, size):
    monkeypatch.setattr(models, "READ", 10)
    path = tmp_path / "file"
    path.write_bytes(os.urandom(size))
    assert models.digest(path) == hashlib.sha256(path.read_bytes()).hexdigest()
