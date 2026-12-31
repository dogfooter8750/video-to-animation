# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
import hashlib
import io
import re
import tomllib
import zipfile

import pytest

from tools import check_public_tree as gate


@pytest.mark.parametrize("value,kind", [
    ("D" + ":/" + "folder/example", "path"),
    ("C" + ":" + chr(92) + "Users" + chr(92) + "name", "path"),
    ("/" + "home" + "/person", "path"),
    ("10." + "12.13.14", "private-address"),
    ("100." + "90.0.1", "private-address"),
    ("172." + "16.0.2", "private-address"),
    ("192." + "168.0.3", "private-address"),
    ("fd" + "12:1234::1", "private-address"),
    ("person" + "@example.org", "email"),
    ("hf_" + "x" * 26, "credential"),
    ("github_pat_" + "y" * 32, "credential"),
    ("password=" + "z" * 18, "credential"),
    ("-----BEGIN " + "PRIVATE KEY-----", "credential"),
])
def test_detection_in_text_and_binary(value, kind):
    assert kind in gate.scan("note.txt", value.encode())
    name = "assets/mannequin/mannequin.blend"
    for encoding in ("ascii", "utf-16le", "utf-16be"):
        payload = b"BLENDER\0" + value.encode(encoding) + b"\0"
        assert kind in gate.scan(name, payload)


def test_packed_numbers_do_not_spell_a_path():
    name = "assets/mannequin/mannequin.fbx"
    head = gate.BINARY[name] + b"\0"
    for chance in (" w" + ":/" + "F", "Y" + ":/" + "K", "q" + ":" + chr(92) + "ab c"):
        assert not gate.scan(name, head + chance.encode() + b"\0")
        assert "path" in gate.scan("note.txt", chance.encode())
    for real in ("F" + ":/" + "a/b/c", "x " + "F" + ":" + chr(92) * 2 + "cache"):
        assert "path" in gate.scan(name, head + real.encode() + b"\0")
    # A web address with a password in it does not lose its start.
    assert "credential" in gate.scan(name, head + b"http:" + b"//u:pw@" + b"host\0")


def test_approved_and_forbidden_patterns():
    assert not gate.findings("test" + "@users.noreply.github.com")
    # Every other address counts, a send-only one too.
    assert "email" in gate.findings("Name <noreply" + "@example.org>")
    assert "email" in gate.findings("test" + "@users.noreply.github.com.example.org")
    assert not gate.findings("nvidia-curand==" + "10." + "4.2.66 " + chr(92))
    for name in ("untracked/example.ckpt", "models/mhr_rig.json", "mhr_face.json"):
        assert "forbidden-file" in gate.scan(name, b"")
    assert not gate.scan("mappings/face.json", b"{}")
    assert "unknown-binary" in gate.scan("readme.md", b"\0")
    # The pictures of the room are known by their names, and only as JPEG files.
    assert not gate.scan("assets/room/sweep.jpg", b"\xff\xd8\xff\xe0\0\x10JFIF\0")
    assert "unknown-binary" in gate.scan("assets/room/sweep.jpg", b"RIFF\0")
    assert "unknown-binary" in gate.scan("assets/room/another.jpg", b"\xff\xd8\xff\0")
    assert "unknown-binary" in gate.scan("assets/mannequin/mannequin.blend", b"wrong")


def test_allowlist_change_and_zip_boundary(tmp_path):
    target = tmp_path / "example.txt"
    target.write_bytes(b"reviewed")
    record = tmp_path / gate.RECORD
    record.parent.mkdir()
    pins = {target.name: hashlib.sha256(target.read_bytes()).hexdigest()}
    record.write_bytes(gate.canonical(pins))
    assert not gate.checkout(tmp_path, pins)
    extra = tmp_path / "cache"
    extra.write_bytes(b"local")
    assert ("cache", "unlisted") in gate.checkout(tmp_path, pins)
    with zipfile.ZipFile(io.BytesIO(gate.archive(tmp_path))) as archive:
        assert "cache" not in archive.namelist()
    extra.unlink()
    target.write_bytes(b"changed")
    with pytest.raises(ValueError):
        gate.archive(tmp_path)
    assert not gate.checkout(tmp_path, pins, refresh=True)
    assert pins == gate.manifest(tmp_path)
    record.write_bytes(gate.canonical({"../outside": "0" * 64}))
    with pytest.raises(ValueError):
        gate.archive(tmp_path)


def test_only_the_files_of_the_mannequin_may_be_large(tmp_path):
    for name, limit in (("web/app.js", 10), *((model, 48) for model in gate.BINARY)):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        for size, fine in ((limit * 1024 ** 2, True), (limit * 1024 ** 2 + 1, False)):
            with path.open("wb") as file:
                file.truncate(size)
            if fine:
                assert len(gate.listed_file(tmp_path, name)) == size
            else:
                with pytest.raises(ValueError):
                    gate.listed_file(tmp_path, name)
        path.unlink()


def test_the_history_holds_only_reviewed_files(monkeypatch):
    """A deleted file is still in it, so its name is written down when it goes."""
    assert not gate.DELETED & gate.manifest().keys()
    names = ("web/app.js", "web/gone.js", "notes.txt")
    answers = {"rev-list": "c" * 40, "cat-file": "text", "ls-tree": "\0".join(f"100644 blob {'b' * 40}\t{n}" for n in names)}
    monkeypatch.setattr(gate, "git_bytes", lambda command, *args: answers[command].encode())
    monkeypatch.setattr(gate, "DELETED", {"web/gone.js"})
    assert gate.history({"web/app.js": ""}) == [("notes.txt", "git-unlisted")]


def test_project_license_coverage():
    names = set(gate.manifest()) | {gate.RECORD}
    names -= {"LICENSE", "LICENSES/GPL-3.0-or-later.txt", "LICENSES/Apache-2.0.txt", "NOTICE",
              "LICENSES/AGPL-3.0-or-later.txt"}
    # License texts and result videos are covered by their own license files and test_showcase.py.
    names = {n for n in names if not n.startswith(("LICENSES/", "docs/media/"))}
    assert (gate.ROOT / "LICENSES/AGPL-3.0-or-later.txt").read_bytes() == (gate.ROOT / "LICENSE").read_bytes()
    with (gate.ROOT / "REUSE.toml").open("rb") as file:
        annotation, head, *videos = tomllib.load(file)["annotations"]
    assert all(name.startswith("docs/media/") for video in videos for name in video["path"])
    assert annotation["SPDX-License-Identifier"] == "AGPL-3.0-or-later"
    assert annotation["SPDX-FileCopyrightText"] == "2026 dogfooter and contributors"
    assert head["SPDX-License-Identifier"] == "AGPL-3.0-or-later AND Apache-2.0"
    assert head["SPDX-FileCopyrightText"][:2] == ["2026 Google LLC", "Meta Platforms, Inc. and affiliates"]
    assert set(head["path"]) == set(gate.BINARY)
    external_headers = {*annotation["path"], *head["path"]}
    assert external_headers == {name for name in names if name.endswith(".json")} | set(gate.BINARY) | {
        "assets/mannequin/bones.txt", "assets/mannequin/bones_followers.txt", "assets/mannequin/bones_hands.txt", "NOTICE"
    }
    permission = "AGPL section 7 additional permission for specified Meta components. See NOTICE."
    for name in names - external_headers:
        head = gate.listed_file(gate.ROOT, name)[:400].decode("utf-8", "ignore")
        if name == "mappings/mhr_skeleton.txt":
            # REUSE-IgnoreStart
            assert "SPDX-License-Identifier: Apache-2.0" in head
            assert "Meta Platforms, Inc. and affiliates" in head
            assert "AGPL" not in head
            # REUSE-IgnoreEnd
            continue
        if name.startswith("unity/"):
            # This one is copied into other people's projects, so it does not carry the AGPL.
            # REUSE-IgnoreStart
            assert re.search(r"SPDX-License-Identifier: Apache-2\.0\r?$", head, re.M), name
            assert "AGPL" not in head, name
            # REUSE-IgnoreEnd
            continue
        blender = name.startswith("blender/")
        license_id = "GPL-3.0-or-later" if blender else "AGPL-3.0-or-later"
        # The identifier ends its line (or comment), otherwise REUSE cannot read it.
        # REUSE-IgnoreStart
        line = rf"SPDX-License-Identifier: {re.escape(license_id)}[ \t]*(?:-->|\*/)?\r?$"
        # REUSE-IgnoreEnd
        assert re.search(line, head, re.M), name
        code = name.endswith((".py", ".sh", ".ps1", ".js", ".mjs", ".css", ".html"))
        assert (permission in head) == (code and not blender), name
        if not blender:
            assert "AGPL section 7(b) attribution applies. See NOTICE." in head, name


def test_notice_matches_pins_and_ships_the_table_license():
    from motion.models import MHR, PINS

    notice = (gate.ROOT / "NOTICE").read_text(encoding="utf-8")
    term, permission = notice.split("Additional permission under GNU AGPL version 3, section 7")
    assert "video-to-animation by dogfooter\nhttps://github.com/dogfooter8750/video-to-animation" in term
    for key in ("sam-3d-body", "dinov3"):
        assert PINS["sources"][key]["commit"] in permission
    assert PINS["files"][MHR]["revision"] in permission
    assert "section 13" in permission and "section 7(b)" in permission
    with zipfile.ZipFile(io.BytesIO(gate.archive())) as archive:
        license_text = archive.read("LICENSES/Apache-2.0.txt")
        assert hashlib.sha256(license_text).hexdigest() == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
        revision = "137525d1f27011afe65e475b9b3071518d43f954"
        for path in ("NOTICE", "THIRD_PARTY_NOTICES.md", "REUSE.toml", "mappings/mhr_skeleton.txt"):
            assert revision in archive.read(path).decode("utf-8")
        for path in ("NOTICE", "THIRD_PARTY_NOTICES.md"):
            assert "MHR/releases/download/v1.2.2/mhr-assets-v1-lod1.zip" in archive.read(path).decode("utf-8")
        for path in ("NOTICE", "THIRD_PARTY_NOTICES.md", "REUSE.toml"):
            assert "google/GNM/tree/69a73d4e70c0daacdb2af9e71cc8e52260868781" in archive.read(path).decode("utf-8")
