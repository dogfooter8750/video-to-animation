# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
import hashlib
import io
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


def test_approved_and_forbidden_patterns():
    assert not gate.findings("test" + "@users.noreply.github.com")
    assert not gate.findings("nvidia-curand==" + "10." + "4.2.66 " + chr(92))
    assert "forbidden-file" in gate.scan("untracked/example.ckpt", b"")
    assert "unknown-binary" in gate.scan("readme.md", b"\0")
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


def test_project_license_coverage():
    names = set(gate.manifest()) | {gate.RECORD}
    names -= {"LICENSE", "LICENSES/GPL-3.0-or-later.txt", "NOTICE"}
    with (gate.ROOT / "REUSE.toml").open("rb") as file:
        annotation, = tomllib.load(file)["annotations"]
    assert annotation["SPDX-License-Identifier"] == "AGPL-3.0-or-later"
    assert annotation["SPDX-FileCopyrightText"] == "2026 dogfooter and contributors"
    external_headers = set(annotation["path"])
    assert external_headers == {name for name in names if name.endswith(".json")} | set(gate.BINARY) | {
        "assets/mannequin/bones.txt"
    }
    for name in names - external_headers:
        head = gate.listed_file(gate.ROOT, name)[:400].decode("utf-8", "ignore")
        blender = name.startswith("blender/") or name == "assets/mannequin/make_mannequin.py"
        license_id = "GPL-3.0-or-later" if blender else "AGPL-3.0-or-later"
        assert f"SPDX-License-Identifier: {license_id}" in head, name
        if not blender:
            assert "NOTICE" in head, name
