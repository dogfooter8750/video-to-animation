# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""T01 입출력 시험: 바꿔치기 쓰기 · 스키마 확인 · 입력 지문 · npz."""
import hashlib
import json
import os
import threading

import numpy as np
import pytest

from motion import io as mio


def leftovers(folder):
    return [p.name for p in folder.iterdir() if p.name.endswith(".tmp")]


# --- write_json ---------------------------------------------------------------
def test_write_json_utf8_no_bom_and_korean_raw(tmp_path):
    p = tmp_path / "a.json"
    mio.write_json(p, {"schema": "x/1", "글": "한글 ✓", "n": 3})
    raw = p.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")  # BOM 없음
    assert "한글".encode("utf-8") in raw  # \uXXXX 로 이스케이프하지 않는다
    assert json.loads(raw.decode("utf-8"))["글"] == "한글 ✓"
    assert leftovers(tmp_path) == []


def test_write_json_creates_parent_and_indent(tmp_path):
    p = tmp_path / "deep" / "dir" / "a.json"
    mio.write_json(p, {"a": [1, 2]}, indent=2)
    assert "\n" in p.read_text(encoding="utf-8")
    assert mio.read_json(p) == {"a": [1, 2]}


def test_write_json_rejects_nan_and_keeps_old_file(tmp_path):
    p = tmp_path / "a.json"
    mio.write_json(p, {"v": 1})
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            mio.write_json(p, {"v": bad})
    assert mio.read_json(p) == {"v": 1}  # 원래 파일 그대로
    assert leftovers(tmp_path) == []


def test_write_json_numpy_values(tmp_path):
    p = tmp_path / "a.json"
    mio.write_json(p, {"s": np.float32(1.5), "i": np.int64(7), "b": np.bool_(True), "a": np.arange(3)})
    assert mio.read_json(p) == {"s": 1.5, "i": 7, "b": True, "a": [0, 1, 2]}
    with pytest.raises(ValueError):
        mio.write_json(p, {"a": np.array([1.0, np.nan])})


def test_write_json_failure_midway_keeps_old_and_cleans_tmp(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    mio.write_json(p, {"v": "old"})

    def boom(src, dst):
        raise OSError("디스크 오류 흉내")

    monkeypatch.setattr(mio.os, "replace", boom)
    with pytest.raises(OSError):
        mio.write_json(p, {"v": "new"})
    monkeypatch.undo()
    assert mio.read_json(p) == {"v": "old"}
    assert leftovers(tmp_path) == []


def test_write_json_readers_never_see_partial_file(tmp_path):
    """쓰는 쪽이 계속 바꿔치기하는 동안 읽는 쪽은 늘 완전한 JSON 만 본다."""
    p = tmp_path / "a.json"
    mio.write_json(p, {"i": 0, "arr": [0] * 20000})
    stop = threading.Event()
    errors = []
    reads = [0]

    def writer():
        i = 1
        while not stop.is_set():
            mio.write_json(p, {"i": i, "arr": [i] * 20000})
            i += 1

    def reader():
        while not stop.is_set():
            try:
                d = mio.read_json(p)
                assert all(x == d["i"] for x in d["arr"]) and len(d["arr"]) == 20000
                reads[0] += 1
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
                return

    ts = [threading.Thread(target=writer), threading.Thread(target=reader), threading.Thread(target=reader)]
    for t in ts:
        t.start()
    threading.Event().wait(1.5)
    stop.set()
    for t in ts:
        t.join()
    assert errors == []
    assert reads[0] > 20
    assert leftovers(tmp_path) == []


# --- read_json · schema -----------------------------------------------------------
def test_read_json_tolerates_bom_and_rejects_nan_constant(tmp_path):
    p = tmp_path / "a.json"
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps({"a": 1}).encode())
    assert mio.read_json(p) == {"a": 1}
    p.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        mio.read_json(p)


def test_schema_check(tmp_path):
    p = tmp_path / "d.json"
    mio.write_json(p, {"schema": "draft/1", "x": 1})
    assert mio.read_json(p, schema="draft/1")["x"] == 1
    mio.write_json(p, {"schema": "draft/1.3"})  # 부 번호는 무시
    mio.read_json(p, schema="draft/1")
    for obj, expect in [
        ({"schema": "draft/2"}, "draft/1"),  # 주 번호가 다르면 멈춘다
        ({"schema": "refined/1"}, "draft/1"),  # 이름이 다르면 멈춘다
        ({"x": 1}, "draft/1"),  # schema 칸이 없다
        ({"schema": "draft"}, "draft/1"),  # 꼴이 틀림
        ({"schema": "draft/x"}, "draft/1"),
        ([1, 2], "draft/1"),
    ]:
        mio.write_json(p, obj)
        with pytest.raises(mio.SchemaError):
            mio.read_json(p, schema=expect)
    assert mio.parse_schema("poses/2") == ("poses", 2)


# --- sha256 · inputs_hash ---------------------------------------------------------------
def test_sha256_file_known_value(tmp_path):
    p = tmp_path / "abc.bin"
    p.write_bytes(b"abc")
    assert mio.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    big = tmp_path / "big.bin"
    data = os.urandom(3 * (1 << 20) + 17)  # 청크 경계를 넘는 크기
    big.write_bytes(data)
    assert mio.sha256_file(big) == hashlib.sha256(data).hexdigest()
    assert mio.sha256_file(big, chunk=4096) == hashlib.sha256(data).hexdigest()


def test_inputs_hash_semantics(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"A" * 100)
    b.write_bytes(b"B" * 100)
    h = mio.inputs_hash([a, b], {"engine": "x", "n": 1})
    assert h.startswith("sha256:") and len(h) == 7 + 64
    # 같은 입력이면 같다(옵션의 키 차례는 상관없다)
    assert mio.inputs_hash([a, b], {"n": 1, "engine": "x"}) == h
    assert mio.inputs_hash([str(a), str(b)], {"engine": "x", "n": 1}) == h
    # 옵션 · 파일 내용 · 파일 차례가 바뀌면 달라진다
    assert mio.inputs_hash([a, b], {"engine": "x", "n": 2}) != h
    assert mio.inputs_hash([b, a], {"engine": "x", "n": 1}) != h
    b.write_bytes(b"B" * 99)
    assert mio.inputs_hash([a, b], {"engine": "x", "n": 1}) != h
    # 옵션이 없으면 빈 옵션과 같다. 한글 옵션도 안정적이다.
    assert mio.inputs_hash([a]) == mio.inputs_hash([a], {})
    assert mio.inputs_hash([a], {"제목": "한글"}) == mio.inputs_hash([a], {"제목": "한글"})
    # 입력 파일이 없으면 오류(조용히 넘어가지 않는다)
    with pytest.raises(FileNotFoundError):
        mio.inputs_hash([tmp_path / "없음.bin"])


# --- npz ----------------------------------------------------------------------------------
def test_write_npz_float32_and_kinds(tmp_path):
    p = tmp_path / "d.npz"
    mio.write_npz(
        p,
        rot=np.random.default_rng(0).normal(size=(4, 26, 4)),  # float64 → float32
        valid=np.array([True, False, True, True]),
        idx=np.arange(4, dtype=np.int64),
        u8=np.zeros((4, 2), np.uint8),
    )
    z = mio.read_npz(p)
    assert z["rot"].dtype == np.float32 and z["rot"].shape == (4, 26, 4)
    assert z["valid"].dtype == bool
    assert z["idx"].dtype == np.int64
    assert z["u8"].dtype == np.uint8
    assert leftovers(tmp_path) == []
    assert p.suffix == ".npz" and sorted(os.listdir(tmp_path)) == ["d.npz"]  # '.npz.npz' 가 생기지 않는다


def test_write_npz_rejects_nan_keeps_old(tmp_path):
    p = tmp_path / "d.npz"
    mio.write_npz(p, a=np.ones(3))
    with pytest.raises(ValueError):
        mio.write_npz(p, a=np.array([1.0, np.nan]))
    assert np.array_equal(mio.read_npz(p)["a"], np.ones(3, np.float32))
    assert leftovers(tmp_path) == []


def test_write_npz_compressed_roundtrip(tmp_path):
    p = tmp_path / "c.npz"
    x = np.linspace(0, 1, 1000)
    mio.write_npz(p, compress=True, x=x)
    assert np.allclose(mio.read_npz(p)["x"], x, atol=1e-7)


def test_tree_size(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"1" * 10)
    (tmp_path / "y.bin").write_bytes(b"2" * 5)
    assert mio.tree_size(tmp_path) == 15
    assert mio.tree_size(tmp_path / "y.bin") == 5


# --- 구현 10차(E3 실측): clip.json 의 출처 메모(rights)는 단계 입력 지문에 넣지 않는다 ----------------------------------------------------------
def _clip(path, rights=None, frames=40):
    memo = {} if rights is None else {"rights": rights}                      # 새로 쓰는 clip.json 에는 그 칸이 없다
    mio.write_json(path, {"schema": "clip/1", "frames": frames, "fps": {"num": 25, "den": 1}, "width": 320, "height": 240, **memo, "cuts": []}, indent=1)
    return path


def test_inputs_hash_ignores_the_rights_memo_in_clip_json_but_not_other_fields(tmp_path):
    a = tmp_path / "clip.json"
    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"video")
    h0 = mio.inputs_hash([a if _clip(a, {"kind": None, "note": ""}) else a, mp4], {"k": 1})
    _clip(a, {"kind": "self_shot", "note": "내가 찍음"})
    h1 = mio.inputs_hash([a, mp4], {"k": 1})
    assert str(h0) == str(h1) and h0.startswith("sha256:")                   # 메모를 고쳐도 같은 입력이다
    _clip(a)
    assert "rights" not in mio.read_json(a)
    assert str(mio.inputs_hash([a, mp4], {"k": 1})) == str(h0)               # 그 칸이 없는 새 clip.json 도 같은 입력이다
    _clip(a, {"kind": "other", "note": "x"}, frames=41)
    assert str(mio.inputs_hash([a, mp4], {"k": 1})) != str(h0)               # 다른 칸이 바뀌면 달라진다
    other = tmp_path / "other.json"                                          # 이름이 clip.json 이 아닌 파일은 바이트 그대로
    _clip(other, {"kind": None, "note": ""})
    ho = mio.inputs_hash([other], {})
    _clip(other, {"kind": "other", "note": "바뀜"})
    assert str(mio.inputs_hash([other], {})) != str(ho)


def test_inputs_hash_carries_the_legacy_fingerprint_made_the_old_way(tmp_path):
    import hashlib

    a = tmp_path / "clip.json"
    _clip(a, {"kind": "other", "note": "m"})
    mp4 = tmp_path / "x.bin"
    mp4.write_bytes(b"x")
    h = mio.inputs_hash([a, mp4], {"k": 2})
    old = hashlib.sha256()                                                   # 옛 방식: 모든 파일을 바이트 그대로
    for p in (a, mp4):
        old.update(mio.sha256_file(p).encode("ascii"))
        old.update(b"\n")
    old.update(mio.canonical_json({"k": 2}).encode("ascii"))
    assert h.legacy == "sha256:" + old.hexdigest() and h.legacy != str(h)
    plain = mio.inputs_hash([mp4], {"k": 2})                                 # clip.json 이 없으면 새 지문 = 옛 지문(따로 둘 까닭이 없다)
    assert plain.legacy is None


def test_inputs_hash_of_a_broken_clip_json_falls_back_to_bytes(tmp_path):
    a = tmp_path / "clip.json"
    a.write_text("{깨짐", encoding="utf-8")
    h = mio.inputs_hash([a], {})
    a.write_text("{다르게 깨짐", encoding="utf-8")
    assert str(mio.inputs_hash([a], {})) != str(h)
