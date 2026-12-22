# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""파일 입출력 공통 (T01). 엔진 기술 설계 2절 '공통 규칙'.

- JSON: UTF-8 · BOM 없음 · `allow_nan=False`. 임시 파일에 쓴 뒤 바꿔치기(`os.replace`)한다.
- 큰 배열: 같은 이름의 `.npz`(실수는 `float32`).
- 파일마다 `schema`(예 `"draft/1"`). 읽는 쪽은 이름 · 주 번호가 다르면 멈춘다.
- 단계의 입력 지문: 입력 파일들의 SHA-256 을 이어 붙이고 옵션과 함께 다시 해시한다(8.3절 재개 판정).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .paths import replace_file


def read_image(path, flags=None):
    """`cv2.imread` for any folder name. OpenCV opens path strings with the Windows ANSI code page,
    so a Korean or Japanese user name makes it return `None`; Python reads the file instead."""
    import cv2
    try:
        data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR if flags is None else flags) if data.size else None


class SchemaError(ValueError):
    """`schema` 칸이 없거나 이름 · 주 번호가 기대와 다르다."""


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"JSON 으로 쓸 수 없는 값: {type(o).__name__}")


def dumps_json(obj, indent: int | None = None) -> str:
    """UTF-8 로 그대로 쓸 문자열(한글 이스케이프 안 함). NaN · Infinity 는 `ValueError`."""
    separators = None if indent is not None else (",", ":")
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=indent, separators=separators, default=_json_default)


def canonical_json(obj) -> str:
    """해시용 정규형: 키 정렬 · 공백 없음 · ASCII 이스케이프."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False, default=_json_default)


def _tmp_name(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def write_bytes_atomic(path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_name(path)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        replace_file(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def write_text_atomic(path, text: str) -> None:
    write_bytes_atomic(path, text.encode("utf-8"))


def write_json(path, obj, indent: int | None = None) -> None:
    """JSON 을 임시 파일에 쓴 뒤 바꿔치기한다. 직렬화가 실패하면(NaN 포함) 원래 파일은 그대로다."""
    data = dumps_json(obj, indent=indent).encode("utf-8")  # 먼저 전부 만든다 — 실패해도 파일을 건드리지 않음
    write_bytes_atomic(path, data)


def _reject_constant(name):
    raise ValueError(f"JSON 에 {name} 은 쓸 수 없다")


def read_json(path, schema: str | None = None):
    """JSON 을 읽는다. `schema="draft/1"` 을 주면 이름과 주 번호를 확인한다(`SchemaError`)."""
    path = Path(path)
    for i in range(200):
        try:
            raw = path.read_bytes()
            break
        except PermissionError:
            if i == 199:
                raise
            time.sleep(min(0.005 * (1 + i), 0.05))
    obj = json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_constant)
    if schema is not None:
        check_schema(obj, schema)
    return obj


def parse_schema(value) -> tuple[str, int]:
    """`"draft/1"` → `("draft", 1)`. `"x/2.1"` 처럼 점이 있으면 주 번호만 본다."""
    if not isinstance(value, str) or "/" not in value:
        raise SchemaError(f"schema 칸이 '이름/번호' 꼴이 아니다: {value!r}")
    name, _, ver = value.partition("/")
    major = ver.split(".")[0]
    if not name or not major.isdigit():
        raise SchemaError(f"schema 칸이 '이름/번호' 꼴이 아니다: {value!r}")
    return name, int(major)


def check_schema(obj, expect: str) -> None:
    """`obj["schema"]` 가 기대(`"이름/주번호"`)와 같은 이름 · 같은 주 번호가 아니면 `SchemaError`."""
    want_name, want_major = parse_schema(expect)
    if not isinstance(obj, Mapping) or "schema" not in obj:
        raise SchemaError(f"schema 칸이 없다(기대 {expect})")
    got_name, got_major = parse_schema(obj["schema"])
    if got_name != want_name or got_major != want_major:
        raise SchemaError(f"schema 가 다르다: 기대 {expect}, 실제 {obj['schema']}")


def write_npz(path, compress: bool = False, **arrays) -> None:
    """배열 묶음을 `.npz` 로 바꿔치기 쓴다. 실수 배열은 `float32`, 정수 · 불 배열은 그대로."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        if a.dtype.kind == "f":
            if not np.all(np.isfinite(a)):
                raise ValueError(f"{k}: 유한하지 않은 값(NaN · Inf)이 있다")
            a = a.astype(np.float32)
        out[k] = a
    tmp = _tmp_name(path)
    try:
        with open(tmp, "wb") as f:
            (np.savez_compressed if compress else np.savez)(f, **out)
            f.flush()
            os.fsync(f.fileno())
        replace_file(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def read_npz(path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def sha256_file(path, chunk: int = 1 << 20) -> str:
    """파일의 SHA-256 (소문자 16진 64자)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Fingerprint(str):
    """단계의 입력 지문 `"sha256:<hex>"`(그냥 문자열처럼 쓴다). `legacy` 는 **옛 방식**(파일 바이트 그대로 해시)으로 낸 같은 입력의 지문이다 —
    `Job.stage_begin` 이 이미 기록된 옛 지문과도 견주어, 새 방식으로 바꾸기 전에 만든 작업이 괜히 다시 돌지 않게 한다."""

    legacy: str | None = None


def _stable_file_sha(path) -> str:
    """입력 파일 하나의 해시. `clip.json` 은 **`rights`(출처 · 권리 메모) 칸을 뺀** 정규형으로 해시한다 — 메모는 어느 단계의 결과에도 영향이 없는데,
    바이트 그대로 해시하면 메모를 고칠 때마다 `m2.draft` · `m3.solve` · `m5.bake` · `m6.*` 가 줄줄이 낡아져 끝난 작업이 '멈춘 작업'으로 보이고(2026-12-10 실측 E3),
    다음 `run` 이 올려 둔 다듬기 판(`m3/refined.*`)까지 다시 풀어 덮을 수 있었다."""
    if Path(path).name == "clip.json":
        try:
            obj = json.loads(Path(path).read_bytes().decode("utf-8-sig"))
            if isinstance(obj, dict):
                obj.pop("rights", None)
                return hashlib.sha256(canonical_json(obj).encode("ascii")).hexdigest()
        except (OSError, ValueError, TypeError):
            pass
    return sha256_file(path)


def inputs_hash(paths: Iterable, options=None) -> Fingerprint:
    """단계의 입력 지문 `"sha256:<hex>"`: 입력 파일 해시를 차례로 이어 붙이고 옵션(정규형 JSON)을 더해 다시 해시한다. `clip.json` 은 `rights` 를 뺀 내용으로(`_stable_file_sha`).

    돌려주는 값의 `.legacy` 는 옛 방식(모든 파일을 바이트 그대로) 지문 — 같으면 `None`. 파일 차례는 호출하는 쪽이 정한다(같은 단계는 늘 같은 차례로 부를 것). 파일이 없으면 `FileNotFoundError`.
    """
    h, hl = hashlib.sha256(), hashlib.sha256()
    for p in paths:
        h.update(_stable_file_sha(p).encode("ascii"))
        h.update(b"\n")
        hl.update(sha256_file(p).encode("ascii"))
        hl.update(b"\n")
    opt = canonical_json({} if options is None else options).encode("ascii")
    h.update(opt)
    hl.update(opt)
    fp = Fingerprint("sha256:" + h.hexdigest())
    legacy = "sha256:" + hl.hexdigest()
    fp.legacy = legacy if legacy != str(fp) else None
    return fp


def tree_size(path) -> int:
    """폴더(또는 파일)의 전체 바이트 수. 읽는 중에 사라진 파일은 건너뛴다."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total
