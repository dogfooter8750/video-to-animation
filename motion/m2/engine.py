# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""엔진의 출처와 약관 사본을 검증한다."""
from pathlib import Path
from typing import Mapping
from ..io import read_json


def export_gate(draft, base=None) -> tuple[bool, str]:
    """내보내기 문. 통과면 `(True, "")`, 막히면 `(False, "<코드>: <까닭>")`.

    `draft` = `draft.json` 의 내용(dict) 또는 그 파일 경로. 통과 조건(차례대로 본다):
      1. `engine` 칸이 있다                                   — 아니면 `engine_missing`
      2. `engine.commercial_ok is True`(참인 불, 문자열 · 1 은 안 됨) — 아니면 `commercial_ok_false`
      3. `engine.license_snapshot` 이 가리키는 파일이 있다(비어 있지 않은 일반 파일) — 아니면 `license_snapshot_missing`
    상대 경로의 `license_snapshot` 은 `base`(없으면 `draft` 가 파일이면 그 폴더, 아니면 현재 폴더) 기준으로 찾는다.
    """
    folder = None
    if isinstance(draft, (str, Path)):
        path = Path(draft)
        folder = path.parent
        try:
            draft = read_json(path)
        except (OSError, ValueError) as e:
            return False, f"draft_unreadable: {path} 를 읽을 수 없다({e})"
    if not isinstance(draft, Mapping):
        return False, "draft_unreadable: draft 가 JSON 객체가 아니다"
    eng = draft.get("engine")
    if not isinstance(eng, Mapping):
        return False, "engine_missing: draft 에 engine 칸이 없다 — 어느 엔진 결과인지 알 수 없어 내보낼 수 없다"
    if eng.get("commercial_ok") is not True:
        return False, (f"commercial_ok_false: 엔진 '{eng.get('name')}'({eng.get('license')}) 결과는 상업 이용이 확인되지 않아 "
                       "내보내기를 막는다(연구용으로만 본다)")
    snap = eng.get("license_snapshot")
    if not isinstance(snap, str) or not snap.strip():
        return False, "license_snapshot_missing: 라이선스 사본(license_snapshot) 칸이 비었다"
    sp = Path(snap)
    if not sp.is_absolute():
        root = Path(base) if base is not None else (folder if folder is not None else Path.cwd())
        sp = root / sp
    try:
        ok = sp.is_file() and sp.stat().st_size > 0
    except OSError:
        ok = False
    if not ok:
        return False, f"license_snapshot_missing: 라이선스 사본 파일이 없거나 비어 있다({snap})"
    return True, ""
