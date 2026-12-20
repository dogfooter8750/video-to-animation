# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""작업 상태 · 재개 · 잠금 (T01). 엔진 기술 설계 2.8절 · 8절.

작업 하나 = 폴더 하나 `work/jobs/<job_id>/`, 상태는 그 안의 `job.json`(스키마 `job/1`).
`Job` 은 상태를 들고 있지 않는다 — 메서드마다 파일을 읽고(`_txn`) 고쳐 쓴다. 그래서 실행기 · 화면 서버 ·
`motion status` 같은 서로 다른 프로세스가 같은 작업을 만져도 서로의 쓰기를 덮지 않는다.

단계 재개 규칙(8.3절)
  - `stage_begin(name, inputs)`: 단계가 `done` 이고 `inputs` 가 같고 산출 파일이 모두 있으면 `False`(건너뜀).
    아니면 `running` 으로 바꾸고 `True`. 이때 이 단계에 기대는 뒤 단계(`STAGE_UPSTREAM` 의 하류)는 `stale` 이 된다.
  - 잠금: `job.json` 의 `lock = {pid, token, heartbeat}`. 10초마다 heartbeat, 60초 넘게 끊기면 죽은 것으로 보고 넘겨받는다.
    넘겨받을 때 `running` 인 채 끊긴 단계는 `failed: interrupted` 가 된다.
"""
from __future__ import annotations

import os
import re
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .paths import job_bytes, work_root
from .io import read_json, tree_size, write_json

SCHEMA = "job/1"

STATES = ("queued", "running", "needs_user", "done", "failed", "canceled")
STAGE_STATUSES = ("pending", "running", "done", "failed", "skipped", "stale")

#: 8.2절 단계 차례
STAGES = (
    "m0.fetch", "m0.clip", "m0.cuts", "m1.track", "m2.kp2d", "m2.infer", "m2.draft",
    "m3.solve", "m5.bake", "m6.render", "m6.compose", "m6.metrics",
)

#: 단계 → 바로 앞(상류) 단계들. 앞 단계가 다시 돌면 이 그림에서 뒤(하류)에 있는 단계는 `stale` 이 된다.
STAGE_UPSTREAM: dict[str, tuple[str, ...]] = {
    "m0.fetch": (),
    "m0.clip": ("m0.fetch",),
    "m0.cuts": ("m0.clip",),
    "m1.track": ("m0.clip", "m0.cuts"),
    "m2.kp2d": ("m1.track",),
    "m2.infer": ("m1.track",),
    "m2.draft": ("m2.infer",),
    "m3.solve": ("m2.draft", "m1.track"),
    "m5.bake": ("m3.solve",),
    "m6.render": ("m5.bake",),
    "m6.compose": ("m6.render",),
    "m6.metrics": ("m3.solve", "m2.kp2d"),
}

DEFAULT_OPTIONS = {
    "engine": "sam3dbody",
    "weapon": "auto",
    "focal": {"mode": "diag"},
    "camera": "auto",
    "allow_cuts": False,
    "continuous_body_contacts": True,
    "export": {"heading_norm": True, "inplace": True},
}

LOCK_STALE_S = 60.0
HEARTBEAT_S = 10.0
GUARD_STALE_S = 30.0

GIB = 1024 ** 3
LOG_KEEP = 5  # 단계마다 최근 5회분


class JobError(Exception):
    def __init__(self, code: str, message: str = ""):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


class JobNotFound(JobError):
    pass


class JobLocked(JobError):
    pass


class DiskLow(JobError):
    pass


def now_iso(ts: float | None = None) -> str:
    """로컬 시각 ISO 8601(밀리초 · 시간대 포함)."""
    dt = datetime.fromtimestamp(time.time() if ts is None else ts).astimezone()
    return dt.isoformat(timespec="milliseconds")


def _age_s(iso: str, now: float | None = None) -> float:
    return (time.time() if now is None else now) - datetime.fromisoformat(iso).timestamp()


def jobs_root(root=None) -> Path:
    if root is not None:
        return Path(root)
    return work_root()


def make_slug(text: str, limit: int = 40) -> str:
    """영문 슬러그: 소문자 · 숫자를 `-` 로 잇는다. 영문이 하나도 없으면 `job`."""
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:limit].strip("-")
    return s or "job"


def make_job_id(slug: str, ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else ts)
    return f"{dt:%Y%m%d-%H%M%S}-{make_slug(slug)}"


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


# 같은 프로세스 안에서 한 작업을 만지는 스레드(메인 · heartbeat)끼리의 상호 배제
_THREAD_LOCKS: dict[str, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _thread_lock(key: str) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.RLock())


def disk_need_bytes(frames: int) -> int:
    """8.4절: 시작 전에 필요한 여유 = 15 GB + (프레임 수 × 1.5 MB + 60 MB)."""
    return job_bytes(frames)


def check_disk(frames: int, path=None, usage=shutil.disk_usage) -> int:
    """여유가 모자라면 `DiskLow("disk_low")`. 통과하면 여유 바이트를 돌려준다."""
    target = Path(path) if path is not None else jobs_root()
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = usage(probe).free
    need = disk_need_bytes(frames)
    if free < need:
        raise DiskLow("disk_low", f"여유 {free / GIB:.1f} GB < 필요 {need / GIB:.1f} GB")
    return free


_SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{16,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{12,}"),
    re.compile(r"(?i)\b(token|secret|password|passwd|api[_-]?key|authorization)\s*[=:]\s*\S+"),
]


def redact(text: str) -> str:
    """로그에 비밀(토큰 · 키)을 남기지 않는다(8.5절). 흔한 꼴만 가리는 보조 장치다 — 처음부터 값을 넘기지 않는 것이 먼저."""
    for pat in _SECRET_PATTERNS:
        text = pat.sub(lambda m: (m.group(1) + "=<가림>") if m.lastindex else "<가림>", text)
    return text


class Job:
    """작업 폴더 하나의 상태 창구. 생성은 `Job.create`, 읽기는 `Job.load`."""

    def __init__(self, job_id: str, root=None, upstream: dict | None = None):
        self.id = job_id
        # 상대 경로(`--jobs-root work/jobs`)도 받는다 — `rel()` 이 상대 경로를 작업 폴더에 다시 이어 붙이므로 절대 경로로 굳힌다(심볼릭 · 8.3 이름은 풀지 않는다).
        self.root = Path(os.path.abspath(jobs_root(root)))
        self.dir = self.root / job_id
        self.upstream = STAGE_UPSTREAM if upstream is None else upstream
        self._tkey = str(self.dir.resolve())


    # ---- 만들기 · 열기 -----------------------------------------------------
    @classmethod
    def create(cls, slug: str, options: dict | None = None, root=None, ts: float | None = None,
               upstream: dict | None = None) -> "Job":
        rootp = jobs_root(root)
        rootp.mkdir(parents=True, exist_ok=True)
        base_id = make_job_id(slug, ts)
        job_id, n = base_id, 1
        while True:
            try:
                (rootp / job_id).mkdir()
                break
            except FileExistsError:
                n += 1
                job_id = f"{base_id}-{n}"
        job = cls(job_id, rootp, upstream)
        data = {
            "schema": SCHEMA,
            "job_id": job_id,
            "state": "queued",
            "created": now_iso(ts),
            "options": _deep_merge(DEFAULT_OPTIONS, options or {}),
            "stages": {},
            "needs_user": None,
            "disk": {"bytes": 0, "checked_at": now_iso(ts)},
            "result": None,
            "lock": None,
        }
        write_json(job.dir / "job.json", data, indent=2)
        return job

    @classmethod
    def load(cls, job_id: str, root=None, upstream: dict | None = None) -> "Job":
        job = cls(job_id, root, upstream)
        if not (job.dir / "job.json").is_file():
            raise JobNotFound("job_not_found", job_id)
        job.read()  # 스키마 확인
        return job

    @classmethod
    def list_ids(cls, root=None) -> list[str]:
        rootp = jobs_root(root)
        if not rootp.is_dir():
            return []
        return sorted(p.name for p in rootp.iterdir() if (p / "job.json").is_file())

    # ---- 읽기 -----------------------------------------------------------------
    @property
    def json_path(self) -> Path:
        return self.dir / "job.json"

    def path(self, *parts) -> Path:
        return self.dir.joinpath(*parts)

    def rel(self, p) -> str:
        """작업 폴더 안의 경로를 `/` 구분의 상대 경로 문자열로. 폴더 밖이면 `ValueError`."""
        p = Path(p)
        if not p.is_absolute():
            p = self.dir / p
        try:
            return p.resolve().relative_to(self.dir.resolve()).as_posix()
        except ValueError:
            raise ValueError(f"작업 폴더 밖의 경로는 산출물로 적을 수 없다: {p}")

    def read(self) -> dict:
        return read_json(self.json_path, schema=SCHEMA)

    @property
    def state(self) -> str:
        return self.read()["state"]

    @property
    def options(self) -> dict:
        return self.read()["options"]

    def stage(self, name: str) -> dict | None:
        return self.read()["stages"].get(name)

    def stage_status(self, name: str) -> str:
        st = self.stage(name)
        return st["status"] if st else "pending"

    # ---- 쓰기(읽고 · 고치고 · 바꿔치기) -------------------------------------------
    @contextmanager
    def _file_guard(self, timeout: float = 15.0):
        """프로세스 사이 상호 배제: 작업 폴더의 `.job.guard` 를 독점 생성한다. 30초 넘은 것은 죽은 것으로 보고 치운다."""
        gpath = self.dir / ".job.guard"
        deadline = time.time() + timeout
        while True:
            try:
                fd = os.open(gpath, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                break
            except (FileExistsError, PermissionError):
                # Windows 는 막 지운(삭제 대기 중) 파일을 다시 만들려 하면 FileExistsError 가 아니라 PermissionError 를 낸다
                try:
                    if time.time() - gpath.stat().st_mtime > GUARD_STALE_S:
                        gpath.unlink()
                        continue
                except OSError:
                    pass
                if time.time() > deadline:
                    raise JobError("guard_timeout", f"{self.id} 상태 파일을 쓰는 중인 프로세스가 끝나지 않는다")
                time.sleep(0.01)
        try:
            yield
        finally:
            for i in range(300):  # 백신 · 색인기가 잠깐 쥐고 있어도 몇 초 안에는 지운다
                try:
                    gpath.unlink()
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    time.sleep(0.01)

    @contextmanager
    def _txn(self):
        """`with self._txn() as d:` — d 를 고치면 나갈 때 바꿔치기로 저장된다. 예외가 나면 저장하지 않는다."""
        with _thread_lock(self._tkey):
            with self._file_guard():
                data = self.read()
                yield data
                write_json(self.json_path, data, indent=2)

    def set_state(self, state: str) -> None:
        if state not in STATES:
            raise ValueError(f"알 수 없는 작업 상태: {state}")
        with self._txn() as d:
            d["state"] = state

    def set_result(self, result: dict | None) -> None:
        """`result`(2.8절: `{fbx, preview, metrics, export_ok}`)를 적는다. 상태는 건드리지 않는다."""
        with self._txn() as d:
            d["result"] = result

    # ---- 단계 ---------------------------------------------------------------------
    def downstream(self, name: str) -> list[str]:
        """`name` 이 다시 돌면 낡아지는 단계들(상류 그림에서 `name` 뒤로 이어지는 모든 단계)."""
        out: list[str] = []
        todo = [name]
        while todo:
            cur = todo.pop()
            for stage, ups in self.upstream.items():
                if cur in ups and stage not in out and stage != name:
                    out.append(stage)
                    todo.append(stage)
        return out

    def stage_begin(self, name: str, inputs: str) -> bool:
        """단계를 시작한다. 건너뛰어도 되면 `False`(`done` · 같은 `inputs` · 산출 파일이 모두 있음), 돌려야 하면 `True`."""
        with self._txn() as d:
            st = d["stages"].get(name)
            # 새 지문(`clip.json` 의 출처 메모를 뺀 것)과, 그 전에 기록된 옛 지문(`inputs.legacy`) 둘 다 '같은 입력'으로 본다
            same = st is not None and st.get("inputs") in (inputs, getattr(inputs, "legacy", None))
            if (st and st.get("status") == "done" and same
                    and all((self.dir / o).exists() for o in st.get("outputs", []))):
                if st.get("inputs") != inputs:       # 옛 지문으로 기록된 단계를 인정하면서 새 지문으로 바꿔 적는다 — 이 뒤로는 메모를 고쳐도 그대로 건너뛴다
                    st["inputs"] = str(inputs)
                return False
            self._rotate_log(name)
            d["stages"][name] = {"status": "running", "started": now_iso(), "inputs": inputs, "outputs": []}
            for ds in self.downstream(name):
                s = d["stages"].get(ds)
                if s and s.get("status") in ("done", "skipped"):
                    s["status"] = "stale"
            d["state"] = "running"
            d["needs_user"] = None
            return True

    def stage_progress(self, name: str, done: int, total: int) -> None:
        with self._txn() as d:
            st = d["stages"].get(name)
            if st is None or st.get("status") != "running":
                raise JobError("stage_not_running", name)
            st["progress"] = {"done": int(done), "total": int(total)}

    def stage_end(self, name: str, outputs=(), **info) -> None:
        """단계를 `done` 으로 마친다. `outputs` 는 작업 폴더 안의 파일 · 폴더(없는 것이 있으면 `JobError`).

        `info` 는 그대로 단계 기록에 합친다(`progress` 등).
        """
        outs = [self.rel(o) for o in outputs]
        missing = [o for o in outs if not (self.dir / o).exists()]
        if missing:
            raise JobError("output_missing", ", ".join(missing))
        with self._txn() as d:
            st = d["stages"].get(name)
            if st is None or st.get("status") != "running":
                raise JobError("stage_not_running", name)
            ended = now_iso()
            st.update(info)
            st.update(
                status="done", ended=ended, outputs=outs,
                seconds=round(datetime.fromisoformat(ended).timestamp() - datetime.fromisoformat(st["started"]).timestamp(), 3),
            )
            st.pop("error", None)
            st.pop("wait", None)
            d["disk"] = {"bytes": tree_size(self.dir), "checked_at": ended}

    def stage_wait(self, name: str, wait: str | None) -> None:
        """도는 단계가 무엇을 기다리는지 적는다: `"gpu"` = 다른 작업이 GPU를 사용 중이다(화면의 'GPU 를 기다려요'). `None` 이면 지운다.
        단계가 끝나거나 실패하면 저절로 지워진다(`stage_end` · `stage_fail`). 도는 단계가 아니면 아무것도 안 한다."""
        with self._txn() as d:
            st = d["stages"].get(name)
            if st is None or st.get("status") != "running":
                return
            if wait:
                st["wait"] = str(wait)
            else:
                st.pop("wait", None)

    def stage_skipped(self, name: str, reason: str = "") -> None:
        with self._txn() as d:
            d["stages"][name] = {"status": "skipped", "ended": now_iso(), "outputs": [], "note": reason}

    def stage_fail(self, name: str, code: str, message: str = "") -> None:
        with self._txn() as d:
            st = d["stages"].setdefault(name, {"outputs": []})
            st.update(status="failed", ended=now_iso(), error={"code": code, "message": message})
            st.pop("wait", None)
            d["state"] = "failed"

    # ---- 사용자 답 필요 -------------------------------------------------------------
    def need_user(self, code: str, message: str, data=None) -> None:
        """멈추고 사용자에게 묻는다(실패가 아니다). 사용자가 답하면 `clear_need_user` 뒤 그 단계부터 잇는다."""
        with self._txn() as d:
            d["needs_user"] = {"code": code, "message": message, "data": data}
            d["state"] = "needs_user"

    def clear_need_user(self) -> dict | None:
        with self._txn() as d:
            prev = d["needs_user"]
            d["needs_user"] = None
            if d["state"] == "needs_user":
                d["state"] = "queued"
            return prev

    def update_options(self, extra: dict) -> dict:
        """작업 옵션에 `extra` 를 깊게 합친다(`motion answer` 가 `allow_cuts` 를 켤 때). 합친 옵션을 돌려준다."""
        with self._txn() as d:
            d["options"] = _deep_merge(d["options"], extra)
            return d["options"]

    def pop_option(self, key: str):
        """작업 옵션 하나를 지운다(`update_options` 는 합치기만 한다). 지운 값(없으면 `None`)을 돌려준다."""
        with self._txn() as d:
            return d["options"].pop(key, None)

    def reset_stages(self, names) -> list[str]:
        """단계 기록을 지운다(`motion run --from <단계>` 가 그 단계부터 강제로 다시 돌게). 지운 단계 이름을 돌려준다.
        뒤 단계는 앞 단계가 다시 돌 때 `stale` 이 된다(`stage_begin`)."""
        gone: list[str] = []
        with self._txn() as d:
            for n in names:
                if d["stages"].pop(n, None) is not None:
                    gone.append(n)
        return gone

    def record_answer(self, code: str, value) -> None:
        """`motion answer` 의 답을 `answers` 칸에 쌓는다(`{code, value, at}`)."""
        with self._txn() as d:
            d.setdefault("answers", []).append({"code": code, "value": value, "at": now_iso()})

    def update_disk(self) -> int:
        size = tree_size(self.dir)
        with self._txn() as d:
            d["disk"] = {"bytes": size, "checked_at": now_iso()}
        return size

    # ---- 잠금 ---------------------------------------------------------------------------
    @contextmanager
    def lock(self, stale_s: float = LOCK_STALE_S, heartbeat_s: float = HEARTBEAT_S):
        """한 작업을 두 프로세스가 돌리지 않게 한다. 살아 있는 잠금이 있으면 `JobLocked`.

        60초(`stale_s`) 넘게 heartbeat 가 끊긴 잠금은 죽은 것으로 보고 넘겨받는다. 이때 `running` 인 채 남은 단계는
        `failed: interrupted` 로 바뀌고 작업은 `queued` 로 돌아간다. 잠금을 쥐는 동안 `heartbeat_s` 마다 heartbeat 를 쓴다.
        """
        token = uuid.uuid4().hex
        with self._txn() as d:
            cur = d.get("lock")
            if cur is not None:
                age = _age_s(cur["heartbeat"])
                if age < stale_s:
                    raise JobLocked("job_locked", f"{self.id}: pid {cur.get('pid')} 가 쥐고 있다(heartbeat {age:.0f}초 전)")
                for name, st in d["stages"].items():
                    if st.get("status") == "running":
                        st.update(status="failed", ended=now_iso(),
                                  error={"code": "interrupted", "message": f"잠금이 끊겨(pid {cur.get('pid')}) 중단된 것으로 본다"})
                if d["state"] == "running":
                    d["state"] = "queued"
            d["lock"] = {"pid": os.getpid(), "token": token, "heartbeat": now_iso()}
        stop = threading.Event()

        def beat():
            while not stop.wait(heartbeat_s):
                try:
                    with self._txn() as dd:
                        lk = dd.get("lock")
                        if not lk or lk.get("token") != token:
                            stop.set()
                            return
                        lk["heartbeat"] = now_iso()
                except Exception:  # 잠깐 못 써도 다음 박자에 다시 한다
                    pass

        th = threading.Thread(target=beat, name=f"job-heartbeat-{self.id}", daemon=True)
        th.start()
        try:
            yield self
        finally:
            stop.set()
            th.join(timeout=5)
            try:
                with self._txn() as d:
                    lk = d.get("lock")
                    if lk and lk.get("token") == token:
                        d["lock"] = None
            except Exception:
                pass

    # ---- 로그(8.5절) ----------------------------------------------------------------------
    def log_path(self, stage: str) -> Path:
        return self.dir / "logs" / f"{stage}.log"

    def _rotate_log(self, stage: str) -> None:
        """단계가 새로 돌 때: 지금 로그를 `.1` 로 밀고(`.1`→`.2` …) 최근 5회분(지금 + 4)만 남긴다."""
        cur = self.log_path(stage)
        if not cur.exists():
            return
        for i in range(LOG_KEEP - 1, 0, -1):
            src = cur if i == 1 else cur.with_name(f"{cur.name}.{i - 1}")
            dst = cur.with_name(f"{cur.name}.{i}")
            if src.exists():
                if dst.exists():
                    dst.unlink()
                os.replace(src, dst)

    def log(self, stage: str, text: str, level: str = "INFO") -> None:
        """`시각(ISO) | 수준 | 단계 | 글` 한 줄을 `logs/<단계>.log` 에 덧붙인다. 비밀 모양은 가린다."""
        p = self.log_path(stage)
        p.parent.mkdir(parents=True, exist_ok=True)
        text = redact(str(text)).replace("\r", "").replace("\n", "\\n")
        with open(p, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"{now_iso()} | {level.upper()} | {stage} | {text}\n")
