# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""로컬 파일을 정규화하고 프레임과 장면 전환 후보를 읽는다."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np

from .io import inputs_hash, read_json, sha256_file, write_json
from .jobs import Job, JobError, now_iso
from .tool_paths import find_media_tool as _tool
from .paths import child_env

CLIP_SCHEMA = "clip/1"
MAX_FPS = 60
RECOMMENDED_S = 10.0
LIMIT_S = 20.0
LIMIT_FRAMES = 600
LONG_SIDE = 1920
CLIP_MAX_MB = 20.0
CRF_START, CRF_STEP, CRF_MAX = 14, 2, 22
RIGHTS_KINDS = ("self_shot", "live_action", "game_capture", "other")
WEAPONS = ("auto", "none", "straight")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ---------------------------------------------------------------------------
# ffmpeg 호출
# ---------------------------------------------------------------------------
def _output_tail(data: bytes) -> str:
    lines = data.decode("utf-8", "replace").strip().splitlines()[-6:]
    return " | ".join(lines)[-2000:]


def _run(cmd: list[str], what: str, timeout: float = 600.0, *, job: Job | None = None,
         stage: str = "m0.clip", retry_silent: bool = True) -> subprocess.CompletedProcess:
    for attempt in (1, 2):
        started = time.monotonic()
        p = subprocess.run(cmd, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL, env=child_env(), creationflags=_NO_WINDOW)
        elapsed = time.monotonic() - started
        status = f"{what}: exit {p.returncode} (0x{p.returncode & 0xFFFFFFFF:X}) · {elapsed:.3f}초"
        if p.returncode == 0:
            if attempt == 2 and job is not None:
                job.log(stage, f"{status} · 시도 {attempt}/2")
            return p
        stderr = _output_tail(p.stderr)
        retry = retry_silent and attempt == 1 and not stderr
        if job is not None:
            job.log(stage, f"{status} · 시도 {attempt}/2",
                    level="WARN" if retry else "ERROR")
        if not retry:
            detail = f"stderr {stderr[-300:]}" if stderr else "stderr 없음"
            raise JobError("ffmpeg_failed", f"{status} · {detail}")
        time.sleep(1)


def probe(path, *, job: Job | None = None, stage: str = "m0.clip", ffprobe: str | None = None) -> dict:
    """ffprobe 로 첫 영상 줄기를 읽는다: 표시 크기(회전 반영) · 평균 fps · 길이 · 회전."""
    out = _run([ffprobe or _tool("ffprobe"), "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0", "-show_streams", "-show_format", "-of", "json", str(path)],
               "ffprobe", job=job, stage=stage).stdout
    info = json.loads(out.decode("utf-8"))
    if not info.get("streams"):
        raise JobError("no_video_stream", str(path))
    st = info["streams"][0]
    rot = 0
    for sd in st.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(round(float(sd["rotation"])))
    if rot == 0 and "rotate" in (st.get("tags") or {}):
        rot = int(float(st["tags"]["rotate"]))
    rot = rot % 360
    w, h = int(st["width"]), int(st["height"])
    if rot in (90, 270):
        w, h = h, w

    def frac(s):
        try:
            f = Fraction(s)
            return f if f > 0 else None
        except (ValueError, ZeroDivisionError, TypeError):
            return None

    fps = frac(st.get("avg_frame_rate")) or frac(st.get("r_frame_rate")) or Fraction(30)
    dur = None
    for src in (st.get("duration"), (info.get("format") or {}).get("duration")):
        try:
            dur = float(src)
            break
        except (TypeError, ValueError):
            pass
    return {"width": w, "height": h, "rotation": rot, "avg_fps": fps, "r_fps": frac(st.get("r_frame_rate")), "duration": dur,
            "codec": st.get("codec_name")}


def count_frames(path, *, job: Job | None = None, stage: str = "m0.clip") -> int:
    """파일을 끝까지 읽어 센 프레임 수(헤더 값을 믿지 않는다)."""
    out = _run([_tool("ffprobe"), "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames",
                "-of", "json", str(path)], "ffprobe 프레임 수", job=job, stage=stage).stdout
    return int(json.loads(out.decode("utf-8"))["streams"][0]["nb_read_frames"])


def clip_fps(avg: Fraction) -> Fraction:
    """정본 클립의 고정 프레임률: 원본 평균 fps(분모 1001 이하로 다듬음 — 29.97 · 59.94 같은 값), 60 초과만 60."""
    f = Fraction(avg).limit_denominator(1001)
    return Fraction(MAX_FPS) if f > MAX_FPS else f


# ---------------------------------------------------------------------------
# m0.fetch
# ---------------------------------------------------------------------------
def _source_json(job: Job) -> Path:
    return job.path("src", "source.json")


def read_source(job: Job) -> dict:
    p = _source_json(job)
    if not p.is_file():
        raise JobError("source_missing", "fetch 를 먼저 해야 한다")
    return read_json(p)


def fetch(job: Job, video) -> dict:
    path = Path(video).resolve()
    if "://" in str(video) or not path.is_file():
        raise JobError("source_missing", "이 PC에서 읽을 수 있는 파일을 선택해 주세요.")
    src = {"kind": "file", "ref": path.name, "path": path.as_posix(), "sha256": sha256_file(path)}
    write_json(_source_json(job), src, indent=1)
    return src


def _encode(src: str, dst: Path, start_s: float, dur_s: float, fps: Fraction, scale: str | None, crf: int, *, job: Job | None = None) -> None:
    vf = f"fps={fps.numerator}/{fps.denominator}"
    if scale:
        vf += "," + scale
    cmd = [_tool("ffmpeg"), "-v", "error", "-nostdin", "-protocol_whitelist", "file", "-y", "-ss", f"{start_s:.6f}", "-t", f"{dur_s:.6f}", "-i", src,
           "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-fps_mode", "cfr", "-movflags", "+faststart", str(dst)]
    _run(cmd, "클립 인코딩", timeout=1800, job=job)


def make_clip(job: Job, start_s: float, end_s: float, rights: dict | None = None, weapon: str = "auto",
              max_mb: float = CLIP_MAX_MB) -> dict:
    """`[start_s, end_s]` 를 잘라 정본 클립 `clip.mp4` · `clip.json`(2.1절)을 만든다. 돌려주는 값 = `clip.json` 내용.

    `rights` = `{kind: self_shot|live_action|game_capture|other, note}`(없으면 비움 — 내보내기 전에 화면이 묻는다).
    길이 · 프레임 수가 상한을 넘으면 `JobError("clip_too_long")`, 권장 10초를 넘으면 경고를 남긴다.
    """
    if not (start_s >= 0 and end_s > start_s):
        raise JobError("range_invalid", f"구간이 맞지 않는다: {start_s} ~ {end_s}")
    if weapon not in WEAPONS:
        raise ValueError(f"weapon 은 {WEAPONS} 중 하나: {weapon}")
    if rights is not None and rights.get("kind") not in RIGHTS_KINDS:
        raise ValueError(f"rights.kind 는 {RIGHTS_KINDS} 중 하나: {rights.get('kind')}")
    src = read_source(job)
    if not Path(src["path"]).is_file():
        raise JobError("source_missing", "원본 파일을 찾을 수 없어요.")
    info = probe(src["path"], job=job)
    dur = end_s - start_s
    fps = clip_fps(info["avg_fps"])
    expect_frames = int(round(float(dur * fps)))
    warnings = []
    if (dur > LIMIT_S + 1e-9 or expect_frames > LIMIT_FRAMES):
        raise JobError("clip_too_long", f"{dur:.2f}초 · 약 {expect_frames}프레임 — 20초(600프레임) 이하만 받는다")
    if info["duration"] is not None and end_s > info["duration"] + 0.05:
        raise JobError("range_invalid", f"원본 길이({info['duration']:.2f}초)를 넘는 구간이다: ~{end_s}")
    if dur > RECOMMENDED_S + 1e-9:
        warnings.append(f"clip_long_recommended: {dur:.1f}초 — 권장은 10초 이하")
    w, h = info["width"], info["height"]
    scaled_from = None
    scale = None
    if max(w, h) > LONG_SIDE:
        scaled_from = [w, h]
        scale = f"scale={LONG_SIDE}:-2" if w >= h else f"scale=-2:{LONG_SIDE}"
    clip_path = job.path("clip.mp4")
    crf = CRF_START
    while True:
        _encode(src["path"], clip_path, start_s, dur, fps, scale, crf, job=job)
        size_mb = clip_path.stat().st_size / (1024 * 1024)
        if size_mb <= max_mb or crf + CRF_STEP > CRF_MAX:
            break
        crf += CRF_STEP
    if size_mb > max_mb:
        warnings.append(f"clip_large: CRF {crf} 에서도 {size_mb:.1f} MB(목표 {max_mb} MB)")
    out = probe(clip_path, job=job)
    frames = count_frames(clip_path, job=job)
    if frames < 1:
        raise JobError("clip_empty", "클립에 프레임이 없다")
    if frames > LIMIT_FRAMES:
        clip_path.unlink()
        raise JobError("clip_too_long", f"{frames}프레임 — 600프레임 이하만 받는다")
    clip = {
        "schema": CLIP_SCHEMA,
        "source": {"kind": src["kind"], "ref": src["ref"], "sha256": src["sha256"]},
        "rights": {"kind": (rights or {}).get("kind"), "note": (rights or {}).get("note", ""), "confirmed": (rights or {}).get("confirmed") is True},
        "range": {"start_s": float(start_s), "end_s": float(end_s)},
        "fps": {"num": fps.numerator, "den": fps.denominator},
        "frames": frames, "width": out["width"], "height": out["height"], "scaled_from": scaled_from,
        "clip_file": "clip.mp4", "clip_sha256": sha256_file(clip_path), "cuts": [], "weapon": weapon,
    }
    if warnings:
        clip["warnings"] = warnings
    write_json(job.path("clip.json"), clip, indent=1)
    for wmsg in warnings:
        job.log("m0.clip", wmsg, level="WARN")
    job.log("m0.clip", f"클립 {frames}프레임 · {float(fps):.3f} fps · {out['width']}x{out['height']} · CRF {crf} · {size_mb:.1f} MB")
    return clip


def read_clip(job: Job) -> dict:
    return read_json(job.path("clip.json"), schema=CLIP_SCHEMA)


# ---------------------------------------------------------------------------
# 프레임 읽기
# ---------------------------------------------------------------------------
def iter_frames(job: Job) -> Iterator[np.ndarray]:
    """`clip.mp4` 의 프레임을 번호 순서대로 BGR `uint8[H,W,3]` 로 내준다(ffmpeg 로 풀어 번호가 어긋나지 않는다).

    끝까지 읽었는데 `clip.json` 의 장수와 다르면 `frame_count_mismatch`.
    """
    clip = read_clip(job)
    w, h = clip["width"], clip["height"]
    size = w * h * 3
    cmd = [_tool("ffmpeg"), "-v", "error", "-nostdin", "-protocol_whitelist", "file", "-i", str(job.path(clip["clip_file"])), "-map", "0:v:0", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-"]
    err = job.path("logs")
    err.mkdir(parents=True, exist_ok=True)
    with open(err / "m0.decode.err", "wb") as ef:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=ef, env=child_env(), creationflags=_NO_WINDOW)
        n = 0
        try:
            while True:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
                n += 1
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    if n != clip["frames"]:
        raise JobError("frame_count_mismatch", f"푼 프레임 {n} ≠ clip.json {clip['frames']}")


CUT_MIN_D = 0.12
CUT_MEDIAN_K = 5.0
CUT_MAX_CORREL = 0.7


def _small_gray(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.resize(g, (64, max(1, int(round(h * 64 / w)))), interpolation=cv2.INTER_AREA).astype(np.float32)


def _hist(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if img.ndim == 3 else cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def _cut_stats(frames):
    from .scenes import scene_changes

    correlations = []

    def grays():
        previous = None
        for image in frames:
            hist = _hist(image)
            if previous is not None:
                correlations.append(float(cv2.compareHist(previous, hist, cv2.HISTCMP_CORREL)))
            previous = hist
            yield _small_gray(image)

    diffs, changes = scene_changes(grays())
    return diffs, np.asarray(correlations), changes


def cut_stats(frames: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """이웃 프레임마다 회색 평균 절대 차 ÷ 255와 HSV 히스토그램 상관을 구한다."""
    return _cut_stats(frames)[:2]


def detect_cuts_info(frames: Iterable[np.ndarray]) -> list[dict]:
    """색이 확 바뀐 컷과 같은 배경에서 한 장 사이에 동작이 끊긴 컷을 함께 찾는다."""
    d, c, changes = _cut_stats(frames)
    if len(d) == 0:
        return []
    thr = max(CUT_MIN_D, CUT_MEDIAN_K * float(np.median(d)))
    indices = set(np.flatnonzero((d > thr) & (c < CUT_MAX_CORREL)))
    indices.update(frame - 1 for frame in changes)
    return [{"frame": int(i) + 1, "diff": round(float(d[i]), 4), "correl": round(float(c[i]), 4)}
            for i in sorted(indices)]


def detect_cuts(frames: Iterable[np.ndarray]) -> list[int]:
    """장면이 바뀐 직후의 첫 프레임 번호들. 페이드와 디졸브는 다루지 않는다."""
    return [x["frame"] for x in detect_cuts_info(frames)]


def segments_from_cuts(n_frames: int, cuts: list[int], fps: float) -> list[list[int]]:
    """컷 없는 구간들 `[[start, end], …]`(양 끝 포함), 1초 이상인 것만."""
    bounds = [0] + sorted(cuts) + [n_frames]
    return [[a, b - 1] for a, b in zip(bounds, bounds[1:]) if (b - a) / fps >= 1.0 - 1e-9]


#: 클립 처음 · 끝에서 이 안(초)에 컷이 있으면 묻지 않고 그 몇 프레임을 잘라 낸다(컷 앞 · 뒤의 토막이 너무 짧아 쓸 수 없다)
CUT_EDGE_S = 0.2
#: 잘라 낸 뒤에도 클립이 이 길이(초) 이상 남아야 자른다(아니면 그대로 두고 추적 뒤에 묻는다)
CUT_KEEP_MIN_S = 1.0
def _fps_of(clip: dict) -> float:
    return clip["fps"]["num"] / clip["fps"]["den"]


def run_cuts(job: Job) -> list[int]:
    """`m0.cuts`: 컷 **후보**를 찾아 `clip.json.cuts`(+ `cuts_info`)에 적는다. **여기서는 묻지 않는다** — 사람을 누르기 전에는 그 컷이 진짜인지 모른다
    (번개 이펙트 · 카메라 휘두름이 컷으로 걸렸다.). 클립 처음 · 끝 0.2초 안의 컷은 그 몇 프레임을 잘라 낸다(`warnings` 에 `cuts_trimmed`).
    돌려주는 값 = 자른 뒤에 남은 후보 번호."""
    clip = read_clip(job)
    info = detect_cuts_info(iter_frames(job))
    clip["cuts"] = [x["frame"] for x in info]
    clip["cuts_info"] = info
    clip["cuts_dismissed"] = []
    write_json(job.path("clip.json"), clip, indent=1)
    job.log("m0.cuts", f"컷 후보 {len(clip['cuts'])}곳: {clip['cuts']}")
    keep = edge_keep_range(clip)
    if keep is not None:
        cut_clip_to(job, keep[0], keep[1], why="edge")
        clip = read_clip(job)
    return clip["cuts"]


def edge_keep_range(clip: dict) -> tuple[int, int] | None:
    """처음 · 끝 0.2초 안의 컷을 잘라 낸 뒤 남길 구간 `(a, b)`(양 끝 포함). 자를 것이 없거나 남는 길이가 1초 미만이면 `None`."""
    cuts = sorted(int(c) for c in clip.get("cuts") or [])
    if not cuts:
        return None
    n, fps = int(clip["frames"]), _fps_of(clip)
    win = int(CUT_EDGE_S * fps + 1e-9)
    a, b = 0, n - 1
    for c in cuts:
        if c <= win:                  # 컷 앞(옛 장면)이 0.2초 이하다 — 앞을 버린다
            a = max(a, c)
        if n - c <= win:              # 컷 뒤(새 장면)가 0.2초 이하다 — 뒤를 버린다
            b = min(b, c - 1)
    if (a, b) == (0, n - 1) or b < a or (b - a + 1) / fps < CUT_KEEP_MIN_S - 1e-9:
        return None
    return a, b


def _encode_range(src: Path, dst: Path, a: int, b: int, fps: Fraction, crf: int, *, job: Job) -> None:
    """`src` 클립의 프레임 `a..b`(양 끝 포함)만 다시 인코딩한다. `select` 로 번호를 고르고 시각을 다시 매겨 프레임이 늘거나 빠지지 않는다."""
    vf = f"select=between(n\\,{int(a)}\\,{int(b)}),setpts=N/({fps.numerator}/{fps.denominator})/TB"
    cmd = [_tool("ffmpeg"), "-v", "error", "-nostdin", "-protocol_whitelist", "file", "-y", "-i", str(src), "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", vf, "-r", f"{fps.numerator}/{fps.denominator}",
           "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    _run(cmd, "클립 다시 자르기", timeout=1800, job=job, stage="m0.cuts")


def cut_clip_to(job: Job, a: int, b: int, why: str, extra: dict | None = None) -> dict:
    """정본 클립을 프레임 `a..b` 로 다시 자른다(`clip.mp4` · `clip.json`). 프레임 번호가 `a` 만큼 당겨지므로 `cuts` · `cuts_info` · `cuts_dismissed` 를 같이 옮긴다.
    `range`(원본 초)도 맞춰 `source_s = range.start_s + i / fps` 가 그대로 맞는다. 쪼갠 프레임 캐시(`frames/`)는 지운다. `why` = `edge`(처음 · 끝 0.2초) · `answer`(컷 물음의 답).
    산출물(`m1/` 이후)은 건드리지 않는다 — 부르는 쪽이 정리한다. 돌려주는 값 = 새 `clip.json`."""
    clip = read_clip(job)
    n, fps_f = int(clip["frames"]), _fps_of(clip)
    if not (0 <= a <= b < n):
        raise JobError("bad_argument", f"자를 구간이 클립 밖이다: {a} ~ {b} (0 ~ {n - 1})")
    fps = Fraction(clip["fps"]["num"], clip["fps"]["den"])
    src = job.path(clip["clip_file"])
    tmp = job.path("clip.recut.mp4")
    crf = CRF_START
    while True:
        _encode_range(src, tmp, a, b, fps, crf, job=job)
        size_mb = tmp.stat().st_size / (1024 * 1024)
        if size_mb <= CLIP_MAX_MB or crf + CRF_STEP > CRF_MAX:
            break
        crf += CRF_STEP
    got = count_frames(tmp, job=job, stage="m0.cuts")
    if got != b - a + 1:
        tmp.unlink(missing_ok=True)
        raise JobError("frame_count_mismatch", f"다시 자른 클립 {got}프레임 ≠ 기대 {b - a + 1}")
    tmp.replace(src)
    out = probe(src, job=job, stage="m0.cuts")
    old_start = float(clip["range"]["start_s"])
    new_start = old_start + a / fps_f
    shift = lambda xs: [int(x) - a for x in xs if a < int(x) <= b]                                    # noqa: E731 — 새 첫 프레임(a)에 있는 컷은 컷이 아니다
    dropped_head, dropped_tail = (list(range(0, a)), list(range(b + 1, n)))
    rec = {"why": why, "keep": [a, b], "dropped": {"head": len(dropped_head), "tail": len(dropped_tail)}, "frames_before": n, "frames_after": b - a + 1,
           "at": now_iso(), **(extra or {})}
    clip.update(frames=b - a + 1, width=out["width"], height=out["height"], clip_sha256=sha256_file(src),
                range={"start_s": new_start, "end_s": new_start + (b - a + 1) / fps_f})
    clip["cuts"] = shift(clip.get("cuts") or [])
    clip["cuts_info"] = [dict(x, frame=int(x["frame"]) - a) for x in clip.get("cuts_info") or [] if a < int(x["frame"]) <= b]
    clip["cuts_dismissed"] = [dict(x, frame=int(x["frame"]) - a) for x in clip.get("cuts_dismissed") or [] if a < int(x["frame"]) <= b]
    clip.setdefault("cuts_trimmed", []).append(rec)
    note = (f"cuts_trimmed: 컷 {'앞' if a else '뒤'} 몇 프레임을 잘랐다(처음 {len(dropped_head)} · 끝 {len(dropped_tail)}프레임) — 클립 {rec['frames_before']} → {rec['frames_after']}프레임"
            if why == "edge" else
            f"cuts_answer: 컷 물음의 답대로 프레임 {a} ~ {b} 만 쓴다 — 클립 {rec['frames_before']} → {rec['frames_after']}프레임")
    clip.setdefault("warnings", []).append(note)
    write_json(job.path("clip.json"), clip, indent=1)
    shutil.rmtree(job.path("frames"), ignore_errors=True)
    job.log("m0.cuts", note, level="WARN" if why == "edge" else "INFO")
    return clip


def run_input(job: Job, video, start_s: float, end_s: float, rights: dict | None = None, weapon: str = "auto") -> dict:
    """세 단계를 상태 파일(8.3절)에 맞춰 돌린다. 입력이 같고 산출물이 있으면 건너뛴다. 돌려주는 값 = `clip.json` 내용."""
    opts = {"start_s": float(start_s), "end_s": float(end_s), "rights": rights, "weapon": weapon}
    if "://" in str(video) or not Path(video).is_file():
        raise JobError("source_missing", "로컬 파일을 선택해 주세요.")
    if job.options.get("clip_request") != opts:
        job.update_options({"clip_request": opts})
    inp = inputs_hash([Path(video)], {})
    if job.stage_begin("m0.fetch", inp):
        try:
            fetch(job, video)
            job.stage_end("m0.fetch", [_source_json(job)])
        except JobError as e:
            job.stage_fail("m0.fetch", e.code, e.message)
            raise
    stage_clip(job, opts)
    stage_cuts(job)
    return read_clip(job)


def stage_clip(job: Job, opts: dict) -> bool:
    """`m0.clip`을 입력 지문에 맞춰 돌린다. 이미 같은 결과가 있으면 `False`."""
    inp = inputs_hash([_source_json(job)], opts)
    if not job.stage_begin("m0.clip", inp):
        return False
    try:
        make_clip(job, **opts)
        job.stage_end("m0.clip", [job.path("clip.mp4"), job.path("clip.json")])
    except JobError as e:
        job.stage_fail("m0.clip", e.code, e.message)
        raise
    return True

def stage_cuts(job: Job) -> bool:
    """단계 `m0.cuts` 하나만(상태 파일에 맞춰). 입력(클립)이 같고 산출물이 있으면 건너뛴다(`False`), 돌렸으면 `True`.
    처음 · 끝 0.2초 안의 컷을 잘라 클립이 바뀌었으면 끝 지문도 바뀐 클립으로 다시 적는다(다음 `run` 이 이 단계를 또 돌지 않게)."""
    inp = _cuts_inputs(job)
    if not job.stage_begin("m0.cuts", inp):
        return False
    try:
        run_cuts(job)
        job.stage_end("m0.cuts", [job.path("clip.json")], inputs=str(_cuts_inputs(job)))
    except JobError as e:
        job.stage_fail("m0.cuts", e.code, e.message)
        raise
    return True


def _cuts_inputs(job: Job):
    """`m0.cuts` 의 입력 지문. 컷 물음이 추적 뒤로 가서 `allow_cuts` 는 이 단계 결과에 영향이 없다 — 지문에서 뺐다. 옛 지문(`allow_cuts` 를 넣은 것)도 같은 입력으로 인정한다."""
    fp = inputs_hash([job.path("clip.mp4")], {"rule": "edge-trim/1"})
    old = inputs_hash([job.path("clip.mp4")], {"allow_cuts": job.options.get("allow_cuts", False)})
    fp.legacy = str(old)
    return fp
