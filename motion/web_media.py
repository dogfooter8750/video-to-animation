# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Inspect actual video bytes and cut a bounded local clip without opening nested URLs."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import time

from .models import atomic_json, digest
from .paths import child_env
from .tool_paths import find_media_tool
from .transfer import MIB, Problem, left, reserve

CODECS = {"h264", "hevc", "mpeg4", "vp8", "vp9", "av1", "theora"}
MAX_CLIP = 128 * MIB
# A picture that starts later than this counts as late. Sound copied or encoded the usual way starts up to .05 s earlier.
LATE = .1


def regular(root, name):
    path = root / name
    if (not path.is_file() or path.is_symlink() or path.resolve() != root / name
            or path.stat().st_nlink != 1 or not path.stat().st_size):
        raise Problem("unavailable", 404)
    return path


def read(root, name):
    path = regular(root, name)
    if path.stat().st_size > MIB:
        raise Problem("record", 409)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise Problem("record", 409)
    return data


def media(tool, args, deadline, cancel):
    if cancel.is_set():
        raise Problem("cancelled", 409)
    left(deadline)
    try:
        cmd = [find_media_tool(tool), "-v", "error", *args]
        proc = subprocess.Popen(cmd, env=child_env(), stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, ValueError):
        raise Problem("tools", 503) from None
    try:
        while not cancel.is_set():
            try:
                out = proc.communicate(timeout=min(.15, left(deadline)))[0]
                if not proc.returncode and len(out) <= MIB:
                    return out.decode("utf-8")
                raise Problem("video", 422)
            except subprocess.TimeoutExpired:
                continue
        raise Problem("cancelled", 409)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate()


def source_args(path):
    with path.open("rb") as stream:
        head = stream.read(16)
    if head[4:8] == b"ftyp":
        fmt = ["-f", "mov", "-enable_drefs", "0", "-use_absolute_path", "0"]
    elif head.startswith(b"\x1aE\xdf\xa3"):
        fmt = ["-f", "matroska"]
    elif head.startswith(b"OggS"):
        fmt = ["-f", "ogg"]
    else:
        raise Problem("format", 415)
    return ["-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm,ogg",
            "-max_alloc", str(256 * MIB), "-threads", "2", *fmt, "-i", str(path)]


def labelled(stream):
    """The length an MKV or WebM writes on its picture as text, in seconds. 0 without one."""
    try:
        hours, minutes, seconds = stream["tags"]["DURATION"].split(":")
        return 3600 * int(hours) + 60 * int(minutes) + float(seconds)
    except (KeyError, ValueError):
        return 0


def late(stream, whole):
    """Seconds from the start of a file to its picture, when its sound starts clearly earlier. 0 for any other file.

    FFmpeg counts the time in a file from its first stream, except in Ogg, where it counts from the picture.
    """
    try:
        begins = round(float(stream["start_time"]) - float(whole["start_time"]), 6)
    except (KeyError, ValueError):
        return 0
    return begins if begins > LATE and whole.get("format_name") != "ogg" else 0


def goes_on(path, whole, limit, deadline, cancel):
    """True when the picture still has frames after `limit` seconds. Reads only that part of the file.

    False also when it cannot be read from there. Decoding tells then.
    """
    try:
        end = float(whole.get("start_time", 0)) + limit          # packets keep the times written in the file
        packets = media("ffprobe", ["-select_streams", "V:0", "-read_intervals", f"{end:.3f}%{end + 1:.3f}",
                                    "-show_entries", "packet=pts_time", "-of", "csv=p=0", *source_args(path)],
                        deadline, cancel)
    except (Problem, ValueError):
        return False
    return any(float(stamp) > end + .01 for stamp in re.findall(r"\d+\.\d+", packets))


def probe(path, deadline, cancel, limits, *, count=False):
    args = ["-select_streams", "V:0", "-show_entries",
            "stream=width,height,codec_name,avg_frame_rate,r_frame_rate,start_time,duration,nb_read_frames:"
            "stream_tags=DURATION:stream_side_data=rotation:format=format_name,start_time,duration", "-of", "json"]
    if count:
        args.append("-count_frames")
    raw = media("ffprobe", [*args, *source_args(path)], deadline, cancel)
    try:
        info = json.loads(raw)
        stream = info["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
        if not (2 <= min(width, height) and max(width, height) <= 4096 and width * height <= 4096 * 2160):
            raise Problem("dimensions", 422)
        if stream["codec_name"] not in CODECS:
            raise Problem("codec", 415)
        for item in stream.get("side_data_list", []):
            if int(item.get("rotation", 0)) % 180:
                width, height = height, width
                break
        rates = [stream.get(k) for k in ("avg_frame_rate", "r_frame_rate")]
        # MKV and WebM often give only the length of the whole file, which longer sound stretches.
        own = stream.get("duration") not in (None, "N/A")
        fps = Fraction(next(v for v in rates if v and v != "0/0")).limit_denominator(1001)
        durations = [float(v) for v in (stream.get("duration"), info.get("format", {}).get("duration"))
                     if v not in (None, "N/A")]
        if not 1 <= fps <= 240:
            raise Problem("fps", 422)
        if not durations or durations[0] <= 0:
            raise Problem("duration", 422)
        # Ranges are chosen on the clock of the file, so a late picture ends later than its own length says.
        begins = late(stream, info.get("format", {}))
        seconds = durations[0] + (begins if own else 0)
        if seconds > limits.source_seconds and (own or labelled(stream) > limits.source_seconds or goes_on(
                path, info["format"], limits.source_seconds, deadline, cancel)):
            raise Problem("duration", 422)
        data = {"width": width, "height": height, "seconds": seconds, "fps": float(fps), "rate": str(fps),
                "sha256": digest(path)}
        if begins:
            data["begins"] = begins
        if not own:
            data["whole"] = True
        if count:
            data["frames"] = int(stream["nb_read_frames"])
        return data
    except (ValueError, KeyError, TypeError, ZeroDivisionError, IndexError, StopIteration, OverflowError):
        raise Problem("video", 422) from None


def inspect_video(path, limits, cancel):
    deadline = time.monotonic() + limits.probe_timeout
    meta = probe(path, deadline, cancel, limits)
    whole = meta.pop("whole", False)      # then the picture's length is the one that comes out of decoding it
    # Decoding takes longer the longer the video is, so it gets time in proportion.
    deadline = time.monotonic() + limits.probe_timeout + 4 * min(meta["seconds"], limits.source_seconds)
    # Decode the selected stream. Reject lying metadata and still image containers.
    out = media("ffmpeg", ["-nostdin", "-xerror", "-nostats", "-progress", "pipe:1",
                           *source_args(path), "-map", "0:V:0", "-an", "-sn", "-dn",
                           "-t", str(limits.source_seconds + 1), "-fps_mode", "passthrough", "-f", "null", "-"],
                deadline, cancel)
    stats = dict(pair.split("=", 1) for pair in out.splitlines() if "=" in pair)
    if stats.get("frame") == "1":
        raise Problem("still", 422)
    try:
        seconds = int(stats["out_time_us"]) / 1_000_000
        frames = int(stats["frame"])
    except (KeyError, ValueError):
        raise Problem("video", 422) from None
    # A picture can be shorter than its file, never longer. A length of its own has to match what decodes.
    off = seconds - meta["seconds"] if whole else abs(seconds - meta["seconds"])
    if (not 2 <= frames <= 240 * limits.source_seconds or not 0 < seconds <= limits.source_seconds + .01
            or off > max(.5, 2 / meta["fps"])):
        raise Problem("duration", 422)
    # Some FFmpeg versions report the last frame's start in out_time_us.
    # Keep that frame only when the decoded count and rate confirm the duration.
    if (abs(seconds - (frames - 1) / meta["fps"]) <= .001
            and (whole or abs(meta["seconds"] - frames / meta["fps"]) <= .001)):
        seconds = frames / meta["fps"] if whole else meta["seconds"]
    meta["seconds"] = seconds if whole else min(meta["seconds"], seconds)
    return meta


def number(value):
    if type(value) not in (int, float) or abs(value) > 1_000_000 or not math.isfinite(value):
        raise Problem("number")
    return value


def clip_rate(rate: str) -> Fraction:
    return min(Fraction(60), Fraction(rate))


def frame_count(duration: float, rate: Fraction) -> int:
    """Clip frames for a range. web/stage.mjs rangeInfo uses the same expression.

    The length times the exact rate, rounded half up. The extra thousandth of a
    frame absorbs ffprobe durations being rounded to microseconds. prepare()
    asks FFmpeg for exactly this many frames.
    """
    return math.floor(duration * rate.numerator / rate.denominator + .501)


def interval(meta, start, end):
    start, end = number(start), number(end)
    duration = end - start
    frames = frame_count(duration, clip_rate(meta["rate"]))
    # 30.01 - 10.01 is 20.000000000000004.
    if start < 0 or end > meta["seconds"] + .001 or not 0 < duration <= 20 + 1e-6 or not 1 <= frames <= 600:
        raise Problem("range", 422)
    return {"start": start, "end": end}


def prepare(root: Path, opts, limits, cancel):
    source = regular(root, "source.bin")
    meta = read(root, "upload.json")
    if digest(source) != meta["sha256"]:
        raise Problem("source_changed", 409)
    span = interval(meta, **opts)
    rate = clip_rate(meta["rate"])
    frames = frame_count(span["end"] - span["start"], rate)
    reserve(root, MAX_CLIP, limits)
    deadline = time.monotonic() + limits.clip_timeout
    # Before a late picture there is nothing to cut. Its first frame stands there, as in a player.
    fill = ":start_time=0" if meta.get("begins", 0) > span["start"] else ""
    # The end can lack the frames of a start that does not count as late, six at 60 fps, and two of rounding.
    vf = (f"fps={rate}{fill},tpad=stop_mode=clone:stop=8,scale=w='min(iw,1920)':h='min(ih,1920)':"
          "force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1")
    pending = root / "pending.mp4"
    try:
        pending.unlink(missing_ok=True)
        media("ffmpeg", ["-nostdin", "-xerror", "-ss", str(span["start"]), *source_args(source),
                         "-map", "0:V:0", "-an", "-sn", "-dn", "-frames:v", str(frames),
                         "-map_metadata", "-1", "-map_chapters", "-1", "-vf", vf, "-c:v", "libx264",
                         "-preset", "veryfast", "-threads", "2", "-crf", "17", "-pix_fmt", "yuv420p",
                         "-fs", str(MAX_CLIP), "-movflags", "+faststart", str(pending)], deadline, cancel)
        verified = probe(pending, deadline, cancel, limits, count=True)
        if (pending.stat().st_size >= MAX_CLIP or verified["frames"] != frames
                or max(verified["width"], verified["height"]) > 1920 or verified["fps"] > 60):
            raise Problem("clip", 422)
        pending.replace(root / "clip.mp4")
        verified.update(range=span, source_hash=meta["sha256"])
        atomic_json(root / "clip.json", verified)
        return verified
    finally:
        pending.unlink(missing_ok=True)


def thumbnail(source: Path, path: Path, limits, cancel):
    """The first frame as a small JPEG, so that a list of jobs can be told apart."""
    pending = path.with_suffix(".part")
    try:
        media("ffmpeg", ["-nostdin", "-xerror", *source_args(source), "-map", "0:V:0", "-frames:v", "1",
                         "-an", "-sn", "-dn", "-map_metadata", "-1", "-vf", "scale=160:-2", "-threads", "1",
                         "-q:v", "6", "-f", "mjpeg", "-y", str(pending)], time.monotonic() + limits.probe_timeout, cancel)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def preview_video(source: Path, limits, cancel):
    """Render a separate silent proxy. Never send the input or full export as a preview."""
    budget = 12 * MIB
    reserve(source.parent, budget, limits)
    vf = ("scale=w='min(iw,960)':h='min(ih,540)':"
          "force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1")
    with tempfile.TemporaryDirectory(dir=source.parent, prefix="preview-") as tmp:
        path = Path(tmp) / "view.mp4"
        media("ffmpeg", ["-nostdin", "-xerror", *source_args(source), "-map", "0:V:0",
                         "-an", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
                         "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "2",
                         "-g", "12", "-preset", "veryfast", "-crf", "26", "-maxrate", "3M",
                         "-bufsize", "3M", "-frames:v", "600", "-t", "21", "-fs", str(budget),
                         "-movflags", "+faststart", str(path)], time.monotonic() + limits.probe_timeout, cancel)
        if not 0 < path.stat().st_size < budget:
            raise Problem("preview", 422)
        return path.read_bytes()
