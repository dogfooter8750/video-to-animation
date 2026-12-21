# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Decode a prepared clip to frames and write a cropped clip, with the FFmpeg this tool already finds."""
from __future__ import annotations

import subprocess

import numpy as np

from ..paths import child_env
from ..tool_paths import find_media_tool

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def frames(path, width, height, count=None):
    """BGR `uint8[H,W,3]` frames in order. Raises ValueError when the file has fewer than `count` frames."""
    size = width * height * 3
    cmd = [find_media_tool("ffmpeg"), "-v", "error", "-nostdin", "-protocol_whitelist", "file", "-i", str(path),
           "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    seen = 0
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          env=child_env(), creationflags=NO_WINDOW) as proc:
        try:
            while count is None or seen < count:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3).copy()
                seen += 1
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    if count is not None and seen != count:
        raise ValueError("frames")


def frame_at(path, width, height, index):
    for i, image in enumerate(frames(path, width, height, index + 1)):
        if i == index:
            return image
    raise ValueError("frames")


class Writer:
    """H.264 clip from BGR frames, written through FFmpeg's standard input."""

    def __init__(self, path, size, rate, crf=14):
        width, height = size
        self.path, self.count = path, 0
        cmd = [find_media_tool("ffmpeg"), "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(rate), "-i", "pipe:0", "-an", "-threads", "2", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-map_metadata", "-1",
               "-movflags", "+faststart", str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, env=child_env(),
                                     creationflags=NO_WINDOW)

    def write(self, image):
        self.proc.stdin.write(np.ascontiguousarray(image).tobytes())
        self.count += 1

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait(timeout=300):
            raise ValueError("encode")
        return self.count

    def abort(self):
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
