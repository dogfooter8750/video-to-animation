# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""What the numbered masks say about each person, and where the numbers are in doubt."""
from __future__ import annotations

from dataclasses import dataclass
import io
import zlib

import numpy as np

from .util import spans

BINS = 12
#: A mask smaller than this share of the frame is "not seen".
MIN_AREA_SHARE = 0.0003
#: Two people whose boxes share this much of the smaller box are "crossing".
CROSS_SHARE = 0.35
#: A doubtful span must last this many frames to be reported (one blurred frame is not a swap).
MIN_SPAN = 3
#: A colour swap needs both people to have come within this many body widths of each other (centre to centre) ...
SWAP_NEAR = 1.0
#: ... within this many frames before or after the stretch.
SWAP_WINDOW = 15


def pack_mask(mask) -> bytes:
    return zlib.compress(np.packbits(np.asarray(mask, dtype=bool)).tobytes(), 1)


def unpack_mask(blob: bytes, height: int, width: int):
    bits = np.frombuffer(zlib.decompress(blob), dtype=np.uint8)
    return np.unpackbits(bits, count=height * width).reshape(height, width).astype(bool)


class MaskStore:
    """Every person's mask in every frame, compressed. 9 people × 600 frames of 1080p stay under ~100 MB."""

    def __init__(self, frames, people, height, width):
        self.frames, self.people, self.height, self.width = frames, people, height, width
        self.blobs = {}

    def put(self, person, frame, mask):
        self.blobs[(person, frame)] = pack_mask(mask)

    def get(self, person, frame):
        blob = self.blobs.get((person, frame))
        if blob is None:
            return np.zeros((self.height, self.width), dtype=bool)
        return unpack_mask(blob, self.height, self.width)

    def save(self, path):
        keys = sorted(self.blobs)
        data = b"".join(self.blobs[k] for k in keys)
        sizes = np.array([len(self.blobs[k]) for k in keys], dtype=np.int64)
        index = np.array(keys, dtype=np.int32).reshape(-1, 2)
        buf = io.BytesIO()
        np.savez(buf, data=np.frombuffer(data, dtype=np.uint8), sizes=sizes, index=index,
                 shape=np.array([self.frames, self.people, self.height, self.width], dtype=np.int32))
        path.write_bytes(buf.getvalue())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            frames, people, height, width = (int(v) for v in z["shape"])
            store = cls(frames, people, height, width)
            data, offset = z["data"].tobytes(), 0
            for (person, frame), size in zip(z["index"], z["sizes"]):
                store.blobs[(int(person), int(frame))] = data[offset:offset + int(size)]
                offset += int(size)
        return store


@dataclass
class Facts:
    """Per frame and person. `box` is x0,y0,x1,y1 in pixels, `foot` the lowest body point, `hist` a clothes colour signature."""
    box: np.ndarray    # [N,P,4] float32
    foot: np.ndarray   # [N,P,2] float32
    area: np.ndarray   # [N,P] int32
    seen: np.ndarray   # [N,P] bool
    hist: np.ndarray   # [N,P,3,BINS] float32

    @classmethod
    def empty(cls, frames, people):
        return cls(np.zeros((frames, people, 4), np.float32), np.zeros((frames, people, 2), np.float32),
                   np.zeros((frames, people), np.int32), np.zeros((frames, people), bool),
                   np.zeros((frames, people, 3, BINS), np.float32))

    def save(self, path):
        np.savez_compressed(path, box=self.box, foot=self.foot, area=self.area, seen=self.seen, hist=self.hist)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(z["box"], z["foot"], z["area"], z["seen"], z["hist"])

    @property
    def frames(self):
        return self.box.shape[0]

    @property
    def people(self):
        return self.box.shape[1]


def describe(image, mask):
    """`(box, foot, area, hist)` of one mask. `hist` covers the torso band of the box, three colour channels."""
    cols, rows = mask.any(axis=0), mask.any(axis=1)
    if not cols.any():
        return None
    x = np.flatnonzero(cols)
    y = np.flatnonzero(rows)
    x0, x1, y0, y1 = int(x[0]), int(x[-1]) + 1, int(y[0]), int(y[-1]) + 1
    sub = mask[y0:y1, x0:x1]
    area = int(sub.sum())
    low = max(0, int(round((y1 - y0) * .96)) - 1)
    lows = np.flatnonzero(sub[low:].any(axis=0))
    foot_x = x0 + (float(lows.mean()) if len(lows) else (x1 - x0) / 2)
    top, bottom = int((y1 - y0) * .2), max(int((y1 - y0) * .2) + 1, int((y1 - y0) * .65))
    band = sub[top:bottom]
    pixels = image[y0 + top:y0 + bottom, x0:x1][band] if image is not None and band.any() else None
    hist = np.zeros((3, BINS), np.float32)
    if pixels is not None and len(pixels):
        for c in range(3):
            hist[c] = np.bincount(pixels[:, c].astype(np.int32) * BINS // 256, minlength=BINS)[:BINS] / len(pixels)
    return (x0, y0, x1, y1), (foot_x, float(y1)), area, hist


def record(facts, person, frame, image, mask, minimum):
    found = describe(image, mask)
    if found is None or found[2] < minimum:
        return False
    box, foot, area, hist = found
    facts.box[frame, person], facts.foot[frame, person] = box, foot
    facts.area[frame, person], facts.hist[frame, person], facts.seen[frame, person] = area, hist, True
    return True


def distance(a, b):
    """0 for the same colours, 1 for entirely different ones."""
    return float(np.abs(a - b).sum(axis=1).mean() / 2)


def overlap(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.


def crossings(facts):
    """`[N,P,P]` share of the smaller box shared by two seen people (0 on the diagonal)."""
    n, p = facts.frames, facts.people
    out = np.zeros((n, p, p), np.float32)
    for i in range(n):
        for a in range(p):
            for b in range(a + 1, p):
                if facts.seen[i, a] and facts.seen[i, b]:
                    out[i, a, b] = out[i, b, a] = overlap(facts.box[i, a], facts.box[i, b])
    return out


def audit(facts, *, limit=64):
    """Doubtful stretches as `{"kind", "person", "start", "end"}` (person from 1, frames from 0).

    - lost: the person has no usable mask.
    - cross: two people overlap on screen, so their numbers could have swapped there.
    - swap: two people who came close both look like each other's clothes, or a person jumped across the screen.
    """
    n, p = facts.frames, facts.people
    near = crossings(facts)
    rows = []
    for k in range(p):
        for a, b in spans(~facts.seen[:, k]):
            rows.append({"kind": "lost", "person": k + 1, "start": a, "end": b})
        for j in range(p):
            if j <= k:
                continue
            for a, b in spans(near[:, k, j] >= CROSS_SHARE):
                if b - a + 1 >= MIN_SPAN:
                    rows += [{"kind": "cross", "person": k + 1, "start": a, "end": b},
                             {"kind": "cross", "person": j + 1, "start": a, "end": b}]
    reference = np.zeros((p, 3, BINS), np.float32)
    for k in range(p):
        clear = facts.seen[:, k] & (near[:, k].max(axis=1) < .1)
        use = np.flatnonzero(clear)[:8] if clear.any() else np.flatnonzero(facts.seen[:, k])[:8]
        reference[k] = np.median(facts.hist[use, k], axis=0) if len(use) else 0
    # Who each person's colours look like instead of their own (-1: nobody, or the person is too close to someone to tell).
    other_of = np.full((n, p), -1)
    for k in range(p):
        for i in np.flatnonzero(facts.seen[:, k] & (near[:, k].max(axis=1) < .05)):
            own = distance(facts.hist[i, k], reference[k])
            other, j = min((distance(facts.hist[i, k], reference[j]), j) for j in range(p) if j != k) if p > 1 else (9., -1)
            if other + .04 < own:
                other_of[i, k] = j
    centre = .5 * (facts.box[..., 0] + facts.box[..., 2])
    width = np.maximum(8., facts.box[..., 2] - facts.box[..., 0])
    for k in range(p):
        for j in range(k + 1, p):
            # Numbers trade places only in pairs, and only between people who came close to each other. A dancer whose
            # shirt looks different in another pose, or two people in alike dark clothes far apart, are not a swap.
            for a, b in spans((other_of[:, k] == j) & (other_of[:, j] == k)):
                if b - a + 1 < MIN_SPAN:
                    continue
                lo, hi = max(0, a - SWAP_WINDOW), min(n, b + SWAP_WINDOW + 1)
                both = facts.seen[lo:hi, k] & facts.seen[lo:hi, j]
                gap = np.abs(centre[lo:hi, k] - centre[lo:hi, j]) / np.maximum(width[lo:hi, k], width[lo:hi, j])
                if both.any() and (gap[both].min() <= SWAP_NEAR or near[lo:hi, k, j].max() > 0):
                    rows += [{"kind": "swap", "person": k + 1, "start": a, "end": b},
                             {"kind": "swap", "person": j + 1, "start": a, "end": b}]
    for k in range(p):
        jump = np.zeros(n, bool)
        seen = np.flatnonzero(facts.seen[:, k])
        for a, b in zip(seen[:-1], seen[1:]):
            if b - a > 2:
                continue
            wide = max(8., float(facts.box[b, k, 2] - facts.box[b, k, 0]))
            jump[b] = abs(float(facts.foot[b, k, 0] - facts.foot[a, k, 0])) > 1.2 * wide * (b - a)
        for a, b in spans(jump):
            rows.append({"kind": "swap", "person": k + 1, "start": max(0, a - 1), "end": b})
    rows.sort(key=lambda r: (r["kind"] != "swap", r["start"], r["person"]))
    return rows[:limit]
