# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""One clip per person: the person on a neutral grey ground, large enough for the single person converter.

The crop follows the person (smoothed), keeps 30 % room around the largest box, and small people are enlarged so that they
are about TARGET_HEIGHT pixels tall. Everything outside the person's own mask (a grown, softened edge) is neutral grey,
so a neighbour cannot be mistaken for the person. While the person is hidden, the last mask is held for a short while.
"""
from __future__ import annotations

from fractions import Fraction

import cv2
import numpy as np

from .util import fill, gauss
from .video import Writer, frames

TARGET_HEIGHT = 600
MAX_SCALE = 4.
ROOM = 1.30
GREY = 155
HOLD = 15            # frames a mask is held while the person is hidden


def even(value, base=8):
    return max(base, int(round(value / base)) * base)


def window(box, seen, scale_cap=MAX_SCALE):
    """`(origins[N,2], (crop_w, crop_h) in source pixels, scale, (out_w, out_h))` for one person."""
    ok = np.flatnonzero(seen)
    heights = box[ok, 3] - box[ok, 1]
    widths = box[ok, 2] - box[ok, 0]
    scale = float(np.clip(TARGET_HEIGHT / max(1., float(np.median(heights))), 1., scale_cap))
    cw, ch = float(widths.max()) * ROOM, float(heights.max()) * ROOM
    ch = max(ch, cw * 1.2)
    cw = max(cw, ch * .68)
    cw, ch = even(np.ceil(cw / 8) * 8), even(np.ceil(ch / 8) * 8)
    centre = np.c_[(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2]
    centre = gauss(fill(centre, seen), 3.)
    origins = np.rint(centre - [cw / 2, ch / 2]).astype(int)
    return origins, (cw, ch), scale, (even(cw * scale), even(ch * scale))


def isolate(image, mask, origin, size, out_size, grow):
    """The crop of `image` with everything beyond the grown `mask` replaced by grey."""
    x, y = origin
    cw, ch = size
    height, width = image.shape[:2]
    crop = np.full((ch, cw, 3), GREY, np.uint8)
    keep = np.zeros((ch, cw), np.uint8)
    u, v, a, b = max(0, x), max(0, y), min(width, x + cw), min(height, y + ch)
    if a > u and b > v:
        crop[v - y:b - y, u - x:a - x] = image[v:b, u:a]
        keep[v - y:b - y, u - x:a - x] = mask[v:b, u:a].astype(np.uint8) * 255
    radius = max(2, int(grow))
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))
    alpha = cv2.GaussianBlur(keep, (0, 0), max(1., radius / 2.5)).astype(np.float32)[..., None] / 255.
    out = (crop.astype(np.float32) * alpha + GREY * (1 - alpha)).astype(np.uint8)
    if out_size != (cw, ch):
        out = cv2.resize(out, out_size, interpolation=cv2.INTER_CUBIC if out_size[0] > cw else cv2.INTER_AREA)
    return out


def interior(mask):
    """The point of a mask farthest from its edge (x, y), a safe place to click.

    Only the middle half of the body is looked at, measured along its length. With an arm against the head the thickest
    place can be the face, and a click there follows a face instead of a person."""
    if not mask.any():
        return None
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(mask)
    spots = np.c_[xs, ys] - [xs.mean(), ys.mean()]
    along = spots @ np.linalg.eigh(spots.T @ spots)[1][:, 1]
    ends = np.abs(along - (along.min() + along.max()) / 2) > np.ptp(along) / 4
    if not ends.all():
        dist[ys[ends], xs[ends]] = 0
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return float(x), float(y)


def build(clip_path, info, facts, store, people, targets, anchor, *, advance=None, cancel=None):
    """Write `targets[k]` (a path) for every person number k in `people` (0-based). Returns {k: spec}.

    `info` is the prepared clip's record, `anchor` the frame the people were picked on. A person's spec has the crop size,
    the enlargement, the click point on the anchor frame as shares of the crop (0..1 over width-1 and height-1), how
    often the mask was held in place of a missing one, and where the crop was cut from in shares of the whole picture.
    """
    width, height, n = info["width"], info["height"], info["frames"]
    rate = Fraction(info["rate"])
    plan, writers, specs = {}, {}, {}
    try:
        for k in people:
            seen = facts.seen[:, k]
            origins, size, scale, out_size = window(facts.box[:, k], seen)
            hh = float(np.median(facts.box[seen, k, 3] - facts.box[seen, k, 1]))
            plan[k] = (origins, size, scale, out_size, max(3., .03 * hh))
            writers[k] = Writer(targets[k], out_size, rate)
            specs[k] = {"width": out_size[0], "height": out_size[1], "scale": round(scale, 3), "held": 0, "click": None,
                        "place": {"origins": np.round(origins / (width, height), 5).tolist(),
                                  "size": [size[0] / width, size[1] / height]}}
        last = {k: (None, -10 ** 9) for k in people}
        for i, image in enumerate(frames(clip_path, width, height, n)):
            if cancel is not None and cancel.is_set():
                raise InterruptedError
            for k in people:
                origins, size, scale, out_size, grow = plan[k]
                mask = store.get(k, i) if facts.seen[i, k] else None
                if mask is not None:
                    last[k] = (mask, i)
                elif last[k][0] is not None and i - last[k][1] <= HOLD:
                    mask = last[k][0]
                    specs[k]["held"] += 1
                else:
                    mask = np.zeros((height, width), bool)
                shot = isolate(image, mask, tuple(origins[i]), size, out_size, grow)
                writers[k].write(shot)
                if i == anchor:
                    inner = interior(cv2.resize(isolate_mask(mask, origins[i], size), out_size, interpolation=cv2.INTER_NEAREST))
                    if inner is not None:
                        specs[k]["click"] = [inner[0] / (out_size[0] - 1), inner[1] / (out_size[1] - 1)]
            if advance is not None:
                advance(i + 1, n)
        for k in people:
            if writers[k].close() != n:
                raise ValueError("crop")
    except BaseException:
        for w in writers.values():
            w.abort()
        raise
    return specs


def isolate_mask(mask, origin, size):
    x, y = origin
    cw, ch = size
    out = np.zeros((ch, cw), np.uint8)
    height, width = mask.shape
    u, v, a, b = max(0, x), max(0, y), min(width, x + cw), min(height, y + ch)
    if a > u and b > v:
        out[v - y:b - y, u - x:a - x] = mask[v:b, u:a]
    return out
