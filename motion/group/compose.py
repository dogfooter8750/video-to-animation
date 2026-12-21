# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Put each person's separately converted motion back on one stage.

Each person was converted from their own crop, so the body motion (joint rotations, height) is that person's own and the
place and facing on the stage come from where they stood in the original video:

- facing: the converted world looks at the person from the crop's camera. On the stage the camera looks at them from the
  original camera position, so the body is turned about the vertical axis by the difference of the two viewing azimuths.
- place: the floor point of the feet in the original frame, smoothed, then nudged so every planted foot stays still.
- feet: where the conversion locked a foot (`locked`), it already moved the body so that foot stays still. Inside such a
  block the turn and the shift added on the stage are constants, between blocks they are blended linearly, and the
  conversion's own horizontal movement is kept (turned by the same angle). Only the slow drift of the floor point seen in
  the video is added, so the locked feet stay still on the stage. A person without any locked foot is placed on the
  floor points seen in the video with every planted foot held still (`lock_feet`).
- hops: a short stretch (at most `HOP_SECONDS`) where the mask bottom rises by `RISE_JUMP` of the person's height and comes
  back to the floor line it left. The rise is not depth, so the floor point of the stretch is the straight line between
  the frames before and after (`floor_path(skip=...)`); without this the floor point reads the rise as a step away from the
  camera, 0.8 m or more. The same rise can be a hop or a dark shoe the mask lost, and the mask cannot tell which (in the
  five person test the shoes were on the floor in three of four stretches), so the body is lifted to the height the rise
  means in metres at that depth only when `LIFT_HOPS` is on (it is off).
- hidden: frames where the person is mostly behind someone and the conversion is doubtful are replaced by a blend of the
  nearest good frames (and listed as "filled").
- floor: each person was converted with a camera of their own, so a stretch where the conversion believes nobody's foot is
  down (crawling, lying) can come out too high. If the mask bottom of that stretch stays on the floor line the person walked
  on before and after it, the person was not in the air and the body is lowered until its lowest point touches the floor.
  A real jump (the mask bottom goes up and comes back) keeps its height, and nothing is ever lowered below the floor.
"""
from __future__ import annotations

import numpy as np

from ..core import rot as R
from ..core import skeleton as sk
from .stage import floor_to_pixel, to_ref
from .util import fill, gauss, median, running_max, spans

FOOT_MIN_SEG = 3
HIDDEN = .25          # share of a person's box covered by someone nearer
CONFIDENCE = .6
JUMP_DEG = 22.
FLESH = .04           # metres between a joint and the surface of the body
RISE_JUMP = .04       # share of the person's height the mask bottom must rise to count as a jump
RISE_FRAMES = 3       # ... and for how many frames of the stretch (a one frame wobble of the mask is not a jump)
EDGE = 6              # frames on each side of a stretch that tell where the floor line is
RAMP = 3              # frames over which a lowering fades in and out where the stretch has neighbours
LOCK_MIN = 3          # shortest run of frames with a foot locked by the conversion that counts as a block
LOCK_GAP = 2          # blocks closer than this many frames are one block
SLOW = 8.             # sigma (frames) of the slow drift that follows the floor point seen in the video
HOP_SECONDS = .8      # longest stretch that can be a hop; a longer rise of the mask bottom is a walk
HOP_EDGE = .01        # share of the person's height the mask bottom is above its surroundings for a frame to be part of a hop
HOP_MIN = 3           # fewest frames of a hop (one or two frames are a bad mask)
HOP_MAX_M = 1.        # no hop is made higher than this
LIFT_HOPS = False     # lift the body over a hop by what the rise of the mask bottom means; off: the mask also drops dark shoes


def rz(delta):
    c, s = np.cos(delta), np.sin(delta)
    m = np.zeros(np.shape(delta) + (3, 3))
    m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1], m[..., 2, 2] = c, -s, s, c, 1
    return m


def slerp_fill(rot_w, root_z, bad):
    """Replace `bad` frames by a blend of the nearest good ones. Returns the new rotations, heights and the filled mask."""
    rot_w, root_z = rot_w.copy(), root_z.copy()
    filled = np.zeros(len(bad), bool)
    good = np.flatnonzero(~bad)
    if not len(good):
        return rot_w, root_z, filled
    for a, b in spans(bad):
        lo, hi = good[good < a], good[good > b]
        if len(lo) and len(hi):
            i0, i1 = lo[-1], hi[0]
            for t in range(a, b + 1):
                w = (t - i0) / (i1 - i0)
                rot_w[t] = R.slerp(rot_w[i0], rot_w[i1], w)
                root_z[t] = (1 - w) * root_z[i0] + w * root_z[i1]
        else:
            ref = lo[-1] if len(lo) else hi[0]
            rot_w[a:b + 1], root_z[a:b + 1] = rot_w[ref], root_z[ref]
        filled[a:b + 1] = True
    return rot_w, root_z, filled


def lock_feet(path, offset, planted):
    """Keep every planted foot still. `path` [N,2] hip floor points, `offset` [N,2,2] foot minus hip, `planted` [N,2]."""
    n = len(path)
    pending = [[] for _ in range(n)]
    for foot in range(2):
        for a, b in spans(planted[:, foot] > 0):
            if b - a + 1 < FOOT_MIN_SEG:
                continue
            target = np.median(path[a:b + 1] + offset[a:b + 1, foot], axis=0)
            for t in range(a, b + 1):
                pending[t].append(target - (path[t] + offset[t, foot]))
    delta = np.full((n, 2), np.nan)
    for t in range(n):
        if pending[t]:
            delta[t] = np.mean(pending[t], axis=0)
    ok = ~np.isnan(delta).any(axis=1)
    return path + (fill(delta, ok) if ok.any() else 0.)


def foot_slide_split(path, points, planted, locked, intervals=None):
    """How far the planted feet slide on the stage, the frames the conversion locked and the ones it only called planted
    counted apart: `{"locked": {...}, "not_locked": {...}}`, each with `frames`, `slid_over_1cm` and `worst_m`.
    `points` holds the foot minus hip floor offsets `[N,2,2]` of the sole points `mid`, `ball` and `heel`. With `intervals`
    (per foot the rows `start`, `end`, `kind`, `point`, `locked` of the conversion's contacts file) every planted interval
    is measured at the point the conversion pinned; without them every run of `planted` is measured at the sole point
    that moves least."""
    out = {"locked": [0, 0, 0.], "not_locked": [0, 0, 0.]}
    locked = np.asarray(locked) > 0

    def count(name, spread):
        row = out[name]
        row[0] += len(spread)
        row[1] += int((spread > .01).sum())
        row[2] = max(row[2], float(spread.max()))

    for foot in range(2):
        if intervals is not None:
            for row in intervals[foot]:
                a, b = int(row["start"]), int(row["end"])
                if row["kind"] != "planted" or b - a + 1 < FOOT_MIN_SEG:
                    continue
                pos = path[a:b + 1] + points[row["point"]][a:b + 1, foot]
                count("locked" if row["locked"] else "not_locked", np.linalg.norm(pos - np.median(pos, axis=0), axis=1))
            continue
        for a, b in spans(planted[:, foot] > 0):
            if b - a + 1 < FOOT_MIN_SEG:
                continue
            spread = []
            for name in ("mid", "ball", "heel"):
                pos = path[a:b + 1] + points[name][a:b + 1, foot]
                spread.append(np.linalg.norm(pos - np.median(pos, axis=0), axis=1))
            d = min(spread, key=lambda v: v.max())
            for name, mask in (("locked", locked[a:b + 1, foot]), ("not_locked", ~locked[a:b + 1, foot])):
                if mask.any():
                    count(name, d[mask])
    return {k: {"frames": v[0], "slid_over_1cm": v[1], "worst_m": round(v[2], 4)} for k, v in out.items()}


def foot_intervals(doc):
    """The two lists of foot intervals (left, right) of a person's contacts file, or None if it has none."""
    try:
        feet = doc["footcontacts"]["feet"]
        return [list(feet[name]["intervals"]) for name in ("L", "R")]
    except (KeyError, TypeError):
        return None


def lock_blocks(locked, min_len=LOCK_MIN, gap=LOCK_GAP):
    """Runs of frames where the conversion has at least one foot locked, as [first, last] pairs. Runs at most `gap`
    frames apart are joined, runs shorter than `min_len` are dropped."""
    out = []
    for a, b in spans(np.asarray(locked).reshape(len(locked), -1).any(axis=1)):
        if b - a + 1 < min_len:
            continue
        if out and a - out[-1][1] - 1 <= gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def block_const(blocks, values, n, fallback):
    """`values` [N,...] held constant (their mean) inside every block, blended linearly between blocks and held at the
    ends. Without blocks it is `fallback`."""
    if not blocks:
        return fallback
    values = np.asarray(values, dtype=np.float64)
    flat = values.reshape(len(values), -1)
    xs, rows = [], []
    for a, b in blocks:
        mean = flat[a:b + 1].mean(axis=0)
        xs += [a, b]
        rows += [mean, mean]
    rows = np.array(rows)
    idx = np.arange(n)
    out = np.stack([np.interp(idx, xs, rows[:, k]) for k in range(rows.shape[1])], axis=1)
    return out.reshape((n,) + values.shape[1:])


def foot_slide(path, offset, planted):
    """`(planted frames, frames where a planted foot is more than 1 cm from its segment's median, worst distance in m)`."""
    total = moved = 0
    worst = 0.
    for foot in range(2):
        for a, b in spans(planted[:, foot] > 0):
            if b - a + 1 < FOOT_MIN_SEG:
                continue
            pos = path[a:b + 1] + offset[a:b + 1, foot]
            d = np.linalg.norm(pos - np.median(pos, axis=0), axis=1)
            total += b - a + 1
            moved += int((d > .01).sum())
            worst = max(worst, float(d.max()))
    return total, moved, worst


def covered(box, seen, k):
    """Share of person k's box that lies behind a nearer person (lower foot line) in each frame. Unseen frames count as 1."""
    n, p = seen.shape
    out = np.ones(n)
    for t in np.flatnonzero(seen[:, k]):
        x0, y0, x1, y1 = box[t, k]
        area = max(1e-6, (x1 - x0) * (y1 - y0))
        worst = 0.
        for j in range(p):
            if j == k or not seen[t, j] or box[t, j, 3] <= y1:
                continue
            ix = max(0., min(x1, box[t, j, 2]) - max(x0, box[t, j, 0]))
            iy = max(0., min(y1, box[t, j, 3]) - max(y0, box[t, j, 1]))
            worst = max(worst, ix * iy / area)
        out[t] = worst
    return out


def pose_jump(T, rot_w, k=3):
    """How many degrees a frame's pose differs from the blend of the frames k before and after (driven bones, mean)."""
    n = len(rot_w)
    idx = np.flatnonzero(T.driven)
    out = np.zeros(n)
    for t in range(k, n - k):
        mid = R.slerp(rot_w[t - k][idx], rot_w[t + k][idx], .5)
        dot = np.abs((mid * rot_w[t][idx]).sum(-1)).clip(0, 1)
        out[t] = float(np.degrees(2 * np.arccos(dot)).mean())
    return out


def ground_view(S, box, foot, seen):
    """`(bottom, tall)` of one person: the mask bottom row of every frame in the first frame's picture (the camera's own
    movement taken out) and the person's height in that picture, in pixels (95th percentile of the seen frames, 0 if never seen)."""
    top = to_ref(S, np.stack([foot[:, 0], box[:, 1]], axis=-1))[:, 1]
    bottom = to_ref(S, np.stack([foot[:, 0], box[:, 3]], axis=-1))[:, 1]
    tall = float(np.percentile((bottom - top)[seen], 95)) if np.asarray(seen).any() else 0.
    return bottom, max(tall, 0.)


def air_stretches(grounded, bottom, tall, seen):
    """The stretches where the person's own conversion says neither foot is down, each with how far the mask bottom rose.

    The floor line of a stretch is the straight line between the median mask bottom of the `EDGE` seen frames before it and
    after it (only one side where the stretch touches the start or the end of the clip). `rise` is the `RISE_FRAMES`-th
    highest value of (line - mask bottom) / height, so a mask that wobbles for one or two frames does not make a jump. A
    stretch is a `jump` when that is at least `RISE_JUMP`; when nothing can tell (no floor line, no seen frame, no height)
    it is a jump too, which leaves the body as the conversion made it."""
    grounded = np.asarray(grounded, dtype=bool)
    seen = np.asarray(seen, dtype=bool)
    n = len(seen)
    out = []
    for a, b in spans(~grounded.any(axis=1)):
        left = bottom[max(0, a - EDGE):a][seen[max(0, a - EDGE):a]]
        right = bottom[b + 1:b + 1 + EDGE][seen[b + 1:b + 1 + EDGE]]
        inside = np.flatnonzero(seen[a:b + 1]) + a
        row = {"from": a, "to": b, "rise": None, "jump": True}
        if tall > 0 and len(inside) and (len(left) or len(right)):
            before = float(np.median(left)) if len(left) else float(np.median(right))
            after = float(np.median(right)) if len(right) else before
            line = before + (after - before) * (inside - (a - 1)) / (b + 1 - (a - 1))
            rise = np.sort((line - bottom[inside]) / tall)[::-1]
            row["rise"] = float(rise[min(RISE_FRAMES, len(rise)) - 1])
            row["jump"] = bool(row["rise"] >= RISE_JUMP)
        out.append(row)
    return out


def lowering(low, stretches):
    """How far to lower each frame so that the lowest point of the body touches the floor, in the stretches that are not
    jumps. `low` [N] is the height of that lowest point. Never lowers below the floor. Where a stretch has frames next to
    it the lowering fades in and out over `RAMP` frames so the height does not step."""
    n = len(low)
    drop = np.zeros(n)
    for row in stretches:
        if row["jump"]:
            continue
        a, b = row["from"], row["to"]
        t = np.arange(a, b + 1)
        weight = np.ones(len(t))
        if a > 0:
            weight = np.minimum(weight, (t - a + 1) / (RAMP + 1))
        if b < n - 1:
            weight = np.minimum(weight, (b - t + 1) / (RAMP + 1))
        drop[a:b + 1] = weight * np.maximum(low[a:b + 1], 0.)
    return drop


def find_hops(bottom, tall, seen, max_frames):
    """Real hops of one person from the mask bottom: short stretches that rise `RISE_JUMP` of the person's height above the
    floor line through the frames before and after them (`EDGE` seen frames each side, both needed) and come back to it.
    A rise that does not come back, that starts or ends with the clip, or that lasts longer than `max_frames` is a walk
    towards or away from the camera, not a hop. Returns rows `{"from", "to", "rise", "left", "right", "rise_px"}`;
    `rise` is the `RISE_FRAMES`-th highest rise in the stretch, `left` and `right` are the floor line levels in pixels and
    `rise_px` the rise of every frame of the stretch in pixels."""
    seen = np.asarray(seen, dtype=bool)
    if tall <= 0 or not seen.any() or max_frames < HOP_MIN:
        return []
    level = median(fill(bottom, seen), 3)
    around = running_max(level, 2 * int(max_frames) + 1)
    up = ((around - level) / tall > HOP_EDGE) & seen
    runs = []
    for a, b in spans(up):
        if runs and a - runs[-1][1] - 1 <= LOCK_GAP:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    out = []
    for a, b in runs:
        if b - a + 1 < HOP_MIN or b - a + 1 > max_frames:
            continue
        left = [t for t in range(max(0, a - EDGE), a) if seen[t] and not up[t]]
        right = [t for t in range(b + 1, min(len(level), b + 1 + EDGE)) if seen[t] and not up[t]]
        if not left or not right:
            continue
        before = float(np.median(level[left]))
        after = float(np.median(level[right]))
        if abs(before - after) / tall > RISE_JUMP:
            continue
        t = np.arange(a, b + 1)
        line = before + (after - before) * (t - (a - 1)) / (b + 1 - (a - 1))
        rise_px = np.where(seen[a:b + 1], line - level[a:b + 1], 0.)
        top = np.sort(rise_px / tall)[::-1]
        peak = float(top[min(RISE_FRAMES, len(top)) - 1])
        if peak >= RISE_JUMP:
            out.append({"from": a, "to": b, "rise": peak, "left": before, "right": after, "rise_px": np.maximum(rise_px, 0.)})
    return out


def hop_mask(hops, n):
    mask = np.zeros(n, bool)
    for row in hops:
        mask[row["from"]:row["to"] + 1] = True
    return mask


def hop_heights(hops, base, stage):
    """Height in metres of the lowest point of the body over every hop frame, `[N]` (zero elsewhere), from the pixels the mask
    bottom is above the floor line: the point at that image row above the floor point `base` of the frame (`stage` holds
    the focal length `f`, the picture centre `cx`, `cy`, the camera height `eye` and tilt `pitch_deg` of the stage)."""
    n = len(base)
    height = np.zeros(n)
    pitch = np.radians(stage["pitch_deg"])
    for row in hops:
        a, b = row["from"], row["to"]
        floor = floor_to_pixel(base[a:b + 1], stage["f"], stage["cx"], stage["cy"], stage["eye"], pitch)[:, 1]
        r = (stage["cy"] - (floor - row["rise_px"])) / stage["f"]
        dz = base[a:b + 1, 1] * (np.sin(pitch) + r * np.cos(pitch)) / (np.cos(pitch) - r * np.sin(pitch))
        height[a:b + 1] = np.clip(stage["eye"] + dz, 0., HOP_MAX_M)
    return height


def place(T, refined, base, seen, hidden, extra=None, ground=None, hops=None, stage=None, contacts=None):
    """One person on the stage.

    `refined` holds rot_w[N,26,4], root_w[N,3], T_wc[N,4,4], planted[N,2], conf[N]; `base` [N,2] is the floor point of the
    feet; `seen` and `hidden` are per frame. `ground` is `(bottom, tall)` from `ground_view`; with it the stretches where
    the conversion says nobody's foot is down are checked against the floor line (see the module notes). `hops` are the rows
    of `find_hops` and `stage` the stage camera; `base` must already skip the hop frames (see `floor_path`). With both, the
    body is lifted to the height of every hop. `contacts` are the two lists of foot intervals of the conversion's contacts file
    (see `foot_slide_split`), used to measure the slide of the planted feet. Returns arrays of the stage motion and a report.
    """
    n = len(base)
    rot_w = np.asarray(refined["rot_w"], dtype=np.float64)[:n]
    root_w = np.asarray(refined["root_w"], dtype=np.float64)[:n]
    planted = np.asarray(refined["planted"])[:n]
    locked = np.asarray(refined["locked"])[:n] if "locked" in refined else np.zeros((n, 2), bool)
    conf = np.asarray(refined["conf"], dtype=np.float64)[:n]
    Twc = np.asarray(refined["T_wc"], dtype=np.float64)[:n]
    jump = pose_jump(T, rot_w)
    bad = (hidden >= HIDDEN) & ((conf < CONFIDENCE) | (jump > JUMP_DEG))
    bad |= ~seen
    for a, b in extra or []:
        bad[a:b + 1] = True
    rot_f, root_f, filled = slerp_fill(rot_w, root_w, bad)
    z_f = root_f[:, 2]
    blocks = lock_blocks(locked)
    view_tool = np.unwrap(np.arctan2(Twc[:, 1, 2], Twc[:, 0, 2]))
    view_stage = np.unwrap(np.arctan2(base[:, 1], base[:, 0]))
    turn = view_stage - view_tool
    delta = block_const(blocks, turn, n, gauss(turn, 2.0))
    Rz = rz(delta)
    rot_s = R.quat_from_mat(np.einsum("nij,nbjk->nbik", Rz, R.mat_from_quat(rot_f)))
    heads = sk.fk_heads(T, rot_f, np.c_[np.zeros((n, 2)), z_f])
    sole = sk.sole_points(T, rot_f, heads)
    foot = .5 * (sole["heel"] + sole["ball"])
    offset = np.einsum("nij,nfj->nfi", Rz, foot)[..., :2]
    low = np.minimum(sole["heel"][..., 2], sole["ball"][..., 2])
    if blocks:
        shifted = np.einsum("nij,nj->ni", Rz[:, :2, :2], root_f[:, :2])
        path = shifted + block_const(blocks, base - gauss(shifted, SLOW), n, base - gauss(shifted, SLOW))
    else:
        path = lock_feet(base, offset, planted)
    lift = np.maximum(0., -low.min(axis=1))
    stretches, drop = [], np.zeros(n)
    if ground is not None and "grounded" in refined:
        lowest = np.minimum(low.min(axis=1), heads[..., 2].min(axis=1) - FLESH) + lift
        stretches = air_stretches(np.asarray(refined["grounded"])[:n], ground[0], ground[1], seen)
        drop = lowering(lowest, stretches)
    height, jumping = np.zeros(n), np.zeros(n, bool)
    if hops and stage is not None:
        jumping = hop_mask(hops, n)
        height = hop_heights(hops, base, stage)
        drop[jumping] = 0.
    sole_now = low.min(axis=1) + lift
    root_z = np.where(jumping, z_f + lift + height - sole_now, z_f + lift - drop)
    root = np.c_[path, root_z]
    total, moved, worst = foot_slide(path, offset, planted)
    before = foot_slide(base, offset, planted)
    points = {"mid": offset}
    for name in ("ball", "heel"):
        points[name] = np.einsum("nij,nfj->nfi", Rz, sole[name])[..., :2]
    split = foot_slide_split(path, points, planted, locked, contacts)
    gap = np.linalg.norm(path - base, axis=1)
    report = {"filled": spans(filled), "filled_frames": int(filled.sum()), "hidden_frames": int((hidden >= HIDDEN).sum()),
              "unseen_frames": int((~seen).sum()), "planted_frames": total, "slid_over_1cm": moved,
              "slid_over_1cm_before": before[1], "worst_slide_m": round(worst, 4),
              "turn_deg": [round(float(np.degrees(delta.min())), 1), round(float(np.degrees(delta.max())), 1)],
              "pose_jump_p95_deg": round(float(np.percentile(jump, 95)), 1),
              "lock_blocks": blocks[:16], "locked": split["locked"], "not_locked": split["not_locked"],
              "from_video_mean_m": round(float(gap.mean()), 3), "from_video_max_m": round(float(gap.max()), 3)}
    if ground is not None:
        report["air"] = [{"from": r["from"], "to": r["to"], "rise": None if r["rise"] is None else round(r["rise"], 4),
                          "jump": r["jump"]} for r in stretches][:16]
        report["lowered_frames"] = int((drop > .005).sum())
        report["lowered_max_m"] = round(float(drop.max()), 3)
    if hops:
        lifted = stage is not None
        report["hops"] = [{"from": h["from"], "to": h["to"], "rise": round(h["rise"], 4),
                           "height_m": round(float(height[h["from"]:h["to"] + 1].max()), 3) if lifted else None}
                          for h in hops][:16]
    return {"q_local": sk.local_from_world(T, rot_s, hemi=True), "hips_loc": sk.hips_channel(T, root), "root": root,
            "rot_w": rot_s, "filled": filled}, report


def floor_path(pos, seen, sigma=5., skip=None):
    """Smoothed floor point of one person's feet, with unseen frames bridged. Frames in `skip` (a hop, where the mask bottom
    is above the floor) are bridged the same way, by the straight line between the frames around them."""
    ok = seen if skip is None else (seen & ~skip)
    if not ok.any():
        return np.zeros_like(pos)
    return gauss(fill(pos, ok), sigma)
