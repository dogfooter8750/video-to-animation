# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The small steps of a conversion: which one runs now, how much is done and how long is left.

The worker says which step it is on and, where frames can be counted, how many are done. The job keeps when every step
began and ended (`rows` below). Everything the page shows is worked out from those rows when it asks.
"""
from __future__ import annotations

import json
import math
from statistics import median
from typing import NamedTuple

from .models import atomic_json
from .paths import home


class Kind(NamedTuple):
    counted: bool        # frames can be counted
    work: str            # what the time goes into: OPEN, MODEL or OWN. Steps of one sort slow down together
    still: float         # usual seconds that do not depend on the length of the clip
    each: float = 0      # usual seconds a frame
    per: int = 1         # frames counted for each frame of the clip


OPEN = "open"            # starting a program and reading the large files it needs
MODEL = "model"          # the GPU, frame after frame
OWN = "own"              # the rest: the processor, Blender and FFmpeg


# The usual seconds come from two conversions on a GTX 1660 SUPER, 69 and 378 frames long. They are only used until
# this PC has finished a conversion of its own (`speed.json`), and then again for a step it has not done yet.
KINDS = {
    "look": Kind(True, OPEN, 20, .015),          # cuts, and the person at the click
    "open_track": Kind(False, OPEN, 150),        # from starting the program to the first followed frame
    "follow": Kind(True, MODEL, 5, 1.1),
    "recheck": Kind(True, MODEL, 10, 1.1),       # back to the picked frame, only for a clip with a doubt
    "joints": Kind(True, OPEN, 10, .1),
    "open_body": Kind(False, OPEN, 150),         # from starting the program to the first finished pose
    "pose": Kind(True, MODEL, 1, 1.25),
    "hands": Kind(True, MODEL, 1, 2.6),          # only with fingers: both hands of each frame of `hand_frames`
    "smooth": Kind(False, OWN, 25),
    "face": Kind(True, OWN, 2, .06, 2),          # only with fingers: every frame is read, and then solved
    "export": Kind(False, OWN, 13),              # the FBX files and their check
    "preview": Kind(True, OWN, 12, .27, 2),      # two pictures a frame, then two videos
    # Several people. The steps above then run once for each of them, without the preview.
    "people_look": Kind(True, OPEN, 25, .015),
    "people_open": Kind(False, OPEN, 150),
    "people_follow": Kind(True, MODEL, 5, 1.1),  # see `weight`
    "people_crop": Kind(True, OWN, 2, .05, 2),   # the camera, then one clip a person
    "stage": Kind(False, OWN, 3),
    "stage_export": Kind(False, OWN, 8),
    "stage_preview": Kind(True, OWN, 5, .2, 2),
}
ONE = ("look", "open_track", "follow", "recheck", "joints", "open_body", "pose", "smooth", "export", "preview")
PERSON = ONE[:-1]
BEFORE = ("people_look", "people_open", "people_follow", "people_crop")
AFTER = ("stage", "stage_export", "stage_preview")
# The result of a step is on the disk once one on the right has begun. A job that goes on only reads it.
STORED = {"open_track": ("joints",), "follow": ("joints",), "recheck": ("joints",), "joints": ("open_body",),
          "open_body": ("smooth",), "pose": ("hands", "smooth"), "hands": ("smooth",)}
# The same work under another name, for a step this PC has not done yet.
LIKE = {"recheck": "follow", "people_look": "look", "people_open": "open_track", "people_follow": "follow"}
MAX = 99                 # after everyone, whose numbers go up to 9
RUNS = 10                # finished conversions kept in speed.json
SPEED = "speed/2"        # what is in it. The first version counted the time that the PC slept as well
FRAMES, SECONDS = 5, 10  # what a step must have done before its own pace is used
WINDOW = 60              # and its pace is that of the last minute: another program can start or end meanwhile
CALM = 60                # seconds of "as usual" mixed into the pace of the opening steps, which say little when short
SLOW = 1.5               # and one that took far longer makes the next at most this much longer: its files were not cached
LATE = 60                # seconds a step may run over before the time left can be unknown (see `remaining`)


def hand_frames(frames, fps):
    """The frames whose hands are read. Every second one is enough for a clip above 40 fps."""
    return range(0, frames, 2 if fps > 40 else 1)


def weight(key, people=1):
    """How many ordinary frames one frame counts for. SAM 2 reads a frame once and then follows everyone in it:
    3 people took 1.58 s a frame and 5 took 2.29 s where one takes 1.1 s."""
    return (people + 3.5) / 4.5 if key == "people_follow" else 1


# ---- what this PC has done before -------------------------------------------------------------------------------
def speed_file():
    return home() / "speed.json"


def runs():
    """The last finished conversions on this PC: seconds and frames of each step, nothing about the video."""
    try:
        data = json.loads(speed_file().read_bytes())
        return [run for run in data["runs"] if usable(run)][-RUNS:] if data["schema"] == SPEED else []
    except (OSError, ValueError, KeyError, TypeError):
        return []


def usable(run):
    def fine(v):
        return type(v) in (int, float) and math.isfinite(v) and v >= 0

    try:
        return bool(run["steps"]) and all(
            key in KINDS and fine(s["still"]) and fine(s["each"]) for key, s in run["steps"].items())
    except (KeyError, TypeError, AttributeError):
        return False


def measured(rows, people):
    """What a finished conversion says about this PC, or None when a step was read back instead of done."""
    if any(row.get("reused") or "kept" in row for row in rows):
        return None
    found = {}
    for row in rows:
        if "start" not in row or "end" not in row or row.get("stopped"):
            continue
        kind, spent = KINDS[row["key"]], max(0, row["end"] - row["start"])
        frames = counting = 0
        if kind.counted:
            frames = row.get("done", 0) - row.get("base", 0)
            if frames < 1:
                continue                          # too short a clip to say how long a frame takes
            counting = min(spent, max(0, row["last"] - row["first"]))
        found.setdefault(row["key"], []).append((spent - counting, counting, frames * weight(row["key"], people)))
    steps = {}
    for key, parts in found.items():
        frames = sum(p[2] for p in parts)
        steps[key] = {"still": round(sum(p[0] for p in parts) / len(parts), 2),
                      "each": round(sum(p[1] for p in parts) / frames, 4) if frames else 0}
    return {"people": people, "steps": steps} if steps else None


def remember(rows, people):
    run = measured(rows, people)
    if run:
        atomic_json(speed_file(), {"schema": SPEED, "runs": [*runs(), run][-RUNS:]})


def usual(key, known):
    """`(still, each)` seconds for a step: the middle of what this PC took, or the built-in values at its speed."""
    kind = KINDS[key]
    for name in (key, LIKE.get(key)):
        rows = [run["steps"][name] for run in known if name in run["steps"]]
        if rows:
            still, each = median(r["still"] for r in rows), median(r["each"] for r in rows)
            return (still if name == key else kind.still), each
    ratios = []
    for run in known:
        for name, step in run["steps"].items():
            if KINDS[name].work == kind.work:
                part = "each" if kind.work == MODEL else "still"
                mine, normal = step[part], getattr(KINDS[name], part)
                if mine and normal:
                    ratios.append(mine / normal)
    ratio = median(ratios) if ratios else 1
    return kind.still * ratio, kind.each * ratio


def chance(key, known):
    """How likely a step is to be needed. Only the second look at the tracking is left out on some clips."""
    return (sum(key in run["steps"] for run in known) + 1) / (len(known) + 2) if key == "recheck" else 1


def rate(known):
    """Seconds for a clip of any length on this PC: `fixed + frame * frames`, each quick and slow. None without a record.

    `one` is a conversion of one person. Several people take `group` once and `person` for each of them.
    `hands` comes on top for each person with fingers, the face included, and its `frame` is one whose hands are read."""
    if not known:
        return None

    def spread(values):
        values = sorted(values)
        apart = len(values) // 4                   # one conversion next to a game says nothing about the next ones
        return values[apart], values[-1 - apart]

    def part(keys, shared=weight):
        fixed, frame = [], []
        for run in known:
            # A step this run did not need (a second look, several people) counts as the others took it.
            took = [(key, *usual(key, [run] if key in run["steps"] else known)) for key in keys]
            fixed.append(sum(still for _, still, _ in took))
            frame.append(sum(each * KINDS[key].per * shared(key) for key, _, each in took))
        return {"fixed": spread(fixed), "frame": spread(frame)}

    def quick(keys):
        return [key for key in keys if key != "recheck" or all("recheck" in run["steps"] for run in known)]

    def both(keys, **options):
        least, most = part(quick(keys), **options), part(keys, **options)
        return {name: [round(least[name][0], digits), round(most[name][1], digits)]
                for name, digits in (("fixed", 1), ("frame", 4))}

    nobody = weight("people_follow", 0)            # SAM 2 reads the frame once, then each person takes their part of it
    follow = part(["people_follow"], shared=lambda key: weight(key, 1) - nobody)["frame"]
    person = both(PERSON)
    person["frame"] = [round(a + b, 4) for a, b in zip(person["frame"], follow)]
    group = both((*BEFORE, *AFTER), shared=lambda key: nobody if key == "people_follow" else 1)
    return {"one": both(ONE), "group": group, "person": person, "hands": both(["hands", "face"])}


def estimate(frames, known, hands=0):
    """The same for a clip of `frames`, of which `hands` have their hands read: seconds, quick and slow."""
    found = rate(known)
    return found and {name: [round(fixed + frame * (hands if name == "hands" else frames))
                             for fixed, frame in zip(part["fixed"], part["frame"])] for name, part in found.items()}


# ---- one conversion ----------------------------------------------------------------------------------------------
def plan(frames, known=(), *, people=None, number=True, count=1, only=None, before=(), hands=0):
    """The rows of a conversion. Each gets its part of the whole now and keeps it, so the percentage never goes back.

    `people`: the numbers still to convert, `number`: whether they are to be told apart first, `count`: everyone.
    `before`: the rows of the run that this one goes on from.
    `hands`: the frames of each person whose hands are read, 0 without fingers."""
    def one(keys):
        with_fingers = {"pose": ("pose", "hands"), "smooth": ("smooth", "face")} if hands else {}
        return tuple(part for key in keys for part in with_fingers.get(key, (key,)))

    if only:
        keys = [(key, None) for key in only]
    elif people is None:
        keys = [(key, None) for key in one(ONE)]
    else:
        keys = [*((key, None) for key in BEFORE if number), *((key, n) for n in people for key in one(PERSON)),
                *((key, None) for key in AFTER)]
    rows = []
    for key, person in keys:
        still, each = usual(key, known)
        each *= weight(key, count) * KINDS[key].per
        row = {"key": key, "still": round(still, 3), "each": round(each, 5),
               "expected": round(still + each * (hands if key == "hands" else frames), 3),
               "chance": round(chance(key, known), 3)}
        rows.append(row if person is None else {**row, "person": person})
    rows = taken_up(rows, before)
    whole = sum(row["expected"] * row["chance"] for row in rows) or 1
    for row in rows:
        row["share"] = row["expected"] * row["chance"] / whole
    return rows


def taken_up(rows, before):
    """`rows` with what was finished `before`, which counts as done from the start. The percentage then goes on as well.

    Such a step can still run once more, to read its result or to open a model again."""
    name = lambda row: (row["key"], row.get("person"))
    begun = {name(row) for row in before if "start" in row or "kept" in row}
    was = {name(row): (row, item(row)) for row in before
           if (over(row) or "kept" in row) and row["key"] not in AFTER}
    for row in rows:
        stored = any((key, row.get("person")) in begun for key in STORED.get(row["key"], ()))
        if stored:
            row["stored"] = True
        shown = was.pop(name(row), (None, {}))[1]
        if shown.get("state") == "done" or (stored and shown):      # a second look was not needed, and is not now
            row["kept"] = shown
    # The rest does not run again: people who are finished or have failed, and telling everyone apart.
    rest = [{**{k: row[k] for k in ("key", "person", "still", "each", "expected", "chance") if k in row},
             "skipped": True, "kept": shown} for row, shown in was.values()]
    return sorted([*rest, *rows], key=lambda row: row.get("person") or (MAX if row["key"] in AFTER else 0))


def again(rows, frames, known=()):
    """Rows for drawing only the preview once more. The conversion before it stays in the list."""
    fresh = plan(frames, known, only=["preview"])
    if not rows or rows[-1]["key"] != "preview":
        return fresh
    return [{**row, "share": 0} for row in rows[:-1]] + fresh


def over(row):
    return "end" in row or bool(row.get("skipped"))


def close(row, now):
    row["end"] = max(now, row["start"])
    if "total" in row and not row.get("stopped"):
        row["done"] = row["total"]                # the last count can be written over before it is read


def note(rows, key, now, *, person=None, done=0, total=0, reused=False):
    """One word from the worker. A step that begins ends the one before it, and those in between were not needed."""
    at = next((i for i, row in enumerate(rows) if row["key"] == key and row.get("person") == person), None)
    if at is None or over(rows[at]):
        return
    for row in rows[:at]:
        if over(row):
            continue
        if "start" in row:
            close(row, now)
        else:
            row["skipped"] = True
    row = rows[at]
    row.setdefault("start", now)
    if reused:
        row["reused"] = True
    if total > 0 and KINDS[key].counted:
        done = max(done, row.get("done", 0))
        if done and "first" not in row:
            row.update(first=now, last=now, base=done, marks=[[now, done]])
        elif done > row.get("done", 0):
            row["last"] = now
            marks = row["marks"]
            if now - marks[-1][0] >= WINDOW / 6:
                marks.append([now, done])
            while len(marks) > 1 and now - marks[1][0] >= WINDOW and done - marks[1][1] >= FRAMES:
                del marks[0]
        row.update(done=done, total=max(total, done))


def finish(rows, now, *, ok):
    """The run is over. After a failure the step that ran stays where it stopped."""
    for row in rows:
        if over(row):
            continue
        if "start" in row:
            if not ok:
                row["stopped"] = True
            close(row, now)
        elif ok:
            row["skipped"] = True


def drop(rows, person, now):
    """A person who failed is not converted any further. What is left of their part counts as done."""
    for row in rows:
        if row.get("person") == person and not over(row):
            if "start" in row:
                row.update(stopped=True, dropped=True)
                close(row, now)
            else:
                row["skipped"] = True


def filled(row, now):
    if "kept" in row or row.get("skipped") or row.get("dropped") or ("end" in row and not row.get("stopped")):
        return 1
    if "start" not in row:
        return 0
    if KINDS[row["key"]].counted:
        return row.get("done", 0) / row["total"] if row.get("total") else 0
    spent = max(0, row.get("end", now) - row["start"])
    return min(.95, 1 - math.exp(-2 * spent / max(1, row["expected"])))


def percent(rows, now):
    return min(99, math.floor(100 * sum(row["share"] * filled(row, now) for row in rows) + 1e-6))


def pace(row, recent=False):
    """`(seconds, frames)` a counted step has really taken, all of it or lately, once that says something."""
    if row.get("reused") or "first" not in row:
        return None
    since, before = row["marks"][0] if recent else (row["first"], row["base"])
    frames, spent = row["done"] - before, row["last"] - since
    return (spent, frames) if frames >= FRAMES and spent >= SECONDS else None


def paces(rows, now, known):
    """How this run compares with the usual seconds, for each sort of work.

    They slow down for different reasons. On a busy PC with cold files the models took far longer to open than on the
    run before, while the frames went as fast as ever and the export as well."""
    model = [(p, row) for row in rows if KINDS[row["key"]].work == MODEL and row["each"] and (p := pace(row))]
    frames = sum(p[0] for p, _ in model) / sum(p[1] * row["each"] for p, row in model) if model else None
    spent = expected = 0
    for row in rows:
        if (KINDS[row["key"]].work != OPEN or "start" not in row or row.get("reused") or row.get("stopped")
                or "kept" in row):
            continue
        took = max(0, row.get("end", now) - row["start"])
        if "end" in row or took > row["expected"]:
            spent, expected = spent + took, expected + row["expected"]
    calm = CALM if known else 0
    opening = (spent + calm) / (expected + calm) if expected + calm else 1
    return {MODEL: frames or (1 if known else None), OPEN: min(SLOW, opening), OWN: 1}


def remaining(rows, now, known):
    """Seconds left. None while this PC has no record and no frame has been timed yet, and while a step without a count
    has run over by more than all that would be left, as when another program keeps the disk busy."""
    scales = paces(rows, now, known)
    if scales[MODEL] is None:
        return None
    left = late = 0
    for row in rows:
        if over(row):
            continue
        own = pace(row, recent=True) if "start" in row else None
        if row.get("stored") and not own:
            continue
        scale = scales[KINDS[row["key"]].work]
        want = row["expected"] * scale
        if "start" not in row:
            left += want * row["chance"]
            continue
        if own:                                    # it says itself how long a frame takes
            each, idle = own[0] / own[1], max(0, now - row["last"])
            rest = row["still"] * scale - (row["first"] - row["start"])      # what it does after its last frame
            to_count = each * (row["total"] - row["done"])
            left += max(1, to_count + max(0, rest) - (min(each, idle) if to_count else idle))
        elif row.get("done"):
            left += want * (1 - .95 * row["done"] / row["total"])
        else:
            spent = max(0, now - row["start"])
            late = spent - row["expected"]
            left += max(want - spent, .05 * want)
    return left if late <= max(LATE, left) else None


def item(row, now=0, working=False):
    """One step for the page."""
    shown = {"key": row["key"], **({"person": row["person"]} if "person" in row else {})}
    anew = "start" in row and not (row.get("reused") or row.get("stopped")) and (working or "end" in row)
    if "kept" in row and not anew:
        shown.update(row["kept"])                 # what it took when it was really done
    elif row.get("skipped"):
        shown["state"] = "skipped"
    elif "start" not in row:
        shown.update(state="waiting", expected=round(row["expected"]))
    else:
        shown["state"] = ("stopped" if row.get("stopped") or not (working or "end" in row) else
                          "done" if "end" in row else "running")
        shown["seconds"] = round(max(0, row.get("end", now) - row["start"]), 1)
        if shown["state"] == "running":
            shown["expected"] = round(row["expected"])
        if row.get("total"):
            shown.update(done=row["done"], total=row["total"])
    return shown


def show(doc, now):
    """The `progress` of a job for the page, or None before its turn."""
    rows, began = doc.get("steps"), doc.get("began")
    if not rows or began is None or doc["state"] == "queued":
        return None
    finished, working = doc["state"] == "done", doc["state"] in ("running", "canceling")
    if not working:
        # A server that was cut off wrote no end. The last thing it wrote down is close enough.
        now = doc.get("ended") or max(began, *(row.get(k, 0) for row in rows for k in ("start", "end", "last")))
    items = [item(row, now, working) for row in rows]
    current = next((row["key"] for row in reversed(rows) if working and "start" in row and not over(row)), None)
    left = remaining(rows, now, doc.get("known")) if doc["state"] == "running" else 0 if finished else None
    took = doc.get("took") if finished and doc.get("took") else now - began
    return {"percent": 100 if finished else percent(rows, now), "elapsed": round(max(0, took)),
            "remaining": None if left is None else round(left), "step": current, "steps": items}
