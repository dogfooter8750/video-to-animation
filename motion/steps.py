# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The small steps of a conversion: which one runs now and how much of it is done.

The worker says which step it is on and, where frames can be counted, how many are done. The job keeps when every step
began and ended (`rows` below). Everything the page shows is worked out from those rows when it asks.
"""
from __future__ import annotations

KINDS = {                    # can the frames of the step be counted?
    "look": True,            # cuts, and the person at the click
    "open_track": False,     # from starting the program to the first followed frame
    "follow": True,
    "recheck": True,         # back to the picked frame, only for a clip with a doubt
    "joints": True,
    "open_body": False,      # from starting the program to the first finished pose
    "pose": True,
    "smooth": False,
    "export": False,         # the FBX files and their check
    "preview": True,         # two pictures a frame, then two videos
    # Several people. The steps above then run once for each of them, without the preview.
    "people_look": True,
    "people_open": False,
    "people_follow": True,
    "people_crop": True,     # the camera, then one clip a person
    "stage": False,
    "stage_export": False,
    "stage_preview": True,
}
ONE = ("look", "open_track", "follow", "recheck", "joints", "open_body", "pose", "smooth", "export", "preview")
PERSON = ONE[:-1]
BEFORE = ("people_look", "people_open", "people_follow", "people_crop")
AFTER = ("stage", "stage_export", "stage_preview")


def plan(*, people=None, number=True, only=None):
    """The rows of a conversion. `people`: the numbers still to convert, `number`: whether they are to be told apart."""
    if only:
        keys = [(key, None) for key in only]
    elif people is None:
        keys = [(key, None) for key in ONE]
    else:
        keys = [*((key, None) for key in BEFORE if number), *((key, n) for n in people for key in PERSON),
                *((key, None) for key in AFTER)]
    return [{"key": key} if person is None else {"key": key, "person": person} for key, person in keys]


def again(rows):
    """Rows for drawing only the preview once more. The conversion before it stays in the list."""
    fresh = plan(only=["preview"])
    return rows[:-1] + fresh if rows and rows[-1]["key"] == "preview" else fresh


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
    if total > 0 and KINDS[key]:
        done = max(done, row.get("done", 0))
        row.update(done=done, total=max(total, done), last=now)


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
    """A person who failed is not converted any further."""
    for row in rows:
        if row.get("person") == person and not over(row):
            if "start" in row:
                row["stopped"] = True
                close(row, now)
            else:
                row["skipped"] = True


def show(doc, now):
    """The `progress` of a job for the page, or None before its turn."""
    rows, began = doc.get("steps"), doc.get("began")
    if not rows or began is None or doc["state"] == "queued":
        return None
    working = doc["state"] in ("running", "canceling")
    if not working:
        # A server that was cut off wrote no end. The last thing it wrote down is close enough.
        now = doc.get("ended") or max(began, *(row.get(k, 0) for row in rows for k in ("start", "end", "last")))
    items, current = [], None
    for row in rows:
        item = {"key": row["key"], **({"person": row["person"]} if "person" in row else {})}
        if row.get("skipped"):
            item["state"] = "skipped"
        elif "start" not in row:
            item["state"] = "waiting"
        else:
            item["state"] = ("stopped" if row.get("stopped") or not (working or "end" in row) else
                             "done" if "end" in row else "running")
            item["seconds"] = round(max(0, row.get("end", now) - row["start"]), 1)
            if item["state"] == "running":
                current = row["key"]
            if row.get("total"):
                item.update(done=row["done"], total=row["total"])
        items.append(item)
    return {"elapsed": round(max(0, now - began)), "step": current, "steps": items}
