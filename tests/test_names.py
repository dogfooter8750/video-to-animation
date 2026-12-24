# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""The name of the chosen video, in the list of jobs and in front of the saved files. No network, model or GPU."""
import http.client
import io
import json
import time
import unicodedata
from urllib.parse import quote, unquote
import zipfile

import pytest

from motion import names, paths, sessions
from test_group_sessions import GROUP, FakeGroup
from test_sessions import PICK, RIGHTS, FakeBackend, movie, running  # noqa: F401  (movie is a fixture)

KOREAN = "공원 트릭킹 (2회차)"


@pytest.fixture(autouse=True)
def private_data(monkeypatch, tmp_path):
    monkeypatch.setenv("VTA_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sessions, "remaining", lambda _: 30 * paths.GIB)


@pytest.mark.parametrize("given,kept", [
    ("dance.mp4", "dance"),
    (KOREAN + ".MOV", KOREAN),
    ("\\".join(["C:", "Videos", "2026", "dance.mp4"]), "dance"),
    ("/videos/2026/dance.final.webm", "dance.final"),
    ("Dance 2.0.mkv", "Dance 2.0"),
    ("take 1.5", "take 1.5"),                                  # not the end of a video file
    (unicodedata.normalize("NFD", "춤.mp4"), "춤"),             # how a Mac writes it
    ("a\tb\r\nc\u3000d.mp4", "a b c d"),
    ("\u202egnp.\u200bspin\x00\x7f.mp4", "gnp.spin"),          # characters that are not seen or turn the text around
    ('what? <"is"> a|b*c:d.mp4', "what is abcd"),
    ("  ..hidden. .mp4", "hidden"),
    ("bad\ufffdbytes\ud800.mp4", "badbytes"),
    ("x" * 300 + ".mp4", "x" * 120),
    ("가" * 119 + " 나다.mp4", "가" * 119),
    (".mp4", None), ("???", None), ("", None), ("..", None), (None, None), (7, None),
])
def test_a_name_keeps_only_what_a_file_name_can_hold(given, kept):
    assert names.clean(given) == kept
    assert kept is None or names.clean(kept) == kept


@pytest.mark.parametrize("url,kept", [
    ("https://media.example.org/a/b/dance.mp4", "dance"),
    ("https://media.example.org/%EA%B3%B5%EC%9B%90%20%ED%8A%B8%EB%A6%AD%ED%82%B9.mp4?key=private#x", "공원 트릭킹"),
    ("https://media.example.org/a%2Fb.mp4/", "b"),
    ("https://media.example.org/%B0%F8%BF%F8.mp4", None),      # not UTF-8, so nothing readable is left
    ("https://media.example.org/", None), ("https://[x", None),
])
def test_the_name_of_a_link_is_the_last_part_of_its_path(url, kept):
    assert names.from_url(url) == kept


def test_a_saved_file_fits_into_a_file_name_of_every_system():
    assert names.saved("공원", "motion.fbx") == "공원_motion.fbx" and names.saved(None, "motion.fbx") == "motion.fbx"
    longest = names.saved("가" * 120, "person-9_contacts.json")
    assert longest.endswith("가_person-9_contacts.json") and 250 < len(longest.encode()) <= 255
    assert names.header("공원_motion.fbx") == (
        "attachment; filename=\"_motion.fbx\"; filename*=UTF-8''%EA%B3%B5%EC%9B%90_motion.fbx")


def headers(api, path):
    """`(saved name, body)` of a download, as the page reads it."""
    conn = http.client.HTTPConnection(api.app.address, timeout=8)
    try:
        conn.request("GET", "/api/" + path)
        resp = conn.getresponse()
        assert resp.status == 200, resp.read()
        shown = resp.headers["Content-Disposition"]
        return unquote(shown.split("filename*=UTF-8''")[1], errors="strict"), resp.read()
    finally:
        conn.close()


def start(api, movie, name=None):
    upload = api.call("uploads", movie, 201, **({} if name is None else {"X-VTA-Name": quote(name)}))
    key = api.call("jobs", {"upload": upload["upload"], "start": .1, "end": .9}, 202)["id"]
    api.wait(key, "needs_user")
    return upload, key


def test_the_chosen_name_follows_the_video_to_its_files(tmp_path, movie):
    backend = FakeBackend()
    with running(tmp_path, backend) as api:
        upload, key = start(api, movie, f"videos\\{KOREAN}.mp4")
        assert upload["name"] == KOREAN == api.call("jobs/" + key)["name"]
        row = api.call("jobs")["jobs"][0]
        assert (row["name"], row["people"], row["percent"], row["took"]) == (KOREAN, 0, None, None)
        backend.hold.set()
        api.call(f"jobs/{key}/select", PICK)
        assert backend.entered.wait(5)
        row = api.call("jobs")["jobs"][0]
        assert row["state"] == "running" and 0 <= row["percent"] < 100 and row["people"] == 1
        time.sleep(1)
        backend.hold.clear()
        api.wait(key, "done")
        row = api.call("jobs")["jobs"][0]
        assert (row["state"], row["percent"], row["people"]) == ("done", None, 1) and 1 <= row["took"] <= 5
        api.call(f"jobs/{key}/rights", RIGHTS)
        for file, saved in (("motion", "motion.fbx"), ("inplace", "inplace.fbx"), ("contacts", "contacts.json"),
                            ("compare", "compare.mp4"), ("clip", "clip.mp4")):
            assert headers(api, f"jobs/{key}/files/{file}")[0] == f"{KOREAN}_{saved}"
        # The name stays with this PC: not in the log for a bug report, nor in any file made for another program.
        shown, log = headers(api, f"jobs/{key}/files/log")
        assert shown == "vta-log.json" and KOREAN not in json.loads(log).values() and KOREAN not in log.decode()
        root = api.app.sessions.jobs / key
        told = [p.name for p in root.rglob("*") if p.is_file() and any(
            text in p.read_bytes() for text in (KOREAN.encode(), json.dumps(KOREAN)[1:-1].encode()))]
        assert sorted(told) == ["session.json", "upload.json"]


def test_a_video_without_a_usable_name_saves_plain_files(tmp_path, movie):
    with running(tmp_path, FakeBackend()) as api:
        for name in (None, "???.mp4"):
            upload, key = start(api, movie, name)
            assert upload["name"] is None and api.call("jobs/" + key)["name"] is None
            api.call(f"jobs/{key}/select", PICK)
            api.wait(key, "done")
            api.call(f"jobs/{key}/rights", RIGHTS)
            assert headers(api, f"jobs/{key}/files/motion")[0] == "motion.fbx"
        # A job from before names were kept.
        doc = sessions.read(api.app.sessions.jobs / key, "session.json")
        for field in ("name", "steps", "began", "ended", "took"):
            doc.pop(field, None)
        sessions.atomic_json(api.app.sessions.jobs / key / "session.json", doc)
        row = next(row for row in api.call("jobs")["jobs"] if row["id"] == key)
        assert (row["name"], row["took"], row["people"]) == (None, None, 1)
        assert api.call("jobs/" + key)["progress"] is None


def test_a_link_gives_the_job_its_name(tmp_path, movie, monkeypatch):
    with running(tmp_path, FakeBackend()) as api:
        def fetch(url, path, stop):
            path.write_bytes(movie)
            return len(movie)

        monkeypatch.setattr(api.app.sessions.downloader, "fetch", fetch)
        upload = api.call("links", {"url": "https://media.example.org/a/" + quote("춤 1.mp4") + "?key=private"}, 201)
        assert upload["name"] == "춤 1" and "example.org" not in json.dumps(upload) and "private" not in json.dumps(upload)


def test_every_file_of_several_people_has_the_name_in_front(tmp_path, movie):
    with running(tmp_path, FakeGroup()) as api:
        key = start(api, movie, "duo.mp4")[1]
        api.call(f"jobs/{key}/rights", RIGHTS)
        api.call(f"jobs/{key}/select", GROUP)
        view = api.wait(key, "done")
        assert api.call("jobs")["jobs"][0]["people"] == view["group"]["count"] == 3
        for file, saved in (("p2-motion", "person-2_motion.fbx"), ("p1-contacts", "person-1_contacts.json"),
                            ("stage", "stage.fbx"), ("all", "people.zip")):
            shown, body = headers(api, f"jobs/{key}/files/{file}")
            assert shown == "duo_" + saved
        inside = zipfile.ZipFile(io.BytesIO(body))
        assert not any("duo" in name for name in inside.namelist())
        assert not any(b"duo" in inside.read(name) for name in inside.namelist())
