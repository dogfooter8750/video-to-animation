# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Result videos on the project page: where they may live, what they may carry and how they are credited."""
import hashlib
import io
import posixpath
import re
import struct
import tomllib
import zipfile

import pytest

from tools import check_public_tree as gate

PATH_TEXT = "C" + ":" + chr(92) + "Users" + chr(92) + "someone"


def box(kind, payload=b""):
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def mp4(tool=b"Lavf62.0", extra=b"", sound=b"\x00\x01\x02" * 10, tail=b""):
    ilst = box(b"ilst", box(b"\xa9too", box(b"data", b"\x00\x00\x00\x01\x00\x00\x00\x00" + tool)) + extra)
    udta = box(b"udta", box(b"meta", b"\x00" * 4 + box(b"hdlr", b"\x00" * 25) + ilst))
    return (box(b"ftyp", b"isom\x00\x00\x02\x00isom") + box(b"moov", box(b"mvhd", b"\x00" * 100) + udta)
            + box(b"mdat", sound) + tail)


def chunk(kind, payload):
    return kind + struct.pack("<I", len(payload)) + payload + b"\x00" * (len(payload) & 1)


def webp(extra=b"", frame=b"\x00\x01\x02\x03"):
    body = (b"WEBP" + chunk(b"VP8X", b"\x02" + b"\x00" * 9) + chunk(b"ANIM", b"\x00" * 6)
            + chunk(b"ANMF", b"\x00" * 16 + chunk(b"VP8 ", frame)) + extra)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_only_the_showcase_folder_may_hold_videos():
    for name, data in (("docs/media/clip-1.mp4", mp4()), ("docs/media/clip-1.webp", webp())):
        assert gate.scan(name, data) == set()
    assert "forbidden-file" in gate.scan("docs/clip.mp4", mp4())
    assert "forbidden-file" in gate.scan("docs/media/more/clip.mp4", mp4())
    assert "unknown-binary" in gate.scan("docs/clip.webp", webp())
    assert gate.scan("docs/media/clip.gif", b"GIF89a\x00")


@pytest.mark.parametrize("name,data", [
    ("docs/media/a.mp4", b"not a video\x00"),
    ("docs/media/a.mp4", mp4(tail=b"left over")),
    ("docs/media/a.mp4", mp4(tail=box(b"uuid", b"\x00" * 24))),
    ("docs/media/a.mp4", mp4(extra=box(b"\xa9xyz", box(b"data", b"\x00" * 8 + b"+01.0+002.0/")))),
    ("docs/media/a.webp", webp() + b"left over"),
    ("docs/media/a.webp", webp(extra=chunk(b"EXIF", b"II*\x00\x08\x00\x00\x00"))),
    ("docs/media/a.webp", webp(extra=chunk(b"XMP ", b"<x:xmpmeta/>"))),
])
def test_extra_containers_and_location_tags_are_refused(name, data):
    assert "bad-media" in gate.scan(name, data)


def test_text_inside_videos_is_scanned():
    assert "path" in gate.scan("docs/media/a.mp4", mp4(tool=PATH_TEXT.encode()))
    assert "path" in gate.scan("docs/media/a.mp4", mp4(sound=b"\x00" + (PATH_TEXT + " x264 options").encode() * 2))
    # Short printable runs occur by chance in compressed picture data.
    assert gate.scan("docs/media/a.mp4", mp4(sound=b"\x00" + PATH_TEXT.encode()[:12] + b"\x00")) == set()


def tree(tmp_path, files):
    pins = {}
    for name, data in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        pins[name] = hashlib.sha256(data).hexdigest()
    record = tmp_path / gate.RECORD
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_bytes(gate.canonical(pins))
    return pins


def test_picture_and_total_size_limits(tmp_path):
    big = webp(frame=b"\x00" * 5_000_000)
    pins = tree(tmp_path, {"docs/media/big.webp": big})
    assert ("docs/media/big.webp", "media-too-large") in gate.checkout(tmp_path, pins)
    part = mp4(sound=b"\x00" * 9_000_000)
    pins = tree(tmp_path / "all", {f"docs/media/{n}.mp4": part for n in "abc"})
    assert ("docs/media", "media-too-large") in gate.checkout(tmp_path / "all", pins)


def test_videos_stay_out_of_the_source_zip_and_are_never_refreshed(tmp_path):
    pins = tree(tmp_path, {"docs/media/a.mp4": mp4(), "docs/media/a.webp": webp(), "text.txt": b"source\n"})
    assert not gate.checkout(tmp_path, dict(pins))
    with zipfile.ZipFile(io.BytesIO(gate.archive(tmp_path))) as package:
        assert set(package.namelist()) == {"text.txt", gate.RECORD}
        package.extractall(tmp_path / "unpacked")
    assert not gate.checkout(tmp_path / "unpacked", gate.manifest(tmp_path / "unpacked"))
    (tmp_path / "docs/media/a.mp4").write_bytes(mp4(tool=b"Lavf63.0"))
    assert ("docs/media/a.mp4", "unreviewed-change") in gate.checkout(tmp_path, dict(pins), refresh=True)


LINK = re.compile(r"\]\(([^)\s]+)\)")


def read(name):
    return (gate.ROOT / name).read_text(encoding="utf-8")


def anchors(text):
    """The names GitHub gives the headings of a page."""
    return {re.sub(r"[^\w\- ]", "", line.lstrip("#").strip().lower()).replace(" ", "-")
            for line in text.splitlines() if line.startswith("#")}


LANGUAGES = {"": "English", ".ko": "한국어", ".ja": "日本語", ".zh-TW": "繁體中文"}
READMES = [f"README{language}.md" for language in LANGUAGES]
PAGES = [name + language + ".md" for name in ("README", "docs/guide", "docs/measurements") for language in LANGUAGES]


@pytest.mark.parametrize("page", [*PAGES, "CREDITS.md", "THIRD_PARTY_NOTICES.md"])
def test_every_link_and_picture_on_the_page_exists(page):
    names = set(gate.manifest()) | {gate.RECORD}
    links = [target for target in LINK.findall(read(page)) if "://" not in target]
    assert links
    for target in links:
        path, _, heading = target.partition("#")
        path = posixpath.normpath(posixpath.join(posixpath.dirname(page), path)) if path else page
        if path.startswith("docs/media/") and not (gate.ROOT / "docs/media").exists():
            continue                                    # the source zip has no videos
        if target.endswith("/"):
            assert any(name.startswith(path + "/") for name in names), target
            continue
        assert path in names and (gate.ROOT / path).is_file(), target
        assert not heading or heading in anchors(read(path)), target


def test_the_notices_give_the_same_terms_in_english_and_korean():
    english, korean = read("THIRD_PARTY_NOTICES.md").split("\n# 외부 모델과 프로그램\n")
    english = english.replace("[한국어](#외부-모델과-프로그램)", "")
    assert not re.search("[가-힣]", english)

    def targets(part):
        return sorted("README.md" if t == "README.ko.md" else t for t in LINK.findall(part))

    assert targets(english) == targets(korean)
    assert sum(line.startswith("|") for line in english.splitlines()) == \
        sum(line.startswith("|") for line in korean.splitlines())
    notice, english = " ".join(read("NOTICE").split()), " ".join(english.split())
    for phrase in ("link or combine that code at run time", "separately and lawfully obtained",
                   "permission to convey the combined work or the Meta components"):
        assert phrase in notice and phrase in english, phrase


def test_each_video_is_explained_in_english_too():
    sections = read("CREDITS.md").split("\n## ")[1:]
    assert len(sections) == 7
    for section in sections:
        lines = [line for line in section.splitlines() if line.startswith("- In English:")]
        assert len(lines) == 1 and "Changes:" in lines[0], section[:40]
        assert re.search(r"- 원본: (\S+)", section)[1] in lines[0]
        assert re.search(r"- 라이선스: \[[^\]]+\]\((https://[^)]+)\)", section)[1] in lines[0]


@pytest.mark.parametrize("name", ["README", "docs/guide", "docs/measurements"])
@pytest.mark.parametrize("language", LANGUAGES)
def test_each_page_starts_with_the_links_to_the_other_languages(name, language):
    lines = [line for line in read(name + language + ".md").splitlines() if line.strip() and not line.startswith("<!--")]
    stem = name.rpartition("/")[2]
    row = " · ".join(label if other == language else f"[{label}]({stem}{other}.md)" for other, label in LANGUAGES.items())
    assert lines[0] == row + ("" if name == "README" else f" | [README](../README{language}.md)")
    assert lines[1].startswith("# ") and (name != "README" or lines[1] == "# Video to Animation")


def shape(text):
    """What a page has in every language: the same headings, commands, pictures and pages to go to."""
    links = [re.sub(r"(README|guide|measurements)\.(?:ko|ja|zh-TW)\.md", r"\1.md", link).partition("#")[0]
             for link in LINK.findall(text.partition("\n# ")[2])]
    return {"headings": [line.split()[0] for line in text.splitlines() if re.match("#+ ", line)],
            "commands": re.findall(r"^```.*?^```", text, re.S | re.M),
            "links": sorted("https://brew.sh/" if link.startswith("https://brew.sh/") else link for link in links),
            "rows": sum(line.startswith("|") for line in text.splitlines())}


@pytest.mark.parametrize("name", ["README", "docs/guide", "docs/measurements"])
@pytest.mark.parametrize("language", [language for language in LANGUAGES if language])
def test_every_language_has_the_same_headings_commands_and_links(name, language):
    assert shape(read(name + language + ".md")) == shape(read(name + ".md"))


def test_the_old_names_are_gone():
    for name in (*READMES, "AGENT_SETUP.md"):
        text = (gate.ROOT / name).read_text(encoding="utf-8")
        assert "Humanoid FBX" not in text and "현재 개발판" not in text, name
    assert "## 영상 변환하기" in read("README.ko.md")          # "바꾸기" reads as swapping the video for another
    for language, says in (("", "[local API](local-api.md) (Korean)"), (".ja", "[ローカルAPI](local-api.md)（韓国語）"),
                           (".zh-TW", "[本機 API](local-api.md)（韓文）")):
        assert says in read(f"docs/guide{language}.md")


def test_a_translated_screen_name_shows_the_english_name_beside_it():
    page = (gate.ROOT / "web/index.html").read_text(encoding="utf-8")
    script = (gate.ROOT / "web/app.js").read_text(encoding="utf-8")
    assert '<small id="brand-en" lang="en">Video to Animation</small>' in page
    assert 'visible("brand-en",t("brand") !== $("brand-en").textContent)' in script


def test_each_video_keeps_its_source_license_and_a_credit():
    media = {name for name in gate.manifest() if name.startswith("docs/media/")}
    if not (gate.ROOT / "docs/media").exists():
        pytest.skip("the source zip has no videos")
    with (gate.ROOT / "REUSE.toml").open("rb") as file:
        annotations = tomllib.load(file)["annotations"]
    licenses = {}
    for annotation in annotations:
        paths = [annotation["path"]] if isinstance(annotation["path"], str) else annotation["path"]
        for name in paths:
            if name.startswith("docs/media/"):
                assert name not in licenses, name
                licenses[name] = annotation["SPDX-License-Identifier"]
    assert media and set(licenses) == media
    credits = (gate.ROOT / "CREDITS.md").read_text(encoding="utf-8")
    for name, license_id in licenses.items():
        for one in license_id.split(" AND "):                 # the film of the first screen has frames of several videos
            assert one in {"CC0-1.0", "CC-BY-3.0", "LicenseRef-Mixkit-Stock-Video-Free"}, name
            assert (gate.ROOT / f"LICENSES/{one}.txt").is_file()
        assert name in credits, name


def test_the_film_of_the_first_screen_is_small_and_credited():
    """The app opens this page from the bottom of its screen. It names every video that the film has frames of."""
    sheets = [f"docs/media/film-{kind}.webp" for kind in ("source", "mannequin")]
    sections = {section.split("docs/media/")[1].split(".mp4")[0]: section
                for section in (gate.ROOT / "CREDITS.md").read_text(encoding="utf-8").split("\n## ")[1:]}
    assert {name for name, section in sections.items() if all(sheet in section for sheet in sheets)} == {
        "tricking", "bigstar-group", "breaking-white", "breaking-pink"}
    for words in ("Brave Entertainment", "https://www.youtube.com/watch?v=T4vr8mA4hoY", "CC BY 3.0",
                  "https://creativecommons.org/licenses/by/3.0/"):
        assert words in sections["bigstar-group"]
    if not (gate.ROOT / "docs/media").exists():
        pytest.skip("the source zip has no videos")
    assert sum((gate.ROOT / sheet).stat().st_size for sheet in sheets) < 500_000


@pytest.mark.parametrize("page", READMES)
def test_attribution_stands_right_below_the_shared_license_video(page):
    if not (gate.ROOT / "docs/media").exists():
        pytest.skip("the source zip has no videos")
    lines = [line for line in (gate.ROOT / page).read_text(encoding="utf-8").splitlines() if line.strip()]
    at = next(i for i, line in enumerate(lines) if "docs/media/bigstar-group.mp4" in line)
    credit = lines[at + 1]
    for part in ("Brave Entertainment", "CC BY", "https://www.youtube.com/watch?v=T4vr8mA4hoY",
                 "https://creativecommons.org/licenses/by/3.0/"):
        assert part in credit
