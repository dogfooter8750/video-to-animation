# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Run with Python, pytest, Playwright, Chromium and FFmpeg already available.

Only loopback, an isolated temporary workspace, a generated test pattern and
the HTTP tests' FakeBackend are used. No capture or model is needed. The first
screen shows docs/media, so this needs a clone and not the source ZIP.
"""
from contextlib import contextmanager
import base64
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch
from urllib.parse import quote

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion import names, paths, server, sessions, shapes, steps, transfer
from motion.models import atomic_json, digest
from motion.tool_paths import find_media_tool
from test_sessions import FakeBackend


def ffmpeg(*args):
    subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", *args],
                   check=True, timeout=20, env=paths.child_env())


# What the person finder sees: by default someone wherever one clicks, so that nothing is asked about.
EVERYWHERE = [{"box": [0, 0, 1, 1], "point": [.5, .5], "score": .9}]
LEFT = [{"box": [.05, .1, .35, .9], "point": [.2, .5], "score": .9}]


class ScreenBackend(FakeBackend):
    def __init__(self):
        super().__init__(expected=None)
        self.fail_once = False
        self.nobody = False
        self.points = []
        self.people, self.looks = EVERYWHERE, []      # looks: the frames the finder was asked about
        self.find_fails = self.find_slow = False
        self.full = False                             # there is too little memory
        self.posing = threading.Event()               # with fingers it stays at the poses while this is set,
        self.reading = threading.Event()              # and at the hands while this one is
        self.face = .66                               # in how much of the clip the face is read then
        self.begun = 0                                # how often it was told to read its models already

    def ahead(self):
        self.begun += 1

    def process(self, stage, folder, run, selection, progress, cancel):
        if stage == "find":
            self.looks.append(selection["frame"])
            if self.find_slow and cancel.wait(40):
                return                                # the conversion has started without it
            if self.find_fails:
                raise sessions.Problem("processing", 503)
            atomic_json(folder / "find.json", {"frame": selection["frame"], "clip": digest(folder / "clip.mp4"),
                                               "people": self.people})
            return
        if stage == "track":
            self.points.append(selection)
            if self.fail_once:
                self.fail_once = False
                raise sessions.TrackingIssue("occluded", 12)
            if self.nobody:
                raise sessions.TrackingIssue("nobody", 0)
            if self.full:
                raise sessions.Problem("memory", 503)
            self.follow(folder, progress)
            if selection.get("fingers"):
                self.hands(folder, progress, cancel)
        super().process(stage, folder, run, selection, progress, cancel)
        if stage == "convert" and not cancel.is_set():
            # Distinct test patterns for the two comparison panels and the optional side view.
            progress(1, 2, "smooth")
            report = sessions.read(folder, "verified.json")
            ffmpeg("-i", str(folder / "clip.mp4"), "-filter_complex",
                   "[0:v]split[l][r];[r]hue=s=0[gray];[l][gray]hstack", "-c:v", "libx264",
                   "-threads", "2", str(folder / "compare.mp4"))
            progress(1, 2, "verify")
            ffmpeg("-i", str(folder / "clip.mp4"), "-vf", "hflip", "-c:v", "libx264",
                   "-threads", "2", str(folder / "side.mp4"))
            report["files"]["compare"] = digest(folder / "compare.mp4")
            (folder / "compare.mp4").replace(folder / "sticks.mp4")
            report["preview"] = "sticks"
            report["warnings"] = [{"code": "contact_doubt", "range": [5, 8]},
                                  {"code": "camera_unreliable", "range": [0, 11]}]
            report["warning"] = {"kind": "cut", "frame": 3}
            (folder / "face.csv").unlink(missing_ok=True)
            if selection.get("fingers"):
                report.update(fingers=[0.97, 0.6], face=self.face)
                if self.face:
                    (folder / "face.csv").write_bytes(b"Timecode,BlendShapeCount\n")
                    report["files"]["face"] = digest(folder / "face.csv")
            atomic_json(folder / "verified.json", report)
            progress(2, 2, "preview")
        elif stage == "preview" and not cancel.is_set():
            report = sessions.read(folder, "verified.json")
            assert run == report["run"]
            (folder / "compare.mp4").write_bytes((folder / "sticks.mp4").read_bytes())
            report.update(preview="rendered", side=digest(folder / "side.mp4"))
            atomic_json(folder / "verified.json", report)
            progress(2, 2, "preview")

    def follow(self, folder, progress):
        """The first half of what a real worker says while it follows someone."""
        frames = sessions.read(folder, "clip.json")["frames"]
        (folder / shapes.FILE).write_bytes(b"")
        for i, at in enumerate(shapes.places(frames)[:shapes.PLACES // 2], 1):
            shapes.add(folder, "outline", at, [body(at / frames)])
            now = {"frame": at, "people": [{"outline": body(at / frames)}]}
            progress(at + 1, frames, step="follow", now=now, film=i)

    def hands(self, folder, progress, cancel):
        """The last pose, then both hands in the middle of the clip, and then a face in its first half."""
        frames = sessions.read(folder, "clip.json")["frames"]
        now = {"frame": frames - 1, "people": [{"outline": body(.5), "joints": joints(.5)}]}
        progress(frames, frames, step="pose", now=now)
        while self.posing.is_set() and not cancel.wait(.02):
            pass
        now = {"frame": frames // 2, "people": [{"outline": body(.5), "hands": [hand(.2), hand(.8)]}]}
        progress(frames, frames, step="hands", count=[frames // 2, frames], now=now)
        while self.reading.is_set() and not cancel.wait(.02):
            pass
        now = {"frame": frames // 4, "people": [{"outline": body(.5), "face": face()}]}
        progress(frames, frames, step="face", count=[frames // 4, 2 * frames], now=now)


def body(x):
    """The outline of someone who walks through the picture, from the left at 0 to the right at 1."""
    x = .15 + .7 * x
    shape = (-.05, .2), (.05, .2), (.09, .45), (.05, .85), (-.05, .85), (-.09, .45)
    return [[round(x + dx, 4), y] for dx, y in shape]


def hand(x):
    """The 21 points of a hand that points up: each finger from its tip to its root, and the wrist."""
    return [[round(x + .02 * finger, 4), round(.3 + .05 * joint, 4)]
            for finger in range(-2, 3) for joint in range(4)] + [[x, .6]]


def face():
    """The six lines of a face that fills the picture, so that each has a part beside the person: the left eye and the
    right one, their eyebrows, and the lips from outside and from inside."""
    def ring(x, y, wide, high, n):
        return [[round(x + wide * math.cos(math.tau * i / n), 4), round(y + high * math.sin(math.tau * i / n), 4)]
                for i in range(n)]

    def brow(x):
        return [[round(x + .05 * i, 4), .15] for i in range(-2, 3)]

    return [ring(.2, .3, .12, .06, 16), ring(.8, .3, .12, .06, 16), brow(.2), brow(.8),
            ring(.5, .75, .35, .12, 20), ring(.5, .75, .3, .06, 20)]


WINDOWS = {"os": "windows", "gpu": {}, "ram": 16, "work_gib": 25, "required_gib": 16,
           "models": {}, "checks": {"models":False, "ffmpeg":True, "cuda_body":None}}
# What motion.doctor finds on a Mac with an older system. tests/test_mac.py checks the names.
MAC = {"os": "macos", "gpu": {"name": "Apple M4 Pro", "macos": "14.7"}, "ram": 24, "work_gib": 25, "required_gib": 16,
       "models": {}, "checks": {"chip":True, "macos":False, "ram":True, "disk":True, "models":True, "ffmpeg":True,
                                "metal_track":False, "metal_body":None}}


@contextmanager
def local_server(root, movie, backend, free=None, apps=None, status=WINDOWS):

    def fake_url(self, url, path, stop):
        if url == "https://nowhere.example.org/movie":
            raise transfer.Problem("connect", 502)
        if url != "https://example.org/movie":
            raise transfer.Problem("url")
        return path.write_bytes(movie.read_bytes())

    with patch.object(transfer.Downloader, "fetch", fake_url), \
            patch.object(sessions, "remaining", lambda _: free[0] if free else 30 * paths.GIB), \
            server.create_server(status, root=root, backend=backend) as app:
        if apps is not None:
            apps.append(app)
        thread = threading.Thread(target=app.serve_forever, args=(.03,), daemon=True)
        thread.start()
        try:
            yield "http://" + app.address + "/"
        finally:
            app.shutdown()
            thread.join(3)


def tab(page, selector):
    for _ in range(65):
        if page.evaluate("(q)=>document.activeElement.matches(q)", selector):
            return
        page.keyboard.press("Tab")
    raise AssertionError(("not reachable by Tab", selector, page.evaluate("document.activeElement.id")))


def press(page, selector, key="Enter"):
    tab(page, selector)
    page.keyboard.press(key)


def wait(page, selector):
    page.locator(selector).first.wait_for(state="visible")


# How many lines of text each choice of what to take has. The time under a name counts, and beside it does not.
CHOICES = """() => [...document.querySelectorAll('#fingers-row label')].map(label => {
    const rows = [...label.querySelectorAll('b,small')].flatMap(el => {
        const text = document.createRange();
        text.selectNodeContents(el);
        return [...text.getClientRects()];
    }).filter(row => row.width).sort((a,b) => a.top - b.top);
    let lines = 0, end = -Infinity;
    for (const {top, bottom} of rows) {
        if (top > end - 4) lines++;
        end = Math.max(end,bottom);
    }
    return lines; })"""


def layout(page, panel):
    wait(page, panel)
    problems = page.evaluate("""() => {
      const tooWide = document.documentElement.scrollWidth > innerWidth;
      const controls = [...document.querySelectorAll(
        'button:not(.hand),.mix,.control,.top,.deck,.copy,.drop :is(b,small),.cap,.url,#note,.t small,.tag,.alert,' +
        '.sum,.d-say,.acts,.film,.why span,#fingers-row label')];
      const errors = controls.filter(el=>el.clientWidth && (el.scrollWidth>el.clientWidth+2 ||
        el.scrollHeight>el.clientHeight+2 || el.getBoundingClientRect().right>innerWidth+1));
      const visible = document.body.innerText;
      if (tooWide || /undefined|\\{\\w+\\}|\\bneeds_user\\b/.test(visible)) errors.push(document.body);
      return errors.map(el=>[el.id || el.className,el.scrollWidth-el.clientWidth,el.scrollHeight-el.clientHeight]);
    }""")
    assert not problems, (panel, page.viewport_size, page.locator("html").get_attribute("lang"), problems)
    if panel == "#selection":
        lines = page.evaluate(CHOICES)
        assert all(n <= 2 for n in lines), (page.viewport_size, page.locator("html").get_attribute("lang"), lines)
    assert page.locator("#deck [aria-current=step]").count() == 1


def open_page(browser, url, width, browser_lang):
    context = browser.new_context(locale=browser_lang, accept_downloads=True,
                                  viewport={"width":width, "height":900 if width>700 else 844})
    page = context.new_page()
    page.set_default_timeout(9000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda req: errors.append("external request") if not req.url.startswith((url,"blob:"+url)) else None)
    page.on("console", lambda m: errors.append(m.text[:100]) if "Content Security Policy" in m.text else None)
    # A conversion that another check has left behind would be opened in place of the first screen.
    end = time.monotonic() + 10
    while time.monotonic() < end and any(job["state"] in ("queued", "running", "canceling")
                                         for job in context.request.get(url + "api/jobs").json()["jobs"]):
        page.wait_for_timeout(50)
    page.goto(url)
    layout(page, "#opening")
    elapsed = page.evaluate("performance.now()")
    assert elapsed < 5000, elapsed
    # What one starts with is in the window. A small one shows the example after a scroll when there is a notice as well.
    assert page.evaluate("""['pick','link','fetchLink','sample'].every(id=>{
        const r=document.getElementById(id).getBoundingClientRect();
        return r.width>0 && r.height>0 && r.top>=0 && (r.bottom<=innerHeight || (id==='sample' && innerWidth<700));
    })""")
    assert page.locator("footer a[href='/source.zip']").is_visible()
    assert page.locator("footer a[href^='https://github.com/']").is_visible()
    for name in ("NOTICE", "LICENSES/Apache-2.0.txt", "CREDITS.md"):
        link = page.locator(f"footer a[href='/{name}']")
        assert link.is_visible()
        response = context.request.get(link.evaluate("a => a.href"))
        assert response.status == 200 and response.body() == (paths.ROOT / name).read_bytes()
    return context, page, errors, elapsed


def leave(context):
    """Close a page whose requests are answered here. One that is still on its way would fail the next check."""
    for page in context.pages:
        page.unroute_all(behavior="ignoreErrors")
    context.close()


def check_locales(browser, url, width):
    context, page, errors, elapsed = open_page(browser, url, width, "zh-CN")
    assert page.locator("html").get_attribute("lang") == "zh-Hant"
    for language in ("en", "ko", "ja", "zh-Hant"):
        page.select_option("#lang", language)
        layout(page, "#opening")
        assert page.evaluate("document.getElementById('sample').getBoundingClientRect().bottom <= innerHeight")
        page.click("#system")
        assert page.locator("#checks dd").count() == 3
        page.keyboard.press("Escape")
        page.click("#sample")
        layout(page, "#results")
        assert page.locator("#video").is_visible() and page.locator("#mannequin").is_visible()
        assert page.locator("#downloads").is_hidden() and page.locator("#save-help").is_hidden()
        expect(page.locator("#seek")).not_to_have_value("0")           # it plays by itself
        page.click("#sync")
        page.click("#home")
    assert not errors, errors
    context.close()
    print("Four languages, diagnostics and sample", width, round(elapsed), "ms", flush=True)


def check_mac(browser, url, movie, backend, width):
    """A Mac has no driver, and its graphics memory is that of the computer. The page neither names nor asks for them.
    It pastes with a key of its own."""
    context, page, errors, _ = open_page(browser, url, width, "en-US")
    asked = []
    page.on("request", lambda request: asked.append(request.url) if request.url.endswith("/api/memory") else None)
    try:
        for language in ("ko", "ja", "zh-Hant", "en"):
            page.select_option("#lang", language)
            expect(page.locator("#drop small")).to_contain_text("⌘V")
            expect(page.locator("#drop small")).not_to_contain_text("Ctrl")
            layout(page, "#opening")
            page.click("#system")
            wait(page, "#diagnostics")
            words = page.locator("#diagnostics").inner_text()
            assert "Apple M4 Pro · macOS 14.7 · " in words, (language, words)
            assert not re.search("nvidia|cuda|vram|undefined|_mac", words, re.I), (language, words)
            assert page.locator("#checks dd").count() == len(MAC["checks"])
            assert page.locator("#checks dd").evaluate_all("rows => rows.map(row => row.className)")[:3] == ["bad", "bad", ""]
            assert page.locator("#terms").inner_text() and page.locator("#snapshot").inner_text()
            expect(page.locator("#remeasure")).to_be_hidden()
            assert page.locator("#diagnostics").evaluate("el => el.scrollWidth <= el.clientWidth + 1"), language
            page.keyboard.press("Escape")
        pick_file(page, movie)                              # five seconds of it, so a short test is offered
        layout(page, "#selection")
        expect(page.locator("#trial")).to_be_visible()
        expect(page.locator("#risk")).to_be_empty()
        expect(page.locator("#measure")).to_be_hidden()
        page.click("#change-range")
        press(page, "#range-end", "Home")                   # as short as it gets: nothing is left to offer in that row
        page.click("#choose-people")
        wait(page, "#target")
        expect(page.locator("#memory-row")).to_be_hidden()
        backend.full = True
        page.click("#target")
        page.click("#convert")
        wait(page, "#log:enabled")
        expect(page.locator("#hint")).to_have_text("This Mac ran out of memory. Close other apps, then try again.")
        all_languages(page, "#recover")
        assert not asked and not errors, (asked, errors)
        print("A Mac sees its own checks", width, flush=True)
    finally:
        backend.full = False
        leave(context)


SAVE = "#results .primary:enabled:visible"       # the first save button. Nothing has to be confirmed before it
PERMISSION = {"ko": "사용할 권한이 있는 영상만 써 주세요.", "en": "Only use videos you have permission to use.",
              "ja": "利用許可のある動画だけを使ってください。", "zh-Hant": "請只使用有使用權限的影片。"}


def all_languages(page, panel):
    before = page.input_value("#lang")
    for code in ["ja", "zh-Hant", "ko", "en", before]:
        page.select_option("#lang", code)
        layout(page, panel)
        if panel == "#results":
            expect(page.locator("#save-help")).to_have_text(PERMISSION[code])


def workflow(browser, url, movie, backend, width):
    context, page, errors, elapsed = open_page(browser, url, width, "ko-KR" if width > 700 else "en-US")
    backend.hold.set()
    backend.entered.clear()
    begun = backend.begun
    try:
        if width > 700:
            with page.expect_file_chooser() as choice:
                press(page, "#pick")
            choice.value.set_files(str(movie))
        else:
            tab(page, "#link")
            page.keyboard.insert_text("https://example.org/movie")
            press(page, "#fetchLink")
        wait(page, "#range")
        assert backend.begun == begun + 1               # the models are read while the part is chosen
        expect(page.locator("#range-start")).to_be_focused()
        assert part(page) == (0, 5)
        all_languages(page, "#range")
        # The arrow keys move a handle by one frame, with Shift by ten.
        press(page, "#range-start", "Shift+ArrowRight")
        page.keyboard.press("ArrowRight")
        assert part(page) == (.37, 5)
        page.keyboard.press("Home")
        press(page, "#range-end", "ArrowLeft")
        assert part(page) == (0, 4.97)
        assert page.get_attribute("#range-end", "aria-valuetext") == ("4.97초" if width > 700 else "4.97 s")
        expect(page.locator("#range-about")).to_contain_text("149")
        page.keyboard.press("ArrowRight")
        press(page, "#choose-people")
        wait(page, "#target")
        assert not page.locator("#advanced").evaluate("el=>el.open")
        count = 14 if width > 700 else 7
        expect(page.locator("#frames canvas")).to_have_count(count)
        expect(page.locator("#target")).to_be_focused()
        press(page, "#frames button", "End")
        assert page.input_value("#seek") == "149"
        page.keyboard.press("ArrowLeft")
        assert 0 < int(page.input_value("#seek")) < 149
        page.keyboard.press("Home")
        assert page.input_value("#seek") == "0"
        all_languages(page, "#selection")
        press(page, "#target", "Shift+ArrowRight")
        page.keyboard.press("Enter")
        press(page, "#exclude")
        press(page, "#target", "ArrowLeft")
        page.keyboard.press("Enter")
        assert page.locator("#pins .pin").count() == 2
        assert page.locator("#pins .negative").count() == 1
        press(page, "#convert")
        assert backend.entered.wait(5)
        wait(page, "#stop:enabled")
        assert backend.points[-1] == {"frame": 0, "point": [.6, .5], "exclude": [[.59, .5]]}
        expect(page.locator("#frame-count")).to_have_text("74 / 150프레임" if width > 700 else "74 / 150 frames")
        picture(page)
        all_languages(page, "#waiting")
        press(page, "#stop")
        wait(page, "#resume:enabled")
        backend.hold.clear()
        backend.fail_once = True
        press(page, "#resume")
        wait(page, "#issue")
        expect(page.locator("#seek")).to_have_value("12")
        all_languages(page, "#recover")
        if width > 700:
            press(page, "#reselect")
            wait(page, "#target")
            press(page, "#target")
            backend.fail_once = True
            press(page, "#convert")
            wait(page, "#issue")
            assert backend.points[-1]["frame"] == 12
        press(page, "#shorten")
        wait(page, "#range")
        expect(page.locator("#range-end")).to_be_focused()
        assert part(page) == (0, .4)
        press(page, "#choose-people")
        wait(page, "#target")
        assert page.locator("#seek").get_attribute("max") == "11"
        press(page, "#target")
        press(page, "#convert")
        wait(page, "#look:enabled")
        expect(page.locator("#look")).to_be_focused()
        all_languages(page, "#waiting")
        press(page, "#look")
        wait(page, SAVE)
        assert page.locator("#right-tag").is_visible()
        assert page.locator("#warning").is_enabled()
        assert page.locator("#downloads button:enabled").count() == 3
        assert page.locator("#rights,#kind,#confirmed,#results :is(select,input)").count() == 0
        wait(page, "#render:enabled")
        assert page.locator("#side").is_hidden()
        press(page, "#review-count")
        wait(page, "#review-list button")
        rows = page.locator("#review-list button")
        assert rows.count() == 2
        expect(rows.first).to_contain_text("영상 전체" if width > 700 else "The whole video")
        press(page, "#review-list button:last-child")
        assert page.input_value("#seek") == "5"
        all_languages(page, "#results")
        press(page, "#review-count")
        calls = len(backend.calls)
        press(page, "#render")
        wait(page, "#side")
        # The view can appear while the preview is still loading and input is busy.
        wait(page, SAVE)
        assert backend.calls[calls:] == ["preview"]
        assert page.locator("#render").is_hidden()
        all_languages(page, "#results")
        press(page, "#side")
        wait(page, "#side[aria-pressed=true]")
        assert page.locator("#right-tag").is_hidden()
        all_languages(page, "#results")
        wait(page, SAVE)
        press(page, "#side")
        wait(page, "#side[aria-pressed=false]")
        wait(page, SAVE)
        press(page, "#keys")
        wait(page, "#frames button")
        press(page, "#frames button")
        press(page, "#warning")
        assert page.input_value("#seek") == "3"
        press(page, "#sync")
        expect(page.locator("#seek")).not_to_have_value("3")
        for key in ("motion", "inplace", "contacts"):
            wait(page, "#" + key + ":enabled")
            with page.expect_download() as event:
                press(page, "#" + key)
            item = event.value
            # The link that is typed on a narrow screen ends in "movie".
            named = movie.stem if width > 700 else "movie"
            assert item.suggested_filename == f"{named}_{key}" + (".json" if key == "contacts" else ".fbx")
            data = item.path().read_bytes()
            assert data == b"[]" if key == "contacts" else data.startswith(b"Kaydara")
            item.delete()

        page.goto(url)
        wait(page, "#opening")
        press(page, "#recent")
        wait(page, "#jobs .row button")
        press(page, "#jobs .row button:first-child")
        wait(page, SAVE)
        assert page.locator("#downloads button:enabled").count() == 3
        press(page, "#recent")
        wait(page, "#jobs .danger")
        press(page, "#jobs .danger")
        wait(page, "#deletion")
        page.keyboard.press("Escape")
        assert page.locator("#history").is_visible()
        press(page, "#jobs .danger")
        press(page, "#remove")
        wait(page, "#opening")
        page.locator("#jobs .row").wait_for(state="detached")
        page.keyboard.press("Escape")
        assert not errors, errors
        print("Keyboard workflow", width, round(elapsed), "ms to open", flush=True)
    except Exception:
        print("At failure", width, page.locator("body").inner_text()[:700], errors, flush=True)
        raise
    finally:
        backend.hold.clear()
        context.close()


def pick_file(page, movie):
    """Open a video and keep the part that is chosen at first."""
    wait(page, "#pick:enabled")                      # a page that was opened just now does not listen before that
    page.set_input_files("#file", str(movie))
    wait(page, "#range")
    page.click("#choose-people")
    wait(page, "#target")
    expect(page.locator("#target")).to_be_focused()


def part(page):
    """The seconds between the two handles."""
    return tuple(float(page.get_attribute(hand, "aria-valuenow")) for hand in ("#range-start", "#range-end"))


def results(page, timeout=None):
    """A conversion that ends in front of someone says so first, and its button leads to the results."""
    page.locator("#look:enabled").wait_for(state="visible", timeout=timeout)
    page.click("#look")
    wait(page, SAVE)


def picture(page, canvas="#now-picture", timeout=None):
    """Wait until there is a picture in the middle of a canvas."""
    page.wait_for_function("""q => { const c = document.querySelector(q); return c.clientWidth > 0 && c.width > 0 &&
        c.getContext('2d').getImageData(c.width >> 1,c.height >> 1,1,1).data[3] === 255; }""", arg=canvas, timeout=timeout)


def check_late(browser, url, movie):
    """The picture starts 1.1 seconds after the sound. The first range is its first five seconds, not a still picture."""
    late = movie.with_name("late.mp4")
    ffmpeg("-itsoffset", "1.1", "-i", str(movie), "-f", "lavfi", "-i", "sine=d=7", "-map", "0:v", "-map", "1:a",
           "-c:v", "copy", "-c:a", "aac", str(late))
    context, page, errors, _ = open_page(browser, url, 390, "ko-KR")
    page.set_input_files("#file", str(late))
    wait(page, "#range")
    start, end = part(page)
    assert 1.1 <= start < 1.2 and abs(end - start - 5) < .001, (start, end)
    layout(page, "#range")
    assert not errors, errors
    context.close()
    print("A picture that starts after its sound", flush=True)


def check_space(browser, url, movie, free, width):
    """A short range is measured with its own length, and again on request."""
    context, page, errors, _ = open_page(browser, url, width, "ko-KR")
    try:
        free[0] = paths.job_bytes(30)
        pick_file(page, movie)
        note = page.locator("#space")
        expect(note).to_contain_text("GiB")
        expect(note).to_contain_text("1초 안으로")
        page.click("#target")
        expect(page.locator("#convert")).to_be_disabled()
        expect(page.locator("#trial")).to_be_disabled()
        all_languages(page, "#selection")
        free[0] = 30 * paths.GIB
        page.click("#space-check")
        expect(page.locator("#space-row")).to_be_hidden()
        expect(page.locator("#convert")).to_be_enabled()

        # The space went away between the check and the start.
        free[0] = paths.job_bytes(30)
        page.click("#convert")
        wait(page, "#recheck")
        expect(page.locator("#hint")).to_contain_text("1초 안으로")
        expect(page.locator("#resume")).to_be_disabled()
        all_languages(page, "#recover")
        free[0] = 0
        page.click("#recheck")
        expect(page.locator("#hint")).not_to_contain_text("초 안으로")
        expect(page.locator("#hint")).to_contain_text("0 GiB")
        free[0] = 30 * paths.GIB
        page.click("#recheck")
        expect(page.locator("#recheck")).to_be_hidden()
        expect(page.locator("#resume")).to_be_enabled()
        page.click("#resume")
        results(page)
        assert not errors, errors
        print("Space measured per range and again", width, flush=True)
    finally:
        context.close()


def check_waiting(browser, url, movie, backend, app):
    """Buttons that start work stay locked while another action is running."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    gate = threading.Event()
    gate.set()
    original = sessions.preview_video

    def gated(*args):
        assert gate.wait(8)
        return original(*args)

    try:
        with patch.object(sessions, "preview_video", gated):
            backend.hold.set()
            pick_file(page, movie)
            page.click("#target")
            page.click("#convert")
            wait(page, "#stop:enabled")
            page.click("#stop")
            wait(page, "#resume:enabled")

            page.goto(url)
            wait(page, "#opening")
            page.click("#recent")
            gate.clear()
            page.click("#jobs .row button:first-child")
            wait(page, "#resume")
            expect(page.locator("#resume")).to_be_disabled()
            expect(page.locator("#resume")).to_have_text("준비 중")
            expect(page.locator("#shorten")).to_be_disabled()
            expect(page.locator("#reselect")).to_be_disabled()
            gate.set()
            expect(page.locator("#resume")).to_be_enabled()
            expect(page.locator("#resume")).to_have_text("다시 시작")
            calls = len(backend.calls)
            backend.entered.clear()
            page.click("#resume")
            wait(page, "#stop:enabled")
            assert backend.entered.wait(9)        # the button is there while the job still waits for its turn
            assert backend.calls[calls:] == ["track"]

            # A job that finishes behind the open history list says so there, and leaves the keyboard in the list.
            page.click("#recent")
            row = page.locator("#jobs .row button:first-child").first
            expect(row).to_be_enabled()
            row.focus()
            with page.expect_response(lambda answer: answer.url.endswith("/preview")):        # its comparison, made ahead
                backend.hold.clear()
                expect(page.locator("#look")).to_be_visible()
            expect(row).to_be_enabled()
            expect(row).to_be_focused()
            page.keyboard.press("Escape")

            # While a history entry is still loading, the start buttons wait.
            page.goto(url)
            wait(page, "#opening")
            page.click("#recent")
            read = app.sessions.view
            loading = threading.Event()

            def slow(key):
                assert loading.wait(8)
                return read(key)

            with patch.object(app.sessions, "view", slow):
                page.click("#jobs .row button:first-child")
                for name in ("pick", "sample", "fetchLink", "link"):
                    expect(page.locator("#" + name)).to_be_disabled()
                gate.clear()
                loading.set()
                # The comparison is on its way. Until it was there, the words said that it cannot be opened.
                wait(page, "#results")
                expect(page.locator("#hint")).to_have_text("원본과 추정한 뼈대 동작을 함께 재생해 보세요.")
                expect(page.locator("#motion")).to_be_disabled()
                gate.set()
                wait(page, SAVE)
                expect(page.locator("#hint")).to_have_text("원본과 추정한 뼈대 동작을 함께 재생해 보세요.")
            # It is not made for two pages at a time. The one that is refused has none to show, and says so.
            app.sessions.previewing.add(page.url.split("#job=")[1])
            page.reload()
            expect(page.locator("#error")).to_have_text("다른 작업을 마친 뒤 다시 시도해 주세요.")
            expect(page.locator("#hint")).to_contain_text("비교 영상을 열 수 없어")
        assert not errors, errors
        print("Buttons wait for the running action", flush=True)
    finally:
        gate.set()
        backend.hold.clear()
        context.close()


def check_busy_picture(browser, url, movie, backend):
    """The page is loaded again while the server still makes the small copy of the clip for the page before. It makes no
    second one meanwhile, so this page asks again. Its picture stayed away until the end of the conversion."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    making, gate, original = threading.Event(), threading.Event(), sessions.preview_video
    gate.set()

    def gated(*args):
        making.set()
        assert gate.wait(20)
        return original(*args)

    try:
        with patch.object(sessions, "preview_video", gated):
            backend.hold.set()
            pick_file(page, movie)
            page.click("#target")
            page.click("#convert")
            wait(page, "#stop:enabled")
            picture(page)
            making.clear()
            gate.clear()
            page.reload()
            assert making.wait(9)
            with page.expect_response(lambda answer: answer.url.endswith("/preview") and answer.status == 409):
                page.reload()
            gate.set()
            wait(page, "#stop:enabled")
            picture(page, timeout=15000)
        assert not errors, errors
        print("A picture that was being made already", flush=True)
    finally:
        gate.set()
        backend.hold.clear()
        context.close()


def check_status_reads(browser, url, movie, backend, app):
    """A status read that fails must not report the running job as a bad video."""
    context, page, errors, _ = open_page(browser, url, 390, "ko-KR")
    read = app.sessions.view
    failures = [0]

    def flaky(key):
        if failures[0]:
            failures[0] -= 1
            raise PermissionError("session.json is being replaced")
        return read(key)

    try:
        with patch.object(app.sessions, "view", flaky):
            backend.hold.set()
            pick_file(page, movie)
            page.click("#target")
            page.click("#convert")
            wait(page, "#stop:enabled")
            failures[0] = 1
            page.wait_for_timeout(900)
            assert failures[0] == 0
            expect(page.locator("#error")).to_be_hidden()
            failures[0] = 16
            expect(page.locator("#error")).to_have_text("진행 상황을 불러오지 못했어요. 자동으로 다시 확인하고 있어요.")
            layout(page, "#waiting")
            expect(page.locator("#error")).to_be_hidden()
            assert failures[0] == 0
            backend.hold.clear()
            results(page)
        print("A failed status read is retried without a false error", flush=True)
    finally:
        backend.hold.clear()
        context.close()


def check_hang(browser, url, movie, backend, app):
    """Opening a file can take many seconds, as while Windows tidies the disk. The conversion goes on, so the page must not
    say that the app has stopped. Its clock goes on as well, and the requests do not pile up."""
    context, page, errors, _ = open_page(browser, url, 390, "ko-KR")
    waiting, most, others, lost = set(), [0], [], [0]

    def asked(request):
        if re.search(r"/api/jobs/[0-9a-f]{32}$", request.url):
            waiting.add(request)
            most[0] = max(most[0], len(waiting))

    def lose(route):
        if not lost[0]:
            return route.continue_()
        lost[0] -= 1
        route.abort("connectionrefused")

    def spent():
        minutes, seconds = re.fullmatch(r"지금까지 (?:(\d+)분 ?)?(?:(\d+)초)?", page.locator("#spent").inner_text()).groups()
        return 60 * int(minutes or 0) + int(seconds or 0)

    page.on("request", asked)
    for event in ("requestfinished", "requestfailed"):
        page.on(event, lambda request: waiting.discard(request))
    try:
        backend.hold.set()
        pick_file(page, movie)
        page.click("#target")
        page.click("#convert")
        expect(page.locator("#spent")).to_contain_text("초")
        page.evaluate("""() => { const el = document.getElementById("error"); window.told = [];
            new MutationObserver(() => told.push(el.textContent)).observe(el,{childList:true, characterData:true, subtree:true}); }""")
        with app.sessions.lock:                       # held by a request that waits for the disk
            app.next_cleanup = 0                      # and it is time to look for old uploads
            others += [socket.create_connection(app.server_address, timeout=9) for _ in range(4)]        # another tab
            before, at = spent(), time.monotonic()
            page.wait_for_timeout(9000)
            assert abs(spent() - before - (time.monotonic() - at)) <= 2
        for peer in others:
            peer.close()
        assert most[0] <= 2, most
        page.wait_for_timeout(600)
        # Nor does a single read that gets no answer say anything.
        page.route(re.compile(r"/api/jobs/[0-9a-f]{32}$|/status\.json$"), lose)
        with page.expect_event("requestfailed", lambda request: request.url.endswith("/status.json")):
            lost[0] = 2                               # the job, and then whether the app is there at all
        page.wait_for_timeout(600)
        assert page.evaluate("told") == []
        layout(page, "#waiting")
        backend.hold.clear()
        results(page)
        print("A disk that hangs for a while", flush=True)
    finally:
        backend.hold.clear()
        leave(context)


def check_tabs(browser, url, movie, backend):
    """One video open in two tabs. While the first converts, the second says to wait, and then it starts. When the first
    has cut another range and stopped, waiting would not help, so the second shows the job as it is now."""
    context, first, _, _ = open_page(browser, url, 390, "ko-KR")
    backend.hold.set()
    try:
        pick_file(first, movie)
        first.click("#target")
        second = context.new_page()
        second.goto(first.url)                        # the address names the job
        wait(second, "#range")
        second.click("#choose-people")
        wait(second, "#target")
        second.click("#target")
        first.click("#convert")
        wait(first, "#stop:enabled")
        for button in ("#find", "#convert"):
            second.click(button)
            expect(second.locator("#error")).to_have_text("다른 작업을 마친 뒤 다시 시도해 주세요.")
            expect(second.locator("#pins .pin")).to_have_count(1)
        layout(second, "#selection")
        backend.hold.clear()
        results(first)
        second.click("#convert")
        results(second)
        expect(second.locator("#error")).to_be_hidden()

        second.click("#person-step")
        second.click("#target")
        expect(second.locator("#pins .pin")).to_have_count(1)
        first.click("#range-step")
        for _ in range(6):
            first.press("#range-end", "Shift+ArrowLeft")
        with patch.object(sessions, "prepare", lambda root, opts, limits, cancel: cancel.wait(40)):
            first.click("#choose-people")
            wait(first, "#stop-cutting:enabled")      # cutting a part has the short screen, with the words it always had
            expect(first.locator("#title")).to_have_text("영상을 확인하고 있어요.")
            expect(first.locator("#hint")).to_have_text("이 창을 닫아도 프로그램을 켜 두면 작업이 계속돼요.")
            expect(first.locator("#waiting")).to_be_hidden()
            layout(first, "#progress")
            first.click("#stop-cutting")
            wait(first, "#resume:enabled")
        second.click("#find")
        wait(second, "#resume:enabled")
        expect(second.locator("#error")).to_be_hidden()
        layout(second, "#recover")
        # The old clip and the person picked on it are gone. Going on cuts the range the first tab has chosen.
        assert second.locator("#video").get_attribute("src") is None
        expect(second.locator("#target")).to_be_hidden()
        second.click("#resume")
        wait(second, "#range")
        assert part(second) == (0, 3)
        second.click("#choose-people")
        wait(second, "#target")
        expect(second.locator("#pins .pin")).to_have_count(0)
        print("The same video in two tabs", flush=True)
    finally:
        backend.hold.clear()
        context.close()


# Drags a file over an element and drops it. True when the page cancelled both, so the browser does nothing.
DROP = """([encoded, selector])=>{
    const data = new DataTransfer();
    data.items.add(new File([Uint8Array.from(atob(encoded), c=>c.charCodeAt(0))], 'movie.mp4', {type:'video/mp4'}));
    const target = document.querySelector(selector);
    const send = type => !target.dispatchEvent(new DragEvent(type,{dataTransfer:data,bubbles:true,cancelable:true}));
    const over = send('dragover');
    return send('drop') && over;
}"""
# Drags a file, or a link, over the page and holds it there.
HOLD = """kind => {
    const data = new DataTransfer();
    if (kind === 'Files') data.items.add(new File(['x'], 'movie.mp4', {type:'video/mp4'}));
    else data.setData(kind,'https://example.org/movie');
    document.body.dispatchEvent(new DragEvent('dragover',{dataTransfer:data,bubbles:true,cancelable:true}));
}"""


def check_drop(browser, url, movie):
    context, page, errors, _ = open_page(browser, url, 390, "ja-JP")
    # A PC that cannot convert says so before a video is chosen, and lists what to fix first.
    wait(page, "#not-ready")
    all_languages(page, "#opening")
    page.click("#not-ready")
    rows = page.locator("#checks > div")
    expect(rows.first.locator("dd")).to_have_class("bad")
    expect(rows.last.locator("dd")).to_have_class("ok")
    page.keyboard.press("Escape")
    # While a file is held over the page, the box says to let go. A link is not a file.
    words = json.loads((paths.ROOT / "web/locales/ja.json").read_text(encoding="utf-8"))
    box, gone = page.locator("#drop b"), "document.body.dispatchEvent(new DragEvent('dragleave',{bubbles:true}))"
    for script, kind, said in ((HOLD, "Files", "dropHere"), (HOLD, "text/uri-list", "drop"),
                               (HOLD, "Files", "dropHere"), (gone, None, "drop")):
        page.evaluate(script, kind)
        expect(box).to_have_text(words[said], use_inner_text=True)
    encoded = base64.b64encode(movie.read_bytes()).decode("ascii")
    # Anywhere on the first screen takes the file, not only the box.
    assert page.evaluate(DROP, [encoded, "footer"])
    wait(page, "#range")
    page.click("#choose-people")
    wait(page, "#target")
    page.click("#target")
    wait(page, "#unavailable")
    assert page.locator("#convert").is_disabled()
    assert page.locator("#pins .pin").count() == 1
    # Later a dropped file changes nothing, and the browser must not open it in place of the screen.
    jobs = len(context.request.get(url + "api/jobs").json()["jobs"])
    assert page.evaluate(DROP, [encoded, "#screen"])
    assert page.locator("#target").is_visible()
    assert len(context.request.get(url + "api/jobs").json()["jobs"]) == jobs
    # A dragged link would leave the screen too. Text dragged into a field still goes in.
    link = """selector=>{
        const data = new DataTransfer();
        data.setData('text/uri-list','https://example.org/movie');
        const drop = new DragEvent('drop',{dataTransfer:data,bubbles:true,cancelable:true});
        return !document.querySelector(selector).dispatchEvent(drop);
    }"""
    assert page.evaluate(link, "footer") and not page.evaluate(link, "#link")
    page.click("#home")
    wait(page, "#drop")
    assert page.evaluate(DROP, [encoded, "#drop"])
    wait(page, "#range")
    assert not errors, errors
    context.close()
    print("Drop, pointer selection and missing backend", flush=True)


def check_copy(browser, url, movie, app):
    """A long copy says how far it got and can be cancelled. Nothing half copied stays behind."""
    words = json.loads((paths.ROOT / "web/locales/ko.json").read_text(encoding="utf-8"))
    checking = words["preparing"]
    copying = re.compile(r"^영상을 복사하고 있어요 · \d{1,2}%$")
    big = movie.with_name("big.mp4")
    padding = 4 * 1024 ** 2                    # an unused box at the end leaves the video as it was
    big.write_bytes(movie.read_bytes() + padding.to_bytes(4, "big") + b"free" + bytes(padding - 8))
    context, page, errors, _ = open_page(browser, url, 390, "ko-KR")
    sent = []
    page.on("request", lambda req: sent.append(req.headers) if req.url.endswith("/api/uploads") else None)
    network = context.new_cdp_session(page)
    uploads = app.sessions.uploads
    note, cancel = page.locator("#buffer-text"), page.locator("#cancel")

    def speed(bytes_per_second):
        network.send("Network.emulateNetworkConditions", {"offline": False, "latency": 0,
                     "downloadThroughput": -1, "uploadThroughput": bytes_per_second})

    def percent():
        return int(note.text_content().rsplit(" ", 1)[1].rstrip("%"))

    def started(file):
        page.set_input_files("#file", str(file))

    try:
        network.send("Network.enable")
        speed(512 * 1024)
        started(big)
        # For the first second the screen says what it always said, so a short copy does not flash.
        expect(note).to_have_text(checking)
        expect(cancel).to_be_hidden()
        expect(note).to_have_text(copying)
        expect(page.locator("#title")).to_have_text(copying)
        expect(cancel).to_have_text("취소")
        expect(cancel).to_be_enabled()
        before = percent()
        page.wait_for_timeout(1500)
        assert before < percent() < 100, (before, percent())
        all_languages(page, "#workspace")
        press(page, "#cancel")
        wait(page, "#opening")
        expect(page.locator("#error")).to_be_hidden()
        expect(page.locator("#pick")).to_be_focused()
        end = time.monotonic() + 8
        while (list(uploads.iterdir()) or app.sessions.receiving) and time.monotonic() < end:
            page.wait_for_timeout(50)
        assert not list(uploads.iterdir()) and not app.sessions.receiving
        assert not context.request.get(url + "api/jobs").json()["jobs"]

        # The same file again. Once all of it is sent the words are the old ones and there is nothing to cancel.
        real = sessions.inspect_video

        def late(*args):
            time.sleep(2)
            return real(*args)

        speed(1024 ** 2)
        with patch.object(sessions, "inspect_video", late):
            started(big)
            expect(note).to_have_text(copying)
            expect(note).to_have_text(checking)
            expect(cancel).to_be_hidden()
            expect(page.locator("#range")).to_be_hidden()
            wait(page, "#range")
        expect(cancel).to_be_hidden()
        assert sent and all(h.get("x-vta-request") == "1" and h.get("content-type") == "application/octet-stream"
                            for h in sent)

        # A short copy never shows the new words.
        speed(-1)
        page.click("#home")
        page.evaluate("""() => {
            const note = document.getElementById('buffer-text');
            window.said = [];
            new MutationObserver(() => window.said.push(note.textContent)).observe(note, {childList: true});
        }""")
        started(movie)
        wait(page, "#range")
        said = page.evaluate("window.said")
        assert not [text for text in said if "복사" in text], said

        # The reasons for a refusal and a stopped program are reported as before.
        def refused(key, file):
            page.click("#home")
            wait(page, "#drop")
            started(file)
            expect(page.locator("#error")).to_have_text(words[key])
            expect(page.locator("#opening")).to_be_visible()
            expect(cancel).to_be_hidden()

        text_file = movie.with_name("note.mp4")
        text_file.write_text("plain text", encoding="utf-8")
        refused("format", text_file)
        huge = movie.with_name("huge.mp4")
        with huge.open("wb") as out:
            out.truncate(512 * 1024 ** 2 + 1)
        refused("limits", huge)
        # Too little room on the drive. The answer comes while the browser is still sending the file.
        with patch.object(transfer, "remaining", lambda _: 0):
            for _ in range(3):
                refused("space", big)
        page.route("**/api/uploads", lambda route: route.fulfill(
            status=413, content_type="application/json", body='{"error":"too_large"}'))
        refused("limits", movie)
        page.unroute("**/api/uploads")
        page.route("**/api/uploads", lambda route: route.abort())
        refused("failed", movie)
        page.route("**/status.json", lambda route: route.abort())
        refused("offline", movie)
        assert not errors, errors
        print("A long copy shows its progress and can be cancelled; refusals read as before", flush=True)
    finally:
        leave(context)


# How far the two halves of the film on the first screen have moved.
MOVED = """() => ['source','mannequin'].map(kind =>
    new DOMMatrix(getComputedStyle(document.getElementById('film-' + kind)).transform).m41)"""
# The same picture stands at the same place on both halves, so what goes into the box comes out as the mannequin. It stands
# there again one turn further on, so that nothing jumps when the film starts over, and by then the screen is still full.
SEAMLESS = """() => {
    const [a, b] = ['source','mannequin'].map(kind => [...document.querySelectorAll('#film-' + kind + ' i')]);
    const at = a.map(el => el.getBoundingClientRect().left), shown = a.map(el => el.style.backgroundPosition);
    const turn = parseFloat(getComputedStyle(a[0]).getPropertyValue('--turn'));
    return a.length === b.length && at.at(-1) - (""" + MOVED + """)()[0] + turn > 3840 && a.every((el, i) =>
        shown[i] === b[i].style.backgroundPosition && Math.abs(at[i] - b[i].getBoundingClientRect().left) < 1 &&
        (i < 40 || (shown[i] === shown[i - 40] && Math.abs(at[i] - at[i - 40] + turn) < 1)));
}"""


def check_film(browser, url, movie, backend):
    """The film of the first screen goes by, and it stands still where nobody sees it, on a screen that was left on, while
    this PC converts and for those who asked for less motion."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    running = page.locator("#running")

    def goes():
        page.wait_for_function(f"from => ({MOVED})()[0] > from + 5", arg=page.evaluate(MOVED)[0])

    def stands():
        page.wait_for_timeout(200)
        before = page.evaluate(MOVED)
        page.wait_for_timeout(600)
        assert page.evaluate(MOVED) == before

    def away(is_away):
        page.evaluate("""is => { Object.defineProperty(document,'hidden',{configurable:true, get:() => is});
            document.dispatchEvent(new Event('visibilitychange')); }""", is_away)

    try:
        for name in ("source", "mannequin"):
            assert page.evaluate("""async name => { const sheet = new Image(); sheet.src = '/film-' + name + '.webp';
                await sheet.decode(); return [sheet.naturalWidth,sheet.naturalHeight]; }""", name) == [3600, 1080]
        for width in (390, 1440):
            page.set_viewport_size({"width": width, "height": 844})
            goes()
            assert page.evaluate(SEAMLESS), width
        away(True)
        stands()
        away(False)
        goes()
        page.emulate_media(reduced_motion="reduce")
        stands()
        page.emulate_media(reduced_motion="no-preference")
        goes()

        # A conversion that another tab starts is told to this one, which has only the first screen.
        backend.hold.set()
        other = context.new_page()
        other.goto(url)
        pick_file(other, movie)
        other.click("#target")
        other.click("#convert")
        wait(other, "#stop:enabled")
        expect(running).to_be_visible()
        stands()
        backend.hold.clear()
        expect(running).to_have_attribute("aria-label", "다 됐어요", timeout=9000)
        goes()

        # The bottom of the screen says where the videos on it come from. One of them asks for its maker and its terms.
        page.click("footer a[href='/CREDITS.md']")
        for said in ("TPowell tricking", "Man breakdancing", "Dancing break dance in an empty parking lot with a face mask",
                     "Full moon shine Dance Practice - BIGSTAR", "Brave Entertainment (YouTube)", "CC BY 3.0"):
            expect(page.locator("body")).to_contain_text(said)
        page.go_back()
        layout(page, "#opening")

        # Nobody touches the screen for three minutes. The film goes on from there when someone is back.
        page.clock.install()
        page.reload()
        layout(page, "#opening")
        page.mouse.move(200, 200)
        page.clock.fast_forward(179_000)
        goes()
        page.clock.fast_forward(2_000)
        stands()
        at = page.evaluate(MOVED)[0]
        page.mouse.move(300, 200)
        goes()
        assert page.evaluate(MOVED)[0] > at
        page.clock.fast_forward(181_000)
        stands()
        away(True)
        away(False)
        goes()

        # The source ZIP has no videos. There the box stands alone, and no example is offered.
        told = context.request.get(url + "status.json").json()
        assert told["example"] is True
        page.route("**/status.json", lambda route: route.fulfill(json={**told, "example": False}))
        page.reload()
        layout(page, "#opening")
        expect(page.locator("#drop")).to_be_visible()
        for name in ("#film-source", "#film-mannequin", ".cap", "#sample"):
            expect(page.locator(name).first).to_be_hidden()
        assert not errors, errors
        print("The film goes by, and stands still where it should", flush=True)
    finally:
        backend.hold.clear()
        leave(context)


def check_latest(browser, url, movie, backend):
    """The first screen has the last four jobs and how far each of them is. Until there is one, the example stands there."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    tiles, sample, reads = page.locator("#tiles button"), page.locator("#sample small"), []
    names_shown, words_shown = tiles.locator("b"), tiles.locator("small")
    page.on("request", lambda request: reads.append(request.url.split("/api/")[1]) if "/api/" in request.url else None)

    def send(path, data, **headers):
        headers = {"Origin": url.rstrip("/"), "X-VTA-Request": "1", **headers}
        answer = context.request.post(url + "api/" + path, data=data, headers=headers)
        assert answer.ok, answer.status
        return answer.json()

    def opened(name):
        """Another tab opens a video."""
        upload = send("uploads", movie.read_bytes(), **{"Content-Type": "application/octet-stream", "X-VTA-Name": quote(name)})
        return send("jobs", {"upload": upload["upload"], "start": 0, "end": 5})["id"]

    def until(key, state):
        end = time.monotonic() + 9
        while (now := context.request.get(f"{url}api/jobs/{key}").json()["state"]) != state:
            assert time.monotonic() < end, (now, state)
            page.wait_for_timeout(50)

    def made(name, state=None):
        key = opened(name)
        until(key, "needs_user")
        if state:
            elsewhere(page, url, key, "select", {"frame": 0, "point": [.5, .5]})
            until(key, state)
        return key

    try:
        for job in context.request.get(url + "api/jobs").json()["jobs"]:
            elsewhere(page, url, job["id"], "delete", {"confirm": True})
        page.reload()
        expect(sample).to_have_text("트릭킹 영상에서 뽑은 동작 · 5초")
        expect(sample).to_be_visible()
        expect(tiles).to_have_count(0)
        expect(page.locator("#latest-title")).to_be_hidden()

        long = "연습실에서 여러 번 다시 찍은 아주 긴 이름의 영상 마지막 수정본 2"
        made("first")
        backend.error = True
        made("second", "failed")
        backend.error = False
        finished = made(long, "done")
        elsewhere(page, url, finished, "render", {})
        until(finished, "done")
        picked = made("fourth")
        backend.hold.set()
        running = made("fifth", "running")
        page.reload()                                                  # to the one that runs, like a tab opened anew
        wait(page, "#stop:enabled")
        page.click("#home")
        expect(names_shown).to_have_text(["fifth", "fourth", long, "second"])
        expect(words_shown).to_have_text([re.compile(r"^변환 중 \d+%( · .+)?$"), "사람 고르기부터 · 5초",
                                          re.compile(r"^완료 · 5초 · .+ 걸림$"), "끝내지 못했어요 · 5초"])
        # The right half of the picture is the mannequin once it is on a video. The bar is as long as the percentage says.
        for i in range(4):
            pictures = tiles.nth(i).locator("img")
            expect(pictures).to_have_count(2 if i == 2 else 1)
            for picture in pictures.all():
                expect(picture).to_have_js_property("naturalWidth", 160)
        assert tiles.nth(0).evaluate("el => el.querySelector('small').textContent.includes(` ${el.querySelector('u').style.width}`)")
        expect(page.locator("#tiles .run")).to_have_count(1)
        expect(page.locator("#tiles .danger")).to_have_count(0)        # jobs are deleted in the window of the recent jobs
        expect(sample).to_be_hidden()
        for width in (390, 1440):
            page.set_viewport_size({"width": width, "height": 844})
            all_languages(page, "#opening")

        # Nothing more is asked of the server for this: only the conversion is read, every two seconds as before.
        page.wait_for_timeout(300)
        reads.clear()
        page.wait_for_timeout(4400)
        assert 1 <= len(reads) <= 3 and set(reads) == {"jobs/" + running}, reads

        tiles.nth(1).click()
        wait(page, "#range")
        assert page.url.endswith(picked)
        page.click("#home")

        # It ends in front of someone who has the keyboard on it.
        tiles.nth(0).focus()
        backend.hold.clear()
        expect(words_shown.nth(0)).to_have_text(re.compile("^완료 · "), timeout=9000)
        expect(tiles.nth(0)).to_be_focused()
        expect(page.locator("#tiles .run")).to_have_count(0)
        page.wait_for_timeout(500)
        reads.clear()
        page.wait_for_timeout(2500)
        assert not reads, reads

        # What was deleted makes room for an older one.
        page.click("#recent")
        page.locator("#jobs .danger").nth(1).click()
        page.click("#remove")
        expect(page.locator("#deletion")).to_be_hidden()
        page.keyboard.press("Escape")
        expect(names_shown).to_have_text(["fifth", long, "second", "first"])

        # A video that is being cut is looked at again until that is over.
        gate, prepare = threading.Event(), sessions.prepare
        with patch.object(sessions, "prepare", lambda *args, **kept: gate.wait(20) and prepare(*args, **kept)):
            opened("sixth")
            page.click("#home")
            expect(words_shown.nth(0)).to_have_text("진행 중")
            gate.set()
            expect(words_shown.nth(0)).to_have_text("사람 고르기부터 · 5초", timeout=9000)
        assert not errors, errors
        print("The last four jobs on the first screen", flush=True)
    finally:
        backend.error = False
        backend.hold.clear()
        context.close()


def check_example(browser, url, movie):
    """The example is a real result: one video with the original on its left half and the mannequin on its right."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    seek, video = page.locator("#seek"), "document.getElementById('video')"

    def shows(frame):
        """The line and the video are at that frame."""
        expect(seek).to_have_value(str(frame))
        page.wait_for_function(f"at => Math.abs({video}.currentTime - at) < .01", arg=(frame + .25) * 1001 / 60000)

    def plays():
        page.wait_for_function(f"from => {video}.paused === false && document.getElementById('seek').valueAsNumber > from",
                               arg=int(seek.input_value()))

    try:
        page.click("#sample")
        wait(page, "#results")
        plays()                                                        # by itself
        expect(page.locator("#summary")).to_have_text("트릭킹 예제")
        expect(page.locator("#hint")).to_have_text(
            "트릭킹 영상에서 이 프로그램으로 뽑은 동작이에요. 아래 FBX는 동작이 들어 있지 않은 기본 마네킹이에요.")
        expect(page.locator("#left-tag")).to_have_text("원본")
        expect(page.locator("#right-tag")).to_have_text("마네킹 · 추정")
        assert page.evaluate(f"[{video}.videoWidth, {video}.videoHeight]") == [1280, 360] and seek.get_attribute("max") == "299"

        # One frame at a time, along the line, and over the end back to the start.
        page.click("#sync")
        expect(page.locator("#sync")).to_have_text("함께 재생")
        page.wait_for_function(f"() => {video}.paused")
        at = int(seek.input_value())
        for key, by in (("ArrowRight", 1), ("ArrowRight", 2), ("ArrowLeft", 1)):
            page.press("#seek", key)
            shows(at + by)
        line = seek.bounding_box()
        y = line["y"] + line["height"] / 2
        page.mouse.move(line["x"] + line["width"] / 4, y)
        page.mouse.down()
        page.mouse.move(line["x"] + line["width"] * .75, y, steps=6)
        page.mouse.up()
        assert 215 < int(seek.input_value()) < 233
        shows(int(seek.input_value()))
        page.press("#seek", "End")
        shows(299)
        page.press("#seek", "PageDown")
        page.click("#play")
        page.wait_for_function(f"() => !{video}.paused && document.getElementById('seek').valueAsNumber < 100")

        page.click("#keys")
        expect(page.locator("#frames canvas")).to_have_count(14)
        page.locator("#frames button").last.click()
        shows(299)
        with page.expect_download() as event:
            page.click("#mannequin")
        assert event.value.path().read_bytes() == (paths.ROOT / "assets/mannequin/mannequin.fbx").read_bytes()
        event.value.delete()
        page.set_viewport_size({"width": 390, "height": 844})
        layout(page, "#results")

        # Asked for less motion, it waits for the button.
        page.click("#home")
        expect(page.locator("#pick")).to_be_focused()
        page.emulate_media(reduced_motion="reduce")
        page.click("#sample")
        wait(page, "#results")
        page.wait_for_timeout(600)
        assert seek.input_value() == "0" and page.evaluate(f"{video}.paused")
        page.click("#sync")
        plays()

        # A video of one's own ends where it ends.
        page.click("#home")
        pick_file(page, movie)
        assert not page.evaluate(f"{video}.loop")
        assert not errors, errors
        print("The example is a real result", flush=True)
    finally:
        context.close()


# Pastes files, and words when there are any, into an element. True when the page took them and the browser does nothing.
PASTE = """([files, words, selector]) => {
    const data = new DataTransfer();
    for (const [name, encoded] of files) {
        data.items.add(new File([Uint8Array.from(atob(encoded), c=>c.charCodeAt(0))],name));
    }
    if (words) data.setData('text/plain',words);
    return !document.querySelector(selector).dispatchEvent(
        new ClipboardEvent('paste',{clipboardData:data,bubbles:true,cancelable:true}));
}"""


def check_paste(browser, url, movie, backend):
    """A copied file comes in with Ctrl+V on the first screen, like one that is dropped there. Nothing else is taken."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    words = json.loads((paths.ROOT / "web/locales/ko.json").read_text(encoding="utf-8"))
    video = ["춤 연습.mp4", base64.b64encode(movie.read_bytes()).decode("ascii")]
    note = ["메모.txt", base64.b64encode(b"plain text").decode("ascii")]
    sent = []
    page.on("request", lambda request: sent.append(request) if request.url.endswith("/api/uploads") else None)

    def paste(files, text=None, at="body"):
        return page.evaluate(PASTE, [files, text, at])

    try:
        expect(page.locator("#drop small")).to_contain_text("Ctrl+V")
        # Words are left to the field, and so is what a document adds to them.
        assert not paste([], "https://example.org/movie", "#link")
        assert not paste([note], "words of a document", "#link")
        assert not sent
        for files, said in (([note], "format"), ([video, note], "oneFile")):
            assert paste(files), said
            expect(page.locator("#error")).to_have_text(words[said])
            expect(page.locator("#opening")).to_be_visible()
        page.click("#recent")
        assert not paste([video])                                      # a window is open over the screen
        page.keyboard.press("Escape")

        begun = backend.begun
        assert paste([video], at="#link")                              # a field cannot take a file
        wait(page, "#range")
        assert backend.begun == begun + 1 and len(sent) == 2           # the note before and this one
        assert context.request.get(url + "api/jobs").json()["jobs"][0]["name"] == "춤 연습"
        # It does nothing on the other screens.
        assert not paste([video])
        page.click("#choose-people")
        wait(page, "#target")
        assert not paste([video])
        page.wait_for_timeout(300)
        assert len(sent) == 2 and page.locator("#target").is_visible()
        assert not errors, errors
        print("A copied file comes in with Ctrl+V", flush=True)
    finally:
        context.close()


# The strongest colour of a part of the film, 0 for grey: between two heights in shares, a little inside both sides.
COLOURS = """([top, bottom, left = 0, right = 1]) => { const c = document.getElementById('film'), {width, height} = c;
    const x = Math.floor(width * left) + 3, y = Math.floor(height * top) + 3;
    const w = Math.floor(width * (right - left)) - 6, h = Math.floor(height * (bottom - top)) - 6;
    const {data} = c.getContext('2d').getImageData(x,y,w,h); let most = 0;
    for (let i = 0; i < data.length; i += 4) most = Math.max(most,Math.max(data[i],data[i+1],data[i+2]) -
        Math.min(data[i],data[i+1],data[i+2]));
    return most; }"""
COLOURFUL = f"at => ({COLOURS})(at) > 40"
GREY = f"at => ({COLOURS})(at) < 8"

GIB = 1024 ** 3
POINTS = [[.2, .5], [.5, .5], [.8, .5]]
WARNINGS = [{"kind": "swap", "person": 1, "start": 1, "end": 4}, {"kind": "filled", "person": 3, "start": 5, "end": 8}]
FOUND = [{"box": [.05, .15, .3, .9], "point": [.17, .5], "score": .9},
         {"box": [.4, .2, .6, .85], "point": [.5, .5], "score": .8},
         {"box": [.7, .1, .95, .95], "point": [.82, .5], "score": .7}]


def crowd(states=("done", "running", "waiting"), step="persons", current=2, warnings=()):
    people = [{"n": i, "state": state, "error": "occluded" if state == "failed" else None,
               "frame": 11 if state == "failed" else None,
               "files": [f"p{i}-{kind}" for kind in ("motion", "inplace", "contacts")] if state == "done" else []}
              for i, state in enumerate(states, 1)]
    return {"count": len(people), "step": step, "current": current, "points": POINTS[:len(people)], "frame": 0,
            "people": people, "warnings": list(warnings), "failed": [p["n"] for p in people if p["state"] == "failed"]}


def crowd_progress(step, person=None, done=0, failed=()):
    """The `progress` of three people while one step of them runs, worked out as the server does."""
    rows, now = steps.plan(69, people=[1, 2, 3], count=3), 0
    for row in rows:
        frames = 69 * steps.KINDS[row["key"]].per if steps.KINDS[row["key"]].counted else 0
        here = (row["key"], row.get("person")) == (step, person)
        steps.note(rows, row["key"], now, person=row.get("person"), done=done if here else frames, total=frames)
        if here:
            break
        now += row["expected"]
    for n in failed:
        steps.drop(rows, n, now)
    shown = steps.show({"state": "running", "steps": rows, "began": 0, "known": True}, now + 5)
    seen = [{"n": n, "outline": body(n / 4)} for n in (1, 2, 3) if n == (person or n)]
    return {**shown, "now": {"frame": max(0, done - 1), "people": seen} if done else None,
            "film": {"followed": 40, "marked": 0, "posed": 0}}


def crowd_view(group, **changes):
    state = changes.pop("state", "running")
    files = [name for person in group["people"] for name in person["files"]]
    if state == "done":
        files += ["stage", "all"]
    return {"state": state, "stage": "convert", "phase": "convert", "done": 5, "total": 12, "error": None, "issue": None,
            "files": files if state == "done" else [], "views": ["compare"] if state == "done" else [],
            "group": group, "warnings": [], "progress": crowd_progress("pose", group["current"], 5), **changes}


class FakePeople:
    """The multi-person calls as the contract describes them. Everything else passes to the real server."""

    def __init__(self, job_id, origin):
        self.id, self.origin = job_id, origin
        self.override, self.after_select, self.after_retry = None, None, None
        self.calls, self.found = [], FOUND
        self.film = {"frames": [], "people": []}

    def real(self, route):
        return route.fetch(url=f"{self.origin}api/jobs/{self.id}", method="GET").json()

    def merged(self, route):
        return {**self.real(route), **(self.override or {})}

    def handle(self, route, request):
        tail = request.url.split(self.id, 1)[1].split("?")[0].lstrip("/")
        body = request.post_data_json if request.method == "POST" else None
        if request.method == "GET" and tail == "":
            return route.fulfill(json=self.merged(route)) if self.override else route.fallback()
        if tail == "film":
            return route.fulfill(json=self.film)
        if tail.startswith("files/"):
            name = tail[6:]
            self.calls.append(("file", name))
            data = (b"PK-zip" if name == "all" else b"[]" if name.endswith("contacts") else
                    (b"Timecode," if name.endswith("face") else b"Kaydara FBX Binary ") + name.encode())
            shown = {"all": "people.zip", "stage": "stage.fbx", "p1-motion": "person-1_motion.fbx",
                     "p3-contacts": "person-3_contacts.json", "p1-face": "person-1_face.csv",
                     "p3-face": "person-3_face.csv"}.get(name, name)
            return route.fulfill(body=data, headers={"Content-Type": "application/octet-stream",
                                                     "Content-Disposition": names.header(names.saved("춤 연습", shown))})
        if tail == "preview":
            if body["view"] == "clip":
                return route.fallback()
            headers = {**request.headers, "origin": self.origin.rstrip("/"), "x-vta-request": "1"}
            return route.fulfill(response=route.fetch(post_data='{"view":"clip"}', headers=headers))
        self.calls.append((tail, body))
        if tail == "select" and "points" in body:
            self.override = self.after_select
        elif tail == "retry":
            self.override = self.after_retry
        elif tail == "find":
            return route.fulfill(json={"frame": body["frame"], "people": self.found})
        return route.fulfill(json=self.merged(route))


def spot(page, x, y):
    target = page.locator("#target")
    # The picture is resized when the chips or notes below it change. Measure after the layout settles.
    page.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
    box = target.bounding_box()
    target.click(position={"x": x * box["width"], "y": y * box["height"]})


def check_running(browser, url, movie, backend):
    """A running job shows its clip, when it is opened again and when the clip appears during the run."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    try:
        expect(page.locator("#not-ready")).to_be_hidden()
        pick_file(page, movie)
        backend.hold.set()
        # The two second trial cuts its clip first and converts it in the same run.
        page.click("#target")
        page.click("#trial")
        wait(page, "#stop:enabled")
        expect(page.locator("#waiting-title")).to_be_focused()          # the keyboard goes along to its screen
        picture(page)

        # A reload keeps the job and the chosen language.
        page.select_option("#lang", "ja")
        page.reload()
        wait(page, "#stop:enabled")
        expect(page.locator("#lang")).to_have_value("ja")
        picture(page)
        page.select_option("#lang", "ko")

        # A tab that is opened anew goes to the conversion that runs, and one that has left it stays away from it.
        page.goto("about:blank")
        page.goto(url)
        wait(page, "#stop:enabled")
        assert "#job=" in page.url
        page.click("#home")
        wait(page, "#opening")
        page.reload()
        expect(page.locator("#running")).to_be_visible()
        expect(page.locator("#opening")).to_be_visible()
        page.click("#recent")
        small = page.locator("#jobs .row img").first
        expect(small).to_be_visible()
        expect(small).to_have_js_property("naturalWidth", 160)          # the server's small picture arrived
        row = page.locator("#jobs .row button:first-child").first       # what it is called, how long it is and how far
        expect(row).to_have_text(re.compile(r"^pattern2초 · 변환 중 \d+% · "))
        layout(page, "#history")
        row.click()
        wait(page, "#stop:enabled")
        picture(page)
        page.click("#stop")
        wait(page, "#resume:enabled")
        # The part that was chosen before the two seconds were tried out is there again.
        page.click("#range-step")
        wait(page, "#range")
        assert part(page) == (0, 5)
        assert not errors, errors
        # An address left over from a deleted job goes back to the first screen.
        page.goto("about:blank")
        page.goto(url + "#job=" + "0" * 32)
        wait(page, "#error")
        wait(page, "#opening")
        assert page.url == url
        print("A running job shows its clip", flush=True)
    finally:
        backend.hold.clear()
        context.close()


def check_failure(browser, url, movie, backend):
    """A failure says where it stopped, offers one main button and a log to report it with."""
    context, page, errors, _ = open_page(browser, url, 390, "ko-KR")
    try:
        pick_file(page, movie)
        backend.error = True
        page.click("#target")
        page.click("#convert")
        wait(page, "#log:enabled")
        expect(page.locator("#stopped-at")).to_contain_text("사람 추적")
        expect(page.locator("#resume")).to_have_class(re.compile(r"\bprimary\b"))
        expect(page.locator("#reselect")).not_to_have_class(re.compile(r"\bprimary\b"))
        all_languages(page, "#recover")
        with page.expect_download() as got:
            page.click("#log")
        assert got.value.suggested_filename == "vta-log.json"
        assert '"error": "processing"' in Path(got.value.path()).read_text(encoding="utf-8")
        # A click on an empty spot says so instead of blaming something in the way.
        backend.error, backend.nobody = False, True
        page.click("#reselect")
        wait(page, "#target")
        page.click("#target")
        page.click("#convert")
        expect(page.locator("#title")).to_have_text("누른 자리에서 사람을 찾지 못했어요")
        expect(page.locator("#hint")).to_have_text("사람 몸 가운데를 다시 눌러 주세요.")
        expect(page.locator("#issue")).to_be_hidden()
        all_languages(page, "#recover")
        assert not errors, errors
        print("A failure names its stage and gives a log", flush=True)
    finally:
        backend.error = backend.nobody = False
        context.close()


def check_stopped(browser, url, movie, backend, app):
    """A stopped app is named as such, not blamed on the file or the address."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    try:
        pick_file(page, movie)
        backend.hold.set()
        page.click("#target")
        page.click("#convert")
        wait(page, "#stop:enabled")
        app.shutdown()
        app.server_close()
        error = page.locator("#error")              # Windows takes a while to refuse, and the screen asks twice
        expect(error).to_contain_text("터미널에서 다시", timeout=15000)   # while following the progress
        page.click("#stop")
        expect(error).to_contain_text("터미널에서 다시", timeout=15000)   # and by a button
        assert not errors, errors
        print("A stopped app is named", flush=True)
    finally:
        backend.hold.clear()
        context.close()


def pins(page):
    return page.locator("#pins .pin.num").all_inner_texts()


def check_people(browser, url, movie, width):
    """Pick, search, convert, fail one, finish, retry and reopen, with the screen contract only."""
    ko = width > 700
    context, page, errors, _ = open_page(browser, url, width, "ko-KR" if ko else "en-US")
    try:
        pick_file(page, movie)
        job_id = context.request.get(url + "api/jobs").json()["jobs"][0]["id"]
        fake = FakePeople(job_id, url)
        page.route(re.compile(rf".*/api/jobs/{job_id}(/.*)?$"), fake.handle)
        start_label = page.locator("#convert").inner_text()

        # Numbered pins. A second click on a pin removes it. Chips remove too, and so do the keys.
        for x in (.2, .5, .8):
            spot(page, x, .5)
        assert pins(page) == ["1", "2", "3"]
        expect(page.locator("#chips button")).to_have_count(3)
        expect(page.locator("#convert")).to_have_text("3명 변환 시작" if ko else "Convert 3 people")
        expect(page.locator("#trial")).to_be_hidden()
        expect(page.locator("#exclude")).to_be_disabled()
        spot(page, .5, .5)
        assert pins(page) == ["1", "2"]
        page.locator("#chips button").first.click()
        assert pins(page) == ["1"]
        expect(page.locator("#target")).to_be_focused()
        expect(page.locator("#convert")).to_have_text(start_label)
        expect(page.locator("#trial")).to_be_visible()
        expect(page.locator("#exclude")).to_be_enabled()
        page.keyboard.press("Enter")
        assert len(pins(page)) == 2
        page.keyboard.press("Enter")
        assert len(pins(page)) == 1
        page.keyboard.press("Enter")
        page.keyboard.press("Backspace")
        assert len(pins(page)) == 1
        page.keyboard.press("Backspace")
        assert not pins(page)
        expect(page.locator("#chips")).to_be_hidden()

        # Nine at most. The tenth click says so and changes nothing.
        grid = [(x, y) for y in (.2, .5, .8) for x in (.15, .5, .85)]
        for x, y in grid:
            spot(page, x, y)
        assert pins(page) == [str(i) for i in range(1, 10)]
        spot(page, .32, .35)
        expect(page.locator("#error")).to_contain_text("9")
        assert len(pins(page)) == 9
        all_languages(page, "#selection")
        page.click("#undo")
        assert not pins(page)
        expect(page.locator("#picked")).to_have_text("")

        # The search shares the same list. Boxes toggle people, and a click elsewhere still adds one.
        page.click("#find")
        expect(page.locator("#boxes .box")).to_have_count(3)
        assert fake.calls[-1] == ("find", {"frame": 0})
        expect(page.locator("#find-note")).to_contain_text("3")
        spot(page, .5, .3)
        assert pins(page) == ["1"]
        expect(page.locator("#boxes .box[data-on=true]")).to_have_count(1)
        assert page.evaluate("document.querySelector('#pins .pin').style.left") == "50%"
        spot(page, .58, .8)
        assert not pins(page)
        spot(page, .17, .5)
        spot(page, .35, .85)
        assert len(pins(page)) == 2
        all_languages(page, "#selection")
        page.click("#hide-boxes")
        expect(page.locator("#boxes .box")).to_have_count(0)
        page.click("#undo")

        # Space grows by a small amount for every extra person and blocks the start when it is not there.
        fake.override = {"space": {"need": 16 * GIB, "per_person": GIB // 2, "free": 17 * GIB, "temp_need": GIB,
                                   "temp_free": 20 * GIB, "max_frames": 600}}
        for x in (.15, .5):
            spot(page, x, .5)
        page.click("#space-check")
        for x, y in ((.85, .5), (.3, .85)):
            spot(page, x, y)
        expect(page.locator("#space")).to_contain_text("GiB")
        expect(page.locator("#convert")).to_be_disabled()
        all_languages(page, "#selection")
        page.locator("#chips button").last.click()
        expect(page.locator("#space-row")).to_be_visible()
        expect(page.locator("#convert")).to_be_enabled()
        fake.override = None
        page.click("#space-check")
        expect(page.locator("#convert")).to_be_enabled()
        page.click("#undo")

        # One person still sends the old request. Several send their points, in order.
        spot(page, .3, .5)
        with page.expect_response(re.compile(r"/select$")):   # a clicked spot is looked at first, then sent
            page.click("#convert")
        wait(page, "#picked")
        name, sent = fake.calls[-1]
        assert name == "select" and set(sent) == {"frame", "point", "exclude"} and sent["exclude"] == [], sent
        assert abs(sent["point"][0] - .3) < .02 and abs(sent["point"][1] - .5) < .02
        spot(page, .7, .5)
        fake.after_select = crowd_view(crowd())
        places = shapes.places(69)
        fake.film = {"frames": places, "people": [{"n": n, "outline": {str(at): body(n / 4) for at in places},
                                                   "marks": {}, "joints": {}} for n in (1, 2, 3)]}
        page.click("#convert")
        wait(page, "#who")
        name, sent = fake.calls[-1]
        assert name == "select" and set(sent) == {"frame", "points"} and len(sent["points"]) == 2, sent

        # A row of the film for each person, and who is being worked on beside what is done.
        run_of = ("2번 · {}" if ko else "Person 2 · {}").format
        expect(page.locator("#who li")).to_have_text(["1", "2", "3"])
        expect(page.locator("#doing")).to_have_text(run_of("한 프레임씩 3D 자세로 바꾸고 있어요" if ko else
                                                           "Turning each frame into a 3D pose"))
        expect(page.locator("#frame-count")).to_have_text("5 / 69프레임" if ko else "5 / 69 frames")
        expect(page.locator("#now-tag")).to_have_text(run_of("프레임별 3D 변환" if ko else "Each frame to 3D"))
        expect(page.locator("#failures")).to_be_hidden()
        expect(page.locator("#people-alert")).to_be_hidden()
        page.wait_for_function(COLOURFUL, arg=[0, .3])             # the cells of the first row have their pictures
        all_languages(page, "#waiting")

        # Everyone is followed together. Nothing is counted while a model is opened.
        fake.override = crowd_view(crowd(("waiting",) * 3, step="people", current=None),
                                   progress=crowd_progress("people_follow", done=30))
        expect(page.locator("#doing")).to_have_text(
            "고른 사람을 따라가고 있어요" if ko else "Following the people you picked")
        expect(page.locator("#frame-count")).to_have_text("30 / 69프레임" if ko else "30 / 69 frames")
        fake.override = crowd_view(crowd(), progress=crowd_progress("open_body", 2))
        expect(page.locator("#doing")).to_have_text(
            run_of("3D로 바꿀 준비를 하고 있어요" if ko else "Getting ready for 3D"))
        expect(page.locator("#frame-count")).to_have_text("")

        # One person fails: the alert names the person and the reason at once while the others go on. The row says why
        # as well, and stays grey.
        states = ("done", "failed", "running")
        fake.override = crowd_view(crowd(states, current=3), progress=crowd_progress("pose", 3, 5, failed=[2]))
        wait(page, "#people-alert")
        expect(page.locator("#people-alert")).to_contain_text("2번 사람 실패" if ko else "Person 2 failed")
        expect(page.locator("#people-alert")).to_contain_text("12" if ko else "Frame 12")
        expect(page.locator("#failures span")).to_have_text(
            "실패 · 가려져서 놓쳤어요 · 12번째 프레임" if ko else "Failed · Hidden behind someone or something · Frame 12")
        expect(page.locator("#failures li").nth(1).locator("span")).to_be_visible()
        expect(page.locator("#doing")).to_contain_text("3번" if ko else "Person 3")
        page.wait_for_function("""([colour]) => { const row = n => (""" + COLOURS + """)([(n + .1) / 3,(n + .6) / 3]);
            return row(0) > colour && row(1) < 8 && row(2) > colour; }""", arg=[40])
        assert page.locator("#stop").is_enabled()
        all_languages(page, "#waiting")

        # A click that found nobody is named as such on that person's row, without a frame number.
        group = crowd(states, current=3)
        group["people"][1]["error"] = "nobody"
        fake.override = crowd_view(group, progress=crowd_progress("pose", 3, 6, failed=[2]))
        expect(page.locator("#failures span")).to_have_text(
            "실패 · 누른 자리에서 사람을 찾지 못했어요. 사람 몸 가운데를 다시 눌러 주세요." if ko else
            "Failed · No person was found where you clicked. Click the middle of the person's body again.")

        # Done with one failure: table, review list, stage tag, downloads.
        group = crowd(("done", "failed", "done"), step="done", current=None, warnings=WARNINGS)
        fake.override = crowd_view(group, state="done")
        results(page)
        wait(page, "#group-table")
        expect(page.locator("#group-table tbody tr")).to_have_count(3)
        expect(page.locator("#group-table tr .bad")).to_have_count(1)
        expect(page.locator("#title")).to_have_text("3명 중 2명을 변환했어요" if ko else "Converted 2 of 3 people")
        expect(page.locator("#right-tag")).to_have_text("무대 · 마네킹 2명" if ko else "Stage · 2 mannequins")
        expect(page.locator("#retry-people")).to_be_visible()
        expect(page.locator("#download-all")).to_be_enabled()
        assert page.locator("#downloads").is_hidden()
        assert page.locator("#review-list button").count() == 2
        page.locator("#review-list button").first.dispatch_event("click")
        assert page.input_value("#seek") == "1"
        all_languages(page, "#results")
        for name, shown in (("all", "people.zip"), ("stage", "stage.fbx")):
            with page.expect_download() as event:
                page.click(f"#download-{name}")
            assert event.value.suggested_filename == "춤 연습_" + shown
            event.value.delete()
        with page.expect_download() as event:
            press(page, "button[data-file='p1-motion']")
        assert event.value.suggested_filename == "춤 연습_person-1_motion.fbx"
        assert event.value.path().read_bytes().startswith(b"Kaydara")
        event.value.delete()
        with page.expect_download() as event:
            page.click("button[data-file='p3-contacts']")
        assert event.value.suggested_filename == "춤 연습_person-3_contacts.json"
        event.value.delete()
        assert page.locator("button[data-file^='p2-']").count() == 0
        assert [c for c in fake.calls if c[0] == "file"] == [("file", "all"), ("file", "stage"), ("file", "p1-motion"),
                                                              ("file", "p3-contacts")]

        # Only the failed person runs again, and the screen comes back to a finished set.
        fake.after_retry = crowd_view(crowd(("done", "running", "done"), current=2))
        page.click("#retry-people")
        expect(page.locator("#doing")).to_contain_text("2번" if ko else "Person 2")
        assert fake.calls[-1] == ("retry", {})
        fake.override = crowd_view(crowd(("done", "done", "done"), step="done", current=None, warnings=WARNINGS), state="done")
        results(page)
        expect(page.locator("#title")).to_have_text("3명 변환이 끝났어요" if ko else "Converted 3 people")
        expect(page.locator("#retry-people")).to_be_hidden()
        expect(page.locator("#download-all")).to_be_enabled()
        all_languages(page, "#results")

        # The page can be reopened from the job view alone, including after a total failure.
        page.goto(url)
        wait(page, "#opening")
        press(page, "#recent")
        wait(page, "#jobs .row button")
        press(page, "#jobs .row button:first-child")
        wait(page, "#group-table")
        expect(page.locator("#group-table tbody tr")).to_have_count(3)
        expect(page.locator("#download-stage")).to_contain_text("3")
        fake.override = {**crowd_view(crowd(("failed", "failed", "failed"), step="persons", current=None),
                                      state="failed"), "error": "processing"}
        page.goto(url)
        wait(page, "#opening")
        press(page, "#recent")
        press(page, "#jobs .row button:first-child")
        wait(page, "#people-fail")
        expect(page.locator("#people-fail li")).to_have_count(3)
        all_languages(page, "#recover")
        press(page, "#reselect")
        wait(page, "#target")
        assert pins(page) == ["1", "2", "3"]
        expect(page.locator("#convert")).to_have_text("3명 변환 시작" if ko else "Convert 3 people")
        assert not errors, errors
        print("People: pins, search, progress, failure, results, retry, reopen", width, flush=True)
    except Exception:
        print("At failure", width, page.locator("body").inner_text()[:900], errors, flush=True)
        raise
    finally:
        leave(context)


def drag(page, hand, seconds, total):
    """Move a handle by some seconds of the line, as the pointer does."""
    line, box = page.locator("#track").bounding_box(), page.locator(hand).bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + seconds / total * line["width"], y, steps=6)


def check_range(browser, url, movie, backend):
    """The part is chosen with two handles, and going back to it keeps what was picked as long as it stays the same."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    sent = []
    page.on("request", lambda req: sent.append(req.post_data_json) if req.url.endswith("/range") else None)
    about, frame = page.locator("#range-about"), 1 / 30
    steps.speed_file().unlink(missing_ok=True)
    try:
        page.set_input_files("#file", str(movie))
        wait(page, "#range")
        expect(about).to_have_text("5초 · 150프레임 · 이 PC에서는 처음이라 변환하면서 시간을 재요")
        expect(page.locator("#whole")).to_be_visible()                 # the small copy plays the chosen part
        page.wait_for_function("() => !document.getElementById('whole').paused")
        page.click("#home")

        # What the last conversion took says how long this one will take, while a handle is still held as well.
        atomic_json(steps.speed_file(), {"schema": steps.SPEED, "runs": [{"people": 1, "steps": {
            key: {"still": 60, "each": 2 if steps.KINDS[key].counted else 0} for key in steps.ONE}}]})

        def minutes(frames, people=1):
            found = steps.estimate(frames, steps.runs())
            seconds = found["one"] if people < 2 else [a + people * b for a, b in zip(found["group"], found["person"])]
            assert seconds[1] - seconds[0] <= .2 * seconds[1]
            whole = round(sum(seconds) / 2 / 60)
            return f"이 PC에서 약 {whole}분" if whole < 60 else f"이 PC에서 약 {whole // 60}시간 {whole % 60}분"

        page.set_input_files("#file", str(movie))
        wait(page, "#range")
        expect(about).to_have_text("5초 · 150프레임 · " + minutes(150))
        drag(page, "#range-end", -2, 6)
        start, end = part(page)
        assert start == 0 and abs(end - 3) <= frame, end
        assert minutes(round(end * 30)) != minutes(150)
        expect(about).to_have_text(f"3초 · {round(end * 30)}프레임 · {minutes(round(end * 30))}")
        page.mouse.up()
        drag(page, "#range-start", 1, 6)
        page.mouse.up()
        start, end = part(page)
        assert abs(start - 1) <= frame and abs(end - 3) <= frame, (start, end)
        assert abs(start * 30 - round(start * 30)) < .3                # on a frame
        # The part between the handles moves as a whole, and a click beside it starts it there.
        drag(page, "#range-part", 2, 6)
        page.mouse.up()
        moved = part(page)
        assert abs(moved[0] - start - 2) <= 2 * frame and abs(moved[1] - moved[0] - (end - start)) <= frame, moved
        box = page.locator("#track").bounding_box()
        page.mouse.click(box["x"] + box["width"] / 6, box["y"] + box["height"] / 2)
        assert abs(part(page)[0] - 1) <= frame
        layout(page, "#range")

        # Cut once, and not again for the same part.
        page.click("#choose-people")
        wait(page, "#target")
        chosen = part(page)
        assert len(sent) == 1 and abs(sent[0]["start"] - chosen[0]) < .01 and abs(sent[0]["end"] - chosen[1]) < .01
        expect(page.locator("#chosen-range")).to_have_text(re.compile(r"^1(\.\d+)? ~ 3(\.\d+)?초 · (59|60|61)프레임$"))
        frames = int(page.get_attribute("#seek", "max")) + 1
        expect(page.locator("#body-time")).to_have_text(minutes(frames).removeprefix("이 PC에서 "))
        spot(page, .3, .5)
        spot(page, .7, .5)
        expect(page.locator("#body-time")).to_have_text(minutes(frames, 2).removeprefix("이 PC에서 "))      # two take longer
        page.click("#change-range")
        wait(page, "#range")
        page.click("#person-step")                                     # the same as its button
        wait(page, "#target")
        assert len(sent) == 1 and pins(page) == ["1", "2"]
        page.click("#range-step")
        page.press("#range-end", "ArrowLeft")
        page.click("#person-step")
        wait(page, "#target")
        expect(page.locator("#pins .pin")).to_have_count(0)
        assert len(sent) == 2

        # After a reload the page is where it was.
        page.reload()
        wait(page, "#target")
        page.click("#change-range")
        page.reload()
        wait(page, "#range")
        assert not errors, errors
        print("The part between two handles", flush=True)
    finally:
        steps.speed_file().unlink(missing_ok=True)
        context.close()


def check_long(browser, url, movie):
    """Five minutes: 40 seconds of it under a line for all of it. A frame can still be chosen."""
    long = movie.with_name("long.mp4")
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=96x54:r=30:d=299", "-c:v", "libx264", "-preset", "ultrafast",
           "-threads", "2", str(long))
    context, page, errors, _ = open_page(browser, url, 1440, "en-US")
    gate, overview = threading.Event(), sessions.overview

    def slow(*args):
        assert gate.wait(30)
        return overview(*args)

    def seconds(clock):
        minutes, rest = clock.split(":")
        return int(minutes) * 60 + float(rest)

    try:
        # Its scenes are found or not, depending on how busy the PC is. Here they never are.
        with patch.object(sessions, "scan", None), patch.object(sessions, "overview", slow):
            page.set_input_files("#file", str(long))
            page.locator("#range").wait_for(state="visible", timeout=40000)
            # The small copy of a long video takes a while. The line and its handles do not wait for it.
            expect(page.locator("#whole-note")).to_have_text("Making a small copy to look through")
            picture(page, "#whole-strip")
            expect(page.locator("#range-times")).to_have_text("0:00.00 to 0:05.00")
            page.press("#range-end", "ArrowRight")
            expect(page.locator("#range-about")).to_contain_text("151 frames")
            page.press("#range-end", "ArrowLeft")
            layout(page, "#range")
            gate.set()
            page.locator("#whole").wait_for(state="visible", timeout=40000)
            expect(page.locator("#whole-note")).to_be_hidden()

        thin, line = (page.locator(name).bounding_box() for name in ("#thin", "#track"))
        page.mouse.click(thin["x"] + thin["width"] / 2, thin["y"] + thin["height"] / 2)
        expect(page.locator("#range-start")).to_be_hidden()            # the part is outside of what the line shows now
        ruler = [seconds(text) for text in page.locator("#ruler span").all_inner_texts()]
        assert ruler and 129 <= ruler[0] and ruler[-1] <= 170, ruler
        page.mouse.click(line["x"] + line["width"] / 2, line["y"] + line["height"] / 2)
        start, end = part(page)
        assert abs(start - 149.5) < .1 and abs(end - start - 5) < .01, (start, end)
        for keys, by in (("ArrowRight", 1), ("ArrowLeft", -1), ("Shift+ArrowRight", 10)):
            before = part(page)[1]
            page.press("#range-end", keys)
            assert round((part(page)[1] - before) * 30) == by
        # Held at the end of the line, the video moves on under the handle. After 20 seconds the other one comes along.
        box = page.locator("#range-end").bounding_box()
        page.mouse.move(box["x"] + 4, box["y"] + 20)
        page.mouse.down()
        page.mouse.move(line["x"] + line["width"] - 2, box["y"] + 20, steps=8)
        page.wait_for_function("() => Number(document.getElementById('range-end').getAttribute('aria-valuenow')) > 172")
        expect(page.locator("#range-about")).to_have_text("Up to 20 seconds at a time")
        page.mouse.up()
        start, end = part(page)
        assert abs(end - start - 20) < .04, (start, end)
        expect(page.locator("#range-about")).to_contain_text("600 frames")
        # With the keyboard as well. The handle was hidden for a moment, and the next key went nowhere.
        for hand, key, back, at in (("#range-start", "Home", "ArrowRight", 0), ("#range-end", "End", "ArrowLeft", 299)):
            page.press(hand, key)
            expect(page.locator(hand)).to_be_focused()
            assert at in part(page)
            page.keyboard.press(back)
            assert at not in part(page) and abs(part(page)[hand == "#range-end"] - at) < .04
            page.keyboard.press(key)
        expect(page.locator("#range-about")).to_contain_text("600 frames")
        layout(page, "#range")
        page.set_viewport_size({"width": 390, "height": 844})
        layout(page, "#range")
        page.click("#choose-people")
        page.locator("#target").wait_for(state="visible", timeout=40000)
        expect(page.locator("#chosen-range")).to_contain_text("600 frames")
        assert not errors, errors
        print("One frame of a five minute video", flush=True)
    finally:
        gate.set()
        context.close()


# A real conversion of 69 frames of 1080x1920 on a PC with a GTX 1660 SUPER: the step, its seconds and its frames.
REAL = (("look", 6.7, 69), ("open_track", 99.5, 0), ("follow", 85.8, 69), ("recheck", 90.1, 69), ("joints", 10.8, 69),
        ("open_body", 110.3, 0), ("pose", 89.7, 69), ("smooth", 11.6, 0), ("export", 10.4, 0), ("preview", 13.5, 138))
JOINTS = [(0, .24), *[(.01 * side, .22) for side in (1, -1, 2, -2)],
          *[(side * x, y) for x, y in ((.04, .32), (.06, .42), (.07, .5), (.03, .5), (.03, .66), (.03, .8))
            for side in (1, -1)],
          *[(.03 * side, .84) for side in (1, 1, 1, -1, -1, -1)]]


def joints(x):
    """The joints of the person in `body`."""
    return [[round(.15 + .7 * x + dx, 4), y] for dx, y in JOINTS]


def real_rows(second, without=()):
    """The steps of that conversion up to a second, from the words the worker said then."""
    rows, now = steps.plan(69), 0
    for key, seconds, frames in REAL:
        if key in without:
            continue
        for done in range(frames + 1):
            at = now + seconds * done / max(1, frames)
            if at <= second:
                steps.note(rows, key, at, done=done, total=frames)
        now += seconds
        if now > second:
            break
    return rows


def real_view(second, film=True, without=()):
    """The job at that second as the server shows it, and what it has for the film by then."""
    shown = steps.show({"state": "running", "steps": real_rows(second, without), "began": 0}, second)
    row = next(step for step in shown["steps"] if step["state"] == "running")
    done = {step["key"]: step.get("done", 0) for step in shown["steps"] if step["state"] in ("running", "done")}
    places, now = shapes.places(69), None
    if film and row["key"] in ("follow", "recheck", "joints", "pose") and row.get("done"):
        at = 69 - row["done"] if row["key"] == "recheck" else row["done"] - 1
        found = {"joints": "marks", "pose": "joints"}.get(row["key"])
        person = {"n": 1, "outline": body(at / 69), **({found: joints(at / 69)} if found else {})}
        now = {"frame": at, "people": [person]}
    kinds = ("outline", "follow", body), ("marks", "joints", joints), ("joints", "pose", joints)
    seen = {kind: {str(at): points(at / 69) for at in places if film and at < done.get(key, 0)}
            for kind, key, points in kinds}
    shown.update(now=now, film=dict(zip(("followed", "marked", "posed"), map(len, seen.values()))))
    view = {"state": "running", "stage": "track", "phase": "track", "frames": 69, "error": None, "issue": None,
            "picked": {"frame": 0, "points": [[.2, .5]]}, "progress": shown}
    return view, {"frames": places, "people": [{"n": 1, **seen}]}


def check_states(browser, url, movie):
    """The screen of a conversion at every kind of moment, with the seconds and counts of a real one."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    pick_file(page, movie)
    address = page.url
    fake = FakePeople(address.split("#job=")[1], url)
    page.route(re.compile(rf".*/api/jobs/{fake.id}(/.*)?$"), fake.handle)
    percents = []

    def text(name):
        return page.locator("#" + name)

    def show(second, changes=None, **options):
        view, seen = real_view(second, **options)
        fake.film, fake.override = seen, {**view, **(changes or {})}
        expect(text("percent-number")).to_have_text(str(view["progress"]["percent"]))
        percents.append(view["progress"]["percent"])

    def says(**words):
        for name, value in words.items():
            expect(text(name.replace("_", "-"))).to_have_text(value)

    def film(left, right, colour):
        page.wait_for_function(COLOURFUL if colour else GREY, arg=[0, .9, left, right])

    def reopen():
        page.goto("about:blank")
        page.goto(address)
        wait(page, "#waiting")

    try:
        # Opened again, a job that runs is shown at once. Nothing was timed on this PC yet.
        view, fake.film = real_view(3)
        fake.override = view
        reopen()
        show(3)
        says(time_left="남은 시간을 재고 있어요", doing="영상과 고른 사람을 살펴보고 있어요", spent="지금까지 3초",
             ends="이 창을 닫아도 프로그램을 켜 두면 계속돼요")
        expect(text("stop")).to_be_enabled()
        picture(page)
        film(0, 1, False)

        # It is followed: the left of the film has its colours, and the rest is still grey.
        for second in (60, 130, 150):
            show(second)
        says(doing="고른 사람을 따라가고 있어요", frame_count="35 / 69프레임", spent="지금까지 2분 30초", now_tag="사람 따라가기",
             time_left=re.compile(r"^약 \d+분 남음$"), ends=re.compile(r"^오[전후] \d+시 \d+분쯤 끝나요$"))
        expect(page).to_have_title(re.compile(r"^\d+% · 약 \d+분 남음$"))
        expect(text("convert-label")).to_have_text(f"동작 변환 {percents[-1]}%")
        film(0, .45, True)
        film(.6, 1, False)
        all_languages(page, "#waiting")
        page.reload()                                                  # a reload changes nothing
        show(150)
        film(0, .45, True)

        # Back from the end, the line under the film fills from the right.
        show(250)
        says(doing="거꾸로 한 번 더 따라가며 확인하고 있어요", frame_count=re.compile(r"^\d+ / 69프레임$"))
        film(0, 1, True)
        line = """x => { const c = document.getElementById('film');
            return [...c.getContext('2d').getImageData(Math.floor(c.width * x),c.height - 2,1,1).data].join(); }"""
        page.wait_for_function(f"() => ({line})(.9) === '228,237,107,255'")
        assert page.evaluate(line, .02) == "54,56,61,255"

        # A slow graphics card is said below, and the free memory is left to the log.
        show(400, {"slow": True, "memory": {"stage": "body", "free": 3601, "total": 6144}})
        expect(text("slow")).to_be_visible()
        says(doing="3D로 바꿀 준비를 하고 있어요", frame_count="")
        assert "3601" not in page.locator("main").inner_text()
        layout(page, "#waiting")
        for second in (440, 490, 497, 505, 520):
            show(second)
        expect(text("slow")).to_be_hidden()
        assert percents == sorted(percents) and percents[-1] >= 90, percents
        says(doing="원본과 비교할 미리보기 영상을 만들고 있어요")
        expect(page.locator("#tail .done")).to_have_count(2)
        expect(page.locator("#tail .running")).to_have_count(1)

        # Stopping: nothing can be pressed until it has.
        view, fake.film = real_view(440)
        fake.override = {**view, "state": "canceling"}
        says(time_left="작업을 멈추고 있어요", doing="", frame_count="")
        expect(text("stop")).to_be_disabled()
        expect(text("bell")).to_be_disabled()

        # Another one has the graphics card. There is no percentage yet, and it can be taken out of the line.
        fake.override = {**view, "state": "queued", "progress": None}
        says(time_left="앞 작업이 끝나면 시작해요", doing="")
        expect(text("percent")).to_be_hidden()
        expect(text("stop")).to_be_enabled()
        layout(page, "#waiting")

        # Without a second look its line is left out, and its share of the whole counts as done.
        view, fake.film = real_view(200, without=("recheck",))
        fake.override = view
        reopen()
        show(200, without=("recheck",))
        assert percents[-1] > real_view(200)[0]["progress"]["percent"]
        page.wait_for_function(f"() => ({line})(.5) === '0,0,0,0'")

        # It goes on after a stop: what was done stays done, from the first moment.
        stopped = real_rows(330)
        steps.finish(stopped, 330, ok=False)
        before = steps.show({"state": "canceled", "steps": stopped, "began": 0, "ended": 330}, 330)["percent"]
        rows = steps.plan(69, before=stopped)
        steps.note(rows, "open_body", 1)
        shown = steps.show({"state": "running", "steps": rows, "began": 0}, 2)
        assert 40 < shown["percent"] <= before, (shown["percent"], before)
        view, fake.film = real_view(330)
        fake.override = {**view, "progress": {**view["progress"], **shown}}
        reopen()
        says(percent_number=str(shown["percent"]), spent="지금까지 2초", doing="3D로 바꿀 준비를 하고 있어요")
        film(0, 1, True)
        picture(page)

        # Without anything for the film, as from an older version, it is a row of grey pictures and no error.
        view, fake.film = real_view(440, film=False)
        fake.override = view
        reopen()
        show(440, film=False)
        picture(page)
        film(0, 1, False)
        assert page.evaluate("""() => { const c = document.getElementById('film'); let most = 0;
            for (const n of c.getContext('2d').getImageData(0,0,c.width,c.height >> 1).data.filter((_,i) => i % 4 < 3))
                most = Math.max(most,n);
            return most; }""") > 40
        expect(text("error")).to_be_hidden()

        # It ends while it is looked at. The result waits behind a button, and then the title is the old one again.
        fake.override = {**view, "state": "done", "stage": "convert", "views": ["compare"], "preview": "rendered",
                         "files": ["motion", "inplace", "contacts", "compare"],
                         "progress": {**view["progress"], "percent": 100, "remaining": 0, "elapsed": 528, "now": None},
                         "warnings": [{"kind": "limb", "start": 0, "end": 68, "whole": True},
                                      {"kind": "contact", "start": 5, "end": 8}]}
        says(percent_number="100", time_left="다 됐어요", doing="원본과 마네킹을 나란히 볼 수 있어요", ends="8분 48초 걸렸어요")
        expect(page).to_have_title("다 됐어요 · pattern")
        expect(text("outcome")).to_be_visible()
        layout(page, "#waiting")
        results(page)
        expect(page).to_have_title("모션 따오기")
        expect(page.locator("#review-list button")).to_have_text(
            [re.compile("^영상 전체 · "), re.compile("^6~9프레임 · ")])

        # A file that is not the one that was checked cannot be saved. The line over the buttons says so, and only that.
        expect(text("save-help")).to_have_text(PERMISSION["ko"])
        fake.override = {**fake.override, "files": ["inplace", "contacts", "compare"]}
        page.reload()
        expect(text("inplace")).to_be_enabled()
        expect(text("motion")).to_be_disabled()
        expect(text("save-help")).to_have_text("확인을 마치지 못한 파일은 저장할 수 없어요. 작업을 다시 실행해 주세요.")
        layout(page, "#results")
        assert not errors, errors
        print("Every moment of a conversion", flush=True)
    finally:
        leave(context)


def check_older(browser, url, movie):
    """A job of an older version has no small copy and no pictures for the line. A part can be chosen all the same."""
    context, page, errors, _ = open_page(browser, url, 390, "ko-KR")
    page.route(re.compile(r".*/files/(strip|overview)$"),
               lambda route: route.fulfill(status=404, json={"error": "missing"}))
    try:
        page.set_input_files("#file", str(movie))
        wait(page, "#range")
        expect(page.locator("#whole-note")).to_be_hidden()
        grey = page.evaluate("""() => { const c = document.getElementById('strip');
            return [...c.getContext('2d').getImageData(c.width >> 1,c.height >> 1,1,1).data]; }""")
        assert grey == [37, 40, 46, 255], grey
        page.press("#range-end", "Shift+ArrowLeft")
        drag(page, "#range-start", 1, 6)
        page.mouse.up()
        start, end = part(page)
        assert abs(start - 1) <= .034 and abs(end - 4.67) < .01, (start, end)
        expect(page.locator("#error")).to_be_hidden()
        layout(page, "#range")
        page.click("#choose-people")
        wait(page, "#target")
        # The clip says that its frames came in pairs.
        fake = FakePeople(page.url.split("#job=")[1], url)
        page.route(re.compile(rf".*/api/jobs/{fake.id}(/.*)?$"), fake.handle)
        fake.override = {"halved": True}
        page.reload()
        expect(page.locator("#halved")).to_have_text("똑같은 프레임이 두 번씩 들어 있어서 30fps로 줄였어요.")
        layout(page, "#selection")
        assert not errors, errors
        print("A range without pictures", flush=True)
    finally:
        leave(context)


def check_next(browser, url, movie, backend, width):
    """While one video is converted, the next one is opened and gets in line behind it."""
    context, page, errors, _ = open_page(browser, url, width, "ko-KR")
    running = page.locator("#running")
    second = movie.with_name("second.mp4")
    second.write_bytes(movie.read_bytes())
    short = width < 700

    def convert(file):
        pick_file(page, file)
        page.click("#target")
        page.click("#convert")
        wait(page, "#waiting")
        return page.url.split("#job=")[1]

    try:
        backend.hold.set()
        first = convert(movie)
        expect(page.locator("#percent")).to_be_visible()
        expect(running).to_be_hidden()
        page.click("#home")
        expect(running).to_have_text(re.compile(r"\d+%"))
        expect(running).to_have_attribute("aria-label", re.compile(r"^변환 중 \d+%$"))
        expect(page).to_have_title(re.compile(r"^\d+%"))
        layout(page, "#opening")
        other = convert(second)
        expect(page.locator("#time-left")).to_have_text("앞 작업이 끝나면 시작해요")
        expect(page.locator("#percent")).to_be_hidden()
        expect(page.locator("#stop")).to_be_enabled()
        layout(page, "#waiting")
        running.click()                                                # to the one that runs
        expect(page.locator("#percent")).to_be_visible()
        assert page.url.endswith(first) and first != other
        expect(running).to_be_hidden()

        # Both end while the first one is on the screen. The top of the page leads to the other result.
        backend.hold.clear()
        results(page)
        expect(running.locator("#running-short" if short else "#running-words")).to_have_text("✓" if short else "다 됐어요")
        expect(page).to_have_title("다 됐어요 · second")
        running.click()
        wait(page, SAVE)
        assert page.url.endswith(other)
        expect(running).to_be_hidden()
        expect(page).to_have_title("모션 따오기")
        page.click("#recent")
        rows = page.locator("#jobs .row button:first-child")
        expect(rows.nth(0)).to_contain_text(re.compile(r"^second5초 · .+ 걸렸어요 · "))
        layout(page, "#history")
        assert not errors, errors
        print("The next video in line", width, flush=True)
    finally:
        backend.hold.clear()
        context.close()


# The notes of the system. A test cannot see the real ones, nor leave the tab.
NOTES = """() => {
    window.notes = [];
    window.away = false;
    window.answer = "granted";
    window.Notification = class {
        static permission = "default";
        static async requestPermission() { return this.permission = window.answer; }
        constructor(title, options) { Object.assign(this,options,{title}); window.notes.push(this); }
        close() { this.closed = true; }
    };
    Object.defineProperty(document,"hidden",{get:() => window.away});
    document.hasFocus = () => !window.away;
}"""


def check_notes(browser, url, movie, backend):
    """A note of the system says that it is over, once that was asked for and only while the page is not looked at."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    context.add_init_script(f"({NOTES})()")
    page.goto(url)
    wait(page, "#opening")
    bell, notes = page.locator("#bell"), "window.notes.map(note => note.title + ' | ' + note.body)"

    def convert():
        backend.hold.set()
        page.click("#target")
        page.click("#convert")
        wait(page, "#stop:enabled")

    def away(is_away):
        page.evaluate("is => {window.away = is; document.dispatchEvent(new Event('visibilitychange'))}", is_away)

    try:
        pick_file(page, movie)
        convert()
        expect(bell).to_have_text("끝나면 알려 주기")
        assert page.evaluate("Notification.permission") == "default"   # nothing is asked before the button is pressed
        bell.click()
        expect(bell).to_have_text("끝나면 알려 드려요")
        expect(bell).to_have_attribute("aria-pressed", "true")
        away(True)
        backend.hold.clear()
        page.wait_for_function("() => window.notes.length === 1")
        (said,) = page.evaluate(notes)
        assert re.fullmatch(r"모션 따오기 \| 변환이 끝났어요 · pattern · \d+초 걸렸어요", said), said
        page.evaluate("window.notes[0].onclick()")                     # back to this tab, with the result
        away(False)
        wait(page, SAVE)
        assert page.evaluate("window.notes[0].closed")

        # Nothing pops up over a page that is being looked at.
        page.click("#person-step")
        wait(page, "#target")
        convert()
        backend.hold.clear()
        results(page)
        assert page.evaluate("window.notes.length") == 1

        # One that stops says so as well.
        page.click("#person-step")
        wait(page, "#target")
        convert()
        away(True)
        backend.error = True
        backend.hold.clear()
        page.wait_for_function("() => window.notes.length === 2")
        assert page.evaluate(notes)[1] == "모션 따오기 | 변환이 멈췄어요 · pattern"
        away(False)
        backend.error = False

        # The browser was told to never ask here.
        page.reload()
        page.evaluate("window.answer = 'denied'")
        wait(page, "#reselect:enabled")
        page.click("#reselect")
        wait(page, "#target")
        convert()
        bell.click()
        expect(page.locator("#bell-blocked")).to_have_text("브라우저 설정에서 이 주소의 알림을 켜 주세요")
        expect(bell).to_have_attribute("aria-pressed", "false")
        layout(page, "#waiting")
        assert not errors, errors
        print("A note when it is over", flush=True)
    finally:
        backend.error = False
        backend.hold.clear()
        context.close()


def elsewhere(page, url, key, name, data):
    """Another tab does something with a job. It asks again while the server is not done with that job."""
    headers, end = {"Origin": url.rstrip("/"), "X-VTA-Request": "1"}, time.monotonic() + 9
    while (answer := page.context.request.post(f"{url}api/jobs/{key}/{name}", data=data, headers=headers)).status == 409:
        assert time.monotonic() < end
        page.wait_for_timeout(20)
    assert answer.ok, answer.status


def check_deleted_elsewhere(browser, url, movie, backend):
    """Another tab stops and deletes the conversion that this one keeps an eye on. Its percentage stayed for good."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    running = page.locator("#running")
    try:
        backend.hold.set()
        pick_file(page, movie)
        page.click("#target")
        page.click("#convert")
        wait(page, "#stop:enabled")
        key = page.url.split("#job=")[1]
        page.click("#home")
        expect(running).to_be_visible()
        elsewhere(page, url, key, "cancel", {})
        elsewhere(page, url, key, "delete", {"confirm": True})
        expect(running).to_be_hidden()
        expect(page).to_have_title("모션 따오기")
        assert not errors, errors
        print("A conversion deleted in another tab", flush=True)
    finally:
        backend.hold.clear()
        context.close()


def check_deleted_result(browser, url, movie, backend):
    """A conversion that has ended is deleted before anyone looked at it. The page went on saying that it is done."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    running = page.locator("#running")

    def ended():
        backend.hold.set()
        pick_file(page, movie)
        page.click("#target")
        page.click("#convert")
        wait(page, "#stop:enabled")
        picture(page)                    # while the small copy for it is being made, the job cannot be deleted
        key = page.url.split("#job=")[1]
        page.click("#home")
        expect(running).to_have_attribute("aria-label", re.compile("변환 중"))      # and not what it said about the last one
        backend.hold.clear()
        expect(running).to_have_attribute("aria-label", "다 됐어요", timeout=9000)
        expect(running).to_be_visible()
        return key

    try:
        ended()
        page.click("#recent")
        page.locator("#jobs .danger").first.click()
        page.click("#remove")
        expect(page.locator("#deletion")).to_be_hidden()
        expect(running).to_be_hidden()
        expect(page).to_have_title("모션 따오기")
        page.keyboard.press("Escape")

        # Another tab has deleted it. The button at the top leads nowhere, and goes.
        elsewhere(page, url, ended(), "delete", {"confirm": True})
        running.click()
        expect(page.locator("#error")).to_have_text("작업을 찾지 못했어요. 최근 작업을 다시 열어 주세요.")
        expect(running).to_be_hidden()
        expect(page).to_have_title("모션 따오기")
        assert not errors, errors
        print("A result deleted before it was seen", flush=True)
    finally:
        backend.hold.clear()
        context.close()


def check_still(browser, url, movie):
    """With less motion asked for, nothing plays by itself and the pictures stay. The values go on."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    page.emulate_media(reduced_motion="reduce")
    look = "document.getElementById('now-picture').toDataURL()"
    try:
        page.set_input_files("#file", str(movie))
        wait(page, "#range")
        wait(page, "#whole")
        page.press("#range-end", "ArrowLeft")
        page.wait_for_timeout(500)
        assert page.evaluate("document.getElementById('whole').paused")
        page.click("#range-play")                                      # but when it is asked to
        page.wait_for_function("() => !document.getElementById('whole').paused")
        page.click("#choose-people")
        wait(page, "#target")
        fake = FakePeople(page.url.split("#job=")[1], url)
        page.route(re.compile(rf".*/api/jobs/{fake.id}(/.*)?$"), fake.handle)
        fake.override, fake.film = real_view(130)
        page.reload()
        picture(page)
        seen = []
        for second in (150, 180):
            fake.override, fake.film = real_view(second)
            expect(page.locator("#percent-number")).to_have_text(str(fake.override["progress"]["percent"]))
            page.wait_for_timeout(400)
            seen.append(page.evaluate(look))
        assert seen[0] == seen[1]
        assert not errors, errors
        print("Less motion", flush=True)
    finally:
        leave(context)


def check_unreachable(browser, url):
    """An address whose site cannot be reached is not told to use HTTPS."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    note = page.locator("#note")
    try:
        # That this PC asks the site itself is said there as soon as something stands in the field.
        for typed, said in (("", PERMISSION["ko"] + " 넣은 영상은 이 PC에만 저장돼요."),
                            ("h", "이 PC가 그 사이트에 직접 요청해요. " + PERMISSION["ko"])) * 2:
            page.fill("#link", typed)
            expect(note).to_have_text(said)
        page.fill("#link", "https://nowhere.example.org/movie")
        page.click("#fetchLink")
        expect(page.locator("#error")).to_have_text("이 주소의 사이트에 연결하지 못했어요. 인터넷 연결과 주소를 확인해 주세요.")
        page.select_option("#lang", "en")
        expect(page.locator("#error")).to_have_text(
            "Couldn't connect to that site. Check your internet connection and the address.")
        assert not errors, errors
        print("A site that cannot be reached is named", flush=True)
    finally:
        context.close()


def check_ask(browser, url, movie, backend, width):
    """A click with no one around it is asked about first; a finder that fails or is slow is not waited for."""
    ko = width > 700
    context, page, errors, _ = open_page(browser, url, width, "ko-KR" if ko else "en-US")
    sent, looked = [], []
    page.on("request", lambda req: sent.append(req.post_data_json) if req.url.endswith("/select") else None)
    page.on("request", lambda req: looked.append(req.post_data_json) if req.url.endswith("/find") else None)
    ask = page.locator("#ask")

    def again(x, y=.5):
        page.click("#person-step")
        wait(page, "#target")
        expect(page.locator("#target")).to_be_focused()
        spot(page, x, y)

    def converted():
        results(page, timeout=35000)

    def asked(button="#convert"):
        page.click(button)
        wait(page, "#ask")

    try:
        backend.people, started_before = LEFT, len(backend.points)
        pick_file(page, movie)
        spot(page, .7, .5)
        asked()
        expect(page.locator("#ask-text")).to_have_text(
            "누른 자리에서 사람을 찾지 못했어요. 사람을 눌렀다면 그대로 변환해도 돼요." if ko else
            "No person was found where you clicked. If you did click a person, you can convert anyway.")
        expect(page.locator("#ask-again")).to_be_focused()
        expect(page.locator("#ask-again")).to_have_class(re.compile(r"\bprimary\b"))
        expect(page.locator("#convert")).to_be_hidden()
        page.click("#convert-step")                 # the step leads to the question while it stands in for the button
        expect(page.locator("#ask-again")).to_be_focused()
        assert not sent and len(backend.points) == started_before
        # The look before converting says where the clicks are, so that it can stop early.
        assert len(looked) == 1 and abs(looked[0]["points"][0][0] - .7) < .02, looked
        all_languages(page, "#selection")
        page.click("#ask-again")
        expect(ask).to_be_hidden()
        assert not pins(page)
        expect(page.locator("#target")).to_be_focused()

        # Picking another spot answers the question too, and that spot is inside someone: no second question.
        spot(page, .7, .5)
        asked()
        spot(page, .2, .5)
        expect(ask).to_be_hidden()
        assert len(pins(page)) == 1
        page.click("#convert")
        converted()
        assert "unfound" not in sent[-1]
        expect(page.locator("#unfound")).to_be_hidden()

        # Converting anyway starts, and the result says so, also after a reload.
        again(.7)
        asked()
        page.click("#ask-anyway")
        converted()
        assert sent[-1]["unfound"] == [1] and abs(sent[-1]["point"][0] - .7) < .02, sent[-1]
        assert "unfound" not in backend.points[-1]
        warning = ("누른 자리에서 사람을 찾지 못한 채 변환했어요. 저장 전에 결과를 잘 확인해 주세요." if ko else
                   "Converted without finding a person where you clicked. Check the result carefully before saving.")
        expect(page.locator("#unfound")).to_have_text(warning)
        all_languages(page, "#results")
        page.reload()
        wait(page, SAVE)
        expect(page.locator("#unfound")).to_have_text(warning)

        # People taken from the search are not asked about, and the search is not run again for them.
        page.click("#person-step")
        wait(page, "#target")
        page.click("#find")
        expect(page.locator("#boxes .box")).to_have_count(1)
        spot(page, .25, .6)
        page.click("#hide-boxes")
        looks = len(backend.looks)
        page.click("#convert")
        converted()
        assert len(backend.looks) == looks and "unfound" not in sent[-1]

        # With the search's boxes on screen, a click outside them is asked about without looking again.
        page.click("#person-step")
        wait(page, "#target")
        page.click("#find")
        expect(page.locator("#boxes .box")).to_have_count(1)
        looks = len(backend.looks)
        spot(page, .7, .5)
        asked()
        assert len(backend.looks) == looks
        page.click("#ask-again")

        # A finder that fails starts the conversion as before.
        backend.find_fails = True
        page.click("#hide-boxes")
        spot(page, .7, .5)
        page.click("#convert")
        converted()
        assert "unfound" not in sent[-1]
        backend.find_fails = False

        # So does one that takes more than twenty seconds. The button says what it is waiting for.
        backend.find_slow = True
        again(.7)
        begin = time.monotonic()
        page.click("#convert")
        expect(page.locator("#convert")).to_have_text("사람을 찾는 중…" if ko else "Finding people…")
        expect(page.locator("#convert")).to_be_disabled()
        expect(page.locator("#undo")).to_be_disabled()               # nor can the pick it is about be taken away
        converted()
        assert 19.5 < time.monotonic() - begin < 35 and "unfound" not in sent[-1]
        backend.find_slow = False

        # The two second test conversion asks the same question.
        again(.7)
        asked("#trial")
        page.click("#ask-anyway")
        converted()
        assert sent[-1]["trial"] is True and sent[-1]["unfound"] == [1], sent[-1]
        expect(page.locator("#unfound")).to_be_visible()

        # With several people the question names the numbers, and only those are taken back.
        page.click("#person-step")
        wait(page, "#target")
        for x, y in ((.2, .5), (.7, .5), (.85, .8)):
            spot(page, x, y)
        asked()
        expect(page.locator("#ask-text")).to_have_text(
            "2, 3번 자리에서 사람을 찾지 못했어요. 사람을 눌렀다면 그대로 변환해도 돼요." if ko else
            "No person was found at number 2, 3. If you did click a person, you can convert anyway.")
        all_languages(page, "#selection")
        page.click("#ask-again")
        assert pins(page) == ["1"]
        spot(page, .7, .5)
        asked()
        job = context.request.get(url + "api/jobs/" + page.url.split("#job=")[1]).json()
        page.route(re.compile(r".*/select$"), lambda route: route.fulfill(json=job))   # the group steps are not here
        with page.expect_request(re.compile(r"/select$")) as got:
            page.click("#ask-anyway")
        body = got.value.post_data_json
        assert body["unfound"] == [2] and len(body["points"]) == 2, body

        assert not errors, errors
        print("A spot with no one is asked about before converting", width, flush=True)
    except Exception:
        print("At failure", width, page.locator("body").inner_text()[:900], errors, flush=True)
        raise
    finally:
        backend.people, backend.find_fails, backend.find_slow = EVERYWHERE, False, False
        leave(context)


# A finished conversion with the built-in seconds of every step, so that the page has times to show.
TIMED = {"people": 1, "steps": {key: {"still": kind.still, "each": kind.each} for key, kind in steps.KINDS.items()}}
# How much of the picture beside the person is in the colour of a left line, a right one and one in the middle. The clip
# under its veil is too dark for any of them, and the edge of the picture is not as pale.
LINES = """() => { const c = document.getElementById('now-picture'), {width, height} = c, found = [0,0,0];
    const {data} = c.getContext('2d').getImageData(0,0,width,height);
    for (let i = 0; i < data.length; i += 4) {
        const x = i / 4 % width / width, [r, g, b] = data.slice(i,i + 3);
        if (x < .4 && g > 130 && b > 55 && g - b > 40) found[0]++;
        if (x > .6 && b > 130 && r > 70 && b - r > 40) found[1]++;
        if ((x < .38 || x > .62) && Math.min(r,g,b) > 110 && Math.max(r,g,b) - Math.min(r,g,b) < 25) found[2]++;
    }
    return found; }"""


def check_fingers(browser, url, movie, backend, width):
    """Fingers and the face are off until they are asked for. Then the time, the request, the wait and the result tell
    of them, and there is one more file."""
    ko = width > 700
    context, page, errors, _ = open_page(browser, url, width, "ko-KR" if ko else "en-US")
    box, only, estimate = (page.locator("#" + name) for name in ("fingers", "body-only", "estimate"))
    times = [page.locator("#" + name) for name in ("body-time", "fingers-time")]
    select, sent = re.compile(r".*/select$"), []
    page.on("request", lambda req: sent.append(req.post_data_json) if req.url.endswith("/select") else None)

    def ask(button, answer=None):
        """What a button sends. The answer is the job as it was, so that nothing is converted."""
        job = context.request.get(url + "api/jobs/" + page.url.split("#job=")[1]).json()
        page.route(select, lambda route: route.fulfill(json=job))
        with page.expect_response(select):
            page.click(button)
            if answer:
                wait(page, "#ask")
                expect(page.locator("#fingers-row")).to_be_hidden()
                page.click(answer)
        page.unroute(select)
        wait(page, "#target")
        expect(page.locator("#fingers-row")).to_be_visible()
        expect(box).to_be_enabled()
        return sent[-1]

    def convert():
        spot(page, .5, .5)
        page.click("#convert")
        wait(page, "#stop:enabled")

    def running():
        return [step["key"] for step in context.request.get(url + "api/jobs/" + page.url.split("#job=")[1])
                .json()["progress"]["steps"]]

    try:
        with patch.object(steps, "runs", lambda: [TIMED]):
            backend.people = LEFT
            pick_file(page, movie)
            for on in (False, True):
                if on:                                                 # Tab reaches the choice, the arrows change it
                    press(page, "#body-only", "ArrowRight")
                    expect(box).to_be_focused()
                    page.keyboard.press("ArrowLeft")
                    expect(only).to_be_checked()
                    page.keyboard.press("ArrowRight")
                expect(box).to_be_checked(checked=on)
                expect(only).to_be_checked(checked=not on)
                more = {"fingers": True} if on else {}

                # Both choices say how long they take, whichever is chosen.
                spot(page, .12, .5)
                for time, minutes in zip(times, (17, 24)):
                    expect(time).to_have_text(f"약 {minutes}분" if ko else f"About {minutes} min")
                expect(estimate).to_be_empty()
                all_languages(page, "#selection")
                body = ask("#convert")
                assert body == {"frame": 0, "point": body["point"], "exclude": [], **more}, body

                spot(page, .3, .5)
                for time, minutes in zip(times, (39, 52)):
                    expect(time).to_have_text(f"약 {minutes}분" if ko else f"About {minutes} min")
                body = ask("#convert")
                assert body == {"frame": 0, "points": body["points"], **more} and len(body["points"]) == 2, body
                page.click("#undo")

                # Anyway, where nobody was found, and the two seconds, which are asked about as well.
                spot(page, .7, .5)
                body = ask("#convert", "#ask-anyway")
                assert body == {"frame": 0, "point": body["point"], "exclude": [], "unfound": [1], **more}, body
                body = ask("#trial", "#ask-anyway")
                assert body == {"frame": 0, "point": body["point"], "exclude": [], "unfound": [1], "trial": True,
                                **more}, body
                expect(box).to_be_checked(checked=on)

        # Nothing was timed on this PC yet.
        backend.people = EVERYWHERE
        with patch.object(steps, "runs", lambda: []):
            page.reload()
            wait(page, "#target")
            expect(box).not_to_be_checked()                     # the page is new, and this job was not converted
            expect(times[0]).to_be_empty()
            expect(times[1]).to_have_text("시간이 더 걸려요" if ko else "Takes longer")
            expect(estimate).to_have_text("이 PC에서는 처음이라 변환하면서 시간을 재요" if ko else
                                          "First time on this PC, so the time is measured as it runs")
            all_languages(page, "#selection")
        label = page.locator("#fingers-row label").nth(1)
        assert label.bounding_box()["height"] >= 42
        label.click()
        expect(box).to_be_checked()

        # The hands come after the poses: another sentence, their own count and their own lines in the picture.
        backend.hold.set()
        backend.posing.set()
        backend.reading.set()
        convert()
        doing = page.locator("#doing")
        expect(doing).to_have_text("한 프레임씩 3D 자세로 바꾸고 있어요" if ko else "Turning each frame into a 3D pose")
        picture(page)
        page.wait_for_function(f"() => ({LINES})().every(n => n < 20)")
        backend.posing.clear()
        expect(doing).to_have_text("손가락을 읽고 있어요" if ko else "Reading the fingers")
        expect(page.locator("#now-tag")).to_have_text("손가락 읽기" if ko else "Fingers")
        expect(page.locator("#frame-count")).to_have_text("75 / 150프레임" if ko else "75 / 150 frames")
        page.wait_for_function(f"() => {{ const [left, right, middle] = ({LINES})(); "
                               "return left > 100 && right > 100 && middle < 20; }")
        all_languages(page, "#waiting")
        assert running().index("hands") == running().index("pose") + 1

        # And the same for the face, between the motion and the files. Its lips are in the colour of the middle.
        backend.reading.clear()
        expect(doing).to_have_text("표정을 읽고 있어요" if ko else "Reading the face")
        expect(page.locator("#now-tag")).to_have_text("표정 읽기" if ko else "Face")
        expect(page.locator("#frame-count")).to_have_text("18 / 150프레임" if ko else "18 / 150 frames")
        page.wait_for_function(f"() => ({LINES})().every(n => n > 40)")
        all_languages(page, "#waiting")
        assert running()[running().index("smooth"):][:3] == ["smooth", "face", "export"]
        assert backend.points[-1]["fingers"] is True
        backend.hold.clear()
        results(page, timeout=35000)

        # Two sentences about each with the result, and the values of the face beside the contacts.
        read, button = page.locator("#fingers-read"), page.locator("#face")
        hands = ("손가락을 읽은 비율은 왼손 97%, 오른손 60%예요. 못 읽은 구간은 대강의 손 모양으로 채웠어요." if ko else
                 "Fingers were read in 97% of the frames for the left hand and 60% for the right. "
                 "The rest was filled in with a rough hand shape.")
        filled = ("얼굴이 가려지거나 옆으로 돌아간 구간은 앞뒤를 잇거나 무표정으로 두었어요." if ko else
                  "Where it was hidden or turned away, the expression was bridged or left at rest.")
        expect(read).to_have_text(f"{hands} 표정을 읽은 비율은 66%예요. {filled}" if ko else
                                  f"{hands} The face was read in 66% of the frames. {filled}")
        expect(button).to_have_text("표정 CSV" if ko else "Face CSV")
        expect(button).to_be_enabled()
        expect(page.locator("#save-help")).to_have_text(PERMISSION["ko" if ko else "en"])
        contacts, values = page.locator("#contacts").bounding_box(), button.bounding_box()
        assert abs(contacts["y"] - values["y"]) < 2 and abs(contacts["height"] - values["height"]) < 2
        assert values["x"] >= contacts["x"] + contacts["width"]
        with page.expect_download() as event:
            press(page, "#face")
        assert event.value.suggested_filename == f"{movie.stem}_face.csv"
        assert event.value.path().read_bytes().startswith(b"Timecode,")
        event.value.delete()
        all_languages(page, "#results")

        # Back at the people it is still on, also in a page that was loaded again. Off, the result says nothing of it.
        page.reload()
        wait(page, SAVE)
        expect(read).to_be_visible()
        expect(button).to_be_enabled()
        page.click("#person-step")
        wait(page, "#target")
        expect(box).to_be_checked()
        press(page, "#fingers", "ArrowLeft")
        backend.hold.set()
        convert()
        expect(page.locator("#frame-count")).to_have_text("74 / 150프레임" if ko else "74 / 150 frames")
        assert "fingers" not in sent[-1] and "fingers" not in backend.points[-1] and "hands" not in running()
        assert "face" not in running()
        backend.hold.clear()
        results(page, timeout=35000)
        expect(read).to_be_hidden()
        expect(button).to_be_hidden()
        assert page.locator("#downloads button:enabled").count() == 3

        # A face that was read all the time, one that was never seen, and fingers from before faces were read.
        whole = f"{url}api/jobs/{page.url.split('#job=')[1]}"
        job = context.request.get(whole).json()
        hands = ("손가락을 읽은 비율은 왼손 100%, 오른손 100%예요." if ko else
                 "Fingers were read in 100% of the frames for the left hand and 100% for the right.")
        for share, words in ((1, " 표정을 읽은 비율은 100%예요." if ko else " The face was read in 100% of the frames."),
                             (0, " 얼굴이 잘 보이지 않아 표정은 넣지 않았어요." if ko else
                              " The face could not be seen well enough, so no expression was added."), (None, "")):
            told = {**job, "fingers": [1, 1], "face": share, "files": [*job["files"], *(["face"] if share else [])]}
            page.route(whole, lambda route: route.fulfill(json=told))
            page.reload()
            wait(page, SAVE)
            expect(read).to_have_text(hands + words)
            expect(button).to_be_visible(visible=bool(share))
            expect(page.locator("#save-help")).to_have_text(PERMISSION["ko" if ko else "en"])
            all_languages(page, "#results")
            page.unroute(whole)

        # Several people have their own shares in the table, and the sentences about the rest are there once.
        fake = FakePeople(job["id"], url)
        page.route(re.compile(rf".*/api/jobs/{fake.id}(/.*)?$"), fake.handle)
        group = crowd(("done", "failed", "done"), step="done", current=None)
        first, _, third = group["people"]
        first.update(fingers=[1, 1], face=.66, files=[*first["files"], "p1-face"])
        third.update(fingers=[.999, .5], face=0)
        fake.override = crowd_view(group, state="done")
        page.reload()
        wait(page, "#group-table")
        shares, faces = page.locator("#group-table small"), page.locator("#group-table button[data-file$='-face']")
        expect(shares).to_have_text(
            ["손가락 왼손 100%, 오른손 100%", "표정 66%", "손가락 왼손 99%, 오른손 50%", "표정 0%"] if ko else
            ["Fingers: left 100%, right 100%", "Face 66%", "Fingers: left 99%, right 50%", "Face 0%"])
        rest = "못 읽은 구간은 대강의 손 모양으로 채웠어요." if ko else "The rest was filled in with a rough hand shape."
        expect(read).to_have_text(f"{rest} {filled}")
        expect(faces).to_have_count(1)
        all_languages(page, "#results")
        third.update(fingers=[1, 1], face=1, files=[*third["files"], "p3-face"])
        first.update(face=1)
        fake.override = crowd_view(group, state="done")
        page.reload()
        wait(page, "#group-table")
        expect(shares).to_have_count(4)
        expect(read).to_be_hidden()
        # Each row gives the face of its own person, next to their contacts.
        expect(faces).to_have_text(["표정 CSV" if ko else "Face CSV"] * 2)
        for row, n in ((0, 1), (2, 3)):
            save = page.locator("#group-table tbody tr").nth(row).locator("button")
            assert [b.get_attribute("data-file") for b in save.all()] == [
                f"p{n}-{kind}" for kind in ("motion", "inplace", "contacts", "face")]
            with page.expect_download() as event:
                save.last.click()
            assert event.value.suggested_filename == f"춤 연습_person-{n}_face.csv"
            assert event.value.path().read_bytes() == f"Timecode,p{n}-face".encode()
            event.value.delete()
        all_languages(page, "#results")
        # Without fingers nothing is said of either.
        for person in (first, third):
            person.update(fingers=None, face=None, files=person["files"][:3])
        fake.override = crowd_view(group, state="done")
        page.reload()
        wait(page, "#group-table")
        expect(shares).to_have_count(0)
        expect(faces).to_have_count(0)
        expect(read).to_be_hidden()

        assert not errors, errors
        print("Fingers and the face are asked for, waited for and told about", width, flush=True)
    except Exception:
        print("At failure", width, page.locator("body").inner_text()[:900], errors, flush=True)
        raise
    finally:
        backend.people = EVERYWHERE
        backend.hold.clear()
        backend.posing.clear()
        backend.reading.clear()
        leave(context)


def main():
    with tempfile.TemporaryDirectory(prefix="stage-") as name, \
            patch.dict(os.environ, dict(TEMP=name, TMP=name, VTA_HOME=name, VTA_JOBS_DIR=name)):
        root = Path(name)
        movie = root / "pattern.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=192x108:r=30:d=6", "-c:v", "libx264",
               "-threads", "2", str(movie))
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--disable-gpu", "--disable-background-networking"],
                                                 downloads_path=name)
            try:
                free, apps = [30 * paths.GIB], []
                with local_server(root / "space", movie, ScreenBackend(), free=free) as url:
                    for width in (1440, 390):
                        check_space(browser, url, movie, free, width)
                backend = ScreenBackend()
                with local_server(root / "waiting", movie, backend, apps=apps) as url:
                    check_waiting(browser, url, movie, backend, apps[-1])
                    check_busy_picture(browser, url, movie, backend)
                    check_status_reads(browser, url, movie, backend, apps[-1])
                    check_hang(browser, url, movie, backend, apps[-1])
                    check_running(browser, url, movie, backend)
                    check_failure(browser, url, movie, backend)
                backend = ScreenBackend()
                with local_server(root / "opened", movie, backend) as url:
                    check_late(browser, url, movie)
                    check_tabs(browser, url, movie, backend)
                    check_range(browser, url, movie, backend)
                    check_long(browser, url, movie)
                    check_older(browser, url, movie)
                backend = ScreenBackend()
                with local_server(root / "running", movie, backend) as url:
                    check_states(browser, url, movie)
                    check_still(browser, url, movie)
                    for width in (1440, 390):
                        check_next(browser, url, movie, backend, width)
                    check_notes(browser, url, movie, backend)
                    check_deleted_elsewhere(browser, url, movie, backend)
                    check_deleted_result(browser, url, movie, backend)
                backend = ScreenBackend()
                with local_server(root / "jobs", movie, backend) as url:
                    for width in (1440, 390):
                        check_locales(browser, url, width)
                        workflow(browser, url, movie, backend, width)
                backend = ScreenBackend()
                with local_server(root / "ask", movie, backend) as url:
                    for width in (1440, 390):
                        check_ask(browser, url, movie, backend, width)
                backend = ScreenBackend()
                with local_server(root / "fingers", movie, backend) as url:
                    for width in (1440, 390):
                        check_fingers(browser, url, movie, backend, width)
                with local_server(root / "people", movie, ScreenBackend()) as url:
                    for width in (1440, 390):
                        check_people(browser, url, movie, width)
                backend = ScreenBackend()
                with local_server(root / "mac", movie, backend, status=MAC) as url:
                    for width in (1440, 390):
                        check_mac(browser, url, movie, backend, width)
                with local_server(root / "local", movie, None) as url:
                    check_drop(browser, url, movie)
                    check_unreachable(browser, url)
                with local_server(root / "copy", movie, ScreenBackend(), apps=apps) as url:
                    check_copy(browser, url, movie, apps[-1])
                backend = ScreenBackend()
                with local_server(root / "first", movie, backend) as url:
                    check_film(browser, url, movie, backend)
                    check_latest(browser, url, movie, backend)
                    check_example(browser, url, movie)
                    check_paste(browser, url, movie, backend)
                backend = ScreenBackend()
                with local_server(root / "stopped", movie, backend, apps=apps) as url:
                    check_stopped(browser, url, movie, backend, apps[-1])
            finally:
                browser.close()


if __name__ == "__main__":
    main()
