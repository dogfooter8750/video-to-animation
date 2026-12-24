# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Run with Python, pytest, Playwright, Chromium and FFmpeg already available.

Only loopback, an isolated temporary workspace, a generated test pattern and
the HTTP tests' FakeBackend are used. No capture or model is needed.
"""
from contextlib import contextmanager
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion import names, paths, server, sessions, transfer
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
            atomic_json(folder / "verified.json", report)
            progress(2, 2, "preview")
        elif stage == "preview" and not cancel.is_set():
            report = sessions.read(folder, "verified.json")
            assert run == report["run"]
            (folder / "compare.mp4").write_bytes((folder / "sticks.mp4").read_bytes())
            report.update(preview="rendered", side=digest(folder / "side.mp4"))
            atomic_json(folder / "verified.json", report)
            progress(2, 2, "preview")


@contextmanager
def local_server(root, movie, backend, free=None, apps=None):
    status = {"os": "windows", "gpu": {}, "ram": 16, "work_gib": 25, "required_gib": 16,
              "models": {}, "checks": {"models":False, "ffmpeg":True, "cuda_body":None}}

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


def layout(page, panel):
    wait(page, panel)
    problems = page.evaluate("""() => {
      const tooWide = document.documentElement.scrollWidth > innerWidth;
      const controls = [...document.querySelectorAll('button, .mix, .control, .top, .deck, .start-box, .tag, .alert')];
      const errors = controls.filter(el=>el.clientWidth && (el.scrollWidth>el.clientWidth+2 ||
        el.scrollHeight>el.clientHeight+2 || el.getBoundingClientRect().right>innerWidth+1));
      const visible = document.body.innerText;
      if (tooWide || /undefined|\\{\\w+\\}|\\bneeds_user\\b|\\bself_shot\\b/.test(visible)) errors.push(document.body);
      return errors.map(el=>[el.id || el.className,el.scrollWidth-el.clientWidth,el.scrollHeight-el.clientHeight]);
    }""")
    assert not problems, (panel, page.viewport_size, page.locator("html").get_attribute("lang"), problems)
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
    page.goto(url)
    layout(page, "#opening")
    elapsed = page.evaluate("performance.now()")
    assert elapsed < 5000, elapsed
    assert page.evaluate("""['pick','link','fetchLink','sample'].every(id=>{
        const r=document.getElementById(id).getBoundingClientRect();
        return r.width>0 && r.height>0 && r.bottom<=innerHeight && r.top>=0;
    })""")
    assert page.locator("footer a[href='/source.zip']").is_visible()
    assert page.locator("footer a[href^='https://github.com/']").is_visible()
    for name in ("NOTICE", "LICENSES/Apache-2.0.txt"):
        link = page.locator(f"footer a[href='/{name}']")
        assert link.is_visible()
        response = context.request.get(link.evaluate("a => a.href"))
        assert response.status == 200 and response.body() == (paths.ROOT / name).read_bytes()
    return context, page, errors, elapsed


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
        assert page.locator("#demo svg").count() == 2
        assert page.locator("#downloads").is_hidden()
        page.click("#sync")
        expect(page.locator("#seek")).not_to_have_value("0")
        page.click("#sync")
        page.click("#home")
    assert not errors, errors
    context.close()
    print("Four languages, diagnostics and sample", width, round(elapsed), "ms", flush=True)


def all_languages(page, panel):
    before = page.input_value("#lang")
    for code in ["ja", "zh-Hant", "ko", "en", before]:
        page.select_option("#lang", code)
        layout(page, panel)


def workflow(browser, url, movie, backend, width):
    context, page, errors, elapsed = open_page(browser, url, width, "ko-KR" if width > 700 else "en-US")
    backend.hold.set()
    backend.entered.clear()
    try:
        if width > 700:
            with page.expect_file_chooser() as choice:
                press(page, "#pick")
            choice.value.set_files(str(movie))
        else:
            tab(page, "#link")
            page.keyboard.insert_text("https://example.org/movie")
            press(page, "#fetchLink")
        wait(page, "#target")
        assert page.input_value("#to") == "5"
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
        expect(page.locator("#meter")).to_have_js_property("value", 1)
        all_languages(page, "#progress")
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
        wait(page, "#cut:enabled")
        expect(page.locator("#to")).to_be_focused()
        assert float(page.input_value("#to")) == .4
        press(page, "#cut")
        wait(page, "#target")
        assert page.locator("#seek").get_attribute("max") == "11"
        press(page, "#target")
        press(page, "#convert")
        wait(page, "#kind:enabled")
        assert page.locator("#right-tag").is_visible()
        assert page.locator("#warning").is_enabled()
        assert page.locator("#downloads button:disabled").count() == 3
        wait(page, "#render:enabled")
        assert page.locator("#side").is_hidden()
        press(page, "#review-count")
        wait(page, "#review-list button")
        assert page.locator("#review-list button").count() == 2
        press(page, "#review-list button:first-child")
        assert page.input_value("#seek") == "5"
        all_languages(page, "#results")
        press(page, "#review-count")
        calls = len(backend.calls)
        press(page, "#render")
        wait(page, "#side")
        # The view can appear while the preview is still loading and input is busy.
        wait(page, "#kind:enabled")
        assert backend.calls[calls:] == ["preview"]
        assert page.locator("#render").is_hidden()
        all_languages(page, "#results")
        press(page, "#side")
        wait(page, "#side[aria-pressed=true]")
        assert page.locator("#right-tag").is_hidden()
        all_languages(page, "#results")
        wait(page, "#kind:enabled")
        press(page, "#side")
        wait(page, "#side[aria-pressed=false]")
        wait(page, "#kind:enabled")
        press(page, "#keys")
        wait(page, "#frames button")
        press(page, "#frames button")
        press(page, "#warning")
        assert page.input_value("#seek") == "3"
        press(page, "#sync")
        expect(page.locator("#seek")).not_to_have_value("3")
        press(page, "#kind", "ArrowDown")
        wait(page, "#confirmed:enabled")
        press(page, "#confirmed", "Space")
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
        wait(page, "#motion:enabled")
        press(page, "#confirmed", "Space")
        wait(page, "#confirmed:enabled")
        assert page.locator("#downloads button:disabled").count() == 3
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
    page.set_input_files("#file", str(movie))
    wait(page, "#target")
    expect(page.locator("#target")).to_be_focused()


def check_late(browser, url, movie):
    """The picture starts 1.1 seconds after the sound. The first range is its first five seconds, not a still picture."""
    late = movie.with_name("late.mp4")
    ffmpeg("-itsoffset", "1.1", "-i", str(movie), "-f", "lavfi", "-i", "sine=d=7", "-map", "0:v", "-map", "1:a",
           "-c:v", "copy", "-c:a", "aac", str(late))
    context, page, errors, _ = open_page(browser, url, 390, "ko-KR")
    pick_file(page, late)
    start, end = (float(page.locator(box).input_value()) for box in ("#from", "#to"))
    assert 1.1 <= start < 1.2 and abs(end - start - 5) < .001, (start, end)
    layout(page, "#selection")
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
        wait(page, "#kind:enabled")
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
            page.click("#resume")
            wait(page, "#stop:enabled")
            assert backend.calls[calls:] == ["track"]

            # A job finishing behind the open history list locks its rows too.
            page.click("#recent")
            row = page.locator("#jobs .row button:first-child").first
            expect(row).to_be_enabled()
            gate.clear()
            backend.hold.clear()
            expect(row).to_be_disabled()
            gate.set()
            expect(row).to_be_enabled()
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
                loading.set()
                wait(page, "#kind:enabled")
        assert not errors, errors
        print("Buttons wait for the running action", flush=True)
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
            layout(page, "#progress")
            expect(page.locator("#error")).to_be_hidden()
            assert failures[0] == 0
            backend.hold.clear()
            wait(page, "#kind:enabled")
        print("A failed status read is retried without a false error", flush=True)
    finally:
        backend.hold.clear()
        context.close()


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
        wait(first, "#kind:enabled")
        second.click("#convert")
        wait(second, "#kind:enabled")
        expect(second.locator("#error")).to_be_hidden()

        second.click("#person-step")
        second.click("#target")
        expect(second.locator("#pins .pin")).to_have_count(1)
        first.click("#range-step")
        first.fill("#to", "3")
        first.press("#to", "Tab")
        with patch.object(sessions, "prepare", lambda root, opts, limits, cancel: cancel.wait(40)):
            first.click("#cut")
            first.click("#stop")
            wait(first, "#resume:enabled")
        second.click("#find")
        wait(second, "#resume:enabled")
        expect(second.locator("#error")).to_be_hidden()
        layout(second, "#recover")
        # The old clip and the person picked on it are gone. Going on cuts the range the first tab has chosen.
        assert second.locator("#video").get_attribute("src") is None
        expect(second.locator("#target")).to_be_hidden()
        second.click("#resume")
        wait(second, "#target")
        expect(second.locator("#to")).to_have_value("3")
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
    encoded = base64.b64encode(movie.read_bytes()).decode("ascii")
    # Anywhere on the first screen takes the file, not only the dashed box.
    assert page.evaluate(DROP, [encoded, "footer"])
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
    wait(page, "#target")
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
            expect(page.locator("#target")).to_be_hidden()
            wait(page, "#target")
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
        wait(page, "#target")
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
        context.close()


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


def crowd_view(group, **changes):
    state = changes.pop("state", "running")
    files = [name for person in group["people"] for name in person["files"]]
    if state == "done":
        files += ["stage", "all"]
    return {"state": state, "stage": "convert", "phase": "convert", "done": 5, "total": 12, "error": None, "issue": None,
            "files": files if state == "done" else [], "views": ["compare"] if state == "done" else [],
            "group": group, "warnings": [], **changes}


class FakePeople:
    """The multi-person calls as the contract describes them. Everything else passes to the real server."""

    def __init__(self, job_id, origin):
        self.id, self.origin = job_id, origin
        self.override, self.after_select, self.after_retry = None, None, None
        self.calls, self.found = [], FOUND

    def real(self, route):
        return route.fetch(url=f"{self.origin}api/jobs/{self.id}", method="GET").json()

    def merged(self, route):
        return {**self.real(route), **(self.override or {})}

    def handle(self, route, request):
        tail = request.url.split(self.id, 1)[1].split("?")[0].lstrip("/")
        body = request.post_data_json if request.method == "POST" else None
        if request.method == "GET" and tail == "":
            return route.fulfill(json=self.merged(route)) if self.override else route.fallback()
        if tail.startswith("files/"):
            name = tail[6:]
            self.calls.append(("file", name))
            data = b"PK-zip" if name == "all" else b"[]" if name.endswith("contacts") else b"Kaydara FBX Binary " + name.encode()
            shown = {"all": "people.zip", "stage": "stage.fbx", "p1-motion": "person-1_motion.fbx",
                     "p3-contacts": "person-3_contacts.json"}.get(name, name)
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
        elif tail == "rights":
            self.override = {**(self.override or {}), "confirmed": body["confirmed"], "kind": body["kind"]}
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
        expect(page.locator("#video")).to_be_visible()
        expect(page.locator("#buffer")).to_be_hidden()

        # A reload keeps the job and the chosen language.
        page.select_option("#lang", "ja")
        page.reload()
        wait(page, "#stop:enabled")
        expect(page.locator("#lang")).to_have_value("ja")
        expect(page.locator("#video")).to_be_visible()
        page.select_option("#lang", "ko")

        page.goto(url)
        wait(page, "#opening")
        page.click("#recent")
        picture = page.locator("#jobs .row img").first
        expect(picture).to_be_visible()
        expect(picture).to_have_js_property("naturalWidth", 160)        # the server's small picture arrived
        layout(page, "#history")
        page.click("#jobs .row button:first-child")
        wait(page, "#stop:enabled")
        expect(page.locator("#video")).to_be_visible()
        expect(page.locator("#buffer")).to_be_hidden()
        page.click("#stop")
        wait(page, "#resume:enabled")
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
        name, body = fake.calls[-1]
        assert name == "select" and set(body) == {"frame", "point", "exclude"} and body["exclude"] == [], body
        assert abs(body["point"][0] - .3) < .02 and abs(body["point"][1] - .5) < .02
        spot(page, .7, .5)
        fake.after_select = crowd_view(crowd())
        page.click("#convert")
        wait(page, "#people-list")
        name, body = fake.calls[-1]
        assert name == "select" and set(body) == {"frame", "points"} and len(body["points"]) == 2, body

        # Progress: "3 of 5" style heading, one row per person, and the step list.
        fake.override = crowd_view(crowd(("done", "running", "waiting")))
        expect(page.locator("#title")).to_have_text("3명 중 2번째를 변환하고 있어요" if ko else "Converting person 2 of 3")
        expect(page.locator("#people-list li")).to_have_count(3)
        expect(page.locator("#people-list li.running progress")).to_have_js_property("value", 5)
        expect(page.locator("#people-list li.done")).to_have_count(1)
        expect(page.locator("#people-alert")).to_be_hidden()
        expect(page.locator("#phases li[aria-current]")).to_have_text("한 명씩 변환" if ko else "Convert one by one")
        assert page.locator("#phases li").count() == 4
        all_languages(page, "#progress")

        # Until the first frame of a stage the screen says that the model is loading, for one person at a time and
        # for the stage that numbers everyone.
        loading = "모델을 불러오고 있어요. 처음에는 몇 분 걸릴 수 있어요." if ko else \
            "Loading the model. The first time can take a few minutes."
        for view in (crowd_view(crowd(("done", "running", "waiting")), done=0),
                     crowd_view(crowd(("waiting",) * 3, step="people", current=None),
                                stage="track", phase="people", done=0, total=0)):
            fake.override = view
            expect(page.locator("#amount")).to_have_text(loading)
            expect(page.locator("#people-list")).not_to_contain_text("0 /")
        fake.override = crowd_view(crowd(("done", "running", "waiting")))
        expect(page.locator("#amount")).to_have_text("5 / 12장" if ko else "5 / 12 frames")

        # One person fails: the alert names the person and the reason at once while the others go on.
        fake.override = crowd_view(crowd(("done", "failed", "running"), current=3))
        wait(page, "#people-alert")
        expect(page.locator("#people-alert")).to_contain_text("2")
        expect(page.locator("#people-alert")).to_contain_text("12" if ko else "Frame 12")
        expect(page.locator("#people-list li.failed")).to_have_count(1)
        expect(page.locator("#title")).to_have_text("3명 중 3번째를 변환하고 있어요" if ko else "Converting person 3 of 3")
        assert page.locator("#stop").is_enabled()
        all_languages(page, "#progress")

        # A click that found nobody is named as such on that person's row, without a frame number.
        group = crowd(("done", "failed", "running"), current=3)
        group["people"][1]["error"] = "nobody"
        fake.override = crowd_view(group)
        expect(page.locator("#people-list li.failed .note")).to_have_text(
            "실패 · 누른 자리에서 사람을 찾지 못했어요. 사람 몸 가운데를 다시 눌러 주세요." if ko else
            "Failed · No person was found where you clicked. Click the middle of the person's body again.")

        # Done with one failure: table, review list, stage tag, downloads behind the rights check.
        group = crowd(("done", "failed", "done"), step="done", current=None, warnings=WARNINGS)
        fake.override = crowd_view(group, state="done")
        wait(page, "#group-table")
        expect(page.locator("#group-table tbody tr")).to_have_count(3)
        expect(page.locator("#group-table tr .bad")).to_have_count(1)
        expect(page.locator("#title")).to_have_text("3명 중 2명을 변환했어요" if ko else "Converted 2 of 3 people")
        expect(page.locator("#right-tag")).to_have_text("무대 · 마네킹 2명" if ko else "Stage · 2 mannequins")
        expect(page.locator("#retry-people")).to_be_visible()
        expect(page.locator("#download-all")).to_be_disabled()
        assert page.locator("#downloads").is_hidden()
        assert page.locator("#review-list button").count() == 2
        page.locator("#review-list button").first.dispatch_event("click")
        assert page.input_value("#seek") == "1"
        all_languages(page, "#results")
        page.select_option("#kind", "self_shot")
        wait(page, "#confirmed:enabled")
        page.check("#confirmed")
        wait(page, "#download-all:enabled")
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
        fake.after_retry = {**crowd_view(crowd(("done", "running", "done"), current=2)), "confirmed": True}
        page.click("#retry-people")
        assert fake.calls[-1] == ("retry", {})
        expect(page.locator("#title")).to_have_text("3명 중 2번째를 변환하고 있어요" if ko else "Converting person 2 of 3")
        fake.override = {**crowd_view(crowd(("done", "done", "done"), step="done", current=None, warnings=WARNINGS),
                                      state="done"), "confirmed": True, "kind": "self_shot"}
        wait(page, "#group-table")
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
        context.close()


def check_unreachable(browser, url):
    """An address whose site cannot be reached is not told to use HTTPS."""
    context, page, errors, _ = open_page(browser, url, 1440, "ko-KR")
    try:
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
        page.locator("#kind:enabled").wait_for(state="visible", timeout=35000)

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
        converted()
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
        context.close()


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
                    check_status_reads(browser, url, movie, backend, apps[-1])
                    check_running(browser, url, movie, backend)
                    check_failure(browser, url, movie, backend)
                backend = ScreenBackend()
                with local_server(root / "opened", movie, backend) as url:
                    check_late(browser, url, movie)
                    check_tabs(browser, url, movie, backend)
                backend = ScreenBackend()
                with local_server(root / "jobs", movie, backend) as url:
                    for width in (1440, 390):
                        check_locales(browser, url, width)
                        workflow(browser, url, movie, backend, width)
                backend = ScreenBackend()
                with local_server(root / "ask", movie, backend) as url:
                    for width in (1440, 390):
                        check_ask(browser, url, movie, backend, width)
                with local_server(root / "people", movie, ScreenBackend()) as url:
                    for width in (1440, 390):
                        check_people(browser, url, movie, width)
                with local_server(root / "local", movie, None) as url:
                    check_drop(browser, url, movie)
                    check_unreachable(browser, url)
                with local_server(root / "copy", movie, ScreenBackend(), apps=apps) as url:
                    check_copy(browser, url, movie, apps[-1])
                backend = ScreenBackend()
                with local_server(root / "stopped", movie, backend, apps=apps) as url:
                    check_stopped(browser, url, movie, backend, apps[-1])
            finally:
                browser.close()


if __name__ == "__main__":
    main()
