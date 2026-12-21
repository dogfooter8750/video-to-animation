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
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion import paths, server, sessions, transfer
from motion.models import atomic_json, digest
from motion.tool_paths import find_media_tool
from test_sessions import FakeBackend


def ffmpeg(*args):
    subprocess.run([find_media_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", *args],
                   check=True, timeout=20, env=paths.child_env())


class ScreenBackend(FakeBackend):
    def __init__(self):
        super().__init__(expected=None)
        self.fail_once = False
        self.points = []

    def process(self, stage, folder, run, selection, progress, cancel):
        if stage == "track":
            self.points.append(selection)
            if self.fail_once:
                self.fail_once = False
                raise sessions.TrackingIssue("occluded", 12)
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
            assert item.suggested_filename == key + (".json" if key == "contacts" else ".fbx")
            data = item.path().read_bytes()
            assert data == b"[]" if key == "contacts" else data.startswith(b"Kaydara")
            item.delete()

        page.reload()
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

            page.reload()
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
            page.reload()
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


def check_drop(browser, url, movie):
    context, page, errors, _ = open_page(browser, url, 390, "ja-JP")
    page.evaluate("""(encoded)=>{
        const t = new DataTransfer();
        t.items.add(new File([Uint8Array.from(atob(encoded), c=>c.charCodeAt(0))],
          'movie.mp4', {type:'video/mp4'}));
        document.querySelector('#drop').dispatchEvent(new DragEvent('drop',{dataTransfer:t}));
    }""", base64.b64encode(movie.read_bytes()).decode("ascii"))
    wait(page, "#target")
    page.click("#target")
    wait(page, "#unavailable")
    assert page.locator("#convert").is_disabled()
    assert page.locator("#pins .pin").count() == 1
    assert not errors, errors
    context.close()
    print("Drop, pointer selection and missing backend", flush=True)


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
                backend = ScreenBackend()
                with local_server(root / "jobs", movie, backend) as url:
                    for width in (1440, 390):
                        check_locales(browser, url, width)
                        workflow(browser, url, movie, backend, width)
                with local_server(root / "local", movie, None) as url:
                    check_drop(browser, url, movie)
            finally:
                browser.close()


if __name__ == "__main__":
    main()
