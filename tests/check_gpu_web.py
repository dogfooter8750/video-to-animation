# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Opt-in full GPU test using only the bundled mannequin's procedural motion."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion import paths, server, sessions
from motion.doctor import diagnostics
from motion.models import digest
from motion.tool_paths import find_media_tool
from motion.web_media import read


def render(root):
    movie = root / "wave.mp4"
    with tempfile.TemporaryDirectory(dir=root) as folder:
        for tool, timeout, args in (
            ("blender", 420, ["-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                              "--python", paths.ROOT / "blender/test_motion.py", "--", folder]),
            ("ffmpeg", 60, ["-nostdin", "-v", "error", "-framerate", "30", "-i", Path(folder) / "%05d.png",
                            "-c:v", "libx264", "-threads", "3", "-crf", "14", "-pix_fmt", "yuv420p", movie]),
        ):
            subprocess.run([find_media_tool(tool), *args], check=True, timeout=timeout, env=paths.child_env(),
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    return movie


def workflow(browser, app, movie, root):
    url = "http://" + app.address + "/"
    errors = []
    page = browser.new_page(viewport={"width": 1440, "height": 920}, locale="ko-KR")
    page.set_default_timeout(30000)
    page.on("pageerror", lambda _: errors.append("script"))
    page.on("request", lambda req: errors.append("external") if not req.url.startswith((url, "blob:" + url)) else None)
    page.goto(url)
    start = time.monotonic()
    page.set_input_files("#file", movie)
    page.wait_for_selector("#range:visible")
    assert [float(page.get_attribute(hand, "aria-valuenow")) for hand in ("#range-start", "#range-end")] == [0, 3]
    page.click("#choose-people")
    page.wait_for_selector("#target:visible")
    assert page.locator("#seek").get_attribute("max") == "89"
    target = page.locator("#target")
    box = target.bounding_box()
    target.click(position={"x": box["width"] * .5, "y": box["height"] * .365})
    assert page.locator("#pins .pin").count() == 1
    selected = time.monotonic()
    page.click("#convert")
    page.wait_for_selector("#waiting:visible")
    (folder,) = [p for p in app.sessions.jobs.iterdir() if p.is_dir()]
    print("Selected", read(folder, "session.json")["selection"], round(selected - start, 3), flush=True)
    page.wait_for_selector("#look:visible, #recover:visible", timeout=7_200_000)
    session = read(folder, "session.json")
    print("Conversion", session["state"], round(time.monotonic() - selected, 3), flush=True)
    print(read(folder, "timings.json")["stages"], flush=True)
    assert session["state"] == "done", session.get("error")
    page.click("#look")
    page.wait_for_selector("#kind:enabled:visible")
    report = read(folder, "verified.json")
    assert len(report["error_mm"]) == 2 and max(report["error_mm"]) <= 1
    assert page.locator("#right-tag").is_visible()
    assert page.locator("#downloads button:disabled").count() == 3
    page.click("#side")
    page.wait_for_selector("#side[aria-pressed=true]")
    page.wait_for_selector("#kind:enabled")
    page.select_option("#kind", "other")
    page.check("#confirmed")
    for key in ("motion", "inplace", "contacts"):
        with page.expect_download() as event:
            page.click("#" + key)
        item = event.value
        name = sessions.OUTPUTS[key][0]
        assert item.suggested_filename == "wave_" + name
        dest = root / name
        item.save_as(dest)
        assert digest(dest) == report["files"][key] == digest(folder / name)
        if key != "contacts":
            with dest.open("rb") as f:
                assert f.read(7) == b"Kaydara"
        print("Saved", name, dest.stat().st_size, flush=True)
    assert not errors, errors
    print("Upload to final download (s)", round(time.monotonic() - start, 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experimental-gpu", action="store_true")
    args = parser.parse_args()
    status = diagnostics(frames=90)
    backend = server.local_backend(status, experimental=args.experimental_gpu)
    if not backend:
        raise SystemExit("Run doctor first. The local backend could not start.")
    paths.work_root().mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="gpu-check-", dir=paths.work_root()))
    print("Test workspace", root, flush=True)
    movie = render(root)
    print("Input SHA-256", digest(movie), flush=True)
    with server.create_server(status, root=root / "session", backend=backend) as app, sync_playwright() as pw:
        thread = threading.Thread(target=app.serve_forever, args=(.1,), daemon=True)
        thread.start()
        try:
            browser = pw.chromium.launch(args=["--disable-gpu", "--disable-background-networking"],
                                         downloads_path=str(root))
            try:
                workflow(browser, app, movie, root)
            finally:
                browser.close()
        finally:
            app.shutdown()
            thread.join(5)


if __name__ == "__main__":
    main()
