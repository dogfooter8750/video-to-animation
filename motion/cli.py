# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 dogfooter and contributors
# AGPL section 7(b) attribution applies. See NOTICE.
# AGPL section 7 additional permission for specified Meta components. See NOTICE.
"""Small standard-library launcher usable before the environments exist."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import webbrowser

from . import models
from .doctor import ADVISORY, diagnostics
from .paths import GIB, ROOT, AlreadyRunning, home, say
from .setup import setup

MESSAGES = {
    "login": ("Hugging Face에서 hf auth login 명령으로 본인 계정에 로그인해 주세요.",
              "Log in to your own Hugging Face account with the command hf auth login."),
    "access": ("모델 접근 권한이 없어요. Hugging Face에서 승인 여부와 읽기 권한을 확인한 뒤 다시 실행해 주세요.",
               "You don't have access to the model. Check your approval and read permission on Hugging Face, "
               "then run this again."),
    "network": ("다운로드 서버에 연결할 수 없어요. 인터넷 연결을 확인한 뒤 다시 실행해 주세요.",
                "Could not reach the download server. Check your internet connection and run this again."),
    "redirect": ("안전한 다운로드 주소를 확인하지 못했어요. 배포판을 확인해 주세요.",
                 "Could not confirm a safe download address. Check that you have an official copy of this tool."),
    "source": ("고정한 소스와 받은 파일이 달라요. 배포판과 출처를 확인해 주세요.",
               "A downloaded file does not match the pinned source. Check your copy and where it came from."),
    "disk": ("저장 공간이 부족해요. 공간을 확보하거나 VTA_HOME을 다른 드라이브로 지정해 주세요.",
             "Not enough free space. Free some up, or set VTA_HOME to a folder on another drive."),
    "damaged": ("파일 크기나 SHA-256이 맞지 않아요. models 명령으로 해당 파일만 다시 받아 주세요.",
                "A file has the wrong size or SHA-256. Run the models command to download only that file again."),
    "missing": ("아직 받지 않은 파일이 있어요. models 명령으로 준비해 주세요.",
                "Some files have not been downloaded yet. Run the models command."),
    "setup": ("자세 추정 환경이 없어요. setup 명령을 실행해 주세요.",
              "The pose estimation environment is missing. Run the setup command."),
    "gles": ("MediaPipe에 필요한 libGLESv2.so.2를 불러올 수 없어요. Ubuntu에서는 libgles2를 설치한 뒤 다시 실행해 주세요.",
             "MediaPipe cannot load libGLESv2.so.2. On Ubuntu, install libgles2 and run this again."),
    "rig": ("인체 골격을 읽지 못했어요. doctor 명령으로 설치 상태를 확인해 주세요.",
            "Could not read the body skeleton. Run the doctor command to check the installation."),
    "rig_count": ("모델 출력과 관절표의 관절 수가 맞지 않아요. 모델과 관절표가 모두 관절 127개를 쓰는 버전인지 확인해 주세요.",
                  "The model output and the joint table have different joint counts. Use versions of both "
                  "with 127 joints."),
    "face": ("인체 모델의 얼굴을 읽지 못했어요. doctor 명령으로 설치 상태를 확인해 주세요.",
             "Could not read the face of the body model. Run the doctor command to check the installation."),
    "uv": ("uv를 설치한 뒤 다시 실행해 주세요.", "Install uv, then run this again."),
    "platform": ("Windows 11 x64, Linux x86-64 또는 애플 칩 맥에서 실행해 주세요.",
                 "Run this on Windows 11 x64, Linux x86-64 or a Mac with Apple silicon."),
    "intel": ("이 맥에는 인텔 칩이 들어 있어요. 애플 칩(M1 이상)이 든 맥에서 실행해 주세요.",
              "This Mac has an Intel processor. Run this on a Mac with Apple silicon (M1 or later)."),
    "rosetta": ("Rosetta로 실행되고 있어요. Rosetta를 끈 터미널에서 애플 칩용 uv를 설치한 뒤 다시 실행해 주세요.",
                "This is running under Rosetta. Install uv for Apple silicon in a terminal that does not use Rosetta, "
                "then run this again."),
    "macos": ("macOS 15 이상으로 업데이트한 뒤 다시 실행해 주세요.", "Update to macOS 15 or later, then run this again."),
    "python": ("설치된 Python이 애플 칩용이 아니에요. 위에 나온 폴더를 지운 뒤 setup 명령을 다시 실행해 주세요.",
               "The installed Python is not for Apple silicon. Delete every folder listed above, "
               "then run the setup command again."),
    "home": ("VTA_HOME을 저장소 밖의 개인 폴더로 지정해 주세요.",
             "Set VTA_HOME to a personal folder outside this repository."),
}

def show_status(status):
    copy = json.loads((ROOT / "web" / "copy.json").read_text(encoding="utf-8"))[say("ko", "en")]
    gpu = status["gpu"]
    if gpu and "macos" in gpu:
        print(f"{gpu['name']} · macOS {gpu['macos']}")
    elif gpu:
        print(f"{gpu['name']} · driver {gpu['driver']} · CC {gpu['capability']} · "
              f"VRAM {gpu['free']} / {gpu['vram']} MiB")
    print(say(f"RAM {status['ram']} GiB · 작업용 여유 {status['work_gib']} / 필요 {status['required_gib']} GiB",
              f"RAM {status['ram']} GiB · free for jobs {status['work_gib']} / needed {status['required_gib']} GiB"))
    print(say(f"모델 폴더 여유 {status['cache_gib']} GiB · 임시 폴더 여유 {status['temp_gib']} GiB",
              f"Free in the model folder {status['cache_gib']} GiB · in the temporary folder {status['temp_gib']} GiB"))
    for key, value in status["checks"].items():
        print(f"  {copy['names'][key]}  {copy['pass'] if value else copy['skip'] if value is None else copy['help'][key]}")
    if status["access"] in MESSAGES:
        print(say(*MESSAGES[status["access"]]))
    for key, value in status["models"].items():
        if value != "ready":
            print(f"  {key}  {say(*MESSAGES[value])}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="video-to-animation", allow_abbrev=False)
    sub = parser.add_subparsers(required=True, dest="command")
    install = sub.add_parser("setup")
    install.add_argument("--ui-only", action="store_true")
    install.add_argument("--test", action="store_true")
    install.add_argument("--dry-run", action="store_true")
    get = sub.add_parser("models")
    access = get.add_mutually_exclusive_group()
    access.add_argument("--offline", action="store_true")
    access.add_argument("--check-access", action="store_true")
    get.add_argument("--public-only", action="store_true")
    check = sub.add_parser("doctor")
    check.add_argument("--json", action="store_true")
    check.add_argument("--quick", action="store_true")
    check.add_argument("--frames", type=int, default=600)
    launch = sub.add_parser("start")
    launch.add_argument("--no-browser", action="store_true")
    launch.add_argument("--experimental-gpu", action="store_true")
    args = parser.parse_args(argv)
    try:
        if home().resolve().is_relative_to(ROOT):
            raise models.PreparationError("home")
        if args.command == "setup":
            setup(ui_only=args.ui_only, test=args.test, dry_run=args.dry_run)
        elif args.command == "models":
            if args.check_access:
                if args.public_only:
                    parser.error("--public-only and --check-access are mutually exclusive")
                models.check_access()
                print(say("SAM 3D Body 다운로드 권한을 확인했어요.", "Download access to SAM 3D Body is confirmed."))
                return 0
            def show_space(current):
                size = f"{models.bytes_needed(current)/GIB:.2f} GiB"
                print(say(f"모델과 소스 준비에 필요한 추가 공간  {size}", f"Extra space needed for models and sources  {size}"))
            status = models.prepare(offline=args.offline, public_only=args.public_only, on_inventory=show_space)
            for key, value in status.items():
                print(f"  {key}  {say(*MESSAGES.get(value, ('확인 완료', 'Checked')))}")
            if not all(value == "ready" for value in status.values()):
                return 2
        elif args.command == "doctor":
            if not 1 <= args.frames <= 600:
                parser.error("1 <= --frames <= 600")
            status = diagnostics(deep=not args.quick, frames=args.frames)
            if args.json:
                print(json.dumps(status, ensure_ascii=True, allow_nan=False))
            else:
                show_status(status)
            return 0 if all(v is not False for k, v in status["checks"].items() if k not in ADVISORY) else 2
        elif args.command == "start":
            from .server import start
            # Lock at launch only if not even one frame fits. Each job checks its own length.
            def reading():
                print(say("모델 파일을 확인하고 있어요. 디스크가 느리면 몇 분 걸릴 수 있어요.",
                          "Checking the model files. On a slow disk this can take a few minutes."), flush=True)
            start(diagnostics(frames=1, quick_models=True, on_hash=reading), launch=not args.no_browser,
                  experimental=args.experimental_gpu)
        return 0
    except models.PreparationError as exc:
        message = say(*MESSAGES.get(str(exc), ("준비를 끝내지 못했어요.", "Could not finish the preparation.")))
    except subprocess.SubprocessError:
        message = say("설치 또는 실행 검사를 마치지 못했어요. 패키지와 외부 도구를 확인해 주세요.",
                      "The install or run check did not finish. Check the packages and external tools.")
    except AlreadyRunning as exc:
        if exc.address:
            print(say("이미 켜져 있어요. 이 주소를 여세요: ", "It is already running. Open this address: ") + exc.address)
            if not args.no_browser:
                webbrowser.open(exc.address)
            return 0
        message = say("이미 켜져 있어요. 켜 둔 터미널에 나온 주소를 여세요.",
                      "It is already running. Open the address shown in the terminal where you started it.")
    except (OSError, ValueError):
        message = say("파일을 읽거나 쓸 수 없어요. 저장 공간과 폴더 권한을 확인해 주세요.",
                      "Could not read or write a file. Check the free space and folder permissions.")
    except KeyboardInterrupt:
        return 130
    print(message, file=sys.stderr)
    return 2
