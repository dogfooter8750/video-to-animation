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
from .paths import GIB, ROOT, AlreadyRunning, home
from .setup import setup

MESSAGES = {
    "login": "Hugging Face에서 hf auth login 명령으로 본인 계정에 로그인해 주세요.",
    "access": "모델 접근 권한이 없어요. Hugging Face에서 승인 여부와 읽기 권한을 확인한 뒤 다시 실행해 주세요.",
    "network": "다운로드 서버에 연결할 수 없어요. 인터넷 연결을 확인한 뒤 다시 실행해 주세요.",
    "redirect": "안전한 다운로드 주소를 확인하지 못했어요. 배포판을 확인해 주세요.",
    "source": "고정한 소스와 받은 파일이 달라요. 배포판과 출처를 확인해 주세요.",
    "disk": "저장 공간이 부족해요. 공간을 확보하거나 VTA_HOME을 다른 드라이브로 지정해 주세요.",
    "damaged": "파일 크기나 SHA-256이 맞지 않아요. models 명령으로 해당 파일만 다시 받아 주세요.",
    "missing": "아직 받지 않은 파일이 있어요. models 명령으로 준비해 주세요.",
    "setup": "자세 추정 환경이 없어요. setup 명령을 실행해 주세요.",
    "gles": "MediaPipe에 필요한 libGLESv2.so.2를 불러올 수 없어요. Ubuntu에서는 libgles2를 설치한 뒤 다시 실행해 주세요.",
    "rig": "인체 골격을 읽지 못했어요. doctor 명령으로 설치 상태를 확인해 주세요.",
    "rig_count": "모델 출력과 관절표의 관절 수가 맞지 않아요. 모델과 관절표가 모두 관절 127개를 쓰는 버전인지 확인해 주세요.",
    "uv": "uv를 설치한 뒤 다시 실행해 주세요.",
    "platform": "Windows 11 x64 또는 Linux x86-64에서 실행해 주세요.",
    "home": "VTA_HOME을 저장소 밖의 개인 폴더로 지정해 주세요.",
}


def show_status(status):
    copy = json.loads((ROOT / "web" / "copy.json").read_text(encoding="utf-8"))["ko"]
    gpu = status["gpu"]
    if gpu:
        print(f"{gpu['name']} · driver {gpu['driver']} · CC {gpu['capability']} · "
              f"VRAM {gpu['free']} / {gpu['vram']} MiB")
    print(f"RAM {status['ram']} GiB · 작업용 여유 {status['work_gib']} / 필요 {status['required_gib']} GiB")
    print(f"모델 폴더 여유 {status['cache_gib']} GiB · 임시 폴더 여유 {status['temp_gib']} GiB")
    for key, value in status["checks"].items():
        print(f"  {copy['names'][key]}  {copy['pass'] if value else copy['skip'] if value is None else copy['help'][key]}")
    if status["access"] in MESSAGES:
        print(MESSAGES[status["access"]])
    for key, value in status["models"].items():
        if value != "ready":
            print(f"  {key}  {MESSAGES[value]}")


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
                print("SAM 3D Body 다운로드 권한을 확인했어요.")
                return 0
            def show_space(current):
                print(f"모델과 소스 준비에 필요한 추가 공간  {models.bytes_needed(current)/GIB:.2f} GiB")
            status = models.prepare(offline=args.offline, public_only=args.public_only, on_inventory=show_space)
            for key, value in status.items():
                print(f"  {key}  {MESSAGES.get(value, '확인 완료')}")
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
                print("모델 파일을 확인하고 있어요. 디스크가 느리면 몇 분 걸릴 수 있어요.", flush=True)
            start(diagnostics(frames=1, quick_models=True, on_hash=reading), launch=not args.no_browser,
                  experimental=args.experimental_gpu)
        return 0
    except models.PreparationError as exc:
        message = MESSAGES.get(str(exc), "준비를 끝내지 못했어요.")
    except subprocess.SubprocessError:
        message = "설치 또는 실행 검사를 마치지 못했어요. 패키지와 외부 도구를 확인해 주세요."
    except AlreadyRunning as exc:
        if exc.address:
            print(f"이미 켜져 있어요. 이 주소를 여세요: {exc.address}")
            if not args.no_browser:
                webbrowser.open(exc.address)
            return 0
        message = "이미 켜져 있어요. 켜 둔 터미널에 나온 주소를 여세요."
    except (OSError, ValueError):
        message = "파일을 읽거나 쓸 수 없어요. 저장 공간과 폴더 권한을 확인해 주세요."
    except KeyboardInterrupt:
        return 130
    print(message, file=sys.stderr)
    return 2
