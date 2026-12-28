<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
[English](README.md)

# Video to Animation

영상 속 사람의 움직임을 내 PC에서 휴머노이드 FBX 애니메이션으로 만듭니다.

한 사람이나, 같은 장면의 여러 사람(최대 9명)을 고릅니다. 사람마다 이동 포함 FBX와 제자리 FBX가 나옵니다. 여러 명이면 원래 대형대로 모은 무대 FBX도 함께 나옵니다.

## 결과 영상

왼쪽이 넣은 영상, 오른쪽이 이 도구가 만든 동작을 입힌 기본 마네킹입니다. 그림을 누르면 MP4 파일로 갑니다. 출처와 라이선스는 [CREDITS.md](CREDITS.md)에 적었습니다.

[![트릭킹하는 사람과 같은 동작의 마네킹](docs/media/tricking.webp)](docs/media/tricking.mp4)

### 다섯 명

[![다섯 명의 안무 연습과 다섯 마네킹](docs/media/bigstar-group.webp)](docs/media/bigstar-group.mp4)

원본: ["달빛소나타 안무 연습 영상 - 빅스타"](https://www.youtube.com/watch?v=T4vr8mA4hoY) · Brave Entertainment · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · 소리를 빼고 구간을 잘라 마네킹 영상을 옆에 붙였습니다.

### 그 밖의 액션

원본 영상은 Mixkit에서 받았습니다.

[![흰 배경의 브레이킹과 마네킹](docs/media/breaking-white.webp)](docs/media/breaking-white.mp4)

[![분홍 조명의 브레이킹과 마네킹](docs/media/breaking-pink.webp)](docs/media/breaking-pink.mp4)

[![해변에서 도는 사람과 마네킹](docs/media/beach-flip.webp)](docs/media/beach-flip.mp4)

## 필요한 것

- Windows와 Linux: CUDA 연산 능력 7.5 이상의 NVIDIA 그래픽 카드와 580 이상의 드라이버. 그래픽 메모리는 6 GB 이상을 권장합니다.
- Mac: 애플 칩(M1 이상)과 macOS 15 이상. 인텔 Mac은 지원하지 않습니다.
- RAM 16 GB 이상.
- 여유 저장 공간: 설치에 Windows 약 14 GiB, Linux 약 21 GiB, Mac 약 5 GiB, 모델과 소스에 약 3.8 GiB, 600장 작업에 약 16 GiB와 임시 공간.
- 본인 Hugging Face 계정으로 승인받은 [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3) 접근 권한. 먼저 [모델 이용 조건](THIRD_PARTY_NOTICES.md)을 읽어 주세요.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), [libx264를 포함한 FFmpeg와 ffprobe](https://ffmpeg.org/download.html), [Blender 5.1](https://download.blender.org/release/Blender5.1/). Mac에서는 [Homebrew](https://brew.sh/ko/)의 `brew install uv ffmpeg`로 앞의 두 가지를 설치하고, Blender는 [blender-5.1.2-macos-arm64.dmg](https://download.blender.org/release/Blender5.1/blender-5.1.2-macos-arm64.dmg)를 받아 응용 프로그램 폴더로 옮긴 뒤 한 번 열었다가 닫으세요. 인터넷에서 받은 앱은 처음 열 때 macOS가 열어도 되는지 묻습니다. Homebrew에는 더 새로운 Blender만 있고, `doctor`는 5.1만 통과시킵니다.

GTX 1660 SUPER를 단 Windows 11 x64와 WSL2의 Ubuntu 24.04, NVIDIA L4를 단 Linux 컨테이너에서 시험했습니다. RTX 카드를 단 Windows와 별도 Linux 데스크톱 PC는 시험하지 않았습니다. 이전 빌드에서는 PyTorch의 그래픽 메모리를 4 GiB로 제한한 NVIDIA A10에서도 GPU 단계 두 개가 끝까지 돌았습니다. M3 Pro(18코어 GPU, 메모리 36 GB) MacBook Pro와 macOS 27.2.1에서도 시험했습니다. 이때 Blender 단계는 5.1이 아니라 5.2.2로 돌렸습니다. 다른 칩이나 메모리가 더 적은 Mac은 시험하지 않았습니다.

## 받기

```sh
git clone https://github.com/dogfooter8750/video-to-animation
cd video-to-animation
```

또는 저장소 화면에서 **Code → Download ZIP**을 눌러 받고 압축을 풉니다.

## 설치하고 켜기

첫 설치에는 인터넷이 필요합니다. 소스 폴더에서 터미널을 엽니다.

### Windows PowerShell

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 setup
& "$env:LOCALAPPDATA\video-to-animation\env\body\Scripts\hf.exe" auth login
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 models
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 doctor
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 start
```

### Linux, WSL2, macOS

```sh
sh run.sh setup
"${VTA_HOME:-${XDG_DATA_HOME:-"$HOME/.local/share"}/video-to-animation}/env/body/bin/hf" auth login
sh run.sh models
sh run.sh doctor
sh run.sh start
```

브라우저가 자동으로 열립니다. 끝낼 때는 터미널에서 Ctrl+C를 누릅니다.

모델을 받기 전에 화면만 보려면 `setup --ui-only` 뒤에 `start`를 하고 **예제 열기**를 누릅니다.

코딩 에이전트를 쓴다면 [AGENT_SETUP.md](AGENT_SETUP.md)를 읽게 하세요. 폴더, 로그인, 점검은 [안내서](docs/guide.ko.md)에 있습니다.

## 영상 변환하기

1. **파일 선택**을 누르거나 이용할 권한이 있는 영상을 끌어다 놓습니다. MP4, MOV, WebM, MKV, OGV 파일을 5분, 512 MiB까지 넣을 수 있습니다.
2. 시간 줄의 양쪽 손잡이를 끌어 뽑을 구간을 정하고 **사람 고르기**를 누릅니다. 한 번에 20초 또는 600장까지 변환합니다.
3. 따라갈 사람을 누릅니다. 여러 명을 함께 바꾸려면 더 누릅니다. 누른 자리에서 사람을 찾지 못하면 시작하기 전에 다시 고를지 그대로 변환할지 묻습니다.
4. 먼저 **2초 시험 변환**을 해 보거나 **변환 시작**을 누릅니다. 변환하는 동안 전체 %와 남은 시간이 보입니다.
5. 원본과 결과를 견주고 표시된 장을 확인한 뒤 파일을 저장합니다.

[영상 준비](docs/guide.ko.md#영상-준비)와 [여러 사람 변환](docs/guide.ko.md#여러-사람-변환)에 더 적었습니다.

## 잘 안 되는 것

- 짧게 뛰는 동작은 높이가 눌립니다.
- 빠르게 돌거나, 장면이 바뀌거나, 사람끼리 지나갈 때 따라가던 사람을 놓칠 수 있습니다.
- 가려진 팔다리와 화면 밖의 발은 추정합니다. 구르기, 거꾸로 도는 동작, 빠른 손목 움직임은 잘못 읽을 수 있습니다.
- 옷이 비슷한 여러 사람은 번호가 바뀔 수 있습니다. 표시된 구간을 확인해 주세요.
- 시간이 걸립니다. GTX 1660 SUPER(6 GiB) · Windows에서, 이 PC를 다른 작업과 나눠 쓰며 한 사람 4~10초 구간에 8~33분, 다섯 명 7.5초에 계산만 약 60분이 걸렸습니다. M3 Pro에서도 다른 작업과 나눠 쓰며 한 사람 2초 구간(60fps)에 약 6분이 걸렸습니다.

[실측 시간](docs/measurements.ko.md)을 참고하세요.

## 내 파일

영상 사본과 결과는 이 PC에 저장합니다. 영상 직링크를 넣으면 이 PC가 그 사이트에서 받아 옵니다. **최근 작업**에서 **지우기**를 누르면 그 작업의 사본과 결과가 지워집니다. 처음 고른 원본 파일은 그대로 남습니다.

보안 문제를 알리는 법은 [SECURITY.md](SECURITY.md)에 있습니다.

## 라이선스

누구나 이 도구의 자체 코드를 무료로 쓰고 상업적으로도 이용할 수 있습니다. [GNU AGPL 3.0 이상](LICENSE)을 적용합니다. 보증은 제공하지 않습니다.

[NOTICE](NOTICE)는 따로 적법하게 받은 Meta 구성 요소를 표시된 프로젝트 코드와 실행 중에 함께 쓰는 AGPLv3 제7조 추가 허가를 줍니다. 함께 배포하는 것을 허락하거나 소스 · 저작자 표기 의무를 없애지 않습니다. [추가 허가와 관절표 이용 조건](THIRD_PARTY_NOTICES.md#실행-중-결합에-대한-추가-허가)을 확인하세요. 이 허가는 따로 받은 SAM 3D Body와 DINOv3를 실행 중에 함께 쓰는 경우에만 적용됩니다.

- 고친 판을 배포할 때는 그 판의 전체 대응 소스를 받는 사람에게 AGPL 조건으로 공개해야 합니다. 고친 판을 네트워크로 제공할 때도 모든 원격 이용자가 그 판의 소스를 무료로 받을 수 있게 눈에 잘 보이는 링크를 두세요. 원본 저장소 주소만으로는 고친 부분을 제공할 수 없습니다.
- [NOTICE](NOTICE)의 AGPL 제7조 (b) 추가 조건에 따라 아래 저작자 표기를 해당 자료에 보존하세요. 법적 고지를 표시하는 경우에는 그 화면이나 라이선스 페이지에 남겨 주세요. 새 화면이나 광고 표시는 요구하지 않습니다.

  > video-to-animation by dogfooter
  >
  > https://github.com/dogfooter8750/video-to-animation

- `blender/`와 `assets/mannequin/make_mannequin.py`에는 [GNU GPL 3.0 이상](LICENSES/GPL-3.0-or-later.txt)이 적용됩니다. 따로 받는 모델과 패키지에는 [각 공급자의 조건](THIRD_PARTY_NOTICES.md)이 적용됩니다.
- 이 도구로 만든 일반적인 FBX와 영상에는 위 소스 공개와 표기 조건이 붙지 않습니다. 타인의 영상, 캐릭터, 모델을 쓰는 경우 해당 자료의 권리와 조건은 따로 확인하세요.
- 위 결과 영상에는 AGPL을 적용하지 않습니다. [CREDITS.md](CREDITS.md)를 보세요.
