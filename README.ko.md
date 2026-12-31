<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
[English](README.md) · 한국어 · [日本語](README.ja.md) · [繁體中文](README.zh-TW.md)

# Video to Animation

영상 속 사람의 움직임을 내 PC에서 휴머노이드 FBX 애니메이션으로 만듭니다.

한 사람을 고르거나 같은 장면에서 최대 9명까지 고를 수 있습니다. 사람마다 이동 포함 FBX와 제자리 FBX가 나옵니다. 여러 명을 고르면 원래 대형대로 모은 무대 FBX도 함께 나옵니다. **몸, 손가락, 표정**을 고르면 손가락과 얼굴 표정까지 움직이는 FBX와 표정 CSV가 나옵니다.

## 결과 영상

왼쪽은 원본 영상이고, 오른쪽은 변환한 동작을 기본 마네킹에 입힌 모습입니다. 그림을 누르면 MP4 파일이 열립니다. 출처와 라이선스는 [CREDITS.md](CREDITS.md)에 있습니다.

[![트릭킹하는 사람과 같은 동작의 마네킹](docs/media/tricking.webp)](docs/media/tricking.mp4)

### 다섯 명

[![다섯 명의 안무 연습과 다섯 마네킹](docs/media/bigstar-group.webp)](docs/media/bigstar-group.mp4)

원본: ["달빛소나타 안무 연습 영상 - 빅스타"](https://www.youtube.com/watch?v=T4vr8mA4hoY) · Brave Entertainment · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · 소리를 빼고 구간을 잘라 마네킹 영상을 옆에 붙였습니다.

### 손가락과 표정

[![노래하듯 춤추는 사람과 표정까지 같은 마네킹](docs/media/face-song.webp)](docs/media/face-song.mp4)

[![춤추는 사람과 손가락 모양까지 같은 마네킹](docs/media/fingers-dance.webp)](docs/media/fingers-dance.mp4)

**몸, 손가락, 표정**으로 변환한 결과입니다. 손과 얼굴이 잘 보이게 영상을 잘라 확대했습니다. 원본 영상은 Mixkit에서 받았습니다.

### 그 밖의 액션

원본 영상은 Mixkit에서 받았습니다.

[![흰 배경의 브레이킹과 마네킹](docs/media/breaking-white.webp)](docs/media/breaking-white.mp4)

[![분홍 조명의 브레이킹과 마네킹](docs/media/breaking-pink.webp)](docs/media/breaking-pink.mp4)

[![해변에서 공중제비를 도는 사람과 마네킹](docs/media/beach-flip.webp)](docs/media/beach-flip.mp4)

## 필요한 것

- Windows와 Linux: CUDA 연산 능력 7.5 이상인 NVIDIA 그래픽 카드와 580 버전 이상의 드라이버. 그래픽 메모리는 6 GB 이상을 권장합니다.
- Mac: 애플 칩(M1 이상)과 macOS 15 이상. 인텔 Mac은 지원하지 않습니다.
- RAM 16 GB 이상.
- 여유 저장 공간: 설치할 때 Windows 약 14 GiB, Linux 약 21 GiB, Mac 약 5 GiB가 필요합니다. 모델과 소스에 약 3.8 GiB, 600프레임 작업에 약 16 GiB와 임시 공간이 더 필요합니다.
- 본인 Hugging Face 계정으로 승인받은 [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3) 접근 권한. 먼저 [모델 이용 조건](THIRD_PARTY_NOTICES.md)을 읽어 주세요.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), [libx264를 포함한 FFmpeg와 ffprobe](https://ffmpeg.org/download.html), [Blender 5.1 이상](https://www.blender.org/download/). Mac에서는 [Homebrew](https://brew.sh/ko/)의 `brew install uv ffmpeg`로 앞의 두 가지를 설치할 수 있습니다. Blender는 응용 프로그램 폴더에 넣은 뒤 한 번 열었다가 닫으세요. 인터넷에서 받은 앱은 처음 열 때 macOS가 열어도 되는지 묻습니다.

Windows 11 x64와 WSL2(Ubuntu 24.04)는 GTX 1660 SUPER가 달린 PC에서 시험했고, Linux 컨테이너는 NVIDIA L4가 달린 환경에서 시험했습니다. RTX 카드가 달린 Windows와 별도의 Linux 데스크톱 PC에서는 시험하지 않았습니다. 이전 빌드에서는 PyTorch의 그래픽 메모리를 4 GiB로 제한한 NVIDIA A10에서도 GPU 작업 두 단계가 끝까지 돌아갔습니다. Mac은 M3 Pro(18코어 GPU, 메모리 36 GB) MacBook Pro와 macOS 27.2.1에서 시험했습니다. 다른 칩이 달렸거나 메모리가 더 적은 Mac에서는 시험하지 않았습니다. Windows에서 Blender 5.1.1, 5.2.6, 5.3.1로 만든 FBX는 애니메이션 결과가 서로 같았습니다. Mac에서는 Blender 5.2.2를 썼습니다. 손가락과 표정은 Windows와 이 Mac에서 시험했습니다.

## 받기

```sh
git clone https://github.com/dogfooter8750/video-to-animation
cd video-to-animation
```

또는 저장소 화면에서 **Code → Download ZIP**을 눌러 내려받고 압축을 푸세요.

## 설치하고 켜기

처음 설치할 때는 인터넷에 연결되어 있어야 합니다. 소스 폴더에서 터미널을 여세요.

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

브라우저가 자동으로 열립니다. 끝낼 때는 터미널에서 Ctrl+C를 누르세요.

모델을 받기 전에 화면부터 둘러보려면 `setup --ui-only`와 `start`를 차례로 실행한 뒤 **예제 열기**를 누르세요.

새 버전으로 바꾼 뒤에는 `models`를 한 번 더 실행하세요. 새로 필요해진 파일만 내려받습니다.

코딩 에이전트를 쓴다면 [AGENT_SETUP.md](AGENT_SETUP.md)를 읽게 하세요. 폴더 위치, 로그인, 점검 방법은 [안내서](docs/guide.ko.md)에 있습니다.

## 영상 변환하기

1. **파일 선택**을 누르거나 사용할 권한이 있는 영상을 끌어다 놓으세요. 5분 이하, 512 MiB 이하인 MP4, MOV, WebM, MKV, OGV 파일을 넣을 수 있습니다.
2. 타임라인 양쪽 손잡이를 끌어 변환할 구간을 정하고 **사람 고르기**를 누르세요. 한 번에 최대 20초 또는 600프레임까지 변환합니다.
3. 따라갈 사람을 누르세요. 여러 명을 함께 변환하려면 사람을 더 누르세요. 누른 자리에서 사람을 찾지 못하면 시작하기 전에 다시 고를지 그대로 변환할지 묻습니다.
4. 손가락과 표정도 필요하면 **몸, 손가락, 표정**을 고르세요. 걸리는 시간이 두 배쯤으로 늘어납니다.
5. 먼저 **2초 시험 변환**을 해 보거나 바로 **변환 시작**을 누르세요. 변환하는 동안 진행률(%)과 남은 시간이 표시됩니다.
6. 원본과 결과를 비교하고 표시된 프레임을 확인한 뒤 파일을 저장하세요.

자세한 내용은 [영상 준비](docs/guide.ko.md#영상-준비)와 [여러 사람 변환](docs/guide.ko.md#여러-사람-변환)을 참고하세요.

## 잘 안 되는 것

- 짧은 점프는 실제보다 낮게 나옵니다.
- 빠르게 돌거나 장면이 전환될 때, 사람들끼리 엇갈려 지나갈 때 추적하던 사람을 놓칠 수 있습니다.
- 가려진 팔다리와 화면 밖에 나간 발은 위치를 짐작해서 만듭니다. 구르기, 몸이 거꾸로 뒤집히는 동작, 빠른 손목 움직임은 자세가 틀어질 수 있습니다.
- 소매나 몸에 가려진 손, 빠르게 움직여 흐려진 손, 화면에 작게 나온 손은 손가락을 읽지 못할 수 있습니다. 이런 구간에는 대강의 손 모양을 넣습니다.
- 얼굴이 작게 나오거나, 옆이나 뒤로 돌아갔거나, 손이나 팔에 가려진 구간은 표정을 읽지 못합니다. 혀의 움직임은 읽지 않습니다.
- 옷차림이 비슷한 사람이 여럿이면 도중에 사람 번호가 서로 뒤바뀔 수 있습니다. 화면에 표시된 구간을 확인하세요.
- 시간이 꽤 걸립니다. GTX 1660 SUPER(6 GiB)가 달린 Windows PC에서 다른 작업도 함께 돌리는 동안, 한 사람 4~10초 구간을 변환하는 데 8~33분이 걸렸습니다. 다섯 명 7.5초 구간은 계산에만 약 60분이 걸렸습니다. 손가락과 표정까지 뽑으면 두 배쯤 걸립니다. M3 Pro에서도 다른 작업을 함께 돌리는 동안 한 사람 2초 구간(60fps)에 약 6분이 걸렸습니다.

[실측 시간](docs/measurements.ko.md)을 참고하세요.

## 내 파일

영상 사본과 결과 파일은 이 PC에 저장됩니다. 영상 파일 주소를 넣으면 이 PC가 해당 사이트에서 바로 내려받습니다. **최근 작업**에서 **지우기**를 누르면 그 작업의 사본과 결과가 삭제됩니다. 처음에 선택한 원본 영상 파일은 지워지지 않습니다.

보안 문제를 제보하는 방법은 [SECURITY.md](SECURITY.md)에 있습니다.

## 라이선스

누구나 이 도구의 자체 코드를 무료로 쓸 수 있고 상업적으로도 이용할 수 있습니다. [GNU AGPL 3.0 이상](LICENSE)이 적용되며, 보증은 제공하지 않습니다.

[NOTICE](NOTICE)에는 적법하게 따로 받은 Meta 구성 요소를 표시해 둔 프로젝트 코드와 실행 중에 함께 쓸 수 있도록 하는 AGPLv3 제7조의 추가 허가가 들어 있습니다. 이 허가가 함께 배포하는 것까지 허용하지는 않으며, 소스 공개와 저작자 표기 의무도 그대로 남습니다. [추가 허가와 관절표 이용 조건](THIRD_PARTY_NOTICES.md#실행-중-결합에-대한-추가-허가)을 확인하세요. 이 허가는 따로 받은 SAM 3D Body와 DINOv3를 실행 중에 함께 쓰는 경우에만 적용됩니다.

- 수정한 버전을 배포할 때는 받는 사람에게 그 버전의 전체 대응 소스를 AGPL 조건에 따라 공개해야 합니다. 수정한 버전을 네트워크 서비스로 제공할 때도 모든 원격 이용자가 그 버전의 소스를 무료로 받을 수 있도록 눈에 잘 띄는 링크를 두세요. 원본 저장소 주소를 안내하는 것만으로는 수정한 부분의 소스 공개 의무를 다할 수 없습니다.
- [NOTICE](NOTICE)의 AGPL 제7조 (b) 추가 조건에 따라 아래 저작자 표기를 해당 자료에 유지하세요. 법적 고지를 띄우는 화면이나 라이선스 페이지가 있다면 그곳에 남겨 주세요. 이를 위해 새 화면을 만들거나 광고 형태로 표시할 필요는 없습니다.

  > video-to-animation by dogfooter
  >
  > https://github.com/dogfooter8750/video-to-animation

- `blender/`에는 [GNU GPL 3.0 이상](LICENSES/GPL-3.0-or-later.txt)이 적용됩니다. `unity/`에는 [Apache-2.0](LICENSES/Apache-2.0.txt)이 적용됩니다. 따로 받는 모델과 패키지에는 [각 공급자의 조건](THIRD_PARTY_NOTICES.md)이 적용됩니다.
- 이 도구로 만든 일반적인 FBX와 영상 결과물에는 위의 소스 공개 및 저작자 표기 의무가 붙지 않습니다. 다른 사람의 영상, 캐릭터, 모델을 사용할 때는 해당 자료의 권리와 이용 조건을 따로 확인하세요.
- 변환한 FBX에는 마네킹이 들어 있습니다. 머리는 Google의 [GNM Head](https://github.com/google/gnm)(Apache-2.0)를, 손은 Meta의 [MHR](https://github.com/facebookresearch/MHR)(Apache-2.0)를 바탕으로 만들었습니다. 얼굴은 AI로 만든 것이며 실제 사람이 아닙니다. 이 마네킹을 배포할 때는 [NOTICE](NOTICE)에 적힌 Apache-2.0 고지를 함께 넣으세요. 내 캐릭터로 옮긴 동작과 표정 값에는 해당하지 않습니다.
- 위에 실린 결과 영상에는 AGPL이 적용되지 않습니다. 자세한 내용은 [CREDITS.md](CREDITS.md)를 확인하세요.
