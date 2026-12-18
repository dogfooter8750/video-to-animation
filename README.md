<!-- SPDX-License-Identifier: AGPL-3.0-or-later | Copyright 2026 dogfooter and contributors | AGPL section 7(b) attribution applies. See NOTICE. -->
# Video to Animation

한 사람의 동작을 영상에서 읽어 휴머노이드 FBX로 만드는 로컬 도구입니다. **현재 개발판**에서는 영상에서 구간과 사람을 고를 수 있습니다. 실제 동작 변환 엔진은 아직 연결하지 않았습니다. 모델 없이도 **예제 열기**로 두 동작을 함께 재생하고 기본 마네킹을 받을 수 있습니다.

## 영상 준비와 저장 위치

**파일 선택**으로 영상을 열거나 화면에 끌어 놓으면 이 PC의 작업 폴더에 사본을 저장합니다. **주소로 받기**를 누르면 해당 사이트와 이동한 대상에 이 PC에서 직접 요청합니다. 다운로드와 이용이 허용된 영상만 사용하세요. 사이트 주소, 재생목록, 로그인이 필요한 페이지는 지원하지 않습니다.

시작과 끝을 바꿨다면 **구간 적용**을 누르세요. 미리보기에서 따라갈 사람을 클릭하세요. 키보드로는 Tab으로 영상에 들어가 방향키로 표시를 옮기고 Enter로 고릅니다. Shift와 방향키를 함께 누르면 크게 움직입니다. 다른 사람이 겹친다면 **다른 사람 제외**를 누르고 같은 장면에서 그 사람을 고르세요.

- 공인 IP로 연결되는 HTTPS(443) 영상 직링크만 받습니다. 자동 이동은 최대 3회, 이동을 포함해 분당 12회까지 허용합니다. 주소, 인증 정보와 원래 파일 이름을 작업 기록에 저장하지 않습니다.
- 영상은 최대 512 MiB, 5분, 긴 쪽 4096픽셀, 전체 4096 × 2160픽셀까지 받습니다. MP4·MOV·WebM·Matroska의 일반 영상 트랙을 FFmpeg로 확인합니다. 전송 120초, 검사 45초, 구간 준비 120초 제한이 있어 큰 파일은 먼저 잘라 주세요.
- 기본 구간은 첫 5초입니다. 최대 20초와 600프레임 중 먼저 닿는 범위로 자르고, 긴 쪽 1920픽셀과 초당 60프레임까지 맞춥니다. 중지한 구간은 다시 준비할 수 있습니다.
- `VTA_JOBS_DIR` 또는 기본 작업 폴더 아래 `web-v1/incoming`에서 작업으로 이어지지 않은 사본은 1시간 뒤 정리합니다. 서버가 꺼져 있으면 다음 시작 때 정리합니다. 작업을 만들면 `web-v1/jobs`에 입력 사본과 결과가 남습니다. **최근 작업**에서 다시 열거나 **지우기**로 해당 작업의 사본과 결과를 지울 수 있습니다. 처음 고른 원본 파일은 그대로 둡니다.

개발용 요청과 파일 제공 조건은 [로컬 API](docs/local-api.md)에 정리했습니다.

## 시작하기

Windows 11 x64 네이티브와 Linux x86-64(Ubuntu 24.04, WSL2 포함)가 시험 대상입니다. 새 PC에서의 전체 설치와 GPU 변환 검증은 남아 있습니다. Windows에서는 PowerShell만으로 시작할 수 있습니다.

1. [uv](https://docs.astral.sh/uv/getting-started/installation/)를 설치합니다. 먼저 소스 폴더에서 터미널을 엽니다.
2. 아래 두 줄을 실행합니다. 첫 실행에는 인터넷이 필요합니다. 화면만 보려면 첫 줄의 `setup` 뒤에 `--ui-only`를 붙이면 됩니다. 설치 전 예상 공간만 보려면 `setup --dry-run`을 씁니다.
3. 브라우저가 자동으로 열립니다. `start --no-browser`로 실행하면 터미널의 로컬 주소를 직접 열 수 있습니다. 끝낼 때 터미널에서 Ctrl+C를 누릅니다.

### Windows PowerShell

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 setup
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 start
```

### Linux 또는 WSL2

```sh
sh run.sh setup
sh run.sh start
```

### 환경과 저장 공간

- `setup`은 해시가 고정된 `env/` 목록으로 화면(Python 3.12), 인물 추적과 자세 추정(각 Python 3.11)을 분리해 설치합니다. `uv pip check`와 패키지 불러오기 검사까지 수행합니다. 모델은 별도입니다.
- 기본 데이터 폴더는 Windows의 `%LOCALAPPDATA%\video-to-animation`, Linux의 `$XDG_DATA_HOME/video-to-animation` 또는 `~/.local/share/video-to-animation`입니다. 다른 드라이브를 쓰려면 설치 전부터 `VTA_HOME`을 소스 폴더 밖의 전용 절대 경로로 지정하고 매번 같은 값을 사용하세요.
- 설치 전 여유 공간은 Windows 14 GiB, Linux 21 GiB, 화면만 설치하면 2 GiB를 잡습니다. 이 값은 패키지와 임시 캐시까지 고려한 추정치입니다. 모델과 소스 준비에 약 3.8 GiB, 작업에 최대 600프레임 기준 약 16 GiB와 별도 임시 공간을 더 확보하세요. `VTA_JOBS_DIR`로 작업 위치를 나눌 수 있습니다.
- 변환용 시험 대상은 네이티브 BF16을 지원하는 NVIDIA RTX 30 시리즈 이상, VRAM 6 GB 이상, RAM 16 GB 이상입니다. CUDA 13.2용 PyTorch와 호환되는 NVIDIA 드라이버, `nvidia-smi`, [FFmpeg와 ffprobe](https://ffmpeg.org/download.html)(libx264 포함), [Blender 5.1](https://www.blender.org/download/)이 필요합니다. Linux에서는 배포판의 OpenGL, PortAudio 등 런타임과 렌더링 환경도 확인하세요.
- 실행 파일을 자동으로 찾지 못하면 `config.example.json`을 데이터 폴더의 `config.json`으로 복사하고 해당 도구의 절대 경로를 지정합니다.

## 모델과 소스 준비

[외부 모델과 패키지의 이용 조건](THIRD_PARTY_NOTICES.md)을 먼저 읽어 주세요. [SAM 3D Body 모델 페이지](https://huggingface.co/facebook/sam-3d-body-dinov3)에서 본인 계정으로 접근을 신청해 승인받고 전체 `setup`을 마칩니다. 아래 첫 명령의 대화형 입력으로 읽기 권한이 있는 Hugging Face 계정에 로그인하세요. 토큰을 명령줄, 소스 폴더, 설정 파일에 넣지 마세요. 이미 로그인했다면 첫 명령을 건너뜁니다.

기본 데이터 폴더를 쓰는 Windows의 예입니다.

```powershell
& "$env:LOCALAPPDATA\video-to-animation\env\body\Scripts\hf.exe" auth login
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 models --check-access
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 models
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 doctor
```

Linux에서는 다음과 같이 실행합니다.

```sh
"${VTA_HOME:-${XDG_DATA_HOME:-"$HOME/.local/share"}/video-to-animation}/env/body/bin/hf" auth login
sh run.sh models --check-access
sh run.sh models
sh run.sh doctor
```

- `models --check-access`는 Hugging Face CLI의 활성 로컬 로그인 파일을 읽어 고정된 체크포인트의 다운로드 권한을 확인합니다. 토큰을 따로 저장하지 않습니다. `VTA_HOME`을 바꿨다면 로그인 명령도 해당 폴더 안의 `hf`를 사용하세요.
- `models --public-only`는 SAM 2와 MediaPipe만 준비합니다. `models`는 [목록](models/manifest.json)의 크기와 SHA-256, 소스 버전과 개별 파일을 확인하고 손상되거나 빠진 항목만 다시 받습니다. 검증한 MHR에서 쉼 자세를 로컬로 계산합니다. 데이터 폴더의 `models/` 아래에 버전별로 보관합니다.
- `models --offline`은 네트워크 없이 파일을 검사합니다. 모두 준비된 뒤에는 `models`도 다시 받지 않습니다. `start`와 `doctor`는 로그인이나 원격 조회 없이 로컬 상태와 마지막 접근 확인 결과를 사용합니다. 현재 서버의 권한을 확인하려면 온라인에서 `models --check-access`를 다시 실행하세요.
- `doctor`는 GPU 및 드라이버, VRAM, RAM, 디스크, 모델, 각 환경과 CUDA 연산, FFmpeg, Blender의 FBX 읽기와 렌더링을 검사합니다. `doctor --quick`은 환경별 연산과 렌더링을 생략합니다. `--json` 및 `--frames 90`도 쓸 수 있습니다. 준비가 부족하면 종료 코드는 2입니다. 화면은 시작할 때 상태를 읽으므로 설치 후 다시 여세요.

## 라이선스

누구나 이 도구의 자체 코드를 무료로 쓰고 상업적으로도 이용할 수 있습니다. [GNU AGPL 3.0 이상](LICENSE)을 적용합니다. 보증은 제공하지 않습니다.

- 고친 판을 배포할 때는 그 판의 전체 대응 소스를 받는 사람에게 AGPL 조건으로 공개해야 합니다. 고친 판을 웹 서비스로 제공할 때도 모든 원격 이용자가 실제로 사용하는 판의 전체 대응 소스를 무료로 받을 수 있게 눈에 잘 보이는 링크를 두세요. 원본 저장소 주소만으로는 수정한 부분을 제공할 수 없습니다.
- [NOTICE](NOTICE)의 AGPL 제7조 (b) 추가 조건에 따라 아래 저작자 표기를 해당 자료에 보존하세요. 법적 고지를 표시하는 경우에는 고지 화면이나 라이선스 페이지에 남겨 주세요. 새 화면이나 광고 표시는 요구하지 않습니다.

  > video-to-animation by dogfooter
  >
  > https://github.com/dogfooter8750/video-to-animation

- `blender/`와 `assets/mannequin/make_mannequin.py`에는 [GNU GPL 3.0 이상](LICENSES/GPL-3.0-or-later.txt)이 적용됩니다. 따로 받는 모델과 패키지에는 [각 공급자의 조건](THIRD_PARTY_NOTICES.md)이 적용됩니다.
- 이 툴로 만든 일반적인 FBX와 영상에는 위 소스 공개와 표기 조건이 붙지 않습니다. 프로그램 코드를 결과물에 포함하거나 타인의 영상, 캐릭터, 모델을 쓰는 경우 해당 자료의 권리와 조건은 따로 확인하세요.

## 개발판 검사

`setup --test`로 화면 환경에 테스트 도구도 설치할 수 있습니다. 그 환경의 Python으로 `python -B -m pytest -p no:cacheprovider tests`를 실행합니다. 소스 폴더에는 개인 파일이나 캐시를 두지 마세요.

화면 상태와 언어 선택은 Node.js로 `node --test tests/stage.test.mjs`를 실행해 검사합니다. pytest, Python용 Playwright, Chromium, FFmpeg와 ffprobe가 준비된 환경에서는 `python -B tests/check_web.py`로 브라우저 흐름도 확인합니다. 이 시험은 임시 로컬 서버와 테스트 영상을 사용합니다. PC 상태와 주소 받기, 동작 추론에는 시험용 데이터를 씁니다.

`python -B tools/check_public_tree.py`는 검토한 파일과 해시, 경로, 주소, 비밀 값 형태, 두 바이너리 및 웹에서 제공하는 소스 ZIP을 검사합니다. Git 기록이 있으면 `--history`로 함께 검사합니다. 파일 변경을 검토한 뒤 기존 텍스트 파일의 해시만 `--refresh`로 갱신할 수 있습니다. 신규 파일과 바이너리는 `tools/public-files.json`에서 직접 검토하고 반영해야 합니다. 수정판을 제공하기 전에 실행 중인 코드와 빌드·설치에 필요한 모든 파일을 목록에 넣어 소스 ZIP을 실제 판과 일치시키세요.
