<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
# Video to Animation

영상 속 한 사람 또는 여러 사람(최대 9명)의 동작을 읽어 휴머노이드 FBX로 만드는 로컬 도구입니다. **현재 개발판**은 PC에서 인물을 추적하고 3D 자세를 추정한 뒤, 이동 포함·제자리 FBX를 사람마다 만듭니다. 여러 명이면 원래 대형대로 한 무대에 모은 FBX도 함께 만듭니다. 모델이 없어도 **예제 열기**로 두 동작을 함께 재생하고 기본 마네킹을 받을 수 있습니다.

A local tool that reads the motion of one person, or of several people in the same clip (up to 9), and turns it into humanoid FBX files: one pair per person, plus one stage FBX that keeps their original formation.

## 결과 영상 / Results

왼쪽이 넣은 영상, 오른쪽이 이 도구가 만든 동작을 입힌 기본 마네킹입니다. 그림을 누르면 MP4 파일로 갑니다. 출처와 라이선스는 [CREDITS.md](CREDITS.md)에 적었습니다.

Left: the input clip. Right: the default mannequin with the motion this tool made. See [CREDITS.md](CREDITS.md).

[![트릭킹하는 사람과 같은 동작의 마네킹](docs/media/tricking.webp)](docs/media/tricking.mp4)

### 다섯 명 / Five people

[![다섯 명의 안무 연습과 다섯 마네킹](docs/media/bigstar-group.webp)](docs/media/bigstar-group.mp4)

원본: ["달빛소나타 안무 연습 영상 - 빅스타"](https://www.youtube.com/watch?v=T4vr8mA4hoY) · Brave Entertainment · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · 소리를 빼고 구간을 잘라 마네킹 영상을 옆에 붙였습니다.

### 그 밖의 액션 / More action

원본 영상은 Mixkit에서 받았습니다.

[![흰 배경의 브레이킹과 마네킹](docs/media/breaking-white.webp)](docs/media/breaking-white.mp4)

[![분홍 조명의 브레이킹과 마네킹](docs/media/breaking-pink.webp)](docs/media/breaking-pink.mp4)

[![해변에서 도는 사람과 마네킹](docs/media/beach-flip.webp)](docs/media/beach-flip.mp4)

### 잘 안 되는 것 / Limits

- 짧게 뛰는 동작은 높이가 눌립니다.
- 빠르게 도는 동작에서는 따라가던 사람을 놓칠 수 있습니다.
- 변환에는 시간이 걸립니다. GTX 1660 SUPER(6 GiB) · Windows에서, 이 PC를 다른 작업과 나눠 쓰며 한 사람 액션 4~10초 구간(101~300프레임)에 8~15분, 다섯 명 7.5초(226프레임)에 계산만 약 60분이 걸렸습니다.

Short jumps come out flatter and fast spins can lose the person. Measured on a shared GTX 1660 SUPER: 8 to 15 min for one person and a 4 to 10 s clip, about 60 min of computing for five people and 7.5 s.

## 영상 준비와 저장 위치

**파일 선택**으로 영상을 열거나 화면에 끌어 놓으면 이 PC의 작업 폴더에 사본을 저장합니다. **주소로 받기**를 누르면 해당 사이트와 이동한 대상에 이 PC에서 직접 요청합니다. 다운로드와 이용이 허용된 영상만 사용하세요. 사이트 주소, 재생목록, 로그인이 필요한 페이지는 지원하지 않습니다.

시작과 끝을 바꿨다면 **구간 적용**을 누르세요. 미리보기에서 따라갈 사람을 클릭하세요. 키보드로는 Tab으로 영상에 들어가 방향키로 표시를 옮기고 Enter로 고릅니다. Shift와 방향키를 함께 누르면 크게 움직입니다. 다른 사람이 겹친다면 **다른 사람 제외**를 누르고 같은 장면에서 그 사람을 고르세요. 여러 명을 한 번에 변환하려면 아래 [여러 사람 변환](#여러-사람-변환--several-people)을 보세요.

- 공인 IP로 연결되는 HTTPS(443) 영상 직링크만 받습니다. 자동 이동은 최대 3회, 이동을 포함해 분당 12회까지 허용합니다. 주소, 인증 정보와 원래 파일 이름을 작업 기록에 저장하지 않습니다.
- 영상은 최대 512 MiB, 5분, 긴 쪽 4096픽셀, 전체 4096 × 2160픽셀까지 받습니다. MP4·MOV·WebM·Matroska·OGV의 일반 영상 트랙을 FFmpeg로 확인합니다. 전송 120초, 검사 45초, 구간 준비 120초 제한이 있어 큰 파일은 먼저 잘라 주세요.
- 기본 구간은 첫 5초입니다. 최대 20초와 600프레임 중 먼저 닿는 범위로 자르고, 긴 쪽 1920픽셀과 초당 60프레임까지 맞춥니다. 중지한 구간은 다시 준비할 수 있습니다.
- `VTA_JOBS_DIR` 또는 기본 작업 폴더 아래 `web-v1/incoming`에서 작업으로 이어지지 않은 사본은 1시간 뒤 정리합니다. 서버가 꺼져 있으면 다음 시작 때 정리합니다. 작업을 만들면 `web-v1/jobs`에 입력 사본과 결과가 남습니다. **최근 작업**에서 다시 열거나 **지우기**로 해당 작업의 사본과 결과를 지울 수 있습니다. 처음 고른 원본 파일은 그대로 둡니다.

변환할 준비가 되면 **동작 변환**을 누릅니다. **작업 중지** 후 **다시 시작**을 누르면 같은 입력에서 검증을 마친 추적 결과와 20프레임 단위의 자세 추정 결과를 재사용합니다. 추적이 끝나기 전에 멈췄다면 처음부터 다시 추적합니다. 사람이 가려지거나 장면이 바뀌면 문제가 생긴 위치를 확인하고 다시 선택하거나 구간을 줄여 주세요.

완료 후에는 원본과 동작을 나란히 재생해 확인하세요. 영상의 출처와 이용 권한을 확인하면 FBX 두 개와 접지·이동 경로 등을 담은 JSON을 저장할 수 있습니다. Blender로 두 FBX를 다시 읽어 프레임 수, 재생 속도, 뼈 위치 오차 1 mm 이내를 확인합니다. 실제 자세 추정에는 오류가 있을 수 있으니 특히 가려진 팔과 발, 빠른 회전을 확인하세요. 요청 형식과 파일 제공 조건은 [로컬 API](docs/local-api.md)에 정리했습니다.

**보정 확인 구간**을 펼치고 항목을 선택하면 해당 구간의 첫 장으로 이동합니다. 마네킹 렌더링에 실패하면 가능한 경우 뼈대 비교 영상을 보여 줍니다. 검증이 끝난 FBX와 JSON은 저장할 수 있습니다. Blender와 그래픽 환경을 확인한 뒤 **미리보기만 다시 만들기**를 누르면 추적과 자세 추정, FBX 내보내기를 건너뜁니다.

## 여러 사람 변환 / Several people

**고르기** 첫 장면(또는 원하는 프레임)에서 변환할 사람을 차례로 누르면 번호 핀이 붙습니다(1번, 2번, …). 이미 놓은 핀이나 칩의 ✕를 누르거나 Backspace를 누르면 빠집니다. 키보드로는 영상에서 방향키로 움직이고 Enter로 넣습니다. 최대 9명이며 화면에 현재 인원이 보입니다. **자동으로 사람 찾기**는 그 장면에서 사람을 찾아 상자로 보여 주고, 상자를 누르면 넣고 뺍니다. 두 방법은 같은 선택 목록을 씁니다. 한 명만 고르면 이전과 똑같이 한 사람 변환입니다.

**변환** 사람마다 번호를 끝까지 이어 붙입니다. 같은 영상에서 SAM 2가 모든 사람을 함께 따라가고, 사람끼리 지나가거나 가려져도 번호가 서로 바뀌지 않았는지 따로 검사합니다. 의심스러운 구간은 작업 기록과 결과 화면에 **확인 구간**으로 남습니다. 그다음 사람마다 그 사람만 남긴 잘린 영상(나머지는 회색)을 만들어, 한 사람 변환을 **차례로** 실행합니다. 동시에 돌리지 않으므로 GPU 메모리는 한 사람 몫이면 됩니다. 진행 표시는 "3명 중 2번째"처럼 나오고, 한 사람이 실패해도 나머지는 계속 처리합니다. 실패한 사람과 이유는 바로 화면에 알리고, 모두 끝난 뒤 **실패한 사람만 다시**를 누르면 그 사람들만 다시 돌립니다.

**무대에 모으기** 사람마다 원래 영상의 위치·방향·시간(원본 프레임 번호 기준)대로 한 무대에 놓습니다. 카메라가 움직였다면 배경 움직임으로 추정해 보정하고, 바닥은 평평하며 렌즈 화각은 가로 폭의 0.714배 초점거리라고 가정합니다. 사람마다 발 접지를 따로 고정합니다. 완전히 가려진 구간은 앞뒤 자세를 이어 채우고 결과 화면에 표시합니다.

**결과** 사람마다 이동 포함·제자리 FBX와 접지 JSON, 모두가 한 파일에 든 `stage.fbx`(사람마다 `Person<번호>` 뼈대, Z축 위, X축 오른쪽, Y축 카메라 반대쪽, 미터), 원본과 마네킹 무대를 나란히 보여 주는 비교 영상, **모두 받기 (ZIP)** 한 개가 나옵니다. 권리 확인과 검증은 한 사람 변환과 같습니다. Blender로 각 FBX를 다시 읽어 1 mm 이내를 확인합니다.

**저장 공간** 한 사람이 끝나면 그 사람의 중간 파일을 곧바로 지우고 FBX와 접지 기록, 풀어 낸 동작, 잘린 영상만 남깁니다. 그래서 필요한 공간은 사람 수에 비례하지 않고 "한 사람 몫 + (인원 − 1) × (약 32 MiB + 프레임당 192 KiB)"입니다. 시작하기 전에 화면에 필요한 공간을 보여 주고, 부족하면 시작하지 않습니다. 시간은 한 사람 변환에 걸리는 시간이 사람 수만큼 더해집니다. 먼저 3~5초 구간으로 시험하세요.

**실측** GTX 1660 SUPER(6 GiB), Windows, 1280×720 30 fps 120프레임(4초) 구간에서 세 명을 변환하는 데 약 20분(사람 찾기와 번호 이어 붙이기 3.5분, 사람마다 5.3~5.4분, 무대 합치기 약 12초)이 걸렸습니다. 같은 영상에서 한 명만 고르면 5.8분입니다. 중간 파일 때문에 늘어난 디스크는 최대 약 47 MiB, 끝난 작업 폴더는 약 25 MiB였습니다. 사람이 가려진 프레임은 한 사람에서 53, 다른 사람에서 65였고, 번호가 바뀐 것으로 보이는 구간은 없었습니다. 사람끼리 겹친 구간은 확인 구간으로만 표시됩니다(이 영상에서는 4개).

**다섯 명 실측** 같은 환경에서 7.5초(1280×720 30 fps, 226프레임) 구간의 다섯 명을 끝까지 변환했습니다. 이 PC를 다른 작업과 나눠 쓰느라 세 번(차례마다 약 20분)에 나눠 돌렸고, 실제 계산은 합쳐 약 60분이었습니다(사람 찾기와 번호 이어 붙이기 9.4분, 사람마다 9.8~10.4분, 무대 합치기 약 37초). 시작하기 전에 화면에 보인 필요 공간은 15.7 GiB(한 사람 몫 15.4 GiB + 네 명 × 74 MiB)였고 실제로 늘어난 디스크는 작았습니다(시험 중 여유 공간 최소 41.5 GiB). 번호는 끝까지 맞았고(겹쳐 지나가는 구간 20장을 눈으로 확인) 겹침 확인 구간은 4개였습니다. 사람마다 따로 변환하므로 사람마다 카메라 기울기 · 높이 추정이 조금씩 다릅니다(이 영상에서 위쪽 각도 −4.9~+4.3°, 높이 0.52~0.96 m). 그 탓에 마지막 1.2초쯤 바닥을 짚고 기는 자세에서 몸이 바닥에서 뜬 사람이 있었습니다(5 cm 넘게 뜬 프레임 35 · 21 · 12 · 24 · 31, 최대 25 cm). 그래서 무대에 모을 때 한 사람 변환이 "두 발 모두 안 닿았다"고 본 구간마다, 앞뒤 6프레임의 마스크 맨 아래를 이은 선과 견줍니다. 구간 안에서 마스크 맨 아래가 사람 키의 4% 넘게(3프레임 이상) 올라가지 않았다면 점프가 아니므로 몸의 가장 낮은 점이 바닥에 닿게 내리고(구간의 앞뒤 3프레임은 서서히), 올라갔다면 그대로 둡니다. 바닥 아래로는 내려가지 않습니다. 이렇게 하면 같은 다섯 명에서 5 cm 넘게 뜬 프레임이 모두 0이 됩니다. 발 미끄러짐도 같은 단계에서 줄입니다. 한 사람 변환이 발을 잠근(locked) 구간 안에서는 몸의 돌림과 이동을 한 값(그 구간에서 영상으로 잰 바닥 위치의 평균)으로 두고, 구간 사이는 직선으로 잇고, 구간 밖에서는 변환이 낸 가로 이동을 무대 방향으로 돌려 그대로 씁니다. 변환이 잠근 구간에서 발이 1 cm 넘게 밀린 프레임이 66 · 115 · 241 · 137 · 93 개에서 모두 0 이 되고(최대 이동 12.7~25.8 cm → 1 cm 이하), 프레임 사이 가로 이동의 최대는 8.7~19.3 cm 에서 2.9~5.0 cm 로, 잠근 구간 경계에서 몸이 밀리는 값은 4.4~15.6 cm 에서 1.2~3.8 cm 로 줄었습니다. 대신 영상에서 잰 바닥 위치와의 거리(평균 / 최대)는 0.09~0.17 / 0.24~0.62 m 에서 0.11~0.28 / 0.36~1.28 m 로 커졌고 큰 값은 마지막 잠금 구간 뒤의 기는 자세와 영상 처음 몇 프레임에 몰려 있습니다. 발이 고정되는 쪽을 택했습니다(좌우 순서는 100% 같고, 앞뒤 순서는 영상과 같은 비율이 97.3% → 96.2%). 마스크 맨 아래가 사람 키의 4% 넘게 올라갔다가 0.8초 안에 앞뒤 바닥 자리로 돌아오는 구간은 그 올라감을 깊이로 읽지 않고 앞뒤 바닥에 닿은 프레임을 이은 선으로 자리를 잡습니다(5번에서 4구간이 나와, 뜀 때 0.84 m 뒤로 밀리던 것이 사라짐). 그 올라감이 진짜 뜀인지 마스크가 어두운 신발을 놓친 것인지는 마스크만으로 가를 수 없어서(5번 4구간 중 3구간은 원본 프레임에서 신발이 바닥에 있었습니다) 몸을 들어 올리는 일은 하지 않습니다(`compose.LIFT_HOPS`, 꺼 둠). 한계: 짧은 실제 뜀의 높이는 되살리지 못하고(한 사람 변환이 높이를 눌러 냄), 영상 처음 · 끝에서 시작하는 올라감, 0.8초보다 긴 올라감, 앞뒤로 크게 걸어 나오는 움직임은 이 판정 밖이며, 잠근 구간 뒤쪽(기는 자세)에서는 영상 바닥 위치와 최대 0.6 m 쯤 어긋납니다. 변환이 디뎠다고만 하고 잠그지 않은 발은 도구가 낸 움직임대로 미끄러집니다(1번 오른발 103~150장 최대 31.8 cm).

**한계** 사람이 오래 가려지거나 서로 크게 겹치면 해당 구간은 놓치거나 앞뒤 자세로 채웁니다. 옷과 체형이 비슷한 사람이 지나가면 번호가 바뀔 수 있으니 확인 구간을 꼭 보세요. 장면이 바뀌면(컷) 이어 붙이지 못합니다. 화면 밖으로 나가는 사람, 앉거나 눕는 사람, 카메라가 크게 흔들리거나 확대되는 영상은 바닥 위치가 부정확합니다. 한 번에 최대 9명이며, 사람 모두 같은 장면에서 골라야 합니다. 결과는 추정이므로 가려진 팔과 발을 직접 확인하세요.

**English.** Click each person on the preview to pin them (numbered 1, 2, …); click a pin, its chip ✕ or press Backspace to remove one, and use **find people** to get boxes for everyone on that frame. Up to 9 people. One pick works exactly as before. All picked people are tracked together with SAM 2 and the tool audits the track numbers for swaps when people cross or hide each other; doubtful spans appear in the job record and on the results page. Each person is then cropped (everyone else greyed out) and converted one after another, never at the same time, with progress like "2 of 3". One failed person does not stop the others; you can re-run only the failed ones afterwards. People are placed on one stage by their original position, heading and frame number (camera motion is estimated from the background; the floor is assumed flat and the focal length is assumed to be 0.714 × the frame width), with planted feet locked per person. You get per-person root-motion and in-place FBX plus contact JSON, one `stage.fbx` with every person (armature `Person<n>`; Z up, X right, Y away from the camera, metres), a side-by-side preview video, and one ZIP with everything. Finished people delete their intermediate files at once, so disk need is one person's working set plus about 32 MiB + 192 KiB per frame for each extra person. Limits: long occlusions, heavy overlap, similar clothing, cuts, people leaving the frame, and large camera motion reduce accuracy; check the marked spans. Measured on a GTX 1660 SUPER (6 GiB) under Windows with a 120-frame 1280×720 30 fps clip: three people took about 20 minutes (3.5 min to find and number them, 5.3–5.4 min per person, about 12 s to assemble the stage); one person from the same clip took 5.8 minutes. Intermediate files added at most about 47 MiB of disk and the finished job folder was about 25 MiB. Five people from a 226-frame (7.5 s) clip took about 60 minutes of computing in three sessions of about 20 minutes each (9.4 min to find and number them, 9.8 to 10.4 min per person, about 37 s to assemble the stage); the screen showed 15.7 GiB as the space needed (15.4 GiB for one person + 4 × 74 MiB), numbering stayed correct to the end, and 4 overlap spans were marked. Each person is converted with a camera estimate of their own (here −4.9 to +4.3° of tilt and 0.52 to 0.96 m of height), which left some people floating up to 25 cm for about 1.2 s while crawling on the floor at the end. When the stage is assembled, every stretch where the single person conversion believes neither foot is down is compared with a floor line drawn through the mask bottom of the 6 frames before and after it: if the mask bottom did not rise by more than 4 % of the person's height (for at least 3 frames) it was not a jump and the lowest point of the body is lowered onto the floor (faded over 3 frames at the ends, never below the floor); a real jump keeps its height. The frames floating over 5 cm went from 35, 21, 12, 24, 31 to 0. The same stage step also stops the planted feet from sliding: inside every stretch where the single person conversion locked a foot, the body's turn and shift are held at one value (the mean floor point seen in the video over that stretch), between stretches they run in a straight line, and outside them the conversion's own horizontal movement is used, turned to the stage. On the same five people the frames in which a locked foot slid more than 1 cm went from 66, 115, 241, 137 and 93 to 0 (worst slide 12.7 to 25.8 cm down to 1 cm or less), the largest horizontal step between two frames from 8.7-19.3 cm to 2.9-5.0 cm, and the jump at the edge of a locked stretch from 4.4-15.6 cm to 1.2-3.8 cm. In exchange the distance to the floor point seen in the video grew from 0.09-0.17 m on average (0.24-0.62 m at most) to 0.11-0.28 m (0.36-1.28 m), mostly in the crawl after the last locked stretch and in the first frames of the clip; the feet are kept still rather than on the video's point (left-right order stays 100 % the same, near-far order agrees with the video in 96.2 % of person pairs and frames instead of 97.3 %). A stretch where the mask bottom rises by more than 4 % of the person's height and is back at the floor line within 0.8 s is not read as a step away from the camera any more: the floor position over it is the straight line between the frames before and after (in the five person clip this removed a 0.84 m push away from the camera while someone hopped). The mask cannot tell a real hop from a dark shoe it lost (in three of the four stretches the shoes were on the floor in the original frames), so the body is not lifted (`compose.LIFT_HOPS`, off). Limits: the height of short real hops stays flattened by the single person conversion; rises that start or end with the clip, last longer than 0.8 s or come from walking far towards or away from the camera are not handled; after the last locked stretch (crawling) the position can differ from the video's floor point by up to about 0.6 m; a foot the conversion called planted but did not lock slides as the conversion moved it (person 1, right foot, frames 103-150, up to 31.8 cm). See [local API](docs/local-api.md) for requests.

## 시작하기

Windows 11 x64와 Linux x86-64가 시험 대상입니다. 같은 PC에서 Windows 네이티브와 WSL2의 Ubuntu 24.04로 설치하고 3초짜리 마네킹 영상을 변환했습니다. Windows RTX와 별도 Linux 데스크톱 PC는 아직 검증하지 않았습니다. Windows에서는 PowerShell로 시작할 수 있습니다.

한 Windows PC에서 같은 자세 추정값을 CPU 1·2·4·8·12스레드로 보정한 결과, 영상 7편 모두 FBX 관절 위치와 회전이 일치했습니다. 다른 CPU와 MKL은 확인하지 않았습니다.

On one Windows PC, processing the same pose estimates with 1, 2, 4, 8 or 12 CPU threads produced identical FBX joint positions and rotations for all seven clips. We have not tested other CPUs or MKL.

2026-12-19에 Linux 컨테이너(Modal NVIDIA L4, 네이티브 BF16)에서 기본 설정으로 같은 영상 90장을 변환하고 두 FBX의 재반입을 확인했습니다. 업로드부터 미리보기 완료까지 280.37초가 걸렸습니다.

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
- 변환에는 CUDA 연산 능력 7.5 이상의 NVIDIA GPU, VRAM 6 GB 이상, RAM 16 GB 이상을 준비하세요. CUDA 13.2용 PyTorch와 호환되는 NVIDIA 드라이버, `nvidia-smi`, [FFmpeg와 ffprobe](https://ffmpeg.org/download.html)(libx264 포함), [Blender 5.1](https://www.blender.org/download/)이 필요합니다.
- Ubuntu 24.04에서는 MediaPipe가 `libGLESv2.so.2`(`libgles2`)와 EGL을 사용합니다. Blender의 Workbench 렌더링에는 OpenGL이 필요합니다. 화면 없는 환경에서는 Mesa의 소프트웨어 렌더링으로 처리 시간이 늘어날 수 있습니다. WSL2에서는 가상 디스크의 남은 용량과 가상 디스크 파일이 있는 Windows 드라이브의 여유 공간을 모두 확인하세요.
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

### GPU로 변환하기

모델 준비와 진단이 끝나면 `start`를 다시 실행합니다. 기본 변환에는 여유 VRAM 4,096 MiB 이상이 필요합니다. 준비가 모자라면 화면에서 PC 상태를 확인하거나 예제를 열 수 있습니다. 추적용 SAM 2와 자세 추정용 SAM 3D Body는 별도 프로세스로 차례로 실행합니다. 각 단계가 끝나면 해당 프로세스를 종료합니다.

인물 추적은 FP32로 계산합니다. 자세 모델에서는 원래 값이 정확히 복원되는 가중치만 16비트로 보관합니다. 네이티브 BF16을 지원하면 일부 선형층에서 입력을 반올림한 값과 남은 차이를 각각 BF16으로 곱해 FP32로 합산합니다. 지원하지 않으면 FP32로 계산합니다. GTX 1660 SUPER 6 GiB에서 384 × 512, 30fps, 3초짜리 마네킹 영상 한 건을 미리보기까지 처리하는 데 Windows 약 5분, WSL2 약 5분 34초가 걸렸습니다. 영상과 장비에 따라 시간과 메모리 사용량이 달라집니다. 짧은 구간으로 먼저 확인하세요.

`start --experimental-gpu`는 해당 실행에서만 여유 VRAM 검사를 건너뜁니다. 공간이 부족하면 도중에 멈출 수 있습니다. 나머지 설치 조건과 `doctor`의 기준은 유지합니다.

## 라이선스

누구나 이 도구의 자체 코드를 무료로 쓰고 상업적으로도 이용할 수 있습니다. [GNU AGPL 3.0 이상](LICENSE)을 적용합니다. 보증은 제공하지 않습니다.

[NOTICE](NOTICE) grants an AGPLv3 section 7 permission to combine marked project code at run time with the listed Meta components you obtain separately and lawfully.
It does not authorize joint distribution or waive source or attribution obligations.

[제7조 추가 허가와 관절표 이용 조건](THIRD_PARTY_NOTICES.md#실행-중-결합에-대한-추가-허가)을 확인하세요. 별도로 받은 SAM 3D Body와 DINOv3를 실행 중에 함께 쓰는 경우에만 이 허가가 적용됩니다.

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

전체 설치와 모델 준비를 마쳤다면 Playwright가 있는 Python에서 `python -B tests/check_gpu_web.py`로 실제 GPU 변환을 시험할 수 있습니다. Blender를 백그라운드로 실행해 동봉한 마네킹의 3초 영상을 만들고, 브라우저에서 업로드부터 결과 저장까지 진행합니다. 작업 폴더의 `gpu-check-*` 아래에 입력, 단계별 `timings.json`, 검증 기록과 저장한 파일을 남깁니다. 실험 옵션을 쓰려면 시험 명령 끝에 `--experimental-gpu`를 붙이세요.

`python -B tools/check_public_tree.py`는 검토한 파일과 해시, 경로, 주소, 비밀 값 형태, 두 바이너리 및 웹에서 제공하는 소스 ZIP을 검사합니다. Git 기록이 있으면 `--history`로 함께 검사합니다. 파일 변경을 검토한 뒤 기존 텍스트 파일의 해시만 `--refresh`로 갱신할 수 있습니다. 신규 파일과 바이너리는 `tools/public-files.json`에서 직접 검토하고 반영해야 합니다. 수정판을 제공하기 전에 실행 중인 코드와 빌드·설치에 필요한 모든 파일을 목록에 넣어 소스 ZIP을 실제 판과 일치시키세요.
