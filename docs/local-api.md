<!-- SPDX-License-Identifier: AGPL-3.0-or-later | Copyright 2026 dogfooter and contributors | AGPL section 7(b) attribution applies. See NOTICE. -->
# 로컬 영상 준비 API

`start`가 표시하는 IPv4 루프백 주소만 사용한다. 요청의 Host는 해당 주소와 포트로 제한한다. 쓰기 요청은 같은 주소의 Origin, `X-VTA-Request: 1`, 단일 Content-Length가 필요하다. 전송 인코딩과 압축 본문은 받지 않는다. 업로드를 제외한 쓰기는 UTF-8 JSON 객체로 1 MiB까지 허용한다. 오류는 HTTP 상태와 `{"error":"..." }`만 전달한다.

| 요청 | 본문 또는 응답 |
| --- | --- |
| POST `/api/uploads` | `application/octet-stream`으로 파일 본문만 보낸다. 201 응답에서 일회용 `upload`와 초 단위 `seconds`, 크기·fps·만료 시각을 받는다. |
| POST `/api/links` | `{"url":"https://media.example.org/clip.mp4"}` 형식으로 보내면 같은 응답을 받는다. 브라우저에서 대상 사이트에 직접 요청하지 않는다. |
| POST `/api/jobs` | `{"upload":"…","start":0,"end":3}`으로 구간을 정한다. 202 응답의 `id`가 작업 번호다. 추가 경로나 제한 해제 옵션은 받지 않는다. |
| GET `/api/jobs`와 `/api/jobs/{id}` | 최근 50건의 요약과 개별 진행 상태를 읽는다. `queued`, `running` 뒤 `needs_user`이면 구간 준비가 끝났다. `available`이 거짓이면 추론을 시작할 수 없다. |
| POST `/api/jobs/{id}/range` | `{"start":1,"end":4}`로 기존 영상의 구간을 바꾼다. 원본 범위와 한도를 확인한 뒤 이전 선택과 권한 확인을 초기화하고 구간을 다시 준비한다. |
| POST `/api/jobs/{id}/preview` | `{"view":"clip"}` 또는 완료된 작업의 `compare`, `side`를 요청한다. 권한 확인 전에도 사람 선택과 비교에 필요한 무음 미리보기를 별도로 인코딩한다. 작업당 한 건, 전체 두 건까지 동시 처리하며 최대 960 × 540픽셀, 600프레임, 21초, 12 MiB 미만이다. |
| POST `/api/jobs/{id}/render` | 완료된 작업의 `preview`가 `sticks`나 `missing`일 때 `{}`로 미리보기만 다시 만든다. 같은 실행의 원본과 보정 데이터가 일치해야 한다. 취소·중단·실패해도 이미 검증된 FBX와 곁 파일을 유지하고 `done`으로 돌아간다. |
| POST `/api/jobs/{id}/select` | `{"frame":0,"point":[0.5,0.4],"exclude":[]}` 형식이다. 프레임은 0부터, 좌표는 좌상단 기준 0~1이다. 제외점은 최대 8개다. `available`이 참이면 추적과 변환을 차례로 실행한다. 새 선택은 이전 결과의 제공을 막는다. |
| POST `/api/jobs/{id}/cancel` 또는 `resume` | `{}`를 보낸다. 진행 중 취소는 `canceling` 뒤 `canceled`로 바뀐다. 종료·재시작으로 중단된 `interrupted` 작업도 명시적으로 재개한다. 구간 준비 또는 사람 추적부터 다시 시작한다. |
| POST `/api/jobs/{id}/rights` | `{"kind":"self_shot","confirmed":true}`로 출처와 권한을 확인한다. `kind`는 `self_shot`, `live_action`, `game_capture`, `other` 중 하나다. `note`는 선택 사항이다. 확인을 철회해도 재계산하지 않는다. |
| GET `/api/jobs/{id}/files/{name}` | 출처와 이용 권한을 확인했을 때만 정규화한 `clip`을 받을 수 있다. `motion`, `inplace`, `contacts`, `compare`는 완료된 이번 실행의 검증 기록에 있는 파일만 허용한다. 원본과 내부 기록은 제공하지 않는다. |
| POST `/api/jobs/{id}/delete` | `{"confirm":true}`를 보내면 해당 작업의 로컬 사본과 결과를 지운다. 진행 중이거나 미리보기를 만드는 동안은 거절한다. |

개별 응답의 `seconds`와 `source_fps`는 원본 기준이다. `phase`는 구간 준비부터 추적, 변환, 보정, 검사, 미리보기까지 현재 단계를 표시한다. 변환 중에는 `progress(done, total, phase)`로 세부 단계를 알릴 수 있다. 추적 중 `TrackingIssue("occluded", 12)`를 보고하면 화면은 `issue`의 종류와 구간 내 0부터 센 프레임 번호로 문제 장면을 연다. 종류는 `lost`, `occluded`, `cut`을 지원한다.

완료된 작업의 `views`에는 비교 영상과 옆모습의 제공 여부가 담긴다. 백엔드는 `verified.json`의 선택 항목인 `warning`에 `{"kind":"cut","frame":3}` 같은 경고를, `side`에 `side.mp4`의 SHA-256을 기록할 수 있다. 미리보기는 인코딩 전후에 해시와 실행 번호를 검사한다. 파일 저장은 별도로 권한 확인과 검증을 거친다.

`preview`는 마네킹과 옆모습을 만든 `rendered`, 뼈대 비교 영상으로 대체한 `sticks`, 둘 다 만들지 못한 `missing` 중 하나다. 예전 결과에는 값이 없을 수 있다. `warnings`는 보정 확인 구간을 최대 32개까지 담는다. 각 항목의 `start`와 `end`는 양 끝을 포함하는 0 기준 프레임 번호다. `kind`는 `camera`, `contact`, `limb`, `sides`, `tracking`, `pose` 중 하나다. 화면에는 1부터 센 번호를 표시한다.

서버를 시작할 때 환경과 모델, 하드웨어를 검사해 로컬 변환 가능 여부를 정한다. 준비되지 않은 PC는 구간 준비와 사람 선택까지 가능하다. GPU 실험 옵션은 시작 명령에서만 받을 수 있다. HTTP 요청으로 실행 환경이나 백엔드를 바꿀 수 없다.

`LocalBackend`는 클릭 지점 확인, 인물 추적, 2D 관절 검출, 3D 자세 추정, 보정·출력의 다섯 프로세스를 순서대로 실행한다. 표준 입력과 작업 폴더의 제어용 JSON으로 요청과 진행 상황을 전달한다. 영상·마스크·관절 배열은 작업 안에 파일로 저장한다. 같은 데이터 폴더를 쓰는 실행기끼리는 GPU 계산 잠금을 공유한다. 중지하면 현재 프로세스와 하위 프로세스를 종료한다. 입력, 선택, 카메라, 모델, 정밀도와 옵션을 대조하고 해시가 일치하는 완료 조각만 이어 쓴다. `timings.json`은 로컬 측정용이며 HTTP 응답에 포함하지 않는다.

각 실행의 `verified.json`은 해당 실행 번호와 클립·엔진 기록·약관 사본·결과의 SHA-256을 묶는다. 제공 시점에 `clip.json`, `draft.json`의 상업 이용 판정, `terms.txt`와 결과 해시를 다시 확인한다. 해시는 로컬 변경과 잘못된 실행 연결을 탐지하는 수단이다. 모델 약관과 영상 권리는 사용자가 직접 검토한다.
