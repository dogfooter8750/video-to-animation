<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
# 로컬 영상 준비 API

`start`가 표시하는 IPv4 루프백 주소만 사용한다. 요청의 Host는 해당 주소와 포트로 제한한다. 쓰기 요청은 같은 주소의 Origin, `X-VTA-Request: 1`, 단일 Content-Length가 필요하다. 전송 인코딩과 압축 본문은 받지 않는다. 업로드를 제외한 쓰기는 UTF-8 JSON 객체로 1 MiB까지 허용한다. 오류는 HTTP 상태와 `{"error":"..." }`만 전달한다. 본문이 남은 쓰기 요청을 거절하면 답을 보낸 뒤 남은 본문을 최대 60초(다른 사이트의 요청은 1초) 받아 버리고 연결을 닫는다.

| 요청 | 본문 또는 응답 |
| --- | --- |
| POST `/api/uploads` | `application/octet-stream`으로 파일 본문만 보낸다. 201 응답에서 일회용 `upload`와 초 단위 `seconds`, 크기·fps·만료 시각을 받는다. `begins`는 그림이 소리보다 늦게 시작하는 파일에서 그림이 시작하는 시각이고, 그 밖에는 0이다. |
| POST `/api/links` | `{"url":"https://media.example.org/clip.mp4"}` 형식으로 보내면 같은 응답을 받는다. 브라우저에서 대상 사이트에 직접 요청하지 않는다. |
| POST `/api/jobs` | `{"upload":"…","start":0,"end":3}`으로 구간을 정한다. 202 응답의 `id`가 작업 번호다. 추가 경로나 제한 해제 옵션은 받지 않는다. |
| GET `/api/jobs`와 `/api/jobs/{id}` | 최근 50건의 요약과 개별 진행 상태를 읽는다. 요약의 `thumb`이 참이면 그 작업에 작은 그림이 있다. `queued`, `running` 뒤 `needs_user`이면 구간 준비가 끝났다. 구간 준비는 변환과 다른 줄에서 처리해 다른 작업이 변환 중이어도 끝난다. 추적, 변환, 미리보기 다시 만들기는 한 번에 한 작업만 한다. 2초 시험은 구간을 준비한 뒤 `queued`로 차례를 기다린다. `available`이 거짓이면 추론을 시작할 수 없다. |
| POST `/api/jobs/{id}/range` | `{"start":1,"end":4}`로 기존 영상의 구간을 바꾼다. 원본 범위와 한도를 확인한 뒤 이전 선택과 권한 확인을 초기화하고 구간을 다시 준비한다. |
| POST `/api/jobs/{id}/preview` | `{"view":"clip"}` 또는 완료된 작업의 `compare`, `side`를 요청한다. 권한 확인 전에도 사람 선택과 비교에 필요한 무음 미리보기를 별도로 인코딩한다. 작업당 한 건, 전체 두 건까지 동시 처리하며 최대 960 × 540픽셀, 600프레임, 21초, 12 MiB 미만이다. |
| POST `/api/jobs/{id}/render` | 완료된 작업의 `preview`가 `sticks`나 `missing`일 때 `{}`로 미리보기만 다시 만든다. 같은 실행의 원본과 보정 데이터가 일치해야 한다. 취소·중단·실패해도 이미 검증된 FBX와 곁 파일을 유지하고 `done`으로 돌아간다. |
| POST `/api/jobs/{id}/select` | `{"frame":0,"point":[0.5,0.4],"exclude":[]}` 형식이다. 프레임은 0부터, 좌표는 좌상단 기준 0~1이다. 제외점은 최대 8개다. `available`이 참이면 추적과 변환을 차례로 실행한다. 새 선택은 이전 결과의 제공을 막는다. 누른 자리에서 사람을 찾지 못했는데도 변환할 때는 `"unfound":[1]`을 함께 보낸다. 작업 응답의 `unfound`에 그대로 남고, 화면은 결과에 경고 한 줄을 더한다. 추적에는 쓰지 않는다. |
| POST `/api/jobs/{id}/select` (여러 명) | `{"frame":0,"points":[[0.15,0.55],[0.4,0.6]]}` 형식이다. 점은 2개에서 9개까지이고 서로 0.02(정규화 좌표) 이상 떨어져야 한다. 모두 같은 프레임의 사람이다. 점 하나는 위의 한 명 형식(`point`)으로 보낸다. `unfound`에는 점을 보낸 순서의 번호(1부터)를 넣는다. 선택하면 `group`이 생기고 한 명씩 차례로 변환한다. 새 선택은 이전 결과를 지운다. |
| POST `/api/jobs/{id}/find` | `{"frame":0}`을 보내면 그 프레임의 사람 후보 `{"frame":0,"people":[{"box":[x0,y0,x1,y1],"point":[x,y],"score":0.7}]}`를 동기로 돌려준다(좌표는 0~1). `"points":[[x,y]]`(1~9개)를 함께 보내면 그 점에 있는 사람만 돌려준다. 점 가까이부터 보고, 점마다 사람을 찾으면 바로 멈춘다(변환 전 확인용). 작업에는 아무것도 저장하지 않는다. 구간 준비가 끝난 작업만 가능하고 동시에 한 건만 처리한다. 그 작업의 변환을 시작하거나 서버를 끄면 하던 찾기를 끝낸다. |
| POST `/api/jobs/{id}/retry` | `{}`를 보낸다. 여러 명 작업이 끝난 뒤 실패한 사람(잘린 영상이 있는 사람)만 다시 변환한다. 끝난 사람은 건드리지 않는다. 다시 할 사람이 없으면 409다. |
| POST `/api/jobs/{id}/cancel` 또는 `resume` | `{}`를 보낸다. 진행 중 취소는 `canceling` 뒤 `canceled`로 바뀐다. 종료·재시작으로 중단된 `interrupted` 작업도 명시적으로 재개한다. 구간 준비 또는 사람 추적부터 다시 시작한다. |
| POST `/api/jobs/{id}/rights` | `{"kind":"self_shot","confirmed":true}`로 출처와 권한을 확인한다. `kind`는 `self_shot`, `live_action`, `game_capture`, `other` 중 하나다. `note`는 선택 사항이다. 확인을 철회해도 재계산하지 않는다. |
| GET `/api/jobs/{id}/files/{name}` | 출처와 이용 권한을 확인했을 때만 정규화한 `clip`을 받을 수 있다. `motion`, `inplace`, `contacts`, `compare`, 여러 명이면 `stage`(무대 전체 FBX)와 `all`(모두 받기 ZIP), 사람별 `p{번호}-motion`·`p{번호}-inplace`·`p{번호}-contacts`는 완료된 이번 실행의 검증 기록에 있는 파일만 허용한다(번호는 1부터). 원본과 내부 기록은 제공하지 않는다. 권한 확인 없이 받는 이름은 둘이다. `thumb`은 준비한 클립의 첫 장면을 가로 160픽셀 JPEG로 준다. `log`는 상태, 단계, 오류 코드, 영상 크기와 걸린 시간, PC 환경만 담은 JSON이며 파일 이름과 경로는 담지 않는다. |
| POST `/api/jobs/{id}/delete` | `{"confirm":true}`를 보내면 해당 작업의 로컬 사본과 결과를 지운다. 진행 중이거나 미리보기를 만드는 동안은 거절한다. |

개별 응답의 `seconds`와 `source_fps`는 원본 기준이다. 그림이 소리보다 늦게 시작하는 파일도 시간은 파일의 맨 앞부터 세며, 그림이 시작하기 전은 첫 그림으로 채운다. `phase`는 구간 준비부터 추적, 변환, 보정, 검사, 미리보기까지 현재 단계를 표시한다. 변환 중에는 `progress(done, total, phase)`로 세부 단계를 알릴 수 있다. 추적 중 `TrackingIssue("occluded", 12)`를 보고하면 화면은 `issue`의 종류와 구간 내 0부터 센 프레임 번호로 문제 장면을 연다. 종류는 `lost`, `occluded`, `cut`, `nobody`를 지원한다. `nobody`는 누른 점에서 사람을 찾지 못했고 누른 장에서 10장 안에 놓치거나 가려졌을 때이며, 추적 방법과 결과는 같고 안내만 다르다. 더 뒤에서 놓치면 `lost`나 `occluded`로 남고 장 번호를 함께 보인다.

완료된 작업의 `views`에는 비교 영상과 옆모습의 제공 여부가 담긴다. 백엔드는 `verified.json`의 선택 항목인 `warning`에 `{"kind":"cut","frame":3}` 같은 경고를, `side`에 `side.mp4`의 SHA-256을 기록할 수 있다. 미리보기는 인코딩 전후에 해시와 실행 번호를 검사한다. 파일 저장은 별도로 권한 확인과 검증을 거친다.

`preview`는 마네킹과 옆모습을 만든 `rendered`, 뼈대 비교 영상으로 대체한 `sticks`, 둘 다 만들지 못한 `missing` 중 하나다. 예전 결과에는 값이 없을 수 있다. `warnings`는 보정 확인 구간을 최대 32개까지 담는다. 각 항목의 `start`와 `end`는 양 끝을 포함하는 0 기준 프레임 번호다. `kind`는 `camera`, `contact`, `limb`, `sides`, `tracking`, `pose` 중 하나다. 화면에는 1부터 센 번호를 표시한다.

서버를 시작할 때 환경과 모델, 하드웨어를 검사해 로컬 변환 가능 여부를 정한다. 준비되지 않은 PC는 구간 준비와 사람 선택까지 가능하다. GPU 실험 옵션은 시작 명령에서만 받을 수 있다. HTTP 요청으로 실행 환경이나 백엔드를 바꿀 수 없다.

`LocalBackend`는 클릭 지점 확인, 인물 추적, 2D 관절 검출, 3D 자세 추정, 보정·출력의 다섯 프로세스를 순서대로 실행한다. 표준 입력과 작업 폴더의 제어용 JSON으로 요청과 진행 상황을 전달한다. 영상·마스크·관절 배열은 작업 안에 파일로 저장한다. 같은 데이터 폴더를 쓰는 실행기끼리는 GPU 계산 잠금을 공유한다. 중지하면 현재 프로세스와 하위 프로세스를 종료한다. 입력, 선택, 카메라, 모델, 정밀도와 옵션을 대조하고 해시가 일치하는 완료 조각만 이어 쓴다. `timings.json`은 로컬 측정용이며 HTTP 응답에 포함하지 않는다.

각 실행의 `verified.json`은 해당 실행 번호와 클립·엔진 기록·약관 사본·결과의 SHA-256을 묶는다. 제공 시점에 `clip.json`, `draft.json`의 상업 이용 판정, `terms.txt`와 결과 해시를 다시 확인한다. 해시는 로컬 변경과 잘못된 실행 연결을 탐지하는 수단이다. 모델 약관과 영상 권리는 사용자가 직접 검토한다.

## 여러 사람

`select`에 `points`(2~9개)를 보내면 작업은 사람마다 번호를 붙여 차례로 변환한다. 번호는 점을 보낸 순서의 1~9다. 같은 작업에서 한 명 `select`를 다시 보내면 `group`이 사라지고 이전과 같은 한 사람 흐름이 된다. 실행 중에는 선택을 바꿀 수 없고(409) 같은 작업에서 한 번에 한 건만 돈다.

개별 응답의 `group`은 한 명 작업에서는 `null`이다. 여러 명이면 다음을 담는다.

| 필드 | 뜻 |
| --- | --- |
| `count`, `points`, `frame` | 고른 인원, 보낸 점, 고른 프레임 |
| `step` | `people`(번호 잇기), `persons`(한 명씩 변환), `stage`(무대에 모으기), `export`(내보내기), `done` |
| `current` | 지금 변환하는 사람 번호(없으면 `null`) |
| `people[]` | `n`, `state`(`waiting`·`running`·`done`·`failed`), `error`(실패 이유 코드 또는 `null`), `frame`(놓친 프레임, 구간 기준 0부터), `files`(받을 수 있는 `motion`·`inplace`·`contacts`) |
| `warnings[]` | 확인할 구간 최대 64개. `kind`는 `lost`(놓침), `cross`(교차), `swap`(번호 교환 의심), `filled`(가려져 채움)이고 `person`은 번호, `start`·`end`는 양 끝을 포함하는 0 기준 프레임이다. |
| `failed[]`, `retryable[]` | 실패한 사람 번호, 다시 돌릴 수 있는 사람 번호(잘린 영상이 남은 사람) |

`phase`는 한 명 흐름의 값(`track`, `convert`, `smooth`, `verify`, `preview`)에 `people`(번호 잇기), `stage`, `export`가 더해진다. `done`·`total`은 지금 단계의 프레임 수다. 한 사람이 실패해도 작업은 이어지고, 하나라도 끝났다면 작업 상태는 `done`이며 `group.failed`에 실패한 번호가 남는다. 모두 실패하면 `failed`다. 중지하거나 서버가 멈추면 `resume`이 끝나지 않은 사람부터 이어 간다.

`space`는 여러 명이면 `per_person`(사람 한 명을 더할 때 늘어나는 바이트)을 함께 준다. 시작 전에 `필요량 = 한 명 작업량 + (인원 − 1) × per_person`을 확인하고 모자라면 `disk`(507)로 거절한다. 한 사람이 끝날 때마다 그 사람의 중간 파일(추적 영상, 마스크, 프레임, 2D·3D 추정 조각)을 서버가 지우고 `clip.mp4`, `motion.fbx`, `inplace.fbx`, `contacts.json`, 검증 기록과 무대에 쓸 풀어 낸 동작만 남긴다.

`stage`는 사람마다 `Person<번호>` 뼈대가 든 FBX 한 개다(Z 위, X 오른쪽, Y 카메라 반대쪽, 미터). `all`은 `stage.fbx`와 끝난 사람마다 `p{번호}-motion.fbx`, `p{번호}-inplace.fbx`, `p{번호}-contacts.json`을 담은 ZIP이다. 압축하지 않고 항목 순서와 시각이 고정되어 같은 입력은 같은 바이트다. 파일 제공 조건은 한 사람과 같고, 사람별 파일은 `person-{번호}-motion.fbx`처럼 받는다.
