<!-- SPDX-License-Identifier: AGPL-3.0-or-later | Copyright 2026 dogfooter and contributors | AGPL section 7(b) attribution applies. See NOTICE. -->
# 로컬 영상 준비 API

`start`가 표시하는 IPv4 루프백 주소만 사용한다. 요청의 Host는 해당 주소와 포트로 제한한다. 쓰기 요청은 같은 주소의 Origin, `X-VTA-Request: 1`, 단일 Content-Length가 필요하다. 전송 인코딩과 압축 본문은 받지 않는다. 업로드를 제외한 쓰기는 UTF-8 JSON 객체로 1 MiB까지 허용한다. 오류는 HTTP 상태와 `{"error":"..." }`만 전달한다.

| 요청 | 본문 또는 응답 |
| --- | --- |
| POST `/api/uploads` | `application/octet-stream`으로 파일 본문만 보낸다. 201 응답에서 일회용 `upload`와 초 단위 `seconds`, 크기·fps·만료 시각을 받는다. |
| POST `/api/links` | `{"url":"https://media.example.org/clip.mp4"}` 형식으로 보내면 같은 응답을 받는다. 브라우저에서 대상 사이트에 직접 요청하지 않는다. |
| POST `/api/jobs` | `{"upload":"…","start":0,"end":3}`으로 구간을 정한다. 202 응답의 `id`가 작업 번호다. 추가 경로나 제한 해제 옵션은 받지 않는다. |
| GET `/api/jobs`와 `/api/jobs/{id}` | 최근 50건의 요약과 개별 진행 상태를 읽는다. `queued`, `running` 뒤 `needs_user`이면 구간 준비가 끝났다. `available`이 거짓이면 추론을 시작할 수 없다. |
| POST `/api/jobs/{id}/select` | `{"frame":0,"point":[0.5,0.4],"exclude":[]}` 형식이다. 프레임은 0부터, 좌표는 좌상단 기준 0~1이다. 제외점은 최대 8개다. 추론이 연결되면 추적과 변환을 차례로 실행한다. 새 선택은 이전 결과의 제공을 막는다. |
| POST `/api/jobs/{id}/cancel` 또는 `resume` | `{}`를 보낸다. 진행 중 취소는 `canceling` 뒤 `canceled`로 바뀐다. 종료·재시작으로 중단된 `interrupted` 작업도 명시적으로 재개한다. 구간 준비 또는 사람 추적부터 다시 시작한다. |
| POST `/api/jobs/{id}/rights` | `{"kind":"self_shot","confirmed":true}`로 출처와 권한을 확인한다. `kind`는 `self_shot`, `live_action`, `game_capture`, `other` 중 하나다. `note`는 선택 사항이다. 확인을 철회해도 재계산하지 않는다. |
| GET `/api/jobs/{id}/files/{name}` | 출처와 이용 권한을 확인했을 때만 정규화한 `clip`을 받을 수 있다. `motion`, `inplace`, `contacts`, `compare`는 완료된 이번 실행의 검증 기록에 있는 파일만 허용한다. 원본과 내부 기록은 제공하지 않는다. |

현재 기본 실행에서 작업은 구간 준비 뒤 멈춘다. 가짜 백엔드는 자동 시험에서만 주입한다. 실제 엔진을 연결할 때 `Backend.process`는 취소 신호를 감시하며 추적 후 변환을 수행한다. 각 실행의 `verified.json`은 해당 실행 번호와 클립·엔진 기록·약관 사본·결과의 SHA-256을 묶는다. 제공 시점에 `clip.json`, `draft.json`의 상업 이용 판정, `terms.txt`와 결과 해시를 다시 확인한다. 해시는 로컬 변경과 잘못된 실행 연결을 탐지하는 수단이다. 모델 약관과 영상 권리는 사용자가 직접 검토한다.
