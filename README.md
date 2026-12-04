<div align="center">

# Angle-Based Squat Counter _ 실시간 월볼 스쿼트 카운터

YOLO26 Pose·Flask 기반 **스쿼트 깊이 판정 웹 서비스** (훈련용)

**개인 프로젝트 · 구현 2026.06 · 1차 개선 2026.09 · 2차 개선 2026.12**

<br>

<img src="docs/diagrams/assets/home.png" alt="Angle-Based Squat Counter 시작 화면" width="88%">

<br>

`Python` · `YOLO26 Pose` · `PyTorch` · `OpenCV` · `NumPy` · `Flask` · `JavaScript` · `Docker` · `pytest`

</div>

---

## 1. 프로젝트 개요

브라우저 카메라로 스쿼트 자세를 촬영하면, 앉음 깊이를 판정해 개수를 자동으로 세는 웹 서비스

- **배경**
  - HYROX 월볼은 심판이 스쿼트 깊이를 눈으로 보고 판정하는 종목
  - 심판에 따라 판단이 엇갈릴 수 있어 NO REP 판정을 둘러싼 논란이 많음- **문제**: 혼자 훈련하면 충분히 앉았는지 스스로 확인하기 어려움
- **개발 방식**: AI 코딩 도구(Claude)와 협업
- **기능**
  - 자동 카운트: 브라우저 카메라 → 포즈 추정 → 앉음 깊이 계산 → 개수 증가
  - 판정 기준: 일반 기준 / 대회 규정 선택
  - 심판 모드: 배번, 목표, NO-REP, REP +1, 리셋, UNBROKEN 달성, 시간 측정(선택), 헤드 저지 호출
  - 선수 모드: 배번, 완료 개수, 상태별 안내 문구
  - 사용법 안내: 실제 화면에서 설명할 곳만 비추는 5단계
- **범위**: 훈련용. 공식 판정 도구가 아니며, 공과 타깃은 확인하지 않음

<details>
<summary><b>용어 풀이</b></summary>

<br>

| 용어 | 뜻 |
|---|---|
| 월볼 | 무게가 있는 공을 들고 앉았다가 일어서며 벽의 타깃에 던지는 동작 |
| REP · NO-REP | 인정된 1회 · 인정되지 않은 동작 |
| UNBROKEN | 쉬지 않고 해낸 것 |
| 포즈 추정 | 영상 속 사람의 관절 위치(17개)를 찾는 것 |
| 엉덩이 높이 | (무릎 y - 엉덩이 y) ÷ 허벅지 길이. 선 자세 약 1.0, 엉덩이가 무릎 높이면 0 |
| 무릎 각도 | 엉덩이·무릎·발목이 이루는 각도. 선 자세에 가까울수록 180° |
| 상태 머신 | 서기 → 내려가기 → 앉기 → 올라오기 순서를 기억해 한 동작을 한 번만 세는 방식 |

</details>

### 1-1. 핵심 성과

| 항목 | 결과 | 상세 |
|---|---|---|
| 자동 카운트 | 브라우저 카메라로 앉음 깊이 판정, 심판·선수 화면 구현 | [4장](#4-처리-흐름) |
| 판정 기준 | 거리와 무관한 깊이 값 사용, 일반 기준 / 대회 규정 분리 | [5-1](#5-1-앉음-깊이-계산) |
| 추론 구조 | 추론을 전용 스레드 1개에서 실행 (요청마다 새 스레드에서 GPU 추론하면 약 4배 느림) | [6-2](#6-2-영상-처리-구조) |
| 자동 테스트 | 카운트 로직과 API 테스트 38개 | [5-4](#5-4-접속자별-상태) |

---

## 2. 주요 화면

### ① 사용법 안내

처음 접속하면 열리는 5단계 안내, 아무 곳이나 누르면 다음 단계

<p align="center">
  <img src="docs/diagrams/assets/guide.png" alt="사용법 안내: 실제 화면에서 설명할 곳만 비춤" width="88%">
</p>

### ② 심판 모드

개수 자동 카운트, 틀린 판정은 NO-REP · REP +1 버튼으로 수정

<p align="center">
  <img src="docs/diagrams/assets/judge.png" alt="심판 모드: 카메라 화면, 배번, 목표, 개수, 판정 버튼" width="88%">
</p>

### ③ 선수 모드

배번, 완료 개수, 상태별 안내 문구 표시

<p align="center">
  <img src="docs/diagrams/assets/athlete.png" alt="선수 모드: 카메라 화면, 배번, 완료 개수, 안내 문구" width="88%">
</p>

> 화면 속 인물은 AI로 생성한 이미지. 선 자세와 앉은 자세 이미지를 앱의 카메라 입력으로 넣어 캡처
>
> 헤드 저지 호출, UNBROKEN, 시간 측정은 같은 브라우저 화면에만 표시되며 다른 기기로 알림을 보내지 않음

---

## 3. 서비스 구조

<p align="center">
  <img src="docs/images/system-flow.png" alt="서비스 구조: 브라우저가 카메라 프레임과 조작을 보내고, Flask 서버가 접속자별 상태를 관리하며, 추론 전용 스레드가 포즈 추정과 판정을 수행" width="92%">
</p>

- **데이터 저장**: DB, 파일 저장 없음. 영상 프레임은 분석 후 버림
- **접속자 상태**: 개수와 목표는 접속자별로 서버 메모리에만 유지 (30분 미사용 또는 서버 재시작 시 초기화)

---

## 4. 처리 흐름

### 4-1. 카운트 흐름

<p align="center">
  <img src="docs/images/process-flow.png" alt="처리 흐름: 접속, 위치 잡기, 스쿼트, 개수 카운트, 목표 달성 단계별로 사용자, 웹 화면, 서버, 판정이 하는 일" width="92%">
</p>

| 단계 | 사용자 동작 | 처리 내용 |
|---|---|---|
| 1. 접속 | 판정 기준과 모드 선택 | 선택한 모드 화면 표시 |
| 2. 위치 잡기 | 카메라 시작, 전신이 보이게 45도 대각선으로 서기 (측면도 가능) | 선 자세 3프레임 확인, 정면에 가까우면 안내 |
| 3. 스쿼트 | 앉았다 일어서기 | 프레임마다 관절 좌표 추정, 앉음 깊이 계산 |
| 4. 개수 카운트 | 필요하면 NO-REP · REP +1 | 앉음 깊이에 닿는 순간 1회 |
| 5. 목표 달성 | 결과 확인 | 축하 배너 표시 |

<details>
<summary><b>더보기</b> (전송 조건, API 목록)</summary>

<br>

- 브라우저는 프레임의 긴 변을 640px 이하로 줄여 JPEG로 전송 (최대 약 30fps)
- 한 번에 한 프레임만 전송: 서버가 느리면 전송 속도도 함께 느려짐
- 화면에 여러 명이 보이면 가장 크게 보이는 사람을 선택
- `/api/status`를 뺀 `/api/*` 요청은 접속자를 구분하는 `X-Session-Id` 헤더 필요

| Method | Endpoint | 설명 |
|---|---|---|
| POST | `/api/frame` | JPEG 프레임 분석, 상태와 관절 좌표 반환 |
| GET | `/api/data` | 무릎 각도, 판정, 개수, 안내 문구 |
| GET | `/api/status` | 서버 상태 |
| POST | `/api/set-mode` | 판정 기준 변경 (`{"official": true}`) |
| POST | `/api/no-rep` | 마지막 1회 취소 |
| POST | `/api/add-rep` | 심판이 직접 1회 인정 |
| POST | `/api/reset-counter` | 개수 초기화 |
| POST | `/api/set-goal` | 목표 개수 변경 (`{"goal": 100}`) |
| POST | `/api/set-athlete` | 선수 배번 변경 (`{"name": "1024"}`) |

</details>

### 4-2. 시퀀스 다이어그램

<details>
<summary><b>프레임 분석 시퀀스 보기</b></summary>

<br>

```mermaid
sequenceDiagram
    actor U as 사용자
    participant F as 화면(브라우저)
    participant B as Flask 서버
    participant I as 추론 전용 스레드<br/>(YOLO26m-pose)
    participant S as 접속자별 상태<br/>(서버 메모리)

    U->>F: 모드 선택, 카메라 시작
    loop 카메라가 켜진 동안
        F->>B: POST /api/frame (JPEG)
        B->>I: 포즈 추정 요청
        I-->>B: 관절 17개 좌표
        B->>S: 앉음 깊이 반영, 상태 머신 갱신
        S-->>B: 개수, 판정, 안내 문구
        B-->>F: 상태와 관절 좌표
        F-->>U: 관절 표시, 개수 갱신
    end
    opt 심판이 판정을 바로잡을 때
        U->>F: NO-REP 또는 REP +1
        F->>B: POST /api/no-rep 또는 /api/add-rep
        B->>S: 개수 수정
        B-->>F: 수정된 개수
    end
```

</details>

---

## 5. 기능

### 5-1. 앉음 깊이 계산

- 무릎과 엉덩이의 높이 차이를 허벅지 길이로 나눠 카메라 거리의 영향을 줄임
- 좌우 다리를 평균 내지 않고 더 잘 보이는 다리 하나를 기준으로 계산
- 선 자세의 허벅지 길이를 기준으로 저장해, 대각선에서 허벅지가 짧게 보이는 것을 보정

<p align="center">
  <img src="docs/images/angle-calc.png" alt="앉음 깊이 계산: YOLO26m-pose 관절 좌표에서 더 잘 보이는 다리를 골라 허벅지 길이 대비 엉덩이 높이와 무릎 각도를 계산" width="92%">
</p>

<details>
<summary><b>더보기</b> (코드, 제외하는 좌표)</summary>

<br>

[squat_analyzer.py](src/squat_analyzer.py)

```python
def hip_height(self, hip, knee):
    thigh = math.hypot(hip['x'] - knee['x'], hip['y'] - knee['y'])
    if thigh == 0:
        return None
    return (knee['y'] - hip['y']) / thigh
```

- 관절 신뢰도가 0.5 미만인 다리는 제외
- 발목이 무릎·엉덩이보다 위이거나 무릎 각도가 30° 미만인 좌표는 제외 (팔이나 책상을 다리로 잡는 경우)

</details>

### 5-2. 반복 판정

| 기준 | 앉음 인정 | 다음 횟수 조건 |
|---|---|---|
| 일반 기준 | 엉덩이 높이 0.2 이하 **또는** 무릎 각도 85° 이하 | 높이 0.5 이상, 무릎 100° 이상으로 올라온 뒤 |
| 대회 규정 | 엉덩이가 무릎보다 아래 (높이 0 미만) | 완전히 일어선 뒤 (높이 0.8 이상) |

「일반 기준」은 연습을 위해 정한 값이며 공식 규정이 아님

<p align="center">
  <img src="docs/images/rep-state.png" alt="반복 판정 상태 머신: UP, DESCENDING, DOWN, ASCENDING. 앉음 깊이에 닿는 순간 1회, 대회 규정은 완전히 일어서야 다음 횟수" width="92%">
</p>

<details>
<summary><b>더보기</b> (코드, 오카운트 방지)</summary>

<br>

[squat_session.py](src/squat_session.py)

```python
HIP_DOWN = 0.2       # 일반 기준: 이하면 앉음
KNEE_DOWN = 85.0     # 일반 기준: 무릎 각도가 이하여도 앉음
HIP_OFFICIAL = 0.0   # 대회 규정: 이 값 미만이어야 앉음

def is_deep(self, height, knee):
    if self.official:
        return height < HIP_OFFICIAL
    return height <= HIP_DOWN or bool(knee) and knee <= KNEE_DOWN
```

- 선 자세를 3프레임 연속 확인한 뒤 카운트 시작
- 다리가 1초 넘게 안 보이면 선 자세부터 다시 확인
- 화면의 초록 표시와 카운트는 같은 함수(`is_deep`)를 사용

</details>

### 5-3. 카메라 방향과 상황별 안내

- 카메라는 무릎~허리 높이, 45도 대각선에서 촬영 (측면도 가능). 정면에 가까우면 개수를 세지 않음
- 상태 배지: OFF, 연결 중, 인식 중, 사람 없음, 다리 안 보임, 연결 끊김

<details>
<summary><b>더보기</b> (방향 판단, 안내 문구)</summary>

<br>

선 자세의 어깨 너비 ÷ 몸통 길이가 0.6을 넘으면 정면에 가깝다고 판단 (45° 대각선은 인정하도록 계산으로 정한 값, 실제 촬영 검증 전). 카운트를 시작한 뒤에는 정면 모습이 1.5초 넘게 이어질 때만 중단

| 상황 | 문구 |
|---|---|
| 선 자세 확인 전 | 똑바로 선 자세에서 시작하세요 |
| 정면에 가까움 | 몸을 옆으로 돌려주세요 |
| 깊이 미달로 일어섬 | 더 깊숙이 앉으세요 |
| 덜 일어선 채 다시 앉음 (대회 규정) | 완전히 일어선 후 다시 앉으세요 |
| 사람 미검출 | 카메라 앞에 서주세요 |
| 하반신 미검출 | 몸 전체(엉덩이~발목)가 보이도록 카메라에서 물러나 주세요 |
| 선 자세에서 두 어깨가 안 보임 (카운트는 계속) | 머리부터 발끝까지 보이게 해 주세요 |

</details>

### 5-4. 접속자별 상태

- 탭마다 고유 ID를 만들어 개수, 목표, 배번, 판정 기준을 접속자별로 분리
- 프레임 크기(1MB, 1280×1280 픽셀)와 접속자 수(200명) 제한

<details>
<summary><b>테스트 보기 (pytest 38개)</b></summary>

<br>

| 대상 | 검증 내용 |
|---|---|
| 카운트 로직 (`squat_session.py`) | 1회 카운트, 경계값, 중복 카운트 방지, 얕은 시도, 선 자세 확인, 검출 끊김, 허벅지 길이 보정, 정면 제외, 일반 기준·대회 규정 |
| API (`app.py`) | 접속자별 개수 분리, 잘못된 ID·프레임 거부, 접속자 수 제한, 심판의 개수 수정, 판정 기준 변경 |
| 각도 분석 (`squat_analyzer.py`) | 사람 다리로 보기 어려운 좌표 제외, 더 잘 보이는 다리 선택과 유지 |

- 포즈 모델은 가짜 객체로 대체, 검출 품질은 테스트 범위 밖

</details>

---

## 6. 문제 해결

### 6-1. 앉음 판단 기준

- **문제점**: 처음에는 골반 y좌표와 무릎 y좌표를 비교, 카메라 거리와 각도에 영향받고 경계 흔들림에 취약
- **시도**: 무릎 각도 두 기준(120° 이하 앉음, 130° 이상 일어섬) 상태 머신
- **해결 방법**: 높이 차이를 허벅지 길이로 나눠 거리와 무관한 값으로 바꾸고 무릎 각도를 함께 사용, 일반 기준과 대회 규정 분리
- **결과**: 규정의 표현(엉덩이가 무릎보다 아래)을 그대로 기준으로 사용, 두 기준 사이 간격으로 중복 카운트 방지

<p align="center">
  <img src="docs/images/trial-counting.png" alt="카운팅 기준 변화: 골반과 무릎 y좌표 비교, 무릎 각도 120도와 130도, 현재의 엉덩이 높이 비율과 무릎 각도" width="92%">
</p>

### 6-2. 영상 처리 구조

- **문제점**: `/video_feed` 요청 안에서 캡처와 추론을 실행해, 동시 요청 시 영상 스트림 멈춤
- **1차 해결**: 캡처와 추론을 백그라운드 스레드 1개로 분리. 서버에 연결한 웹캠만 사용 가능하고 모든 접속자가 개수를 공유하는 문제가 남음
- **해결 방법**: 브라우저 카메라로 전환하고 접속자별 상태 분리. 요청마다 새 스레드에서 GPU 추론을 하면 약 4배 느려져 추론은 전용 스레드 1개에서 실행
- **결과**: 각자의 기기 카메라를 사용하고 개수를 따로 관리

<p align="center">
  <img src="docs/images/trial-thread.png" alt="영상 처리 구조 변화: 요청 안에서 추론, 캡처 스레드 분리, 현재의 브라우저 카메라와 추론 전용 스레드" width="92%">
</p>

### 6-3. 판정 표시와 카운트 기준 불일치

- **문제점**: 화면의 깊이 판정과 실제 카운트 결과가 달라 혼동
- **원인**: 화면 판정과 카운트가 서로 다른 기준값을 따로 관리
- **해결 방법**: 화면의 앉음 판정(관절의 초록 표시)과 카운트가 같은 함수(`is_deep`)를 사용
- **결과**: 화면 판정과 카운트 결과 일치

<details>
<summary><b>더보기</b> (MediaPipe API 폐기)</summary>

<br>

### 6-4. MediaPipe API 폐기

- **문제점**: MediaPipe 0.10.35에서 `mp.solutions` API 사용 불가
- **원인**: 해당 버전에서 `mp.solutions` API 폐기
- **해결 방법**: YOLOv8m-pose(ultralytics)로 전환, COCO 관절 17개 형식에 맞춰 각도 계산 인덱스 지정
- **결과**: 관절 좌표와 신뢰도 추출 (이후 YOLO26m-pose로 업그레이드, 관절 17개 형식 동일)

</details>

---

## 7. 한계와 개선 방향

**한계**

- **카메라 높이**: 높은 곳에서 내려다보면 깊게 앉아도 엉덩이가 무릎보다 위로 보여, 특히 대회 규정에서 인정되지 않을 수 있음
- **정확도 미측정**: 실제 촬영 영상으로 카운트 정확도와 대각선 촬영의 오차를 측정하지 않음
- **판정 범위**: 스쿼트 깊이만 판정. 공을 던졌는지, 타깃에 맞았는지는 확인하지 않음
- **심판 호출**: 화면 표시만 하며 알림 전송 기능 없음
- **서버 추론 지연**: 네트워크와 서버 성능에 따라 반응이 느려지고 빠른 동작은 놓칠 수 있음
- **서버 구조**: 상태가 메모리에 있어 서버 프로세스 1개만 지원
- **배포**: 아직 배포하지 않음. 브라우저 카메라는 `localhost` 또는 HTTPS에서만 열림

**개선 방향**

- 실제 촬영 영상으로 카운트 정확도 측정
- HTTPS 배포로 태블릿에서 접속
- 다양한 촬영 각도와 환경에서 기준값 조정

---

## 8. 프로젝트를 하며 배운 점

- **포즈 추정**: 관절 좌표를 그대로 쓰기보다 신뢰도와 다리 모양을 함께 확인해야 잘못 잡힌 좌표를 거를 수 있음
- **판정 규칙**: 기준 하나로 판단하면 경계에서 흔들리므로, 앉음과 일어섬 기준 사이에 간격이 필요함
- **실시간 처리**: 추론을 어느 스레드에서 실행하는지가 속도에 영향을 줌
- **사용자 화면**: 심판과 선수에게 필요한 정보가 달라 화면을 나눠 구성

---

## 9. 설치 및 실행

**로컬 실행** (Windows, Python 3.10, 카메라 필요)

```bash
git clone https://github.com/Jenny5789/angle-based-squat-counter.git
cd angle-based-squat-counter
py -3.10 -m venv squatcounter
squatcounter\Scripts\activate
python -m pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python app.py
```

`http://localhost:5000` 접속. 첫 실행 시 `yolo26m-pose.pt` 가중치 자동 다운로드

<details>
<summary><b>더보기</b> (GPU 조건, 설정, 테스트, 배포 설정)</summary>

<br>

- `torch` 설치 줄은 NVIDIA GPU(CUDA 12.1 기준)를 쓸 때만 필요
- 환경변수(선택): `POSE_MODEL`(예: `yolo26n-pose.pt`), `PORT`(기본 5000), `SECRET_KEY`(미설정 시 `dev`)

**테스트**

```bash
pytest tests/test_squat_session.py tests/test_app.py -v
```

**배포 설정** (Hugging Face Spaces, Docker SDK. 아직 배포하지 않음)

- `Dockerfile`: CPU에서 `yolo26n-pose.pt` 사용, 7860 포트
- Spaces에 올릴 때는 Space의 `README.md` 맨 위에 아래 설정이 필요

```yaml
---
title: Angle-Based Squat Counter
sdk: docker
app_port: 7860
license: agpl-3.0
---
```

</details>

---

## 10. 디렉터리 구성

```
app.py              Flask 앱, 프레임 분석 API, 접속자별 상태
src/                포즈 추정, 각도 계산, 반복 판정
templates/          웹 화면 (HTML)
static/             CSS, JavaScript, 배경 이미지
tests/              자동 테스트
docs/               README 이미지, 도식 원본, 스프린트 문서
Dockerfile          배포 이미지
```

---

## 11. 모델과 이미지 출처

- 포즈 추정 모델: [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26m-pose ([AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html), 공개 배포 시 소스 공개 필요)
- 화면 속 인물: AI 생성 이미지
