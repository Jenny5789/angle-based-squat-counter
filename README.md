---
title: Angle-Based Squat Counter
sdk: docker
app_port: 7860
license: agpl-3.0
---

<div align="center">

# Angle-Based Squat Counter

YOLO26 Pose·Flask로 구현한 **실시간 월볼 스쿼트 카운터** (훈련용)

`Python` · `YOLO26 Pose` · `PyTorch` · `OpenCV` · `NumPy` · `Flask` · `JavaScript`

</div>

---

## 1. 프로젝트 개요

- **배경:** HYROX 월볼 종목은 심판이 스쿼트 깊이를 눈으로 판정, 심판 재량에 따라 NO COUNT 발생
- **목표:** 카메라 영상으로 스쿼트 깊이를 판정하고 개수를 자동으로 세기
- **기간:** 2026.06 (구현), 2026.09 ~ 2026.12 (개선)
- **역할:** 개인 프로젝트 (기획, 포즈 추정, 카운팅 로직, 백엔드, 웹 UI)
- **범위:** 훈련용. 공식 판정 도구가 아니며, 공과 타깃은 확인하지 않음

| 영역 | 기술 | 사용 이유 |
| --- | --- | --- |
| 포즈 추정 | YOLO26m-pose (ultralytics), PyTorch | 관절 17개 좌표와 신뢰도, GPU 있으면 CUDA 추론 |
| 영상 처리 | getUserMedia, OpenCV | 브라우저 카메라 프레임을 JPEG로 전송, 서버에서 디코딩 |
| 각도, 깊이 계산 | NumPy | 무릎 각도와 허벅지 길이 대비 엉덩이 높이 |
| 백엔드 | Flask, waitress | 프레임 분석 API, 접속자별 상태 관리 |
| 프론트엔드 | HTML, CSS, JavaScript | 카메라 촬영, 관절 표시, 심판·선수 화면 |
| 개발 도구 | VS Code, Git, GitHub, venv (Python 3.10) | 개발 환경, 버전 관리, Python 가상 환경 |

---

## 2. 서비스 구조

<p align="center">
  <img src="docs/images/system-flow.png" alt="서비스 구조: 브라우저가 카메라 프레임과 조작을 보내고, Flask 서버가 접속자별 상태를 관리하며, 추론 전용 스레드가 포즈 추정과 판정을 수행" width="100%" />
</p>

- **현재 구조:** 브라우저 카메라 → `POST /api/frame` → 포즈 추정 → 접속자별 판정 → 상태와 관절 좌표 응답
- **데이터 저장:** DB, 파일 저장 없음. 영상 프레임은 분석 후 버리고, 개수와 목표는 접속자별로 서버 메모리에만 유지 (30분 미사용 또는 서버 재시작 시 초기화)

---

## 3. 처리 흐름

<p align="center">
  <img src="docs/images/process-flow.png" alt="처리 흐름: 접속, 위치 잡기, 스쿼트, 개수 카운트, 목표 달성 단계별로 사용자, 웹 화면, 서버, 판정이 하는 일" width="100%" />
</p>

---

## 4. 주요 화면

<p align="center">
  <img src="docs/images/screens.png" alt="주요 화면: 시작 화면, 사용법 안내, 심판 모드, 선수 모드" width="90%" />
</p>

> 심판·선수 모드의 인물은 AI로 생성한 이미지. 선 자세와 앉은 자세 이미지를 현재 앱의 카메라 입력으로 넣어 캡처한 것

| 화면 | 내용 |
| --- | --- |
| 시작 화면 | 일반 기준 / 대회 규정 선택, 심판 모드 / 선수 모드 선택 |
| 사용법 안내 | 처음 접속하면 열림. 실제 화면에서 설명할 곳만 비추는 5단계, 아무 곳이나 누르면 다음 |
| 심판 모드 | 배번, 목표, 개수, NO-REP, REP +1, 리셋, UNBROKEN 달성, 시간 측정(선택), 헤드 저지 호출 |
| 선수 모드 | 배번, 완료 개수, 상태별 안내 문구 |

헤드 저지 호출, UNBROKEN, 시간 측정은 같은 브라우저 화면에만 표시되며 다른 기기로 알림을 보내지 않음

---

## 5. 주요 기능

### 5-1. 앉음 깊이 계산

- **이유:** 화면 좌표의 높이만 비교하면 카메라 거리의 영향을 받고, 측면 촬영에서는 먼 쪽 다리가 가려짐

<p align="center">
  <img src="docs/images/angle-calc.png" alt="앉음 깊이 계산: YOLO26m-pose 관절 좌표에서 더 잘 보이는 다리를 골라 허벅지 길이 대비 엉덩이 높이와 무릎 각도를 계산" width="100%" />
</p>

- **결과:** 선 자세 약 1.0, 엉덩이가 무릎 높이면 0, 무릎보다 아래면 음수. 선 자세의 허벅지 길이를 기준으로 저장해 대각선에서 허벅지가 짧게 보이는 것을 보정

<details>
<summary>코드: 허벅지 길이 대비 엉덩이 높이</summary>

<br />

[squat_analyzer.py](src/squat_analyzer.py)

```python
def hip_height(self, hip, knee):
    thigh = math.hypot(hip['x'] - knee['x'], hip['y'] - knee['y'])
    if thigh == 0:
        return None
    return (knee['y'] - hip['y']) / thigh
```

</details>

### 5-2. 반복 판정

| 기준 | 앉음 인정 | 다음 횟수 조건 |
| --- | --- | --- |
| 일반 기준 | 엉덩이 높이 0.2 이하 **또는** 무릎 각도 85° 이하 | 높이 0.5 이상, 무릎 100° 이상으로 올라온 뒤 |
| 대회 규정 | 엉덩이가 무릎보다 아래 (높이 0 미만) | 완전히 일어선 뒤 (높이 0.8 이상) |

「일반 기준」은 연습을 위해 정한 값이며 공식 규정이 아님

<p align="center">
  <img src="docs/images/rep-state.png" alt="반복 판정 상태 머신: UP, DESCENDING, DOWN, ASCENDING. 앉음 깊이에 닿는 순간 1회, 대회 규정은 완전히 일어서야 다음 횟수" width="100%" />
</p>

- **카운트 시점:** 앉음 깊이에 닿는 순간 1회
- **오카운트 방지:** 선 자세를 3프레임 연속 확인한 뒤 시작, 다리가 1초 넘게 안 보이면 다시 확인. 발목이 무릎·엉덩이보다 위이거나 무릎 각도가 30° 미만인 좌표는 제외

<details>
<summary>코드: 기준별 앉음 판단</summary>

<br />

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

</details>

### 5-3. 카메라 방향과 상황별 안내

- **방향:** 대각선 또는 측면. 선 자세의 어깨 너비 / 몸통 길이가 0.5를 넘으면 정면에 가깝다고 보고 세지 않음 (대략 정면에서 45° 미만, 실제 촬영 검증 전)
- **상태 배지:** OFF, 연결 중, 인식 중, 사람 없음, 다리 안 보임, 연결 끊김
- **안내 문구:**

| 상황 | 문구 |
| --- | --- |
| 선 자세 확인 전 | 똑바로 선 자세에서 시작하세요 |
| 정면에 가까움 | 몸을 옆으로 돌려주세요 |
| 깊이 미달로 일어섬 | 더 깊숙이 앉으세요 |
| 덜 일어선 채 다시 앉음 (대회 규정) | 완전히 일어선 후 다시 앉으세요 |
| 사람 미검출 | 카메라 앞에 서주세요 |
| 하반신 미검출 | 몸 전체(엉덩이~발목)가 보이도록 카메라에서 물러나 주세요 |

---

## 6. 문제 해결 경험

### 1) 카운팅: 앉음 판단 기준

- **문제:** 처음에는 골반 y좌표와 무릎 y좌표를 비교, 카메라 거리와 각도에 영향받고 경계 흔들림에 취약
- **시도:** 무릎 각도 두 기준(120° 이하 앉음, 130° 이상 일어섬) 상태 머신
- **해결:** 높이 차이를 허벅지 길이로 나눠 거리와 무관한 값으로 바꾸고, 무릎 각도를 함께 사용. 일반 기준과 대회 규정을 선택하도록 분리
- **결과:** 규정의 표현(엉덩이가 무릎보다 아래)을 그대로 기준으로 사용 가능, 두 기준 사이 간격으로 중복 카운트 방지

<p align="center">
  <img src="docs/images/trial-counting.png" alt="카운팅 기준 변화: 골반과 무릎 y좌표 비교, 무릎 각도 120도와 130도, 현재의 엉덩이 높이 비율과 무릎 각도" width="100%" />
</p>

### 2) 영상 처리 구조

- **문제:** `/video_feed` 요청 안에서 캡처와 추론을 실행해, 동시 요청 시 영상 스트림 멈춤
- **1차 해결:** 캡처와 추론을 백그라운드 스레드 1개로 분리
- **남은 문제:** 서버에 연결한 웹캠만 사용 가능, 모든 접속자가 개수를 공유
- **현재:** 브라우저 카메라로 전환, 접속자별 상태 분리. 요청마다 새 스레드에서 GPU 추론을 하면 약 4배 느려져 추론은 전용 스레드 1개에서 실행

<p align="center">
  <img src="docs/images/trial-thread.png" alt="영상 처리 구조 변화: 요청 안에서 추론, 캡처 스레드 분리, 현재의 브라우저 카메라와 추론 전용 스레드" width="100%" />
</p>

### 3) 화면: 판정 표시와 카운트 기준 불일치

- **문제:** 화면의 깊이 판정과 실제 카운트 결과가 달라 혼동
- **원인 분석:** 화면 판정과 카운트가 서로 다른 기준값을 따로 관리
- **해결:** 화면의 앉음 판정(관절의 초록 표시)과 카운트가 같은 함수(`is_deep`)를 사용
- **결과:** 화면 판정과 카운트 결과 일치

### 4) 포즈 추정: MediaPipe API 폐기

- **문제:** MediaPipe 0.10.35에서 `mp.solutions` API 사용 불가
- **원인 분석:** 해당 버전에서 `mp.solutions` API 폐기
- **해결:** YOLOv8m-pose(ultralytics)로 전환, COCO 관절 17개 형식에 맞춰 각도 계산 인덱스 지정
- **결과:** 관절 좌표와 신뢰도 추출 (이후 YOLO26m-pose로 업그레이드, 관절 17개 형식 동일)

---

## 7. 한계와 개선 방향

- **정확도 미측정:** 실제 촬영 영상으로 카운트 정확도, 대각선 촬영의 오차 측정 필요
- **판정 범위:** 스쿼트 깊이만 판정. 공을 던졌는지, 타깃에 맞았는지는 확인하지 않음
- **심판 호출:** 화면 표시만 하며 알림 전송 기능 없음
- **서버 추론 지연:** 네트워크와 서버 성능에 따라 반응이 느려지고 빠른 동작은 놓칠 수 있음
- **단일 서버:** 상태가 메모리에 있어 서버 프로세스 1개만 지원
- **태블릿 접속:** 브라우저 카메라는 `localhost` 또는 HTTPS에서만 열리므로, 다른 기기에서 쓰려면 HTTPS 배포 필요

---

<details>
<summary><b>API 목록</b></summary>

<br />

`/api/status`를 뺀 `/api/*` 요청은 접속자를 구분하는 `X-Session-Id` 헤더 필요

| Method | Endpoint | 설명 |
| --- | --- | --- |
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

<details>
<summary><b>실행 방법과 폴더 구조</b></summary>

<br />

**환경** (Python 3.10, 카메라 필요. 대각선 또는 측면에서 엉덩이~발목이 보이게 촬영)

```bash
py -3.10 -m venv squatcounter
squatcounter\Scripts\activate.bat
python -m pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121   # NVIDIA GPU 사용 시
pip install -r requirements.txt
python app.py              # http://localhost:5000
```

- `yolo26m-pose.pt`: 첫 실행 시 ultralytics가 자동 다운로드 (`POSE_MODEL` 환경변수로 `yolo26n-pose.pt` 등으로 교체 가능)
- GPU 추론: 그래픽카드에 맞는 PyTorch CUDA 빌드 설치 필요 (위 명령은 CUDA 12.1 기준)
- `.env`의 `SECRET_KEY` (선택, 미설정 시 `dev`)

**배포 설정** (Hugging Face Spaces, Docker SDK. 아직 배포하지 않음)

- `Dockerfile`: CPU에서 `yolo26n-pose.pt` 사용, 7860 포트
- `ultralytics`가 AGPL-3.0이므로 공개 배포 시 소스 공개 필요

**테스트**

```bash
pytest tests/test_squat_session.py tests/test_app.py -v
```

```text
angle-based-squat-counter/
├── app.py              # Flask 앱, 프레임 분석 API, 접속자별 상태
├── src/
│   ├── pose_detector.py        # YOLO 포즈 추정
│   ├── squat_analyzer.py       # 무릎 각도, 엉덩이 높이 계산
│   ├── squat_session.py        # 접속자별 반복 판정 상태 머신
│   └── repetition_counter.py   # 이전 상태 머신 카운터 (앱 미사용)
├── templates/          # 웹 UI (index.html)
├── static/             # CSS, JavaScript, 배경 이미지
├── tests/              # pytest 단위 테스트
├── docs/               # README 이미지, 도식 원본(diagrams/), 스프린트 문서
├── Dockerfile          # 배포 이미지 (Hugging Face Spaces)
└── requirements.txt
```

</details>

---

## 8. 프로젝트를 통해 얻은 경험

- **포즈 추정 모델 활용:** 관절 좌표와 신뢰도로 깊이를 계산, 측면 촬영에서 더 잘 보이는 다리를 선택
- **판정 규칙 설계:** 상태 머신과 두 기준 사이 간격으로 중복 카운트 방지, 일반 기준과 대회 규정 분리
- **실시간 처리 구조:** 서버 웹캠에서 브라우저 카메라로 전환, 접속자별 상태와 추론 전용 스레드 구성
- **라이브러리 전환:** MediaPipe API 폐기 후 YOLO Pose로 전환
- **사용자 화면 설계:** 심판·선수 화면 분리, 상태별 안내 문구, 실제 화면을 비추는 사용법 안내

---

<div align="center">

### Angle-Based Squat Counter

**SQUAT DEPTH CHECK**

</div>
