---
title: Angle-Based Squat Counter
sdk: docker
app_port: 7860
license: agpl-3.0
---

<div align="center">

# Angle-Based Squat Counter

YOLO26 Pose·OpenCV·Flask로 구현한 **실시간 스쿼트 카운터**

`Python` · `YOLO26 Pose` · `PyTorch` · `OpenCV` · `NumPy` · `Flask` · `JavaScript`

</div>

---

## 1. 프로젝트 개요

- **배경:** HYROX 월볼 종목은 심판이 스쿼트 깊이를 눈으로 판정, 심판 재량에 따라 NO COUNT 발생
- **목표:** 웹캠 영상의 무릎 각도로 스쿼트 깊이 판정, 유효 반복 횟수 자동 카운트
- **기간:** 2026.06 (구현), 2026.09 (개선)
- **역할:** 개인 프로젝트 (기획, 포즈 추정, 카운팅 로직, 백엔드, 웹 UI)

| 영역 | 기술 | 사용 이유 |
| --- | --- | --- |
| 포즈 추정 | YOLO26m-pose (ultralytics), PyTorch | 관절 17개 좌표와 신뢰도, GPU 있으면 CUDA 추론 |
| 영상 처리 | OpenCV, getUserMedia | 브라우저 카메라 프레임을 JPEG로 전송, 서버에서 디코딩 |
| 각도 계산 | NumPy | 엉덩이, 무릎, 발목 벡터 사이 각도 |
| 백엔드 | Flask (배포: gunicorn, Docker) | 프레임 분석 API, 접속자별 상태 관리 |
| 프론트엔드 | HTML, CSS, JavaScript | 카메라 캡처, 관절 표시, 반복 횟수와 각도 표시 |
| 개발 도구 | VS Code, Git, GitHub, venv (Python 3.10) | 개발 환경, 버전 관리, Python 가상 환경 |

---

## 2. 서비스 구조

<p align="center">
  <img src="docs/images/system-flow.png" alt="서비스 구조: 브라우저, Flask 요청 스레드, 캡처 스레드 3단 구성. 브라우저와 요청 스레드는 MJPEG, JSON, POST로 통신하고 캡처 스레드는 최신 JPEG와 상태를 공유 상태에 저장" width="100%" />
</p>

- **데이터 저장:** DB, 파일 저장 없음. 영상 프레임은 분석 후 버리고, 횟수와 목표는 접속자별로 서버 메모리에만 유지 (30분 미사용 또는 서버 재시작 시 초기화)
- **현재 구조:** 브라우저 카메라 → `POST /api/frame` → 포즈 추정 → 접속자별 카운트 → 상태와 관절 좌표 응답. 위 도식과 아래 처리 흐름, 스레드 분리 설명은 서버 웹캠을 쓰던 이전 버전 기준

---

## 3. 처리 흐름

<p align="center">
  <img src="docs/images/process-flow.png" alt="처리 흐름: 접속, 위치 잡기, 스쿼트, 횟수 카운트, 목표 달성 단계별로 사용자, 웹 화면, 요청 스레드, 캡처 스레드가 하는 일과 API" width="100%" />
</p>

---

## 4. 주요 화면

> **현재 화면:** 시작 화면에서 심판 모드와 선수 모드 선택. 심판 모드는 배번, 목표 설정과 NO-REP, REP +1, 리셋, UNBROKEN 달성, 헤드 저지 호출(같은 화면에 표시만 하며 알림은 보내지 않음). 선수 모드는 배번, 완료 횟수, 안내 문구. 아래 이미지는 이전 버전

<p align="center">
  <img src="docs/images/screens.png" alt="주요 화면: 대기, 스쿼트 판정, 관절 표시, 목표 달성" width="75%" />
</p>

---

## 5. 주요 기능

### 5-1. 무릎 각도 계산

- **이유:** 스쿼트 깊이 판정에 엉덩이, 무릎, 발목 좌표 필요, 측면 촬영 시 반대쪽 다리 관절 미검출

<p align="center">
  <img src="docs/images/angle-calc.png" alt="무릎 각도 계산: YOLOv8m-pose 관절 17개, 엉덩이 무릎 발목 선택과 신뢰도 0.5 미만 제외, 벡터 내적 각도, 좌우 평균 또는 한쪽 값" width="100%" />
</p>

- **결과:** 매 프레임 좌우 무릎 각도와 평균 각도 계산, 한쪽 다리만 보여도 판정 가능

<details>
<summary>코드: 세 관절 좌표로 무릎 각도 계산</summary>

<br />

[squat_analyzer.py](src/squat_analyzer.py)

```python
vector_ba = np.array([point_a['x'] - point_b['x'], point_a['y'] - point_b['y']])   # 무릎 → 엉덩이
vector_bc = np.array([point_c['x'] - point_b['x'], point_c['y'] - point_b['y']])   # 무릎 → 발목

cos_angle = np.dot(vector_ba, vector_bc) / (np.linalg.norm(vector_ba) * np.linalg.norm(vector_bc))
cos_angle = np.clip(cos_angle, -1.0, 1.0)            # 부동소수 오차로 acos 범위 이탈 방지
angle = math.degrees(math.acos(cos_angle))

# 좌우 평균, 신뢰도 0.5 미만으로 한쪽이 None이면 다른 쪽 값만 사용
if left_knee_angle is not None and right_knee_angle is not None:
    average_angle = (left_knee_angle + right_knee_angle) / 2
elif left_knee_angle is not None:
    average_angle = left_knee_angle
elif right_knee_angle is not None:
    average_angle = right_knee_angle
# (길이 0 벡터 처리 생략)
```

</details>

### 5-2. 반복 판정

> **카운트 시점:** 앉음 깊이에 닿는 순간 1회, 어느 정도(0.5 이상) 올라온 뒤 다시 앉으면 다음 횟수 (완전히 일어설 필요 없음). 연습 모드는 엉덩이 높이 0.2 이하 또는 무릎 85° 이하면 인정, 대회 모드는 엉덩이가 무릎보다 아래이고 완전히 일어선 뒤에 다음 횟수. 아래 설명 중 "일어서면 1회"는 이전 방식

> **카메라 방향:** 선 자세의 허벅지 길이를 기준으로 저장하고 일어설 때마다 갱신. 선 자세의 어깨 너비 / 몸통 길이가 0.5를 넘으면 정면에 가깝다고 보고 "몸을 옆으로 돌려주세요" 안내. 이 값은 영상 검증 전

> **현재 기준:** 엉덩이가 무릎 높이 이하로 내려갔다가 다시 일어서면 1회. 값은 `(무릎 y - 엉덩이 y) / 허벅지 길이`로, 0.2 이하가 앉음, 0.8 이상이 선 자세. 관절 신뢰도가 높은 다리 하나를 사용. 아래 도식, 코드, 문제 해결 경험의 각도 120°/130° 기준은 이전 버전

- **이유:** 기준 각도 하나로 판정 시 경계 근처 흔들림에 중복 카운트, 얕은 시도와 덜 일어선 시도 구분 필요

<p align="center">
  <img src="docs/images/rep-state.png" alt="반복 판정 상태 머신: UP, DESCENDING, DOWN, ASCENDING을 거쳐 130도 이상 복귀 시 1회 카운트. 얕은 시도와 덜 일어선 시도는 카운트 없이 안내 문구" width="100%" />
</p>

- **오카운트 방지:** 선 자세를 3프레임 연속 확인한 뒤 카운트 시작, 다리가 1초 넘게 안 보이면 다시 확인. 발목이 무릎, 엉덩이보다 위이거나 각도가 30° 미만인 좌표는 제외
- **결과:** 120° 이하로 앉았다가 130° 이상으로 일어설 때만 1회 카운트, 실패한 시도는 3초간 안내 문구 표시

<details>
<summary>코드: 두 기준 각도 상태 머신</summary>

<br />

[squat_session.py](src/squat_session.py)

```python
REP_ANGLE_DOWN = 120.0  # 이하면 DOWN
REP_ANGLE_UP = 130.0    # 이상이면 UP 확정 (두 기준 사이 간격으로 경계 근처 중복 카운트 방지)

if rep_state == 'UP':
    if angle < REP_ANGLE_UP:
        rep_state = 'DESCENDING'
elif rep_state == 'DESCENDING':
    if angle <= REP_ANGLE_DOWN:
        rep_state = 'DOWN'
    elif angle >= REP_ANGLE_UP:                       # 깊이 미달로 복귀
        set_transient_guidance('더 깊이 앉으세요')
        rep_state = 'UP'
elif rep_state == 'DOWN':
    if angle > REP_ANGLE_DOWN:
        rep_state = 'ASCENDING'
elif rep_state == 'ASCENDING':
    if angle >= REP_ANGLE_UP:                         # 완전히 일어섬: 1회 카운트
        wb_rep_count += 1
        rep_state = 'UP'
    elif angle <= REP_ANGLE_DOWN:                     # 덜 일어선 채 재하강
        set_transient_guidance('완전히 일어선 후 다시 앉으세요')
        rep_state = 'DOWN'
```

</details>

### 5-3. 상황별 안내와 판정 보정

- **이유:** 카메라 미연결, 사람 미검출, 하반신 미검출 시 각도 계산 불가
- **안내 조건:**
  - 카메라 `read()` 10회 연속 실패: "카메라 신호 없음", 안내 프레임 송출
  - 관절 미검출: "카메라 앞에 서주세요"
  - 엉덩이, 무릎, 발목 신뢰도 부족: "몸 전체(엉덩이~발목)가 보이도록 카메라에서 물러나 주세요"
- **결과:** 카운트가 멈춘 원인을 영상 하단 문구로 표시, 잘못된 카운트는 NO-REP으로 마지막 1회만 취소

---

## 6. 문제 해결 경험

### 1) 카운팅: 골반, 무릎 높이 비교 방식의 한계

- **문제:** 월볼 규정(골반이 무릎보다 아래)대로 골반 y좌표 ≥ 무릎 y좌표로 앉음 판정, 카메라 거리와 각도에 영향
- **원인 분석:** 화면 좌표 높이 비교는 참, 거짓만 반환해 기준 조절 불가, 경계 1개라 경계 근처 흔들림에 취약
- **해결:** 무릎 각도 두 기준(120° 이하 DOWN, 130° 이상 UP) 상태 머신으로 교체
- **결과:** 각도 값으로 기준 조절, 경계 근처 중복 카운트 방지, 얕은 시도 안내 추가

<p align="center">
  <img src="docs/images/trial-counting.png" alt="카운팅 기준 변경: Before 골반과 무릎 y좌표 비교, After 무릎 각도 120도와 130도 두 기준" width="100%" />
</p>

### 2) 스트리밍: 부하 시 영상 스트림 멈춤

- **문제:** `/video_feed`, `/api/data` 동시 요청 시 영상 스트림 멈춤
- **원인 분석:** `/video_feed` 요청 스레드 안에서 웹캠 캡처와 포즈 추론 실행, 연결마다 추론 반복으로 CPU, GPU 점유
- **해결:** 캡처와 추론을 백그라운드 스레드 1개로 분리, 요청은 Lock으로 보호한 최신 JPEG와 상태만 반환
- **결과:** 동시 요청 시 스트림 유지, 요청 처리와 추론 분리

<p align="center">
  <img src="docs/images/trial-thread.png" alt="스레드 분리: Before 요청 스레드에서 캡처와 추론, After capture_loop 스레드 1개에서 처리 후 요청은 저장값 반환" width="100%" />
</p>

### 3) 화면: 판정 표시와 카운트 기준 불일치

- **문제:** 화면 판정(DEEP, NORMAL, SHALLOW)과 실제 카운트 결과가 달라 혼동
- **원인 분석:** 판정은 `SquatAnalyzer`의 88°, 110° 기준, 카운트는 `app.py`의 120° 기준으로 따로 관리
- **해결:** 화면 판정을 카운트 기준(120°)과 같은 값으로 깊음, 얕음 2단계 표시
- **결과:** 화면 판정과 카운트 결과 일치

### 4) 포즈 추정: MediaPipe API 폐기

- **문제:** MediaPipe 0.10.35에서 `mp.solutions` API 사용 불가
- **원인 분석:** 해당 버전에서 `mp.solutions` API 폐기
- **해결:** YOLOv8m-pose(ultralytics)로 전환, COCO 관절 17개 형식에 맞춰 각도 계산 인덱스 지정
- **결과:** 관절 좌표와 신뢰도 추출, 각도 계산과 판정 로직 유지 (이후 YOLO26m-pose로 업그레이드, 관절 17개 형식 동일)

---

## 7. 한계와 개선 방향

- **정확도 미측정:** 테스트 영상 수집 미완료, 카운트 정확도 측정 필요
- **서버 추론 지연:** 프레임을 서버로 보내 분석하므로 네트워크와 서버 성능에 따라 반응이 느려짐. 빠른 동작은 놓칠 수 있음
- **단일 서버:** 상태가 메모리에 있어 서버 프로세스 1개만 지원

---

<details>
<summary><b>API 목록</b></summary>

<br />

`/api/status`를 뺀 `/api/*` 요청은 접속자를 구분하는 `X-Session-Id` 헤더 필요

| Method | Endpoint | 설명 |
| --- | --- | --- |
| POST | `/api/frame` | JPEG 프레임 분석, 상태와 관절 좌표 반환 |
| GET | `/api/data` | 무릎 각도, 판정, 반복 횟수, 안내 문구 |
| GET | `/api/status` | 서버 상태 |
| POST | `/api/no-rep` | 마지막 1회 취소 |
| POST | `/api/add-rep` | 심판이 직접 1회 인정 |
| POST | `/api/reset-counter` | 반복 횟수 초기화 |
| POST | `/api/set-goal` | 목표 횟수 변경 (`{"goal": 20}`) |
| POST | `/api/set-athlete` | 선수 배번 변경 (`{"name": "1024"}`) |

</details>

<details>
<summary><b>실행 방법과 폴더 구조</b></summary>

<br />

**환경** (Python 3.10, 웹캠 필요. 카메라를 측면에 두고 엉덩이~발목이 보이게 촬영)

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

**배포** (Hugging Face Spaces, Docker SDK)

- Space를 Docker SDK로 만들고 이 저장소를 push하면 `Dockerfile`로 빌드, 7860 포트로 실행
- 서버는 CPU에서 `yolo26n-pose.pt` 사용
- `ultralytics`가 AGPL-3.0이므로 공개 배포 시 소스 공개 필요

**테스트**

```bash
pytest tests/ -v --ignore=tests/test_webcam.py
```

```text
angle-based-squat-counter/
├── app.py              # Flask 앱, 프레임 분석 API, 접속자별 상태
├── src/
│   ├── pose_detector.py        # YOLO 포즈 추정
│   ├── squat_analyzer.py       # 무릎 각도 계산
│   ├── squat_session.py        # 접속자별 반복 판정 상태 머신
│   └── repetition_counter.py   # 상태 머신 카운터 (테스트용, 앱 미사용)
├── templates/          # 웹 UI (index.html)
├── static/             # CSS, JavaScript
├── tests/              # pytest 단위 테스트
├── docs/               # README 이미지, 도식 원본(diagrams/), 스프린트 문서
├── Dockerfile          # 배포 이미지 (Hugging Face Spaces)
└── requirements.txt
```

</details>

---

## 8. 프로젝트를 통해 얻은 경험

- **포즈 추정 모델 활용:** YOLO Pose 관절 좌표와 신뢰도로 무릎 각도 계산, 측면 촬영 시 한쪽 다리 값 사용
- **판정 규칙 설계:** 두 기준 각도(히스테리시스) 상태 머신으로 반복 판정, 얕은 시도와 덜 일어선 시도 구분
- **실시간 처리 구조:** 캡처, 추론 스레드와 요청 처리 분리로 동시 요청 시 스트림 멈춤 해결
- **라이브러리 전환:** MediaPipe API 폐기 후 YOLOv8 Pose로 전환, 기존 각도 계산 로직 유지
- **사용자 피드백 설계:** 각도 계산 불가 원인별 안내 문구, 화면 판정과 카운트 기준 일치

---

<div align="center">

### Angle-Based Squat Counter

**SQUAT DEPTH CHECK**

</div>
