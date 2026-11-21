<div align="center">

# Angle-Based Squat Counter

YOLOv8 Pose·OpenCV·Flask로 구현한 **실시간 스쿼트 카운터**

`Python` · `YOLOv8 Pose` · `PyTorch` · `OpenCV` · `NumPy` · `Flask` · `JavaScript`

</div>

---

## 1. 프로젝트 개요

- **배경:** HYROX 월볼 종목은 심판이 스쿼트 깊이를 눈으로 판정, 심판 재량에 따라 NO COUNT 발생
- **목표:** 웹캠 영상의 무릎 각도로 스쿼트 깊이 판정, 유효 반복 횟수 자동 카운트
- **기간:** 2026.06 (구현), 2026.09 (개선)
- **역할:** 개인 프로젝트 (기획, 포즈 추정, 카운팅 로직, 백엔드, 웹 UI)

| 영역 | 기술 | 사용 이유 |
| --- | --- | --- |
| 포즈 추정 | YOLOv8m-pose (ultralytics), PyTorch | 관절 17개 좌표와 신뢰도, GPU 있으면 CUDA 추론 |
| 영상 처리 | OpenCV | 웹캠 캡처, JPEG 인코딩 |
| 각도 계산 | NumPy | 엉덩이, 무릎, 발목 벡터 사이 각도 |
| 백엔드 | Flask | MJPEG 영상 스트리밍, 상태 조회와 제어 API |
| 프론트엔드 | HTML, CSS, JavaScript | 영상, 반복 횟수, 각도 표시 (100ms 간격 상태 요청) |
| 개발 도구 | VS Code, Git, GitHub, venv (Python 3.10) | 개발 환경, 버전 관리, Python 가상 환경 |

---

## 2. 서비스 구조

<p align="center">
  <img src="docs/images/system-flow.png" alt="서비스 구조: 브라우저, Flask 요청 스레드, 캡처 스레드 3단 구성. 브라우저와 요청 스레드는 MJPEG, JSON, POST로 통신하고 캡처 스레드는 최신 JPEG와 상태를 공유 상태에 저장" width="100%" />
</p>

- **데이터 저장:** DB, 파일 저장 없음. 각도, 반복 횟수, 목표는 서버 메모리(`current_data`)에만 유지, 서버 재시작 시 초기화

---

## 3. 처리 흐름

<p align="center">
  <img src="docs/images/process-flow.png" alt="처리 흐름: 접속, 위치 잡기, 스쿼트, 횟수 카운트, 목표 달성 단계별로 사용자, 웹 화면, 요청 스레드, 캡처 스레드가 하는 일과 API" width="100%" />
</p>

---

## 4. 주요 화면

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

- **이유:** 기준 각도 하나로 판정 시 경계 근처 흔들림에 중복 카운트, 얕은 시도와 덜 일어선 시도 구분 필요

<p align="center">
  <img src="docs/images/rep-state.png" alt="반복 판정 상태 머신: UP, DESCENDING, DOWN, ASCENDING을 거쳐 130도 이상 복귀 시 1회 카운트. 얕은 시도와 덜 일어선 시도는 카운트 없이 안내 문구" width="100%" />
</p>

- **결과:** 120° 이하로 앉았다가 130° 이상으로 일어설 때만 1회 카운트, 실패한 시도는 3초간 안내 문구 표시

<details>
<summary>코드: 두 기준 각도 상태 머신</summary>

<br />

[app.py](app.py)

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
- **결과:** 관절 좌표와 신뢰도 추출, 각도 계산과 판정 로직 유지

---

## 7. 한계와 개선 방향

- **정확도 미측정:** 테스트 영상 수집 미완료, 카운트 정확도 측정 필요
- **카운팅 테스트 없음:** 단위 테스트는 앱에서 쓰지 않는 `RepetitionCounter` 대상, `app.py` 판정 함수 테스트 필요
- **로컬 실행 전용:** 서버 PC 웹캠(`cv2.VideoCapture(0)`) 사용, 배포 시 브라우저 카메라 입력 필요

---

<details>
<summary><b>API 목록</b></summary>

<br />

| Method | Endpoint | 설명 |
| --- | --- | --- |
| GET | `/video_feed` | MJPEG 영상 스트림 |
| GET | `/api/data` | 무릎 각도, 판정, 반복 횟수, 안내 문구 |
| GET | `/api/status` | 서버 상태 |
| POST | `/api/no-rep` | 마지막 1회 취소 |
| POST | `/api/reset-counter` | 반복 횟수 초기화 |
| POST | `/api/set-goal` | 목표 횟수 변경 (`{"goal": 20}`) |
| POST | `/api/set-athlete` | 이름 변경 (`{"name": "GUEST"}`) |
| POST | `/api/toggle-keypoints` | 관절 표시 켜기, 끄기 |

</details>

<details>
<summary><b>실행 방법과 폴더 구조</b></summary>

<br />

**환경** (Python 3.10, 웹캠 필요. 카메라를 측면에 두고 엉덩이~발목이 보이게 촬영)

```bash
py -3.10 -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
python app.py              # http://localhost:5000
```

- `yolov8m-pose.pt`: 첫 실행 시 ultralytics가 자동 다운로드
- GPU 추론: 그래픽카드에 맞는 PyTorch CUDA 빌드 설치 필요
- `.env`의 `SECRET_KEY` (선택, 미설정 시 `dev`)

**테스트**

```bash
pytest tests/ -v
```

```text
angle-based-squat-counter/
├── app.py              # Flask 앱, 캡처 스레드, 반복 판정
├── src/
│   ├── pose_detector.py        # YOLOv8 포즈 추정
│   ├── squat_analyzer.py       # 무릎 각도 계산
│   └── repetition_counter.py   # 상태 머신 카운터 (테스트용, 앱 미사용)
├── templates/          # 웹 UI (index.html)
├── static/             # CSS, JavaScript
├── tests/              # pytest 단위 테스트
├── docs/               # README 이미지, 도식 원본(diagrams/), 스프린트 문서
└── requirements.txt
```

</details>

---

## 8. 프로젝트를 통해 얻은 경험

- **포즈 추정 모델 활용:** YOLOv8 Pose 관절 좌표와 신뢰도로 무릎 각도 계산, 측면 촬영 시 한쪽 다리 값 사용
- **판정 규칙 설계:** 두 기준 각도(히스테리시스) 상태 머신으로 반복 판정, 얕은 시도와 덜 일어선 시도 구분
- **실시간 처리 구조:** 캡처, 추론 스레드와 요청 처리 분리로 동시 요청 시 스트림 멈춤 해결
- **라이브러리 전환:** MediaPipe API 폐기 후 YOLOv8 Pose로 전환, 기존 각도 계산 로직 유지
- **사용자 피드백 설계:** 각도 계산 불가 원인별 안내 문구, 화면 판정과 카운트 기준 일치

---

<div align="center">

### Angle-Based Squat Counter

**SQUAT DEPTH CHECK**

</div>
