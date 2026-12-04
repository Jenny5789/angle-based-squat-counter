"""Flask 앱.

카메라는 접속자의 브라우저가 열고, 프레임(JPEG)을 /api/frame 으로 보내면
서버가 포즈를 추정해 접속자별 카운트 상태를 갱신한다.
"""

import io
import os
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, abort, jsonify, render_template, request
from PIL import Image

from src.squat_analyzer import SquatAnalyzer
from src.squat_session import SquatSession

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev')
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024  # 프레임 1장 최대 1MB

MAX_FRAME_PIXELS = 1280 * 1280
SESSION_TTL_SECONDS = 30 * 60
MAX_SESSIONS = 200
SESSION_ID_PATTERN = re.compile(r'^[A-Za-z0-9-]{8,64}$')

analyzer = SquatAnalyzer()

# 모델은 처음 필요할 때 한 번만 로드. 추론은 전용 스레드 하나에서만 실행한다.
# (요청마다 새 스레드에서 GPU 추론을 하면 스레드별 초기화 때문에 4배쯤 느려짐)
detector = None
inference_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix='inference')

# 접속자별 상태 (서버 메모리). 오래 안 쓴 순서대로 정렬됨
sessions = OrderedDict()  # id -> [SquatSession, 마지막 사용 시각, Lock]
sessions_lock = threading.Lock()


def get_detector():
    """inference_thread 안에서 호출할 것"""
    global detector
    if detector is None:
        from src.pose_detector import PoseDetector
        detector = PoseDetector()
    return detector


def estimate_landmarks(frame):
    model = get_detector()
    return model.get_landmarks(model.infer(frame))


@contextmanager
def current_session():
    """X-Session-Id 헤더에 해당하는 접속자 상태를 잠그고 돌려준다."""
    session_id = request.headers.get('X-Session-Id', '')
    if not SESSION_ID_PATTERN.match(session_id):
        abort(400, 'invalid session id')

    now = time.monotonic()
    with sessions_lock:
        while sessions:
            oldest_id, oldest = next(iter(sessions.items()))
            if now - oldest[1] <= SESSION_TTL_SECONDS:
                break
            del sessions[oldest_id]

        entry = sessions.get(session_id)
        if entry is None:
            while len(sessions) >= MAX_SESSIONS:
                sessions.popitem(last=False)
            entry = sessions[session_id] = [SquatSession(), now, threading.Lock()]
        entry[1] = now
        sessions.move_to_end(session_id)

    with entry[2]:
        yield entry[0]


def decode_frame(data):
    """JPEG 바이트를 OpenCV 프레임으로 변환. 잘못된 입력이면 None"""
    try:
        # 크기는 압축을 풀기 전에 헤더만 읽어서 확인
        with Image.open(io.BytesIO(data)) as image:
            if image.format != 'JPEG' or image.width * image.height > MAX_FRAME_PIXELS:
                return None
    except (OSError, Image.DecompressionBombError):
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/frame', methods=['POST'])
def process_frame():
    """프레임 1장을 분석하고 갱신된 상태와 관절 좌표를 반환"""
    frame = decode_frame(request.get_data())
    if frame is None:
        return jsonify({'status': 'error', 'message': 'invalid frame'}), 400

    with current_session() as session:
        landmarks = inference_thread.submit(estimate_landmarks, frame).result()

        session.process(analyzer.analyze(landmarks, session.side) if landmarks else None)
        data = session.to_dict()

    data['keypoints'] = [
        [round(p['x'], 1), round(p['y'], 1), round(p['confidence'], 2)]
        for p in (landmarks or [])
    ]
    return jsonify(data)


@app.route('/api/data')
def get_data():
    with current_session() as session:
        return jsonify(session.to_dict())


@app.route('/api/reset-counter', methods=['POST'])
def reset_counter():
    with current_session() as session:
        session.reset()
        return jsonify({'status': 'ok', 'rep_count': session.rep_count})


@app.route('/api/set-goal', methods=['POST'])
def set_goal():
    body = request.get_json(silent=True) or {}
    try:
        goal = int(body.get('goal'))
    except (TypeError, ValueError):
        return jsonify({'status': 'error', 'message': 'invalid goal'}), 400

    if goal <= 0:
        return jsonify({'status': 'error', 'message': 'goal must be positive'}), 400

    with current_session() as session:
        session.rep_target = goal
    return jsonify({'status': 'ok', 'rep_target': goal})


@app.route('/api/set-athlete', methods=['POST'])
def set_athlete():
    body = request.get_json(silent=True) or {}
    name = str(body.get('name', '')).strip()[:20]

    if not name:
        return jsonify({'status': 'error', 'message': 'name must not be empty'}), 400

    with current_session() as session:
        session.athlete_name = name
    return jsonify({'status': 'ok', 'athlete_name': name})


@app.route('/api/set-mode', methods=['POST'])
def set_mode():
    body = request.get_json(silent=True) or {}
    official = body.get('official')
    if not isinstance(official, bool):
        return jsonify({'status': 'error', 'message': 'official must be true or false'}), 400

    with current_session() as session:
        session.set_official(official)
    return jsonify({'status': 'ok', 'official': official})


@app.route('/api/no-rep', methods=['POST'])
def no_rep():
    """방금 카운트된 반복 1회만 무효 처리 (전체 리셋 아님)"""
    with current_session() as session:
        session.no_rep()
        return jsonify({'status': 'ok', 'rep_count': session.rep_count})


@app.route('/api/add-rep', methods=['POST'])
def add_rep():
    """심판이 직접 1회 인정"""
    with current_session() as session:
        session.add_rep()
        return jsonify({'status': 'ok', 'rep_count': session.rep_count})


@app.route('/api/status')
def status():
    return jsonify({
        'status': 'ABSC System Running',
        'message': 'Pose detection and squat analysis active'
    })


if __name__ == '__main__':
    from waitress import serve

    # 브라우저 카메라는 localhost 또는 HTTPS에서만 열린다.
    # localhost가 IPv6(::1)로 먼저 접속하므로 둘 다 열고, 연결은 재사용(keep-alive)
    port = int(os.getenv('PORT', '5000'))
    # 첫 접속자가 모델 로딩을 기다리지 않도록 미리 한 번 추론
    print('모델 로딩 중...', flush=True)
    inference_thread.submit(estimate_landmarks, np.zeros((480, 640, 3), np.uint8)).result()
    print(f'http://localhost:{port}', flush=True)
    serve(app, listen=f'127.0.0.1:{port} [::1]:{port}', threads=8)
