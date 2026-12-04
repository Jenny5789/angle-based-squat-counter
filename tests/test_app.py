import cv2
import numpy as np
import pytest

import app as app_module


class FakeDetector:
    """엉덩이 높이를 지정해 17개 관절 좌표를 만들어 주는 가짜 모델"""

    def __init__(self):
        self.height = 1.0

    def infer(self, frame):
        return None

    def get_landmarks(self, results):
        h = self.height
        points = [{'x': 0.0, 'y': 0.0, 'confidence': 0.0} for _ in range(17)]
        points[11] = {'x': 100.0 - 100 * (1 - h * h) ** 0.5, 'y': 100.0 - 100 * h,
                      'confidence': 0.9}                           # hip
        points[13] = {'x': 100.0, 'y': 100.0, 'confidence': 0.9}   # knee
        points[15] = {'x': 100.0, 'y': 200.0, 'confidence': 0.9}   # ankle
        return points


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, 'detector', FakeDetector())
    app_module.sessions.clear()
    return app_module.app.test_client()


def jpeg(width=64, height=48):
    return cv2.imencode('.jpg', np.zeros((height, width, 3), np.uint8))[1].tobytes()


def headers(name):
    return {'X-Session-Id': f'session-{name}'}


def squat(client, name):
    for height in (1.0, 1.0, 1.0, 0.5, -0.2, 0.5, 1.0):
        app_module.detector.height = height
        response = client.post('/api/frame', data=jpeg(), headers=headers(name))
        assert response.status_code == 200
    return response.get_json()


def test_frames_count_reps_per_session(client):
    data = squat(client, 'one')
    assert data['rep_count'] == 1
    assert len(data['keypoints']) == 17
    assert client.get('/api/data', headers=headers('two')).get_json()['rep_count'] == 0


def test_controls_only_affect_own_session(client):
    squat(client, 'one')
    squat(client, 'two')
    client.post('/api/reset-counter', headers=headers('one'))
    client.post('/api/set-goal', json={'goal': 7}, headers=headers('one'))
    other = client.get('/api/data', headers=headers('two')).get_json()
    assert (other['rep_count'], other['rep_target']) == (1, 100)


def test_rejects_missing_session_and_bad_frames(client):
    assert client.post('/api/frame', data=jpeg()).status_code == 400
    assert client.post('/api/frame', data=b'junk', headers=headers('one')).status_code == 400
    big = jpeg(2000, 2000)
    assert client.post('/api/frame', data=big, headers=headers('one')).status_code == 400
    too_large = b'0' * (1024 * 1024 + 1)
    assert client.post('/api/frame', data=too_large, headers=headers('one')).status_code == 413


def test_session_count_is_bounded(client, monkeypatch):
    monkeypatch.setattr(app_module, 'MAX_SESSIONS', 2)
    for name in ('one', 'two', 'three'):
        client.get('/api/data', headers=headers(name))
    assert list(app_module.sessions) == ['session-two', 'session-three']


def test_implausible_legs_are_ignored():
    analyzer = app_module.analyzer
    points = FakeDetector().get_landmarks(None)
    assert analyzer.analyze(points)['knee_angles']['average_knee_angle'] > 160
    points[15] = {'x': 100.0, 'y': 20.0, 'confidence': 0.9}  # 발목이 무릎보다 위
    assert analyzer.analyze(points)['knee_angles']['average_knee_angle'] is None


def test_uses_more_confident_leg():
    points = FakeDetector().get_landmarks(None)
    points[12] = {'x': 100.0, 'y': 150.0, 'confidence': 0.6}   # 흐린 반대쪽: 앉은 모양
    points[14] = {'x': 200.0, 'y': 150.0, 'confidence': 0.6}
    points[16] = {'x': 200.0, 'y': 250.0, 'confidence': 0.6}
    angles = app_module.analyzer.analyze(points)['knee_angles']
    assert angles['hip_height'] == pytest.approx(1.0)


def test_reports_how_many_shoulders_are_visible():
    points = FakeDetector().get_landmarks(None)
    assert app_module.analyzer.analyze(points)['knee_angles']['shoulders_visible'] == 0
    points[5] = {'x': 90.0, 'y': 0.0, 'confidence': 0.9}
    assert app_module.analyzer.analyze(points)['knee_angles']['shoulders_visible'] == 1


def test_judge_can_add_and_remove_reps(client):
    for path in ('add-rep', 'add-rep', 'no-rep'):
        client.post(f'/api/{path}', headers=headers('one'))
    assert client.get('/api/data', headers=headers('one')).get_json()['rep_count'] == 1
    assert client.get('/api/data', headers=headers('two')).get_json()['rep_count'] == 0


def test_keeps_same_leg_unless_other_is_clearly_better():
    points = FakeDetector().get_landmarks(None)
    for i, source in ((12, 11), (14, 13), (16, 15)):
        points[i] = dict(points[source], confidence=0.95)
    analyzer = app_module.analyzer
    assert analyzer.analyze(points, 'left')['knee_angles']['side'] == 'left'
    for i in (12, 14, 16):
        points[i]['confidence'] = 0.99
    points[11]['confidence'] = points[13]['confidence'] = points[15]['confidence'] = 0.6
    assert analyzer.analyze(points, 'left')['knee_angles']['side'] == 'right'


def test_judge_can_switch_rule_mode(client):
    path = '/api/set-mode'
    assert client.post(path, json={'official': 'yes'}, headers=headers('one')).status_code == 400
    assert client.post(path, json={'official': True}, headers=headers('one')).status_code == 200
    assert client.get('/api/data', headers=headers('one')).get_json()['official'] is True
    assert client.get('/api/data', headers=headers('two')).get_json()['official'] is False
