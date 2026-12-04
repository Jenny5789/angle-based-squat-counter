import numpy as np
import math

class SquatAnalyzer:
    """스쿼트 깊이 판정 클래스"""
    
    # COCO 형식 관절점 인덱스
    NOSE = 0
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16

    SIDE_SWITCH_MARGIN = 0.15  # 반대쪽 다리가 이만큼 더 잘 보여야 기준 다리를 바꿈
    MIN_KNEE_ANGLE = 30.0  # 이보다 작은 무릎 각도는 사람의 스쿼트로 보지 않음
    
    def __init__(self):
        """초기화"""
        self.confidence_threshold = 0.5  # 신뢰도 임계값
    
    def calculate_angle(self, point_a, point_b, point_c):
        """
        3개의 점으로 각도 계산
        
        Args:
            point_a: 첫 번째 점 {'x': ..., 'y': ...}
            point_b: 중간 점 (꼭짓점)
            point_c: 세 번째 점
        
        Returns:
            angle: 각도 (0-180도)
        """
        # 벡터 계산
        vector_ba = np.array([
            point_a['x'] - point_b['x'],
            point_a['y'] - point_b['y']
        ])
        
        vector_bc = np.array([
            point_c['x'] - point_b['x'],
            point_c['y'] - point_b['y']
        ])
        
        # 내적 계산
        dot_product = np.dot(vector_ba, vector_bc)
        
        # 크기 계산
        magnitude_ba = np.linalg.norm(vector_ba)
        magnitude_bc = np.linalg.norm(vector_bc)
        
        # 각도 계산 (라디안 → 도)
        if magnitude_ba == 0 or magnitude_bc == 0:
            return 0
        
        cos_angle = dot_product / (magnitude_ba * magnitude_bc)
        # cos 값을 -1~1 범위로 제한
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        
        angle = math.degrees(math.acos(cos_angle))
        
        return angle
    
    def _leg_angle(self, hip, knee, ankle):
        """한쪽 다리의 무릎 각도. 믿을 수 없는 좌표면 None.

        다리가 화면 밖일 때 모델이 팔이나 책상을 다리로 잡는 경우가 있어,
        신뢰도 외에 서거나 앉은 사람의 다리 모양인지도 확인한다.
        """
        if any(p['confidence'] < self.confidence_threshold for p in (hip, knee, ankle)):
            return None
        # 화면 좌표는 아래로 갈수록 y가 커짐: 발목이 가장 아래에 있어야 함
        if ankle['y'] <= knee['y'] or ankle['y'] <= hip['y']:
            return None
        angle = self.calculate_angle(hip, knee, ankle)
        return angle if angle >= self.MIN_KNEE_ANGLE else None

    def hip_height(self, hip, knee):
        """무릎보다 엉덩이가 얼마나 높은지를 허벅지 길이로 나눈 값.

        카메라 거리와 무관하다. 선 자세 약 1.0, 엉덩이와 무릎이 같은 높이면 0,
        엉덩이가 무릎보다 아래면 음수. (측면 촬영 기준)
        """
        thigh = math.hypot(hip['x'] - knee['x'], hip['y'] - knee['y'])
        if thigh == 0:
            return None
        return (knee['y'] - hip['y']) / thigh

    def shoulder_ratio(self, landmarks):
        """어깨 너비 / 몸통 길이. 몸이 향한 방향의 대략적인 지표.

        선 자세에서 정면이면 약 0.75, 옆으로 돌수록 0에 가까워진다.
        양 어깨나 엉덩이가 안 보이면 None.
        """
        def visible(i):
            return landmarks[i]['confidence'] >= self.confidence_threshold

        shoulders = [landmarks[i] for i in (self.LEFT_SHOULDER, self.RIGHT_SHOULDER) if visible(i)]
        hips = [landmarks[i] for i in (self.LEFT_HIP, self.RIGHT_HIP) if visible(i)]
        if len(shoulders) < 2 or not hips:
            return None
        left, right = shoulders
        torso = math.hypot(
            (left['x'] + right['x']) / 2 - sum(p['x'] for p in hips) / len(hips),
            (left['y'] + right['y']) / 2 - sum(p['y'] for p in hips) / len(hips))
        if torso == 0:
            return None
        return math.hypot(left['x'] - right['x'], left['y'] - right['y']) / torso

    def calculate_knee_angle(self, landmarks, preferred_side=None):
        """
        무릎 각도와 엉덩이 높이 계산

        측면 촬영에서는 먼 쪽 다리가 가려져 부정확하므로, 좌우를 평균 내지 않고
        관절 신뢰도가 더 높은 다리 하나를 기준으로 삼는다.

        Returns:
            {
                'left_knee_angle': 각도 또는 None,
                'right_knee_angle': 각도 또는 None,
                'average_knee_angle': 기준 다리의 각도 또는 None,
                'hip_height': 기준 다리의 엉덩이 높이 또는 None,
                'knee_point': 기준 다리의 무릎 좌표 또는 None
            }
        """
        if not landmarks or len(landmarks) < 17:
            return None

        angles = {}
        usable = []
        for side, indexes in (
            ('left', (self.LEFT_HIP, self.LEFT_KNEE, self.LEFT_ANKLE)),
            ('right', (self.RIGHT_HIP, self.RIGHT_KNEE, self.RIGHT_ANKLE)),
        ):
            hip, knee, ankle = (landmarks[i] for i in indexes)
            angles[side] = self._leg_angle(hip, knee, ankle)
            if angles[side] is not None:
                score = min(hip['confidence'], knee['confidence'], ankle['confidence'])
                if side == preferred_side:
                    score += self.SIDE_SWITCH_MARGIN
                usable.append((score, angles[side], hip, knee, side))

        result = {
            'left_knee_angle': angles['left'],
            'right_knee_angle': angles['right'],
            'average_knee_angle': None,
            'hip_height': None,
            'knee_point': None,
            'side': None,
            'thigh_length': None,
            'shoulder_ratio': self.shoulder_ratio(landmarks),
            'shoulders_visible': sum(
                landmarks[i]['confidence'] >= self.confidence_threshold
                for i in (self.LEFT_SHOULDER, self.RIGHT_SHOULDER)),
        }
        if usable:
            _, angle, hip, knee, result['side'] = max(usable, key=lambda leg: leg[0])
            result['average_knee_angle'] = angle
            result['hip_height'] = self.hip_height(hip, knee)
            result['knee_point'] = (knee['x'], knee['y'])
            result['thigh_length'] = math.hypot(hip['x'] - knee['x'], hip['y'] - knee['y'])
        return result

    def judge_squat_depth(self, average_angle):
        """
        스쿼트 깊이 판정
        
        Args:
            average_angle: 평균 무릎 각도
        
        Returns:
            {
                'depth': 'DEEP' | 'NORMAL' | 'SHALLOW',
                'confidence': 신뢰도 (0-1),
                'description': 설명
            }
        """
        if average_angle is None:
            return {
                'depth': 'UNKNOWN',
                'confidence': 0,
                'description': '포즈를 감지할 수 없습니다'
            }
        
        # 판정 기준
        if average_angle < 88:
            return {
                'depth': 'DEEP',
                'confidence': 0.95,
                'description': f'✅ 좋은 깊이! ({average_angle:.1f}°)'
            }
        elif average_angle < 110:
            return {
                'depth': 'NORMAL',
                'confidence': 0.80,
                'description': f'⚠️  중간 깊이 ({average_angle:.1f}°)'
            }
        else:
            return {
                'depth': 'SHALLOW',
                'confidence': 0.60,
                'description': f'❌ 얕은 깊이 ({average_angle:.1f}°)'
            }
    
    def analyze(self, landmarks, preferred_side=None):
        """
        전체 분석 (각도 계산 + 판정)
        
        Returns:
            {
                'knee_angles': {...},
                'verdict': {...}
            }
        """
        knee_angles = self.calculate_knee_angle(landmarks, preferred_side)
        
        if knee_angles is None:
            return {
                'knee_angles': None,
                'verdict': {
                    'depth': 'UNKNOWN',
                    'confidence': 0,
                    'description': '포즈를 감지할 수 없습니다'
                }
            }
        
        average_angle = knee_angles['average_knee_angle']
        verdict = self.judge_squat_depth(average_angle)
        
        return {
            'knee_angles': knee_angles,
            'verdict': verdict
        }