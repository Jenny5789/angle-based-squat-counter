"""사용자 한 명의 스쿼트 카운트 상태.

접속자마다 인스턴스를 하나씩 만들어 횟수/목표/이름이 서로 섞이지 않게 한다.
"""

import time

# 반복은 엉덩이가 무릎 높이 아래로 내려갔다가 다시 일어서면 1회로 센다.
# 값은 SquatAnalyzer.hip_height: (무릎 y - 엉덩이 y) / 허벅지 길이
HIP_DOWN = 0.0     # 이하면 앉음 인정 (엉덩이가 무릎과 같거나 아래)
HIP_BOTTOM_EXIT = 0.1  # 이보다 올라와야 상승 시작 (경계에서 흔들림 방지)
HIP_UP = 0.8       # 이상이면 선 자세 (허벅지가 수직에서 약 37도 이내)

# 얕은 시도/덜 일어선 시도처럼 순간적인 문제의 안내 문구 표시 시간
TRANSIENT_GUIDANCE_SECONDS = 3.0

# 선 자세가 이 프레임 수만큼 연속으로 보여야 카운트를 시작하고, 다리가 이 시간
# 넘게 안 보이면 다시 선 자세부터 확인한다 (순간적으로 잘못 잡힌 좌표 방지)
STANDING_FRAMES_TO_START = 3
LOST_RESET_SECONDS = 1.0

GUIDANCE_STAND_FIRST = '똑바로 선 자세에서 시작하세요'
GUIDANCE_SHALLOW = '엉덩이를 무릎 아래까지 내리세요'
GUIDANCE_NOT_STANDING = '완전히 일어선 후 다시 앉으세요'
GUIDANCE_NO_PERSON = '카메라 앞에 서주세요'
GUIDANCE_NO_LEGS = '몸 전체(엉덩이~발목)가 보이도록 카메라에서 물러나 주세요'


class SquatSession:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.rep_target = 20
        self.athlete_name = ''  # 선수 배번(BIB)
        self.reset()

    def reset(self):
        """반복 횟수와 상태 머신 초기화 (목표와 이름은 유지)"""
        self.rep_state = 'UP'  # UP -> DESCENDING -> DOWN -> ASCENDING -> UP
        self.rep_count = 0
        self.counter_state = 'IDLE'
        self.knee_angle = 0
        self.left_knee = 0
        self.right_knee = 0
        self.depth_state = 'READY'
        self.hip_height = None
        self.knee_point = None
        self.confidence = 0
        self.guidance = ''
        self.frame_count = 0
        self._transient_guidance = ''
        self._transient_until = 0.0
        self._last_seen = None
        self._disarm()

    def add_rep(self):
        """심판이 직접 1회 인정"""
        self.rep_count += 1

    def no_rep(self):
        """방금 카운트된 반복 1회만 무효 처리"""
        self.rep_count = max(0, self.rep_count - 1)

    def process(self, analysis):
        """프레임 하나의 분석 결과를 반영한다.

        Args:
            analysis: SquatAnalyzer.analyze() 결과. 사람이 없으면 None
        """
        self.frame_count += 1

        if analysis is None:
            self._standing_frames = 0
            self.knee_angle = self.left_knee = self.right_knee = 0
            self.hip_height = self.knee_point = None
            self.depth_state = 'UNKNOWN'
            self.confidence = 0
            self.counter_state = 'UNKNOWN'
            self.guidance = GUIDANCE_NO_PERSON
            return

        angles = analysis['knee_angles'] or {}
        average = angles.get('average_knee_angle')

        self.knee_angle = average or 0
        self.left_knee = angles.get('left_knee_angle') or 0
        self.right_knee = angles.get('right_knee_angle') or 0
        self.confidence = analysis['verdict']['confidence']
        height = angles.get('hip_height')
        self.hip_height = height
        self.knee_point = angles.get('knee_point')

        # 화면 판정은 실제 카운트와 같은 기준(HIP_DOWN)으로 둘로만 나눔
        if height is None:
            self.depth_state = 'UNKNOWN'
            self._standing_frames = 0
            self.counter_state = 'UNKNOWN'
            self.guidance = GUIDANCE_NO_LEGS
            return
        self.depth_state = 'DEEP' if height <= HIP_DOWN else 'SHALLOW'

        now = self._clock()
        if self._last_seen is not None and now - self._last_seen > LOST_RESET_SECONDS:
            self._disarm()
        self._last_seen = now

        if not self.armed:
            self._standing_frames = self._standing_frames + 1 if height >= HIP_UP else 0
            self.armed = self._standing_frames >= STANDING_FRAMES_TO_START
            self.counter_state = 'UP' if self.armed else 'READY'
            self.guidance = '' if self.armed else GUIDANCE_STAND_FIRST
            return

        self.update_height(height)
        self.guidance = self._active_transient_guidance()

    def update_height(self, height):
        """4단계 상태 머신(UP -> DESCENDING -> DOWN -> ASCENDING -> UP)으로 반복을
        카운트한다. 깊이를 못 채우고 올라오거나 다 일어서지 않고 다시 내려가면
        안내 문구를 띄운다."""
        if self.rep_state == 'UP':
            if height < HIP_UP:
                self.rep_state = 'DESCENDING'
        if self.rep_state == 'DESCENDING':
            if height <= HIP_DOWN:
                self.rep_state = 'DOWN'
            elif height >= HIP_UP:
                self._set_transient_guidance(GUIDANCE_SHALLOW)
                self.rep_state = 'UP'
        elif self.rep_state == 'DOWN':
            if height >= HIP_UP:  # 프레임 사이에 한 번에 일어선 경우
                self.rep_count += 1
                self.rep_state = 'UP'
            elif height > HIP_BOTTOM_EXIT:
                self.rep_state = 'ASCENDING'
        elif self.rep_state == 'ASCENDING':
            if height >= HIP_UP:
                self.rep_count += 1
                self.rep_state = 'UP'
            elif height <= HIP_DOWN:
                self._set_transient_guidance(GUIDANCE_NOT_STANDING)
                self.rep_state = 'DOWN'

        self.counter_state = self.rep_state

    def to_dict(self):
        """script.js가 기대하는 필드명"""
        return {
            'status': 'ok',
            'knee_angle': self.knee_angle,
            'left_knee': self.left_knee,
            'right_knee': self.right_knee,
            'depth_state': self.depth_state,
            'confidence': self.confidence,
            'hip_height': self.hip_height,
            'knee_point': self.knee_point,
            'rep_count': self.rep_count,
            'rep_target': self.rep_target,
            'counter_state': self.counter_state,
            'frame_count': self.frame_count,
            'guidance': self.guidance,
            'athlete_name': self.athlete_name,
        }

    def _disarm(self):
        self.armed = False
        self._standing_frames = 0
        self.rep_state = 'UP'

    def _set_transient_guidance(self, message):
        self._transient_guidance = message
        self._transient_until = self._clock() + TRANSIENT_GUIDANCE_SECONDS

    def _active_transient_guidance(self):
        if self._clock() < self._transient_until:
            return self._transient_guidance
        return ''
