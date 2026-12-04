"""사용자 한 명의 스쿼트 카운트 상태.

접속자마다 인스턴스를 하나씩 만들어 횟수/목표/이름이 서로 섞이지 않게 한다.
"""

import time
from collections import deque
from statistics import median

# 엉덩이가 무릎 높이 근처까지 내려가는 순간 1회로 세고, 어느 정도 올라와야 다음 횟수를 센다.
# 연습 모드는 완전히 일어서는 것을 요구하지 않는다 (월볼은 공을 던지려면 일어서게 됨).
# 값은 SquatAnalyzer.hip_height: (무릎 y - 엉덩이 y) / 허벅지 길이
HIP_DOWN = 0.2     # 이하면 앉음 인정 (엉덩이가 무릎 높이 근처: 허벅지가 수평에서 약 12도 이내)
KNEE_DOWN = 85.0   # 연습 모드: 무릎 각도가 이하여도 앉음 인정 (엉덩이 높이와 둘 중 하나)
KNEE_REARM = 100.0 # 연습 모드: 다음 횟수 전에 무릎도 이만큼은 펴져야 함
HIP_OFFICIAL = 0.0 # 대회 모드: 엉덩이가 무릎보다 아래(이 값 미만)여야 인정
HIP_REARM = 0.5    # 이상 올라오면 다음 횟수를 셀 수 있음 (경계 흔들림으로 중복 카운트 방지)
HIP_UP = 0.8       # 이상이면 선 자세 (허벅지가 수직에서 약 37도 이내)

# 얕은 시도처럼 순간적인 문제의 안내 문구 표시 시간
TRANSIENT_GUIDANCE_SECONDS = 3.0

# 선 자세가 이 프레임 수만큼 연속으로 보여야 카운트를 시작하고, 다리가 이 시간
# 넘게 안 보이면 다시 선 자세부터 확인한다 (순간적으로 잘못 잡힌 좌표 방지)
STANDING_FRAMES_TO_START = 3
LOST_RESET_SECONDS = 1.0

# 선 자세(허벅지가 거의 수직)로 볼 조건. 이때의 허벅지 길이를 기준으로 저장해,
# 대각선에서 앉을 때 허벅지가 짧게 보여도 같은 기준으로 깊이를 잰다
STANDING_RATIO = 0.9
STANDING_ANGLE = 150.0
CALIBRATION_WEIGHT = 0.3   # 새로 선 자세를 볼 때마다 기준을 갱신하는 비율

# 선 자세의 어깨 너비 / 몸통 길이가 이보다 크면 정면에 가깝다고 판단
# 45도 대각선은 인정해야 함: 정면 값이 약 0.75~0.85면 45도에서는 약 0.53~0.60
# (계산으로 정한 값. 영상으로 조정 필요)
MAX_SHOULDER_RATIO = 0.6
ORIENTATION_FRAMES = 5
# 카운트를 시작한 뒤에는 정면으로 선 모습이 이 시간 넘게 이어질 때만 멈춘다.
# 앉기 시작하는 순간(아직 선 자세로 보임)에는 상체가 숙여져 어깨가 잠깐 넓게 보임
FRONT_SECONDS_TO_STOP = 1.5
# 선 자세에서 두 어깨가 모두 이 프레임 수만큼 이어서 안 보이면 상체가 잘렸다고 알림
CUT_OFF_FRAMES = 5

GUIDANCE_STAND_FIRST = '똑바로 선 자세에서 시작하세요'
GUIDANCE_TURN = '몸을 옆으로 돌려주세요'
GUIDANCE_SHALLOW = '더 깊숙이 앉으세요'
GUIDANCE_NOT_STANDING = '완전히 일어선 후 다시 앉으세요'  # 대회 모드에서만
GUIDANCE_NO_PERSON = '카메라 앞에 서주세요'
GUIDANCE_NO_LEGS = '몸 전체(엉덩이~발목)가 보이도록 카메라에서 물러나 주세요'
GUIDANCE_FULL_BODY = '머리부터 발끝까지 보이게 해 주세요'  # 알림만, 카운트는 계속


class SquatSession:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.rep_target = 100
        self.athlete_name = ''  # 선수 배번(BIB)
        self.official = False   # True면 대회 모드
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
        self.side = None
        self.confidence = 0
        self.guidance = ''
        self.frame_count = 0
        self._transient_guidance = ''
        self._transient_until = 0.0
        self._last_seen = None
        self._disarm()

    def set_official(self, official):
        """판정 모드 전환. 횟수는 유지하고 진행 중인 동작만 처음부터 본다."""
        self.official = official
        self.rep_state = 'UP'
        self.depth_state = 'READY'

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
        self.side = angles.get('side') or self.side  # 다음 프레임에도 같은 다리 우선

        if height is None:
            self.depth_state = 'UNKNOWN'
            self._standing_frames = 0
            self.counter_state = 'UNKNOWN'
            self.guidance = GUIDANCE_NO_LEGS
            return

        now = self._clock()
        if self._last_seen is not None and now - self._last_seen > LOST_RESET_SECONDS:
            self._disarm()
        self._last_seen = now

        standing = height >= STANDING_RATIO and average >= STANDING_ANGLE
        thigh = angles.get('thigh_length')
        if standing:
            self._calibrate(thigh)
            if angles.get('shoulders_visible') == 0:
                self._cut_off_frames += 1  # 방향은 알 수 없으므로 이전 판단을 유지
            else:
                self._cut_off_frames = 0
                self._watch_orientation(angles.get('shoulder_ratio'))
        if thigh and self._standing_thigh:
            # 지금 보이는 길이가 아니라 선 자세의 허벅지 길이로 나눈 값으로 변환
            height *= thigh / self._standing_thigh
        self.hip_height = height
        # 화면 판정은 실제 카운트와 같은 기준으로 둘로만 나눔
        # 초록(DEEP)은 카운트가 되는 상태에서만: 선 자세 확인 전에는 켜지 않음
        deep = self.is_deep(height, average)
        self.depth_state = 'DEEP' if self.armed and deep else 'SHALLOW'

        if not (standing and self.facing_front):
            self._front_since = None
        elif self._front_since is None:
            self._front_since = now

        if self._front_since is not None and (
                not self.armed or now - self._front_since >= FRONT_SECONDS_TO_STOP):
            self.armed = False
            self._standing_frames = 0
            self.rep_state = 'UP'
            self.counter_state = 'READY'
            self.guidance = GUIDANCE_TURN
            return

        if not self.armed:
            self._standing_frames = self._standing_frames + 1 if standing else 0
            self.armed = self._standing_frames >= STANDING_FRAMES_TO_START
            self.counter_state = 'UP' if self.armed else 'READY'
            # 정면이라 시작하지 못한 상태면, 앉는 중에도 진짜 이유를 계속 알려 줌
            if self.facing_front:
                self.guidance = GUIDANCE_TURN
            else:
                self.guidance = self._framing_guidance() or ('' if self.armed else GUIDANCE_STAND_FIRST)
            return

        self.update_height(height, average)
        self.guidance = self._active_transient_guidance() or self._framing_guidance()

    def is_deep(self, height, knee):
        """앉음 깊이를 채웠는지. 대회 모드는 엉덩이 높이만, 연습 모드는
        엉덩이 높이와 무릎 각도 중 하나만 채우면 된다."""
        if self.official:
            return height < HIP_OFFICIAL
        return height <= HIP_DOWN or bool(knee) and knee <= KNEE_DOWN

    def update_height(self, height, knee=None):
        """상태 머신(UP -> DESCENDING -> DOWN -> ASCENDING). 앉음 깊이에 닿는 순간
        1회로 센다. 연습 모드는 어느 정도 올라오면(ASCENDING) 다시 앉아 다음 횟수를
        셀 수 있고, 대회 모드는 완전히 일어서야(UP) 한다."""
        deep = self.is_deep(height, knee)
        if self.rep_state == 'UP':
            if height < HIP_UP:
                self.rep_state = 'DESCENDING'
        if self.rep_state == 'DESCENDING':
            if deep:
                self.rep_count += 1
                self.rep_state = 'DOWN'
            elif height >= HIP_UP:
                self._set_transient_guidance(GUIDANCE_SHALLOW)
                self.rep_state = 'UP'
        elif self.rep_state == 'DOWN':
            knee_open = self.official or not knee or knee >= KNEE_REARM
            if height >= HIP_UP:
                self.rep_state = 'UP'
            elif height >= HIP_REARM and knee_open:
                self.rep_state = 'ASCENDING'
        elif self.rep_state == 'ASCENDING':
            if height >= HIP_UP:
                self.rep_state = 'UP'
            elif deep:
                if self.official:
                    self._set_transient_guidance(GUIDANCE_NOT_STANDING)
                else:
                    self.rep_count += 1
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
            'side': self.side,
            'shoulder_ratio': median(self._shoulders) if self._shoulders else None,
            'rep_count': self.rep_count,
            'rep_target': self.rep_target,
            'counter_state': self.counter_state,
            'frame_count': self.frame_count,
            'guidance': self.guidance,
            'athlete_name': self.athlete_name,
            'official': self.official,
        }

    @property
    def facing_front(self):
        """최근 선 자세들로 볼 때 정면에 가깝게 서 있는지"""
        return bool(self._shoulders) and median(self._shoulders) > MAX_SHOULDER_RATIO

    def _calibrate(self, thigh):
        if not thigh:
            return
        if self._standing_thigh is None:
            self._standing_thigh = thigh
        else:
            self._standing_thigh += CALIBRATION_WEIGHT * (thigh - self._standing_thigh)

    def _watch_orientation(self, ratio):
        # 선 자세인데 어깨 너비를 잴 수 없으면 한쪽 어깨가 가려진 것(옆모습)으로 봄.
        # 건너뛰면 이전의 정면 값이 남아, 옆으로 돌아도 계속 정면으로 판단함
        self._shoulders.append(0.0 if ratio is None else ratio)

    def _disarm(self):
        self.armed = False
        self._standing_thigh = None
        self._shoulders = deque(maxlen=ORIENTATION_FRAMES)
        self._standing_frames = 0
        self._front_since = None
        self._cut_off_frames = 0
        self.rep_state = 'UP'

    def _framing_guidance(self):
        return GUIDANCE_FULL_BODY if self._cut_off_frames >= CUT_OFF_FRAMES else ''

    def _set_transient_guidance(self, message):
        self._transient_guidance = message
        self._transient_until = self._clock() + TRANSIENT_GUIDANCE_SECONDS

    def _active_transient_guidance(self):
        if self._clock() < self._transient_until:
            return self._transient_guidance
        return ''
