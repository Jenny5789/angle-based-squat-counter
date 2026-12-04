from src.squat_session import (
    GUIDANCE_FULL_BODY, GUIDANCE_NO_LEGS, GUIDANCE_NO_PERSON, GUIDANCE_NOT_STANDING,
    GUIDANCE_SHALLOW, GUIDANCE_STAND_FIRST,
    GUIDANCE_TURN, SquatSession,
)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def analysis(height):
    """height: 엉덩이 높이 (1.0 선 자세, 0 이하 앉음). None이면 다리 미검출"""
    angle = None if height is None else 90 + 90 * height
    return {
        'knee_angles': {'left_knee_angle': angle, 'right_knee_angle': None,
                        'average_knee_angle': angle, 'hip_height': height},
        'verdict': {'confidence': 0.8},
    }


def standing(clock=None):
    """선 자세 확인을 마친 세션"""
    session = SquatSession(clock=clock) if clock else SquatSession()
    feed(session, 1.0, 1.0, 1.0)
    return session


def feed(session, *angles):
    for height in angles:
        session.process(analysis(height))


def test_full_squat_counts_one_rep():
    session = standing()
    feed(session, 1.0, 0.5, -0.2, 0.5, 1.0)
    assert session.rep_count == 1


def test_exact_thresholds_count():
    session = standing()
    feed(session, 0.79, 0.0, 0.05, 0.8)
    assert session.rep_count == 1


def test_jitter_between_thresholds_counts_once():
    session = standing()
    feed(session, 1.0, 0.5, -0.05, 0.05, -0.05, 0.05, 0.7, 0.9, 0.7, 0.9)
    assert session.rep_count == 1


def test_shallow_attempt_is_not_counted_and_guidance_expires():
    clock = FakeClock()
    session = standing(clock)
    feed(session, 1.0, 0.5, 0.9)
    assert session.rep_count == 0
    assert session.guidance == GUIDANCE_SHALLOW

    for _ in range(8):  # 프레임이 계속 들어오며 4초 경과
        clock.now += 0.5
        feed(session, 1.0)
    assert session.guidance == ''


def test_counts_again_without_standing_fully():
    session = standing()
    feed(session, 0.5, -0.2, 0.6, -0.2)
    assert (session.rep_count, session.guidance) == (2, '')


def test_small_rise_from_bottom_does_not_count_twice():
    session = standing()
    feed(session, 0.5, -0.2, 0.4, 0.1, 0.45, 0.0)
    assert session.rep_count == 1


def test_missing_person_and_missing_legs():
    session = SquatSession()
    session.process(None)
    assert (session.guidance, session.counter_state) == (GUIDANCE_NO_PERSON, 'UNKNOWN')
    feed(session, None)
    assert session.guidance == GUIDANCE_NO_LEGS


def test_dropout_mid_squat_keeps_progress():
    session = standing()
    feed(session, 0.5, -0.2)
    session.process(None)
    feed(session, 0.5, 1.0)
    assert session.rep_count == 1


def test_no_rep_and_reset_keep_goal_and_name():
    session = SquatSession()
    session.rep_target, session.athlete_name = 5, 'A'
    session.no_rep()
    assert session.rep_count == 0
    feed(session, 1.0, 1.0, 1.0, 0.5, -0.2, 0.5, 1.0)
    session.reset()
    assert (session.rep_count, session.rep_target, session.athlete_name) == (0, 5, 'A')


def test_does_not_count_without_standing_first():
    session = SquatSession()
    feed(session, -0.2, 1.0, -0.2, 1.0, -0.2, 1.0)
    assert session.rep_count == 0
    assert session.guidance == GUIDANCE_STAND_FIRST


def test_long_dropout_requires_standing_again():
    clock = FakeClock()
    session = standing(clock)
    feed(session, 0.5)
    clock.now += 2
    feed(session, -0.2, 1.0)
    assert session.rep_count == 0


def test_hip_above_knee_never_counts():
    session = standing()
    feed(session, 0.5, 0.25, 0.5, 1.0, 0.3, 0.22, 1.0)
    assert session.rep_count == 0


def pose(vertical, thigh, shoulder=0.2):
    """화면상 허벅지 길이(thigh)와 무릎-엉덩이 높이차(vertical)로 만든 프레임"""
    data = analysis(vertical / thigh)
    data['knee_angles'].update(thigh_length=thigh, shoulder_ratio=shoulder)
    return data


def run(session, *frames):
    for frame in frames:
        session.process(frame)


def test_foreshortened_thigh_uses_standing_length():
    # 대각선: 허벅지가 짧게 보여 순간 비율은 0.29지만 선 자세 기준으로는 0.18
    session = SquatSession()
    run(session, *[pose(100, 100)] * 3, pose(40, 70), pose(18, 62), pose(40, 70), pose(100, 100))
    assert session.rep_count == 1


def test_recalibrates_when_distance_changes():
    session = SquatSession()
    run(session, *[pose(100, 100)] * 3, *[pose(150, 150)] * 12)
    run(session, pose(60, 130), pose(25, 120), pose(70, 130), pose(150, 150))
    assert session.rep_count == 1


def test_facing_front_is_not_counted_until_turned():
    session = SquatSession()
    run(session, *[pose(100, 100, 0.75)] * 3, pose(10, 60, 0.75), pose(100, 100, 0.75))
    assert (session.rep_count, session.guidance) == (0, GUIDANCE_TURN)
    run(session, *[pose(100, 100, 0.25)] * 8, pose(50, 80), pose(10, 70), pose(100, 100))
    assert session.rep_count == 1


def test_squatting_while_front_keeps_turn_guidance():
    session = SquatSession()
    run(session, *[pose(100, 100, 0.75)] * 3, pose(50, 80, 0.75), pose(10, 60, 0.75))
    assert (session.rep_count, session.guidance) == (0, GUIDANCE_TURN)


def test_hidden_shoulder_after_front_counts_as_side():
    session = SquatSession()
    run(session, *[pose(100, 100, 0.75)] * 3, *[pose(100, 100, None)] * 8)
    run(session, pose(50, 80), pose(10, 70), pose(100, 100))
    assert session.rep_count == 1


def test_shoulders_widening_as_descent_starts_still_counts():
    # 실제 기록: 옆으로 서서 준비된 뒤, 앉기 시작할 때(아직 선 자세로 보임) 어깨 값이 커짐
    clock = FakeClock()
    session = SquatSession(clock=clock)
    run(session, *[pose(100, 100, None)] * 5)
    for frame in [pose(95, 100, 0.8)] * 8 + [pose(50, 80), pose(10, 70)]:
        clock.now += 0.05
        session.process(frame)
    assert session.rep_count == 1


def test_turning_to_front_and_staying_stops_counting():
    clock = FakeClock()
    session = SquatSession(clock=clock)
    run(session, *[pose(100, 100, 0.25)] * 5)
    for _ in range(40):  # 정면으로 돌아 2초 동안 서 있음
        clock.now += 0.05
        session.process(pose(100, 100, 0.8))
    assert session.guidance == GUIDANCE_TURN
    run(session, pose(50, 80, 0.8), pose(10, 70, 0.8))
    assert session.rep_count == 0


def test_diagonal_45_degrees_is_counted():
    # 정면 어깨 값 0.8인 사람이 45도 돌면 약 0.57
    session = SquatSession()
    run(session, *[pose(100, 100, 0.57)] * 3, pose(50, 80, 0.57), pose(10, 70, 0.57))
    assert session.rep_count == 1


def cut_pose(vertical, thigh):
    """두 어깨가 모두 화면에 없는 프레임"""
    data = pose(vertical, thigh, None)
    data['knee_angles']['shoulders_visible'] = 0
    return data


def test_warns_when_upper_body_is_cut_off_but_still_counts():
    session = SquatSession()
    run(session, *[cut_pose(100, 100)] * 8)
    assert session.guidance == GUIDANCE_FULL_BODY
    run(session, cut_pose(50, 80), cut_pose(10, 70))
    assert session.rep_count == 1


def test_no_cut_off_warning_when_one_shoulder_is_hidden_or_briefly_lost():
    session = SquatSession()
    side = pose(100, 100, None)
    side['knee_angles']['shoulders_visible'] = 1
    run(session, *[side] * 8, cut_pose(100, 100), cut_pose(100, 100))
    assert session.guidance == ''


def test_counts_the_moment_depth_turns_green():
    session = standing()
    feed(session, 0.5)
    assert (session.rep_count, session.depth_state) == (0, 'SHALLOW')
    feed(session, 0.1)
    assert (session.rep_count, session.depth_state) == (1, 'DEEP')


def test_not_green_before_standing_is_confirmed():
    session = SquatSession()
    feed(session, 0.1)
    assert (session.rep_count, session.depth_state) == (0, 'SHALLOW')


def knee_frame(height, knee):
    data = analysis(height)
    data['knee_angles']['average_knee_angle'] = knee
    return data


def test_practice_counts_by_knee_angle_alone():
    session = standing()
    run(session, knee_frame(0.6, 120), knee_frame(0.4, 85), knee_frame(0.55, 90), knee_frame(0.45, 84))
    assert session.rep_count == 1  # 무릎이 덜 펴지면 다시 세지 않음
    run(session, knee_frame(0.6, 110), knee_frame(0.4, 80))
    assert session.rep_count == 2


def test_knee_just_above_limit_is_not_enough():
    session = standing()
    run(session, knee_frame(0.6, 120), knee_frame(0.4, 86), knee_frame(1.0, 175))
    assert session.rep_count == 0


def test_official_mode_needs_hip_below_knee():
    session = standing()
    session.set_official(True)
    run(session, knee_frame(0.5, 100), knee_frame(0.1, 70), knee_frame(0.0, 70))
    assert (session.rep_count, session.depth_state) == (0, 'SHALLOW')
    run(session, knee_frame(-0.05, 65))
    assert (session.rep_count, session.depth_state) == (1, 'DEEP')


def test_official_mode_needs_full_stand_between_reps():
    session = standing()
    session.set_official(True)
    feed(session, 0.5, -0.2, 0.6, -0.2)
    assert (session.rep_count, session.guidance) == (1, GUIDANCE_NOT_STANDING)
    feed(session, 1.0, -0.2)
    assert session.rep_count == 2
    session.reset()
    assert session.official is True
