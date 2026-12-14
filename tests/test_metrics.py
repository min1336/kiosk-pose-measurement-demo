import math

import pytest

from app.pose.metrics import (
    KEY_LANDMARKS,
    Landmark,
    MetricsError,
    assess_quality,
    compute_metrics,
    joint_angle,
    knee_valgus,
    tilt_degrees,
)

W, H = 1280, 960


def standing_pose(visibility: float = 0.99) -> list[Landmark]:
    """정면으로 똑바로 선 사람의 33개 랜드마크 (원본 이미지 기준, y는 아래로 증가).

    MediaPipe의 left는 피험자의 해부학적 왼쪽 = 비거울 원본 이미지에서 '오른쪽(x가 큼)'.
    """
    lms = [Landmark(0.5, 0.5, visibility=visibility) for _ in range(33)]
    pts = {
        11: (0.60, 0.30),
        12: (0.40, 0.30),  # 어깨 (좌=이미지 오른쪽)
        23: (0.58, 0.55),
        24: (0.42, 0.55),  # 골반
        25: (0.58, 0.72),
        26: (0.42, 0.72),  # 무릎
        27: (0.58, 0.90),
        28: (0.42, 0.90),  # 발목
    }
    for idx, (x, y) in pts.items():
        lms[idx] = Landmark(x, y, visibility=visibility)
    return lms


def test_joint_angle_right_and_straight():
    assert joint_angle((0, 1), (0, 0), (1, 0)) == pytest.approx(90)
    assert joint_angle((0, 0), (0, 1), (0, 2)) == pytest.approx(180)


def test_joint_angle_rejects_overlapping_points():
    with pytest.raises(MetricsError):
        joint_angle((0, 0), (0, 0), (1, 0))


def test_angle_uses_pixel_space_on_non_square_image():
    """정규화 좌표로 계산하면 4:3 화면에서 각도가 틀어진다 (이 자세에서는 약 7°)."""
    lms = standing_pose()
    lms[23] = Landmark(0.5, 0.5)  # 왼쪽 고관절
    lms[25] = Landmark(0.5, 0.7)  # 왼쪽 무릎
    lms[27] = Landmark(0.6, 0.9)  # 왼쪽 발목
    m = compute_metrics(lms, width=1280, height=960)
    # 픽셀: hip(640,480) knee(640,672) ankle(768,864)
    # 고관절→발목 선(무릎 높이에서 x=704)보다 무릎(x=640)이 −x = 왼다리의 안쪽 → 외반(+)
    expected = math.degrees(math.atan2(128, 192))  # 픽셀 기준 이탈각 33.69°
    assert m["left_knee_valgus"] == pytest.approx(expected, abs=0.01)
    naive = math.degrees(math.atan2(0.1, 0.2))  # 정규화 좌표로 계산한 잘못된 값 26.57
    assert abs(abs(m["left_knee_valgus"]) - naive) > 5


def test_tilt_sign_means_anatomical_left_lower():
    # 해부학적 왼쪽 어깨(이미지 오른쪽)가 아래(y 큼)에 있으면 +
    left, right = (768, 300), (512, 288)
    assert tilt_degrees(left, right) > 0
    assert tilt_degrees((768, 288), (512, 288)) == pytest.approx(0)


def test_tilt_uses_pixel_aspect():
    lms = standing_pose()
    lms[11] = Landmark(0.6, 0.31)
    lms[12] = Landmark(0.4, 0.30)
    m = compute_metrics(lms, width=1280, height=960)
    # 픽셀 dx=256, dy=9.6 → 2.15° (정규화로 계산하면 2.86°로 과대)
    assert m["shoulder_tilt"] == pytest.approx(
        math.degrees(math.atan2(9.6, 256)), abs=0.01
    )


def test_standing_pose_is_aligned_and_symmetric():
    m = compute_metrics(standing_pose(), width=720, height=1280)
    assert m["left_knee_valgus"] == pytest.approx(0, abs=0.5)
    assert m["knee_valgus_asymmetry"] == pytest.approx(0, abs=0.5)
    assert m["pelvic_tilt"] == pytest.approx(0, abs=0.5)


def test_vertical_shoulders_raise_metrics_error():
    lms = standing_pose()
    lms[11] = Landmark(0.5, 0.3)
    lms[12] = Landmark(0.5, 0.4)
    with pytest.raises(MetricsError):
        compute_metrics(lms, width=640, height=480)


def _knees(left_dx: float, right_dx: float) -> list[Landmark]:
    """무릎을 x로 옮긴 자세. dx는 이미지 x 방향 이동량(정규화)."""
    lms = standing_pose()
    lms[25] = Landmark(0.58 + left_dx, 0.72)
    lms[26] = Landmark(0.42 + right_dx, 0.72)
    return lms


def test_knee_valgus_sign_distinguishes_knock_knee_and_bow_leg():
    """부호 없는 각도는 X자·O자를 같은 값으로 만든다. 방향을 구분해야 한다."""
    knock = compute_metrics(_knees(-0.03, +0.03), W, H)  # 두 무릎이 안쪽으로 = X자
    bow = compute_metrics(_knees(+0.03, -0.03), W, H)  # 두 무릎이 바깥쪽으로 = O자
    assert knock["left_knee_valgus"] > 0 and knock["right_knee_valgus"] > 0
    assert bow["left_knee_valgus"] < 0 and bow["right_knee_valgus"] < 0
    assert knock["left_knee_valgus"] == pytest.approx(-bow["left_knee_valgus"])
    assert knock["knee_valgus_asymmetry"] == pytest.approx(0, abs=0.01)


def test_windswept_knees_are_asymmetric():
    # 한쪽 X·한쪽 O (둘 다 이미지 오른쪽으로 쏠림): 부호 없는 계산이면 비대칭 0이 나오던 경우
    m = compute_metrics(_knees(-0.03, -0.03), W, H)
    assert m["left_knee_valgus"] > 0 > m["right_knee_valgus"]
    assert m["knee_valgus_asymmetry"] == pytest.approx(
        2 * abs(m["left_knee_valgus"]), abs=0.02
    )


def test_knee_valgus_on_straight_leg_is_zero():
    assert knee_valgus((0, 0), (0, 5), (0, 10), medial_x=-1) == 0


def test_quality_ok_for_clear_pose():
    assert assess_quality(standing_pose(), 0.6, W, H).ok


def test_quality_retake_when_facing_away():
    lms = standing_pose()
    lms[11], lms[12] = lms[12], lms[11]  # 뒤돌면 좌우 순서가 뒤집힌다
    lms[23], lms[24] = lms[24], lms[23]
    report = assess_quality(lms, 0.6, W, H)
    assert not report.ok and "정면" in report.reasons[0]


def test_quality_retake_when_standing_sideways():
    # 옆으로 서면 어깨 폭이 거의 0 → 이전에는 어깨 기울기 -82° 같은 값이 done으로 나왔다
    lms = standing_pose()
    lms[11], lms[12] = Landmark(0.501, 0.30), Landmark(0.499, 0.30)
    lms[23], lms[24] = Landmark(0.501, 0.55), Landmark(0.499, 0.55)
    report = assess_quality(lms, 0.6, W, H)
    assert not report.ok and "옆으로" in report.reasons[0]


def test_quality_retake_when_no_person():
    report = assess_quality(None, 0.6, W, H)
    assert not report.ok and "감지되지" in report.reasons[0]


def test_quality_retake_when_key_joint_occluded():
    lms = standing_pose()
    lms[KEY_LANDMARKS["left_knee"]] = Landmark(0.58, 0.72, visibility=0.2)
    report = assess_quality(lms, 0.6, W, H)
    assert not report.ok
    assert any("left_knee" in r for r in report.reasons)


@pytest.mark.parametrize("x,y", [(0.58, 1.05), (1.02, 0.9), (-0.01, 0.9)])
def test_quality_retake_when_out_of_frame(x, y):
    lms = standing_pose()
    lms[KEY_LANDMARKS["left_ankle"]] = Landmark(x, y, visibility=0.9)
    assert not assess_quality(lms, 0.6, W, H).ok
