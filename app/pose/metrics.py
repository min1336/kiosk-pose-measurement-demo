"""랜드마크 → 근골격 기능 지표 계산과 측정 품질 판정.

MediaPipe와 분리된 순수 함수라 모델 없이 단위 테스트할 수 있다.

좌표 규칙
- 입력은 MediaPipe 정규화 좌표(x, y ∈ [0, 1], 거울 반전 없는 원본 이미지 기준).
- 각도·기울기는 반드시 픽셀 좌표(x*W, y*H)로 바꾼 뒤 계산한다.
  정규화 좌표로 계산하면 4:3·16:9 화면에서 가로가 눌려 각도가 수 도씩 틀어진다.
- left/right는 MediaPipe 정의대로 '피험자의 해부학적' 좌우다(화면상 좌우가 아님).

지표의 의미 (정면 2D 촬영의 한계)
- 정면 사진으로는 무릎 '굴곡'을 볼 수 없다. 여기서 계산하는 것은 정면(frontal plane)에서
  무릎이 고관절-발목 선에서 벗어난 각도이며, 부호로 방향을 구분한다.
  + = 외반(valgus, 무릎이 안쪽으로 모임, X자 방향), − = 내반(varus, 밖으로 벌어짐, O자 방향).
  부호가 없으면 X자와 O자가 같은 값이 되고, 한쪽 X·한쪽 O인 경우 좌우 차이가 0이 된다.
- 검증되지 않은 기능 지표이며 진단이 아니다.
"""

import math
from dataclasses import dataclass, field

METRICS_VERSION = "frontal-2d-v3"

# 정면 판정: 어깨 폭 / 몸통 높이(픽셀). 정면은 약 0.7~0.9, 옆으로 서면 0.1 근처까지 떨어진다.
MIN_FRONTAL_WIDTH_RATIO = 0.35

# MediaPipe Pose 랜드마크 인덱스 (33개 중 정면 기능평가에 쓰는 것만)
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

KEY_LANDMARKS: dict[str, int] = {
    "left_shoulder": L_SHOULDER,
    "right_shoulder": R_SHOULDER,
    "left_hip": L_HIP,
    "right_hip": R_HIP,
    "left_knee": L_KNEE,
    "right_knee": R_KNEE,
    "left_ankle": L_ANKLE,
    "right_ankle": R_ANKLE,
}


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


@dataclass
class QualityReport:
    ok: bool
    reasons: list[str] = field(default_factory=list)


class MetricsError(ValueError):
    """좌표가 겹치는 등 기하학적으로 계산할 수 없는 자세. 시스템 오류가 아니라 재측정 대상."""


def _px(lm: Landmark, width: int, height: int) -> tuple[float, float]:
    return lm.x * width, lm.y * height


def joint_angle(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float:
    """b를 꼭짓점으로 하는 a-b-c 각도(도). 입력은 픽셀 좌표. 일직선 ≈ 180°."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        raise MetricsError("관절 좌표가 겹쳐 각도를 계산할 수 없습니다")
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def tilt_degrees(left: tuple[float, float], right: tuple[float, float]) -> float:
    """해부학적 좌·우 점을 잇는 선이 수평에서 기운 각도(도, 픽셀 좌표).

    이미지 y는 아래로 증가하므로 +값이면 피험자의 '왼쪽'이 더 낮다.
    """
    dx = abs(left[0] - right[0])
    if dx == 0:
        raise MetricsError("좌우 점이 수직으로 겹쳐 기울기를 계산할 수 없습니다")
    return math.degrees(math.atan2(left[1] - right[1], dx))


def facing_problem(lm: list[Landmark], width: int, height: int) -> str | None:
    """정면을 보고 섰는지 확인. 문제가 있으면 사유, 없으면 None.

    - 비거울 원본에서 정면이면 해부학적 왼쪽이 x가 크다. 뒤돌면 좌우 순서가 뒤집힌다.
    - 옆으로 서면 어깨 폭이 몸통 높이에 비해 크게 줄어든다.
    """
    ls, rs = _px(lm[L_SHOULDER], width, height), _px(lm[R_SHOULDER], width, height)
    lh, rh = _px(lm[L_HIP], width, height), _px(lm[R_HIP], width, height)
    if ls[0] <= rs[0] or lh[0] <= rh[0]:
        return "정면을 보고 서 주세요 (좌우 순서가 뒤집힘: 뒤돌았거나 옆으로 섬)"
    torso = abs((lh[1] + rh[1]) / 2 - (ls[1] + rs[1]) / 2)
    if torso == 0 or math.dist(ls, rs) / torso < MIN_FRONTAL_WIDTH_RATIO:
        return "정면을 보고 서 주세요 (어깨 폭이 좁게 보임: 옆으로 섬)"
    return None


def assess_quality(
    landmarks: list[Landmark] | None, min_visibility: float, width: int, height: int
) -> QualityReport:
    """결과를 보여줘도 되는지 판정한다. 틀린 결과보다 재측정 안내가 낫다.

    브라우저 가이드(static/kiosk.js)도 /v1/config로 같은 기준을 받아 같은 검사를 한다.
    """
    if not landmarks:
        return QualityReport(ok=False, reasons=["사람이 감지되지 않았습니다"])
    reasons: list[str] = []
    for name, idx in KEY_LANDMARKS.items():
        lm = landmarks[idx]
        if lm.visibility < min_visibility:
            reasons.append(f"{name} 가림/불확실 (visibility={lm.visibility:.2f})")
        elif not (0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0):
            reasons.append(f"{name} 화면 밖")
    if not reasons and (problem := facing_problem(landmarks, width, height)):
        reasons.append(problem)
    return QualityReport(ok=not reasons, reasons=reasons)


def knee_valgus(
    hip: tuple[float, float],
    knee: tuple[float, float],
    ankle: tuple[float, float],
    medial_x: int,
) -> float:
    """무릎이 고관절-발목 선에서 벗어난 각도(도, 픽셀 좌표). + 외반(안쪽), − 내반(바깥쪽).

    medial_x: 이 다리의 '안쪽'이 이미지 x의 어느 방향인지 (+1 또는 −1).
    """
    deviation = 180.0 - joint_angle(hip, knee, ankle)
    # 고관절→발목 벡터 기준으로 무릎이 x의 어느 쪽에 있는지 (2D 외적의 부호)
    d = (ankle[0] - hip[0], ankle[1] - hip[1])
    k = (knee[0] - hip[0], knee[1] - hip[1])
    cross = d[0] * k[1] - d[1] * k[0]
    if cross == 0:
        return 0.0
    knee_side_x = -1 if cross > 0 else 1  # y가 아래로 증가하는 좌표계 기준
    return deviation if knee_side_x == medial_x else -deviation


def compute_metrics(lm: list[Landmark], width: int, height: int) -> dict[str, float]:
    """정면 서기 자세 기준 정렬 지표(도). width/height는 분석한 이미지의 픽셀 크기."""
    if width <= 0 or height <= 0:
        raise ValueError("이미지 크기가 올바르지 않습니다")
    p = {i: _px(lm[i], width, height) for i in KEY_LANDMARKS.values()}
    # 정면·비거울 원본: 왼다리(이미지 오른쪽)의 안쪽은 −x, 오른다리의 안쪽은 +x
    m = {
        "left_knee_valgus": knee_valgus(p[L_HIP], p[L_KNEE], p[L_ANKLE], medial_x=-1),
        "right_knee_valgus": knee_valgus(p[R_HIP], p[R_KNEE], p[R_ANKLE], medial_x=+1),
        "shoulder_tilt": tilt_degrees(p[L_SHOULDER], p[R_SHOULDER]),
        "pelvic_tilt": tilt_degrees(p[L_HIP], p[R_HIP]),
    }
    # 부호 있는 값의 차이: 한쪽 X·한쪽 O면 크게 나온다
    m["knee_valgus_asymmetry"] = abs(m["left_knee_valgus"] - m["right_knee_valgus"])
    return {k: round(v, 2) for k, v in m.items()}
