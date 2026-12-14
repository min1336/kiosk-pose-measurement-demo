"""랜드마크 → 근골격 기능 지표 계산과 측정 품질 판정.

MediaPipe와 분리된 순수 함수라 모델 없이 단위 테스트할 수 있다.

좌표 규칙
- 입력은 MediaPipe 정규화 좌표(x, y ∈ [0, 1], 거울 반전 없는 원본 이미지 기준).
- 각도·기울기는 반드시 픽셀 좌표(x*W, y*H)로 바꾼 뒤 계산한다.
  정규화 좌표로 계산하면 4:3·16:9 화면에서 가로가 눌려 각도가 수 도씩 틀어진다.
- left/right는 MediaPipe 정의대로 '피험자의 해부학적' 좌우다(화면상 좌우가 아님).

지표의 의미 (정면 2D 촬영의 한계)
- 정면 사진으로는 무릎 '굴곡'을 볼 수 없다. 여기서 계산하는 것은 정면(frontal plane)
  정렬 각도로, 다리가 안/밖으로 휜 정도에 가깝다. 굴곡은 측면 촬영이나 영상이 필요하다.
- 검증되지 않은 기능 지표이며 진단이 아니다.
"""

import math
from dataclasses import dataclass, field

METRICS_VERSION = "frontal-2d-v2"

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


def assess_quality(
    landmarks: list[Landmark] | None, min_visibility: float
) -> QualityReport:
    """결과를 보여줘도 되는지 판정한다. 틀린 결과보다 재측정 안내가 낫다.

    브라우저 가이드(static/index.html)도 /v1/config로 같은 기준을 받아 같은 검사를 한다.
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
    return QualityReport(ok=not reasons, reasons=reasons)


def compute_metrics(lm: list[Landmark], width: int, height: int) -> dict[str, float]:
    """정면 서기 자세 기준 정렬 지표(도). width/height는 분석한 이미지의 픽셀 크기."""
    if width <= 0 or height <= 0:
        raise ValueError("이미지 크기가 올바르지 않습니다")
    p = {i: _px(lm[i], width, height) for i in KEY_LANDMARKS.values()}
    m = {
        # 고관절-무릎-발목 정면 정렬 (180 = 일직선, 작을수록 안/밖으로 꺾임)
        "left_knee_frontal_alignment": joint_angle(p[L_HIP], p[L_KNEE], p[L_ANKLE]),
        "right_knee_frontal_alignment": joint_angle(p[R_HIP], p[R_KNEE], p[R_ANKLE]),
        "shoulder_tilt": tilt_degrees(p[L_SHOULDER], p[R_SHOULDER]),
        "pelvic_tilt": tilt_degrees(p[L_HIP], p[R_HIP]),
    }
    m["knee_alignment_asymmetry"] = abs(
        m["left_knee_frontal_alignment"] - m["right_knee_frontal_alignment"]
    )
    return {k: round(v, 2) for k, v in m.items()}
