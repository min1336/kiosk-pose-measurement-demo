"""서버 없이 사진 한 장을 분석한다. 랜드마크를 그린 이미지도 저장한다.

사용: uv run python -m scripts.analyze_image 사진.jpg
"""

import json
import sys
from pathlib import Path

import cv2

from app.config import settings
from app.pose.analyzer import MediaPipePoseAnalyzer, decode_image
from app.pose.metrics import (
    KEY_LANDMARKS,
    MetricsError,
    assess_quality,
    compute_metrics,
)


def main(path: str) -> None:
    rgb = decode_image(Path(path).read_bytes())
    analyzer = MediaPipePoseAnalyzer(settings.model_path, settings.model_name)
    det = analyzer.detect(rgb)
    quality = assess_quality(
        det.landmarks, settings.min_visibility, det.width, det.height
    )
    out = {
        "model_version": analyzer.model_version,
        "image_size": [det.width, det.height],
        "quality_ok": quality.ok,
    }
    if quality.ok:
        try:
            out["metrics"] = compute_metrics(det.landmarks, det.width, det.height)
        except MetricsError as exc:
            out["retake_reasons"] = [str(exc)]
    else:
        out["retake_reasons"] = quality.reasons
    print(json.dumps(out, ensure_ascii=False, indent=2))

    if det.landmarks:
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for idx in KEY_LANDMARKS.values():
            lm = det.landmarks[idx]
            color = (
                (0, 200, 0) if lm.visibility >= settings.min_visibility else (0, 0, 255)
            )
            cv2.circle(
                img, (int(lm.x * det.width), int(lm.y * det.height)), 8, color, -1
            )
        dst = Path(path).with_name(Path(path).stem + "_pose.jpg")
        cv2.imwrite(str(dst), img)
        print(f"시각화 저장: {dst}  (초록=신뢰, 빨강=가림/불확실)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("사용: uv run python -m scripts.analyze_image <이미지 경로>")
    main(sys.argv[1])
