"""이미지 바이트 → 랜드마크. 분석 엔진을 인터페이스 뒤에 숨겨 API와 분리한다."""

import hashlib
import io
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.pose.metrics import Landmark

# 디코딩 폭탄 방지: 업로드 바이트가 작아도 픽셀 수가 거대할 수 있다 (161KB PNG → 12000x12000).
# 그래서 전체 디코딩 '전에' 헤더의 가로·세로만 읽어 거른다.
MAX_PIXELS = 4096 * 4096


class InvalidImageError(ValueError):
    pass


@dataclass(frozen=True)
class Detection:
    landmarks: list[Landmark] | None  # None이면 사람 미감지
    width: int
    height: int


class PoseAnalyzer(Protocol):
    model_version: str

    def detect(self, rgb: np.ndarray) -> Detection: ...


def decode_image(image_bytes: bytes) -> np.ndarray:
    """바이트를 RGB 배열로 디코딩. 이미지가 아니거나 너무 크면 InvalidImageError."""
    try:
        with Image.open(
            io.BytesIO(image_bytes)
        ) as im:  # 헤더만 읽는다 (픽셀은 아직 안 읽음)
            width, height = im.size
    except (
        Image.DecompressionBombError
    ) as exc:  # Pillow 자체 상한(약 1.8억 px)도 넘는 경우
        raise InvalidImageError("이미지 해상도가 너무 큽니다") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("이미지를 디코딩할 수 없습니다") from exc
    if width * height > MAX_PIXELS:
        raise InvalidImageError("이미지 해상도가 너무 큽니다")
    bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise InvalidImageError("이미지를 디코딩할 수 없습니다")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # OpenCV는 BGR, MediaPipe는 RGB


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MediaPipePoseAnalyzer:
    def __init__(self, model_path: Path, model_name: str) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"포즈 모델 파일이 없습니다: {model_path}")
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=1,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._lock = threading.Lock()  # landmarker 인스턴스는 스레드 안전하지 않다
        # 이름만이 아니라 실제 모델 파일 해시를 버전에 넣는다: 파일을 바꾸면 버전도 바뀐다
        self.model_version = f"{model_name}@sha256:{file_sha256(model_path)[:12]}"

    def detect(self, rgb: np.ndarray) -> Detection:
        h, w = rgb.shape[:2]
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        with self._lock:
            result = self._landmarker.detect(image)
        if not result.pose_landmarks:
            return Detection(None, w, h)
        landmarks = [
            Landmark(x=p.x, y=p.y, z=p.z, visibility=p.visibility or 0.0)
            for p in result.pose_landmarks[0]
        ]
        return Detection(landmarks, w, h)
