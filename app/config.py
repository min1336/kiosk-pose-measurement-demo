"""환경 변수 기반 설정. 운영에서는 값을 환경 변수로 주입한다."""

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    database_url: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'app.db'}"
    )
    upload_dir: Path = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "data" / "uploads")))
    model_path: Path = Path(
        os.getenv(
            "POSE_MODEL_PATH", str(BASE_DIR / "models" / "pose_landmarker_lite.task")
        )
    )
    # 실제 저장되는 model_version은 "이름@sha256:파일해시" (analyzer.py)
    model_name: str = os.getenv("POSE_MODEL_NAME", "mediapipe-pose-lite-float16")
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    # 핵심 관절 visibility가 이 값보다 낮으면 결과 대신 재측정을 안내한다.
    # 브라우저 가이드도 /v1/config로 이 값을 받아 쓴다(기준 한 곳에서 관리).
    min_visibility: float = float(os.getenv("MIN_VISIBILITY", "0.6"))
    # 분석은 CPU 바운드 + 모델 락으로 직렬화되므로 전용 워커 수를 작게 둔다.
    analysis_workers: int = int(os.getenv("ANALYSIS_WORKERS", "1"))


settings = Settings()
