"""모델 파일과 브라우저용 MediaPipe 에셋을 받아 sha256으로 검증한다.

- 외부 CDN을 런타임에 쓰지 않고(공급망·CSP) 서버가 직접 서빙하기 위함.
- 해시가 다르면 실패한다: 같은 버전 문자열로 다른 파일이 들어오는 것을 막는다.

사용: uv run python -m scripts.fetch_assets
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0"
VENDOR = ROOT / "static" / "vendor" / "tasks-vision-1.4.0"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

ASSETS: list[tuple[str, Path, str]] = [
    (
        MODEL_URL,
        ROOT / "models" / "pose_landmarker_lite.task",
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    ),
    (
        f"{CDN}/vision_bundle.mjs",
        VENDOR / "vision_bundle.mjs",
        "17897aaa970254b67480e15e574a07eefff881b837e64e686e0b09ccd1db80e6",
    ),
    (
        f"{CDN}/LICENSE",
        VENDOR / "LICENSE",
        "8707eef0533987efc5b155d64761eeb6e20793f50b9bd1a68dad1cf4719d0ed8",
    ),
    (
        f"{CDN}/wasm/vision_wasm_internal.js",
        VENDOR / "wasm" / "vision_wasm_internal.js",
        "6923fb81cd329cc178bf6431810b075a5318ed82d4727ed0c14b99b4657159bb",
    ),
    (
        f"{CDN}/wasm/vision_wasm_internal.wasm",
        VENDOR / "wasm" / "vision_wasm_internal.wasm",
        "f576c8eb51efd419e700b13c5802cfb9df1d150e1ada442a73eb1194bb2683e3",
    ),
    (
        f"{CDN}/wasm/vision_wasm_module_internal.js",
        VENDOR / "wasm" / "vision_wasm_module_internal.js",
        "046d9379701c7dfe637daa64abfa9a7202b5600ce1ea59a8fed86a57bb7a35e7",
    ),
    (
        f"{CDN}/wasm/vision_wasm_module_internal.wasm",
        VENDOR / "wasm" / "vision_wasm_module_internal.wasm",
        "14066d89e6339d0a5957754adb33f95e2e8b68a1276183d77dc7125e360cf48f",
    ),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    failed = False
    for url, dst, expected in ASSETS:
        if dst.exists() and sha256(dst) == expected:
            print(f"ok      {dst.relative_to(ROOT)}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        actual = sha256(tmp)
        if actual != expected:
            tmp.unlink()
            print(f"MISMATCH {dst.relative_to(ROOT)}: {actual}", file=sys.stderr)
            failed = True
            continue
        tmp.replace(dst)
        print(f"fetched {dst.relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
