# MMOM Pose Measurement API (demo)

키오스크 카메라 이미지로 자세를 추정하고, 근골격 **기능 지표**를 계산하는 API 데모입니다.

- MMOM Healthcare 풀스택 개발자 공고(Python · FastAPI · MediaPipe · OpenCV · AWS · GitHub Actions)를 보고 학습 목적으로 만들었습니다.
- 진단용이 아닙니다.
- 설계 배경은 [ARCHITECTURE.md](ARCHITECTURE.md)에 있습니다.

## 기능

- **웹캠 키오스크 화면 (`/`)**
  - 브라우저에서 MediaPipe(JS, GPU)로 골격을 실시간으로 그리고, 자세를 안내합니다 ("한두 걸음 뒤로", "가운데로").
  - 자세가 맞으면 측정 버튼이 활성화됩니다. 3초 카운트다운 후 프레임을 캡처해 서버로 업로드합니다.
  - 서버 판정 결과(지표 또는 재측정 사유)를 보여주고, 이전 측정과 비교한 변화량을 함께 표시합니다.

- `POST /v1/sessions`: 이미지를 업로드하면 즉시 `202 pending`을 응답하고, 전용 분석 스레드가 원자적으로 선점해 분석합니다. `Idempotency-Key` 헤더로 재전송 중복을 막고, 서버 재시작 시 멈춘 세션을 복구합니다.
- 품질 게이트: 사람 미감지, 핵심 관절 가림(`visibility < 0.6`), 화면 밖, 계산 불가 자세 → `retake` (재측정 안내). 기준은 `/v1/config`로 브라우저와 공유합니다.
- 지표(정면 2D, **픽셀 좌표로 계산**): 무릎 정렬 각도(좌·우, **+ 안쪽/X자 방향, − 바깥쪽/O자 방향**), 좌우 차이, 어깨·골반 기울기
- 정면이 아니면(뒤돌거나 옆으로 섬) `retake`. 정면 사진으로는 무릎 굴곡을 볼 수 없다는 한계는 문서에 적었습니다.
- 업로드 이미지는 전체 디코딩 전에 헤더의 해상도로 거릅니다(디코딩 폭탄 방지).
- 재현 정보 저장: `model_version`(모델 파일 sha256 포함), `metrics_version`, `min_visibility`, 이미지 크기
- 원본 이미지는 분석 후 삭제(`failed`만 재처리용으로 보존). 키오스크는 CSP와 자체 호스팅 에셋을 사용합니다.
- 한계는 [ARCHITECTURE.md 6-1](ARCHITECTURE.md)에 정리했습니다.
- 기관별 API 키(해시 저장). 다른 기관 데이터를 요청하면 404를 응답합니다.
- `GET /v1/subjects/{id}/sessions`: 대상자 측정 이력 (변화 추적용)

## 실행

```bash
uv sync
uv run python -m scripts.fetch_assets   # 모델·MediaPipe 웹 에셋 (sha256 검증)
uv run python -m scripts.seed            # 데모 기관 생성, API 키 출력
uv run uvicorn app.main:app --reload
# http://localhost:8000      웹캠 키오스크 화면 (실시간 자세 가이드 → 촬영 → 서버 판정)
# http://localhost:8000/docs API 문서

# 서버 없이 사진 한 장 분석 + 랜드마크 시각화 이미지 저장
uv run python -m scripts.analyze_image ./photo.jpg
```

## 테스트

```bash
uv run ruff check . && uv run pytest -q
```

- **단위 테스트:** 관절 각도, 기울기, 품질 판정
- **API 테스트:** 가짜 분석기를 주입해 검증합니다.
  - 정상 분석
  - 재측정
  - 분석기 예외 → `failed`
  - 인증
  - 기관 간 격리
  - 잘못된 파일 거부
  - 이력 정렬

## 구조

```
app/
  main.py            API, 인증·권한, 백그라운드 분석
  db.py              SQLAlchemy 모델 (기관·대상자·측정 세션)
  config.py          환경 변수 설정
  pose/analyzer.py   MediaPipe PoseLandmarker 래퍼 (Tasks API)
  pose/metrics.py    지표 계산·품질 판정 (순수 함수)
scripts/             seed, 단일 이미지 분석, fetch_assets(모델·웹 에셋 sha256 검증 다운로드)
tests/               pytest
models/              pose_landmarker_lite.task
```
