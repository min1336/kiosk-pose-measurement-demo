"""측정 API.

흐름: 키오스크 업로드 → 세션 생성(pending) 후 즉시 202 응답
      → 전용 분석 워커가 원자적으로 선점(processing) → 품질 게이트 → done | retake | failed
"""

import logging
import uuid
from collections.abc import Iterator
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import (
    Depends,
    FastAPI,
    Form,
    Header,
    HTTPException,
    Query,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.db import (
    Base,
    MeasurementSession,
    Organization,
    SessionLocal,
    SessionStatus,
    Subject,
    hash_api_key,
)
from app.pose.analyzer import (
    InvalidImageError,
    MediaPipePoseAnalyzer,
    PoseAnalyzer,
    decode_image,
)
from app.pose.metrics import (
    KEY_LANDMARKS,
    METRICS_VERSION,
    MIN_FRONTAL_WIDTH_RATIO,
    MetricsError,
    assess_quality,
    compute_metrics,
)

log = logging.getLogger("mmom")
ALLOWED_TYPES = {"image/jpeg", "image/png"}
ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT_DIR / "static"


# ---------- 분석 작업 ----------


def claim(db: Session, session_id: str) -> str | None:
    """pending → processing 원자적 전이. 성공하면 선점 토큰, 이미 선점됐으면 None."""
    token = uuid.uuid4().hex
    result = db.execute(
        update(MeasurementSession)
        .where(
            MeasurementSession.id == session_id,
            MeasurementSession.status == SessionStatus.PENDING,
        )
        .values(status=SessionStatus.PROCESSING, claim_token=token)
    )
    db.commit()
    return token if result.rowcount == 1 else None


def analyze(image_path: str, analyzer: PoseAnalyzer) -> dict:
    """원본 이미지 → 저장할 결과 값. DB와 무관한 순수 처리."""
    rgb = decode_image(Path(image_path).read_bytes())
    det = analyzer.detect(rgb)
    out: dict = {"image_width": det.width, "image_height": det.height}
    if det.landmarks:  # retake여도 원천 결과를 남겨 임계값 조정 근거로 쓴다
        out["landmarks"] = [lm.__dict__ for lm in det.landmarks]
    quality = assess_quality(
        det.landmarks, settings.min_visibility, det.width, det.height
    )
    if not quality.ok:
        return out | {
            "status": SessionStatus.RETAKE,
            "quality_reasons": quality.reasons,
        }
    try:
        metrics = compute_metrics(det.landmarks, det.width, det.height)
    except MetricsError as exc:  # 기하학적으로 계산 불가 = 촬영 문제, 시스템 오류 아님
        return out | {"status": SessionStatus.RETAKE, "quality_reasons": [str(exc)]}
    return out | {"status": SessionStatus.DONE, "metrics": metrics}


def run_analysis(
    session_id: str, analyzer: PoseAnalyzer, factory: sessionmaker
) -> None:
    """분석 워커 진입점. 어떤 예외도 스레드풀 안에서 조용히 사라지지 않게 로그를 남긴다."""
    try:
        _run_analysis(session_id, analyzer, factory)
    except Exception:
        log.exception("analysis worker crashed session=%s", session_id)


def _run_analysis(
    session_id: str, analyzer: PoseAnalyzer, factory: sessionmaker
) -> None:
    with factory() as db:
        token = claim(db, session_id)
        if token is None:
            return  # 이미 다른 워커가 처리 중이거나 끝남
        image_path = db.get(MeasurementSession, session_id).image_path
        values: dict = {
            "model_version": analyzer.model_version,
            "metrics_version": METRICS_VERSION,
            "min_visibility": settings.min_visibility,
        }
        try:
            values |= analyze(image_path, analyzer)
            values["image_path"] = None  # 얼굴이 담긴 원본은 분석 후 보관하지 않는다
        except Exception as exc:  # 실패를 성공으로 두지 않고, 원본은 재처리용으로 보존
            log.exception("analysis failed session=%s", session_id)
            values |= {"status": SessionStatus.FAILED, "error": type(exc).__name__}
        values["analyzed_at"] = datetime.now(UTC)
        # 내 선점 토큰이 그대로일 때만 저장: 그 사이 다른 워커가 다시 선점했으면 덮어쓰지 않는다
        result = db.execute(
            update(MeasurementSession)
            .where(
                MeasurementSession.id == session_id,
                MeasurementSession.status == SessionStatus.PROCESSING,
                MeasurementSession.claim_token == token,
            )
            .values(**values)
        )
        db.commit()
        if result.rowcount != 1:
            log.warning("lost claim, result discarded session=%s", session_id)
            return
        if values["status"] != SessionStatus.FAILED:  # done/retake면 원본 삭제
            Path(image_path).unlink(missing_ok=True)


def recover_stuck_sessions(
    factory: sessionmaker, analyzer: PoseAnalyzer, executor: Executor
) -> int:
    """재시작으로 중단된 세션(processing)을 pending으로 되돌리고 pending 전부를 다시 큐잉.

    다른 프로세스가 아직 처리 중인 세션을 되돌려도, 그 워커는 선점 토큰이 바뀌어 결과를 덮어쓰지 못한다.
    (중복 분석은 생길 수 있다. 운영에서는 SQS visibility timeout으로 대체한다.)
    """
    with factory() as db:
        db.execute(
            update(MeasurementSession)
            .where(MeasurementSession.status == SessionStatus.PROCESSING)
            .values(status=SessionStatus.PENDING)
        )
        db.commit()
        ids = list(
            db.scalars(
                select(MeasurementSession.id).where(
                    MeasurementSession.status == SessionStatus.PENDING
                )
            )
        )
    for sid in ids:
        executor.submit(run_analysis, sid, analyzer, factory)
    return len(ids)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 테스트에서는 가짜 분석기·인메모리 DB·동기 실행기를 미리 주입하므로 없을 때만 만든다
    if not hasattr(app.state, "session_factory"):
        app.state.session_factory = SessionLocal
    if not hasattr(app.state, "analyzer"):
        app.state.analyzer = MediaPipePoseAnalyzer(
            settings.model_path, settings.model_name
        )
    own_executor = not hasattr(app.state, "executor")
    if own_executor:
        # 요청 처리용 스레드풀과 분리: 분석이 밀려도 조회·인증 요청은 굶지 않는다
        app.state.executor = ThreadPoolExecutor(settings.analysis_workers, "analysis")
    Base.metadata.create_all(app.state.session_factory.kw["bind"])
    requeued = recover_stuck_sessions(
        app.state.session_factory, app.state.analyzer, app.state.executor
    )
    if requeued:
        log.warning("requeued %d pending sessions after restart", requeued)
    yield
    if own_executor:
        app.state.executor.shutdown(wait=True)


app = FastAPI(title="MMOM Pose Measurement API (demo)", lifespan=lifespan)

# 브라우저용 MediaPipe JS/WASM을 외부 CDN이 아니라 이 서버에서 서빙한다 (scripts.fetch_assets)
app.mount("/static", StaticFiles(directory=STATIC_DIR, check_dir=False), name="static")

_CSP_DIRECTIVES = (
    "default-src 'self'",
    "script-src 'self' 'wasm-unsafe-eval'",
    "connect-src 'self'",
    "img-src 'self' blob: data:",
    "media-src 'self' blob: mediastream:",
    "worker-src 'self' blob:",
    "style-src 'self' 'unsafe-inline'",
    "frame-ancestors 'none'",
)
KIOSK_CSP = "; ".join(_CSP_DIRECTIVES)


@app.middleware("http")
async def security_headers(request, call_next):
    # /static/index.html 처럼 다른 경로로 열어도 같은 정책이 걸리도록 모든 응답에 붙인다
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy", KIOSK_CSP)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    return response


@app.get("/", include_in_schema=False)
def kiosk_page() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"}
    )


@app.get("/models/pose_landmarker_lite.task", include_in_schema=False)
def model_file() -> FileResponse:
    # 디렉터리 전체가 아니라 이 파일 하나만 공개한다
    return FileResponse(settings.model_path, media_type="application/octet-stream")


# ---------- 의존성 ----------


def get_db() -> Iterator[Session]:
    db = app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


DB = Annotated[Session, Depends(get_db)]


def current_org(
    db: DB, x_api_key: Annotated[str | None, Header()] = None
) -> Organization:
    if not x_api_key:
        raise HTTPException(401, "X-API-Key 헤더가 필요합니다")
    org = db.scalar(
        select(Organization).where(Organization.api_key_hash == hash_api_key(x_api_key))
    )
    if org is None:
        raise HTTPException(401, "유효하지 않은 API 키입니다")
    return org


Org = Annotated[Organization, Depends(current_org)]
NOT_FOUND = HTTPException(
    404, "찾을 수 없습니다"
)  # 다른 기관 데이터는 존재 여부도 숨긴다


def org_subject(db: Session, org: Organization, subject_id: str) -> Subject:
    s = db.scalar(
        select(Subject).where(Subject.id == subject_id, Subject.org_id == org.id)
    )
    if s is None:
        raise NOT_FOUND
    return s


# ---------- 엔드포인트 ----------


def _serialize(ms: MeasurementSession) -> dict:
    return {
        "id": ms.id,
        "subject_id": ms.subject_id,
        "kiosk_id": ms.kiosk_id,
        "status": ms.status,
        "model_version": ms.model_version,
        "metrics_version": ms.metrics_version,
        "min_visibility": ms.min_visibility,
        "image_size": [ms.image_width, ms.image_height] if ms.image_width else None,
        "metrics": ms.metrics,
        "retake_reasons": ms.quality_reasons,
        "error": ms.error,
        "created_at": ms.created_at,
        "analyzed_at": ms.analyzed_at,
    }


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "model_version": app.state.analyzer.model_version}


@app.get("/v1/config")
def client_config() -> dict:
    """브라우저 가이드가 서버 품질 게이트와 같은 기준을 쓰도록 내려준다."""
    return {
        "min_visibility": settings.min_visibility,
        "min_frontal_width_ratio": MIN_FRONTAL_WIDTH_RATIO,
        "key_landmarks": KEY_LANDMARKS,
        "model_version": app.state.analyzer.model_version,
        "metrics_version": METRICS_VERSION,
    }


@app.post("/v1/subjects", status_code=201)
def create_subject(
    org: Org,
    db: DB,
    response: Response,
    external_ref: Annotated[str, Form(min_length=1, max_length=64)],
) -> dict:
    """같은 기관·같은 번호면 기존 대상자를 돌려준다 (중복 생성 방지)."""
    existing = db.scalar(
        select(Subject).where(
            Subject.org_id == org.id, Subject.external_ref == external_ref
        )
    )
    if existing is None:
        existing = Subject(org_id=org.id, external_ref=external_ref)
        db.add(existing)
        try:
            db.commit()
        except IntegrityError:  # 동시 요청 경합
            db.rollback()
            existing = db.scalar(
                select(Subject).where(
                    Subject.org_id == org.id, Subject.external_ref == external_ref
                )
            )
    else:
        response.status_code = 200
    return {"id": existing.id, "external_ref": existing.external_ref}


def _replay(dup: MeasurementSession, subject_id: str) -> dict:
    # 같은 키를 다른 대상자에 재사용하면 엉뚱한 세션을 돌려주지 않고 거부한다
    if dup.subject_id != subject_id:
        raise HTTPException(
            409, "같은 Idempotency-Key가 다른 요청에 이미 사용되었습니다"
        )
    return {"id": dup.id, "status": dup.status}


@app.post("/v1/sessions", status_code=202)
def create_session(  # 동기 함수: 디코딩·파일·DB 작업을 이벤트 루프가 아닌 스레드풀에서 실행
    org: Org,
    db: DB,
    image: UploadFile,
    subject_id: Annotated[str, Form(max_length=32)],
    kiosk_id: Annotated[str, Form(min_length=1, max_length=64)],
    idempotency_key: Annotated[str | None, Header(max_length=64)] = None,
) -> dict:
    org_subject(db, org, subject_id)
    if idempotency_key:
        dup = db.scalar(
            select(MeasurementSession).where(
                MeasurementSession.org_id == org.id,
                MeasurementSession.idempotency_key == idempotency_key,
            )
        )
        if dup is not None:  # 재전송: 새로 만들지 않고 기존 세션을 돌려준다
            return _replay(dup, subject_id)

    if image.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "JPEG 또는 PNG만 업로드할 수 있습니다")
    data = image.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, "파일이 너무 큽니다")
    try:
        decode_image(data)  # 헤더만 믿지 않고 실제 디코딩·해상도 상한 확인
    except InvalidImageError as exc:
        raise HTTPException(422, str(exc)) from exc

    ms = MeasurementSession(
        org_id=org.id,
        subject_id=subject_id,
        kiosk_id=kiosk_id,
        idempotency_key=idempotency_key,
    )
    db.add(ms)
    try:
        db.flush()  # id 확보 + 멱등 키 유니크 제약 검사
    except IntegrityError:
        db.rollback()
        if not idempotency_key:  # 멱등 키 충돌이 아닌 제약 위반은 그대로 올린다
            raise
        dup = db.scalar(
            select(MeasurementSession).where(
                MeasurementSession.org_id == org.id,
                MeasurementSession.idempotency_key == idempotency_key,
            )
        )
        return _replay(dup, subject_id)
    # 운영에서는 S3 같은 오브젝트 스토리지. 경로는 서버가 만든 id로만 구성한다.
    path = settings.upload_dir / org.id / f"{ms.id}.img"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    ms.image_path = str(path)
    db.commit()

    app.state.executor.submit(
        run_analysis, ms.id, app.state.analyzer, app.state.session_factory
    )
    return {"id": ms.id, "status": ms.status}


@app.get("/v1/sessions/{session_id}")
def get_session(session_id: str, org: Org, db: DB) -> dict:
    ms = db.scalar(
        select(MeasurementSession).where(
            MeasurementSession.id == session_id, MeasurementSession.org_id == org.id
        )
    )
    if ms is None:
        raise NOT_FOUND
    return _serialize(ms)


@app.get("/v1/subjects/{subject_id}/sessions")
def subject_history(
    subject_id: str, org: Org, db: DB, limit: Annotated[int, Query(ge=1, le=100)] = 20
) -> list[dict]:
    """같은 대상자의 측정 이력. 이전의 나와 비교하는 경험(변화 추적)용."""
    org_subject(db, org, subject_id)
    rows = db.scalars(
        select(MeasurementSession)
        .where(
            MeasurementSession.subject_id == subject_id,
            MeasurementSession.org_id == org.id,
        )
        .order_by(MeasurementSession.created_at.desc(), MeasurementSession.id.desc())
        .limit(limit)
    )
    return [_serialize(ms) for ms in rows]
