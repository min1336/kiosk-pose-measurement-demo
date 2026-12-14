"""DB 모델. 모든 데이터는 기관(organization) 단위로 분리된다(B2B 멀티테넌트)."""

import enum
import hashlib
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    String,
    TypeDecorator,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from app.config import settings


def _now() -> datetime:
    return datetime.now(UTC)


def _uuid() -> str:
    return uuid.uuid4().hex


def hash_api_key(raw: str) -> str:
    """API 키는 원문이 아니라 해시로만 저장한다."""
    return hashlib.sha256(raw.encode()).hexdigest()


class UTCDateTime(TypeDecorator):
    """항상 UTC aware datetime으로 저장·반환. SQLite가 tzinfo를 버리는 문제를 막는다."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("naive datetime은 저장할 수 없습니다")
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(self, value, dialect):
        return value.replace(tzinfo=UTC) if value is not None else None


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict] = {datetime: UTCDateTime}


class SessionStatus(enum.StrEnum):
    PENDING = "pending"  # 업로드 완료, 분석 대기
    PROCESSING = "processing"  # 워커가 원자적으로 선점함
    DONE = "done"  # 결과 제공 가능
    RETAKE = "retake"  # 품질 미달 → 재측정 안내
    FAILED = "failed"  # 시스템 오류 (원본 보존, 재처리 대상)


class Organization(Base):
    __tablename__ = "organizations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    name: Mapped[str]
    api_key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)


class Subject(Base):
    """측정 대상자. 개인정보는 최소화하고 기관 내부 식별자만 둔다."""

    __tablename__ = "subjects"
    __table_args__ = (UniqueConstraint("org_id", "external_ref"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    external_ref: Mapped[str] = mapped_column(String(64))


class MeasurementSession(Base):
    __tablename__ = "measurement_sessions"
    # 키오스크 재전송으로 같은 측정이 두 번 등록되지 않게 한다
    __table_args__ = (UniqueConstraint("org_id", "idempotency_key"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    subject_id: Mapped[str] = mapped_column(ForeignKey("subjects.id"), index=True)
    kiosk_id: Mapped[str] = mapped_column(String(64))
    idempotency_key: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[SessionStatus] = mapped_column(
        default=SessionStatus.PENDING, index=True
    )
    # 선점할 때마다 새로 발급. 결과 저장은 이 토큰이 일치할 때만 한다(늦게 끝난 워커의 덮어쓰기 방지).
    claim_token: Mapped[str | None] = mapped_column(String(32))
    # 분석이 끝나면(done/retake) 원본 이미지는 삭제하고 None으로 둔다. 재계산은 랜드마크로 한다.
    image_path: Mapped[str | None]
    image_width: Mapped[int | None]
    image_height: Mapped[int | None]
    # 재현에 필요한 것: 모델(파일 해시 포함), 지표 공식 버전, 품질 임계값
    model_version: Mapped[str | None]
    metrics_version: Mapped[str | None]
    min_visibility: Mapped[float | None]
    landmarks: Mapped[list | None] = mapped_column(JSON)  # 원천 결과 (retake여도 저장)
    metrics: Mapped[dict | None] = mapped_column(JSON)  # 요약 지표 (done일 때만)
    quality_reasons: Mapped[list | None] = mapped_column(JSON)
    error: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(default=_now)
    analyzed_at: Mapped[datetime | None]


if settings.database_url.startswith("sqlite:///"):
    Path(settings.database_url.removeprefix("sqlite:///")).parent.mkdir(
        parents=True, exist_ok=True
    )

IS_SQLITE = settings.database_url.startswith("sqlite")
engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if IS_SQLITE else {},
)

if IS_SQLITE:  # PostgreSQL 등 다른 DB에는 적용하지 않는다

    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _):
        # 데모용 SQLite: 읽기/쓰기 동시성을 위해 WAL, 잠금 대기 5초, 외래 키 강제
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()


SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
