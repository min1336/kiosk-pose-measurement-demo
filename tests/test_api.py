"""API 테스트. 실제 모델 대신 가짜 분석기를 주입해 빠르고 결정적으로 검증한다.

분석 실행기도 '모아 두었다가 실행'하는 가짜로 바꿔, 업로드 직후 상태와 분석 후 상태를 각각 검사한다.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select, update
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import main
from app.config import settings
from app.db import Base, MeasurementSession, Organization, SessionStatus, hash_api_key
from app.pose.analyzer import Detection
from app.pose.metrics import METRICS_VERSION, Landmark
from tests.test_metrics import standing_pose

KEY_A, KEY_B = "key-org-a", "key-org-b"


def png_bytes(w: int = 64, h: int = 48) -> bytes:
    ok, buf = cv2.imencode(".png", np.zeros((h, w, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


class FakeAnalyzer:
    model_version = "fake@sha256:000000000000"

    def __init__(self) -> None:
        self.landmarks: list[Landmark] | None = standing_pose()
        self.raise_error = False
        self.calls = 0

    def detect(self, rgb):
        self.calls += 1
        if self.raise_error:
            raise RuntimeError("boom")
        h, w = rgb.shape[:2]
        return Detection(self.landmarks, w, h)


class ManualExecutor:
    """submit된 작업을 모아 두었다가 run_all()로 실행. pending 상태를 관찰할 수 있다."""

    def __init__(self) -> None:
        self.jobs = []

    def submit(self, fn, *args):
        self.jobs.append((fn, args))

    def run_all(self):
        jobs, self.jobs = self.jobs, []
        for fn, args in jobs:
            fn(*args)

    def shutdown(self, wait=True):
        pass


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        db.add_all(
            [
                Organization(name="A 검진센터", api_key_hash=hash_api_key(KEY_A)),
                Organization(name="B 재활센터", api_key_hash=hash_api_key(KEY_B)),
            ]
        )
        db.commit()
    monkeypatch.setattr(settings, "upload_dir", tmp_path)

    analyzer, executor = FakeAnalyzer(), ManualExecutor()
    main.app.state.analyzer = analyzer
    main.app.state.session_factory = factory
    main.app.state.executor = executor
    try:
        with TestClient(main.app) as client:
            yield client, analyzer, executor, factory
    finally:
        for attr in ("analyzer", "session_factory", "executor"):
            delattr(main.app.state, attr)


def H(key=KEY_A, **extra):
    return {"X-API-Key": key, **extra}


def make_subject(client, key=KEY_A, ref="M-001") -> str:
    r = client.post("/v1/subjects", data={"external_ref": ref}, headers=H(key))
    assert r.status_code in (200, 201)
    return r.json()["id"]


def upload(client, subject_id, key=KEY_A, content=None, ctype="image/png", idem=None):
    headers = H(key, **({"Idempotency-Key": idem} if idem else {}))
    return client.post(
        "/v1/sessions",
        data={"subject_id": subject_id, "kiosk_id": "kiosk-1"},
        files={
            "image": (
                "pose.png",
                content if content is not None else png_bytes(),
                ctype,
            )
        },
        headers=headers,
    )


def get(client, session_id, key=KEY_A):
    return client.get(f"/v1/sessions/{session_id}", headers=H(key))


# ---------- 인증·격리 ----------


def test_requires_api_key(ctx):
    client, *_ = ctx
    assert client.get("/v1/sessions/x").status_code == 401
    assert client.get("/v1/sessions/x", headers=H("wrong")).status_code == 401
    assert client.post("/v1/subjects", data={"external_ref": "x"}).status_code == 401


def test_other_org_cannot_see_or_use_data(ctx):
    client, _, executor, _ = ctx
    sid = make_subject(client, KEY_A)
    session_id = upload(client, sid, KEY_A).json()["id"]
    executor.run_all()
    assert get(client, session_id, KEY_B).status_code == 404
    assert (
        client.get(f"/v1/subjects/{sid}/sessions", headers=H(KEY_B)).status_code == 404
    )
    assert upload(client, sid, KEY_B).status_code == 404  # A 대상자로 B가 업로드 불가
    assert make_subject(client, KEY_B) != sid  # 같은 번호라도 기관이 다르면 별개 대상자


# ---------- 분석 흐름 ----------


def test_upload_is_pending_then_done(ctx):
    client, _, executor, _ = ctx
    sid = make_subject(client)
    r = upload(client, sid, content=png_bytes(1280, 960))
    assert r.status_code == 202
    session_id = r.json()["id"]
    assert get(client, session_id).json()["status"] == "pending"  # 분석 전 상태 관찰

    executor.run_all()
    body = get(client, session_id).json()
    assert body["status"] == "done"
    assert body["model_version"].startswith("fake@sha256:")
    assert body["metrics_version"] == METRICS_VERSION
    assert body["min_visibility"] == settings.min_visibility
    assert body["image_size"] == [1280, 960]  # 각도 계산에 쓴 실제 이미지 크기
    assert body["metrics"]["knee_valgus_asymmetry"] == pytest.approx(0, abs=0.5)
    assert body["created_at"].endswith(("Z", "+00:00"))  # UTC 시간대 포함


def test_original_image_deleted_after_analysis(ctx, tmp_path):
    client, _, executor, factory = ctx
    session_id = upload(client, make_subject(client)).json()["id"]
    assert len(list(tmp_path.rglob("*.img"))) == 1
    executor.run_all()
    assert list(tmp_path.rglob("*.img")) == []
    with factory() as db:
        assert db.get(MeasurementSession, session_id).image_path is None


def test_low_visibility_is_retake_and_keeps_landmarks(ctx):
    client, analyzer, executor, factory = ctx
    analyzer.landmarks = standing_pose(visibility=0.1)
    session_id = upload(client, make_subject(client)).json()["id"]
    executor.run_all()
    body = get(client, session_id).json()
    assert body["status"] == "retake"
    assert body["metrics"] is None and body["retake_reasons"]
    with factory() as db:  # 임계값 조정 근거로 retake여도 원천 결과 저장
        assert len(db.get(MeasurementSession, session_id).landmarks) == 33


def test_geometrically_invalid_pose_is_retake_not_failed(ctx):
    client, analyzer, executor, _ = ctx
    lms = standing_pose()
    lms[11] = Landmark(0.5, 0.3)
    lms[12] = Landmark(0.5, 0.4)  # 어깨가 수직으로 겹침
    analyzer.landmarks = lms
    session_id = upload(client, make_subject(client)).json()["id"]
    executor.run_all()
    assert get(client, session_id).json()["status"] == "retake"


def test_analyzer_crash_is_failed_and_keeps_image_for_reprocessing(ctx, tmp_path):
    client, analyzer, executor, _ = ctx
    analyzer.raise_error = True
    session_id = upload(client, make_subject(client)).json()["id"]
    executor.run_all()
    body = get(client, session_id).json()
    assert body["status"] == "failed" and body["error"] == "RuntimeError"
    assert len(list(tmp_path.rglob("*.img"))) == 1


# ---------- 동시성·복구 ----------


def test_analysis_runs_once_even_if_submitted_twice(ctx):
    client, analyzer, executor, factory = ctx
    session_id = upload(client, make_subject(client)).json()["id"]
    main.run_analysis(session_id, analyzer, factory)
    main.run_analysis(
        session_id, analyzer, factory
    )  # 두 번째 워커는 선점 실패 → 아무것도 안 함
    executor.run_all()  # 큐에 있던 원래 작업도 선점 실패
    assert analyzer.calls == 1


def test_second_claim_fails_after_first(ctx):
    # 순차 호출로 '조건부 UPDATE' 의미만 확인한다 (진짜 동시성 검증은 아님)
    client, _, _, factory = ctx
    session_id = upload(client, make_subject(client)).json()["id"]
    with factory() as db1, factory() as db2:
        assert main.claim(db1, session_id) is not None
        assert main.claim(db2, session_id) is None


def test_stale_worker_cannot_overwrite_result(ctx, monkeypatch, tmp_path):
    """A가 분석하는 사이 다른 프로세스가 재시작 복구로 다시 선점하면, 늦게 끝난 A의 결과는 버린다."""
    client, _, executor, factory = ctx
    session_id = upload(client, make_subject(client)).json()["id"]
    executor.jobs.clear()

    def analyze_while_another_process_reclaims(image_path, analyzer):
        with factory() as db:  # 다른 프로세스: processing → pending 복구 후 재선점
            db.execute(
                update(MeasurementSession)
                .where(MeasurementSession.id == session_id)
                .values(status=SessionStatus.PENDING)
            )
            db.commit()
            assert main.claim(db, session_id) is not None
        return {"status": SessionStatus.DONE, "metrics": {}}

    monkeypatch.setattr(main, "analyze", analyze_while_another_process_reclaims)
    main.run_analysis(session_id, FakeAnalyzer(), factory)
    assert get(client, session_id).json()["status"] == "processing"  # A 결과 미반영
    assert len(list(tmp_path.rglob("*.img"))) == 1  # 새 선점자가 쓸 원본도 지우지 않음


def test_worker_crash_outside_analysis_is_logged_not_raised(ctx, caplog):
    _, analyzer, _, _ = ctx

    def broken_factory():
        raise RuntimeError("db down")

    main.run_analysis("nope", analyzer, broken_factory)  # 예외가 스레드풀로 새지 않는다
    assert "analysis worker crashed" in caplog.text


def test_restart_recovers_stuck_sessions(ctx):
    client, analyzer, executor, factory = ctx
    session_id = upload(client, make_subject(client)).json()["id"]
    executor.jobs.clear()  # 큐에 있던 작업이 재시작으로 사라졌다고 가정
    with factory() as db:
        main.claim(db, session_id)  # 처리 도중 죽음 → processing에 멈춤
    assert get(client, session_id).json()["status"] == "processing"

    assert main.recover_stuck_sessions(factory, analyzer, executor) == 1
    executor.run_all()
    assert get(client, session_id).json()["status"] == "done"


# ---------- 멱등성 ----------


def test_idempotency_key_prevents_duplicate_sessions(ctx):
    client, _, _, factory = ctx
    sid = make_subject(client)
    first = upload(client, sid, idem="capture-123").json()["id"]
    second = upload(client, sid, idem="capture-123").json()["id"]
    assert first == second
    with factory() as db:
        assert db.scalar(select(func.count()).select_from(MeasurementSession)) == 1


def test_idempotency_key_reused_for_other_subject_is_rejected(ctx):
    client, *_ = ctx
    upload(client, make_subject(client, ref="M-1"), idem="capture-9")
    r = upload(client, make_subject(client, ref="M-2"), idem="capture-9")
    assert r.status_code == 409


def test_subject_is_get_or_create(ctx):
    client, *_ = ctx
    r1 = client.post("/v1/subjects", data={"external_ref": "M-9"}, headers=H())
    r2 = client.post("/v1/subjects", data={"external_ref": "M-9"}, headers=H())
    assert (r1.status_code, r2.status_code) == (201, 200)
    assert r1.json()["id"] == r2.json()["id"]


# ---------- 입력 검증 ----------


def test_rejects_bad_uploads(ctx, monkeypatch):
    client, *_ = ctx
    sid = make_subject(client)
    assert upload(client, sid, content=b"not an image").status_code == 422
    assert upload(client, sid, ctype="application/pdf").status_code == 415
    assert (
        upload(client, sid, content=b"\x89PNG\r\n\x1a\n" + b"\0" * 64).status_code
        == 422
    )
    monkeypatch.setattr(settings, "max_upload_bytes", 100)
    assert (
        upload(client, sid, content=png_bytes(256, 256) + b"\0" * 200).status_code
        == 413
    )


def test_rejects_decompression_bomb_before_decoding(ctx):
    """작은 파일이 거대한 해상도로 풀리는 이미지는 전체 디코딩 전에 거른다."""
    client, *_ = ctx
    bomb = cv2.imencode(".png", np.zeros((5000, 5000), dtype=np.uint8))[1].tobytes()
    assert len(bomb) < 200_000
    r = upload(client, make_subject(client), content=bomb)
    assert r.status_code == 422 and "해상도" in r.json()["detail"]


def test_rejects_overlong_fields(ctx):
    client, *_ = ctx
    r = client.post("/v1/subjects", data={"external_ref": "x" * 65}, headers=H())
    assert r.status_code == 422


def test_history_newest_first_with_limit(ctx):
    client, *_ = ctx
    sid = make_subject(client)
    ids = [upload(client, sid).json()["id"] for _ in range(3)]
    rows = client.get(f"/v1/subjects/{sid}/sessions?limit=2", headers=H()).json()
    assert [r["id"] for r in rows] == ids[::-1][:2]


# ---------- 키오스크 화면·설정 ----------


def test_kiosk_page_has_csp_and_no_external_scripts(ctx):
    client, *_ = ctx
    page = client.get("/")
    assert page.status_code == 200
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert "cdn.jsdelivr" not in page.text
    js = client.get("/static/kiosk.js")
    assert js.status_code == 200 and "cdn.jsdelivr" not in js.text
    # 다른 경로로 같은 페이지를 열어도 정책이 걸린다
    direct = client.get("/static/index.html")
    assert "script-src 'self'" in direct.headers["content-security-policy"]


def test_config_shares_quality_gate_with_browser(ctx):
    client, *_ = ctx
    cfg = client.get("/v1/config").json()
    assert cfg["min_visibility"] == settings.min_visibility
    assert cfg["key_landmarks"]["left_ankle"] == 27
    assert cfg["min_frontal_width_ratio"] > 0


def test_only_model_file_is_exposed(ctx):
    client, *_ = ctx
    if not settings.model_path.exists():
        pytest.skip("모델 파일 없음 (scripts.fetch_assets 실행 필요)")
    assert client.get("/models/pose_landmarker_lite.task").status_code == 200
    assert client.get("/models/").status_code == 404


# ---------- 실제 MediaPipe ----------


@pytest.mark.skipif(not Path(settings.model_path).exists(), reason="모델 파일 없음")
def test_real_mediapipe_detects_no_person_on_blank_image():
    from app.pose.analyzer import MediaPipePoseAnalyzer, decode_image

    analyzer = MediaPipePoseAnalyzer(settings.model_path, "real")
    assert "@sha256:" in analyzer.model_version
    det = analyzer.detect(decode_image(png_bytes(640, 480)))
    assert det.landmarks is None and (det.width, det.height) == (640, 480)
