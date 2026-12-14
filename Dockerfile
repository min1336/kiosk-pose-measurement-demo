FROM python:3.12.12-slim-bookworm

# mediapipe/opencv 런타임 의존 라이브러리 (mediapipe 1.x는 EGL/GLES 필요)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*

# uv 버전 고정 (latest 태그는 바뀔 수 있다)
COPY --from=ghcr.io/astral-sh/uv:0.10.2 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

COPY app ./app
COPY scripts ./scripts
COPY static ./static
# 모델·브라우저 에셋은 sha256 검증 후 내려받는다 (해시 불일치면 빌드 실패)
RUN uv run --no-dev python -m scripts.fetch_assets

RUN useradd --create-home appuser && mkdir -p /app/data && chown appuser /app/data
USER appuser

# DB·업로드는 컨테이너 재시작에도 남도록 볼륨으로 둔다
VOLUME ["/app/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
# 런타임에 lock 재검사·쓰기를 하지 않도록 가상환경의 uvicorn을 직접 실행
CMD ["/app/.venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
