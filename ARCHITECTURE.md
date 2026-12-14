# 아키텍처 설계 — AI 근골격 기능 측정 플랫폼

> MMOM Healthcare 풀스택 공고를 보고 설계한 개인 학습용 아키텍처입니다.
> 실제 회사 구조를 아는 상태에서 만든 것이 아니므로, 면접에서는 **"제가 생각한 구조"**로 소개합니다.

## 1. 가정한 요구사항

| 구분 | 요구 | 근거 |
|---|---|---|
| 사용자 | 기관(검진센터·재활·피트니스) 관리자, 측정 대상자, 내부 운영자 | 공고: B2B SaaS, 검진·재활·헬스케어 |
| 입력 | 키오스크·디바이스 카메라로 찍은 이미지와 영상 | 공고: 키오스크·디바이스, 센서 |
| 분석 | 자세 추정 → 관절 각도·좌우 비대칭 같은 기능 지표 | 공고: MediaPipe, Pose Estimation, OpenCV, CNN |
| 출력 | 결과 리포트, 이전 측정과 비교, 생활 속 가이드 | 슬로건: "검진 → 생활 속 실천" |
| 비기능 | 기관 간 데이터 분리, 민감정보 보호, 결과 추적성 | 디지털의료기기 태그, GMP 품질책임자 채용 |

## 2. 전체 구조 (목표)

```mermaid
flowchart LR
    subgraph Edge["현장 (기관)"]
        K["키오스크 / 디바이스<br/>카메라 + 촬영 가이드 UI<br/>(경량 포즈 모델로 자세 가이드)"]
    end

    subgraph AWS
        GW["API (FastAPI)<br/>인증·권한·검증"]
        S3[("S3<br/>원본 이미지/영상<br/>보관기간 정책")]
        Q[["작업 큐<br/>SQS"]]
        W["분석 워커<br/>MediaPipe / PyTorch<br/>품질 게이트 → 지표 계산"]
        DB[("PostgreSQL (RDS)<br/>기관·대상자·세션·결과<br/>감사 로그")]
        REG[("모델 레지스트리<br/>버전·검증 기록")]
    end

    subgraph Clients["사용자 화면"]
        ADM["기관 관리자 대시보드 (웹)"]
        APP["대상자 리포트 (웹/앱)<br/>변화 추적·운동 가이드"]
    end

    K -- "1. 업로드 (API Key / 디바이스 토큰)" --> GW
    GW -- "2. 원본 저장" --> S3
    GW -- "3. 세션 생성 pending" --> DB
    GW -- "4. 분석 작업 등록" --> Q
    Q --> W
    W -- "원본 읽기" --> S3
    W -- "모델 버전 고정 로드" --> REG
    W -- "5. done / retake / failed" --> DB
    ADM -- "JWT, 기관 범위" --> GW
    APP -- "JWT, 본인 범위" --> GW
    GW -- "조회" --> DB
```

## 3. 측정 세션 상태 흐름

```mermaid
stateDiagram-v2
    [*] --> pending: 업로드·검증 통과
    pending --> processing: 워커가 원자적으로 선점
    processing --> done: 품질 OK → 지표 계산 (원본 삭제)
    processing --> retake: 사람 미감지 / 핵심 관절 가림 / 화면 밖 / 계산 불가 자세 (원본 삭제, 랜드마크 보존)
    processing --> failed: 시스템 오류 (원인 기록, 원본 보존)
    processing --> pending: 서버 재시작 시 복구 (recover_stuck_sessions)
    retake --> [*]: 키오스크에 재측정 안내
    done --> [*]
```

- 원칙: **틀린 결과를 보여주느니 재측정을 안내한다.**
- 실패는 조용히 성공으로 두지 않는다. `failed` 상태와 원인을 반드시 남긴다.
- **원자적 선점:** `UPDATE ... SET status='processing' WHERE id=? AND status='pending'`이 1행을 바꾼 워커만 분석한다. 같은 작업이 두 번 큐잉되거나 워커가 여러 개여도 분석은 한 번만 한다(테스트로 검증).
- **재시작 복구:** 기동 시 `processing`에 멈춘 세션을 `pending`으로 되돌리고, `pending` 전체를 다시 큐잉한다.
- `failed → pending` 재처리는 운영자 기능으로 남겨 두었다(미구현).

## 4. 핵심 설계 결정

### 4.1 업로드와 분석을 분리 (비동기)
- **이유:** 키오스크 사용자는 분석이 끝날 때까지 기다리면 안 됩니다. 분석 시간과 부하도 업로드와 독립적으로 늘어납니다.
- **데모:** API와 분리된 전용 분석 스레드풀(`ThreadPoolExecutor`). 분석이 밀려도 조회·인증 요청 스레드는 굶지 않습니다.
- **운영:** SQS + 별도 워커. 워커만 따로 수평 확장하고, 재시도와 DLQ(실패 작업 격리 큐)를 둡니다.
- 결항확인서 자동화에서 파일 업로드와 후속 분석을 분리했던 경험을 그대로 적용했습니다.

### 4.2 품질 게이트
- 사람 미감지, 핵심 관절 8개의 `visibility < 0.6`, 관절이 화면 밖(x·y)이면 `retake`
- 좌표가 겹쳐 각도를 계산할 수 없는 자세도 시스템 오류(`failed`)가 아니라 `retake`로 처리합니다.
- 임계값은 설정값이고, 서버가 `/v1/config`로 내려줘서 **브라우저 가이드도 같은 기준**을 씁니다.
- 실제 임계값은 현장 데이터로 조정해야 합니다. 그 근거로 쓰도록 `retake`여도 랜드마크를 저장합니다.

### 4.2-1 지표 계산의 좌표계와 한계
- 각도는 **픽셀 좌표**(x·W, y·H)로 계산합니다. 정규화 좌표(0~1)로 계산하면 4:3 화면에서 무릎 각도가 약 7° 틀어집니다(회귀 테스트로 고정).
- left/right는 MediaPipe 정의대로 **피험자의 해부학적 좌우**입니다. 키오스크 화면은 거울 모드지만, 서버는 반전 없는 원본을 분석합니다.
- **정면 2D 촬영으로는 무릎 굴곡을 볼 수 없습니다.** 그래서 지표 이름을 `knee_frontal_alignment`(정면 정렬)로 정직하게 붙였습니다. 굴곡이나 동작 범위는 측면 촬영이나 영상(VIDEO 모드)이 필요합니다.
- 카메라가 기울면 어깨·골반 기울기에 그대로 섞입니다. 운영에서는 키오스크 카메라 수평 보정이 필요합니다.
- 검증되지 않은 기능 지표이며 진단이 아닙니다. 공식이 바뀌면 `metrics_version`을 올리고, 화면은 같은 버전끼리만 비교합니다.

### 4.3 원천 결과와 요약 지표를 분리 저장
- `landmarks`(33개 좌표): 지표 공식이 바뀌어도 원본 영상 없이 재계산할 수 있게 남깁니다.
- `metrics`(관절 각도·기울기·비대칭): 화면과 비교용입니다.
- 재현 정보: `model_version`(이름 + **모델 파일 sha256**), `metrics_version`(공식 버전), `min_visibility`(판정 임계값), `image_size`(각도 계산에 쓴 이미지 크기)를 결과마다 저장합니다. 모델 파일이 바뀌면 버전 문자열도 자동으로 바뀝니다. 의료기기 인증에서 요구하는 추적성의 기본입니다.

### 4.4 멀티테넌트 (기관별 데이터 분리)
- 모든 테이블에 `org_id`를 두고, 모든 조회의 WHERE 절에 기관 조건을 겁니다(가져온 뒤 비교하지 않음).
- 대상자는 `(org_id, external_ref)` 유니크입니다. 같은 번호로 다시 등록하면 기존 대상자를 돌려줍니다.
- 다른 기관 데이터를 요청하면 **403이 아니라 404**로 응답합니다. 데이터가 존재한다는 사실조차 노출하지 않기 위해서입니다.
- 운영 단계에서는 PostgreSQL Row-Level Security를 이중 안전장치로 검토합니다.
- 권한은 세 가지로 나눕니다: 기관 관리자(기관 범위), 대상자(본인 범위), 내부 운영자(감사 로그 남김).

### 4.5 민감정보 보호
- API 키와 토큰은 해시로만 저장합니다.
- 대상자 개인정보는 최소화합니다. 기관 내부 식별자만 두고, 이름·연락처는 기관 시스템에 남깁니다.
- 원본 이미지는 분석이 끝나면(`done`/`retake`) 즉시 삭제합니다. 재계산에는 랜드마크만 있으면 됩니다. `failed`만 재처리를 위해 보존하고, 운영에서는 S3 Lifecycle로 기한을 둡니다.
- 키오스크 화면은 대상자 정보를 메모리에만 둡니다. "다음 사람"을 누르면 초기화되고, 브라우저 저장소에 남기지 않습니다.
- 키오스크 페이지에 CSP를 적용했습니다(`script-src 'self'`). MediaPipe JS·WASM도 외부 CDN이 아니라 서버가 직접 서빙합니다. 에셋은 `scripts/fetch_assets.py`가 sha256을 검증해 받습니다.
- 로그에 건강정보와 이미지를 남기지 않습니다. 세션 ID만 남깁니다.
- 업로드는 MIME 타입 허용 목록, 크기 제한, 실제 디코딩 검사를 거칩니다. 저장 경로는 서버가 만든 ID로만 구성합니다(경로 조작 방지).

### 4.6 엣지 vs 서버 추론
| | 키오스크(엣지) | 서버 |
|---|---|---|
| 용도 | 실시간 촬영 가이드 ("한 걸음 뒤로") | 정밀 분석, 결과 저장 |
| 모델 | 경량 모델 (lite) | full/heavy 모델, 자체 모델 |
| 장점 | 지연 없음, 네트워크 불필요 | 모델 일괄 교체, 결과 일관성, 추적성 |

- 제안: **가이드는 엣지에서, 판정은 서버에서.**
- 현장 네트워크가 불안정할 수 있습니다. 키오스크는 촬영마다 `Idempotency-Key`를 만들고, 네트워크 오류일 때 같은 키로 재전송합니다. 서버는 `(org_id, idempotency_key)` 유니크로 중복 세션을 막습니다(구현·테스트 완료). 오프라인 대기열은 미구현입니다.

### 4.7 의료기기 인증을 고려한 개발 프로세스 (추정 대응)
- 모든 변경을 PR 단위로 남깁니다: 변경 내용, 영향 범위, 테스트 방법, 검증하지 못한 범위.
- CI에서 lint와 테스트를 통과해야 병합할 수 있습니다.
- 모델 버전·임계값·지표 공식 변경을 이력으로 관리합니다.
- 분석 결과는 "진단"이 아니라 "기능 평가"로 표기합니다.

## 5. 데이터 모델

```mermaid
erDiagram
    ORGANIZATION ||--o{ SUBJECT : has
    ORGANIZATION ||--o{ MEASUREMENT_SESSION : owns
    SUBJECT ||--o{ MEASUREMENT_SESSION : measured_in
    ORGANIZATION {
        string id PK
        string name
        string api_key_hash
    }
    SUBJECT {
        string id PK
        string org_id FK
        string external_ref "기관 내부 식별자, org 내 유니크"
    }
    MEASUREMENT_SESSION {
        string id PK
        string org_id FK
        string subject_id FK
        string kiosk_id
        string idempotency_key "org 내 유니크"
        enum status "pending|processing|done|retake|failed"
        string image_path "분석 후 삭제(null)"
        int image_width
        int image_height
        string model_version "이름@sha256"
        string metrics_version
        float min_visibility
        json landmarks "원천 33점"
        json metrics "요약 지표"
        json quality_reasons
        string error
        datetime created_at
        datetime analyzed_at
    }
```

## 6. 데모 구현 범위 (이 저장소)

| 항목 | 데모 | 운영 확장 |
|---|---|---|
| API | FastAPI | 그대로 + API Gateway/ALB |
| 비동기 | 전용 스레드풀 + 원자적 선점 + 재시작 복구 | SQS + 워커, DLQ |
| 저장소 | 로컬 디스크 | S3 + Lifecycle |
| DB | SQLite | PostgreSQL(RDS) + RLS |
| 인증 | 기관 API 키 (해시 저장), 키오스크 CSP·자체 호스팅 에셋 | 디바이스 토큰 + 사용자 JWT, 역할별 권한 |
| 모델 | MediaPipe Pose lite (IMAGE 모드) | 영상 VIDEO 모드, 자체 CNN, 모델 레지스트리 |
| 배포 | Dockerfile | ECR → ECS, GitHub Actions CD |
| CI | 에셋 sha256 검증 → ruff → pytest(실제 MediaPipe 포함) → Docker 빌드·헬스체크 | + 커버리지, 보안 스캔 |

## 6-1. 알려진 한계 (데모라서 의도적으로 남긴 것)

| 한계 | 위험 | 운영에서의 해결 |
|---|---|---|
| 키오스크가 **기관 전체 권한 API 키**를 씀 (탭 메모리·sessionStorage에만 보관) | 키오스크에서 키가 유출되면 기관 전체 이력 조회 가능 | 키오스크 전용·업로드 전용·단기 디바이스 토큰, 조회는 관리자 JWT |
| 분석 워커가 API 프로세스 안의 스레드 | 프로세스가 죽으면 진행 중 작업 지연 (재시작 시 복구는 됨) | SQS + 별도 워커, DLQ |
| SQLite (WAL, busy_timeout) | 쓰기 동시성 한계 | PostgreSQL + Row-Level Security |
| `create_all`로 스키마 생성 | 스키마 변경 이력 없음 | Alembic 마이그레이션 |
| 브라우저(VIDEO·GPU·라이브 프레임)와 서버(IMAGE·CPU·JPEG)의 추론 조건 차이 | 같은 모델·같은 기준이어도 경계값에서 판정이 엇갈릴 수 있음 | 최종 판정은 서버만. 엇갈림 비율을 모니터링 |
| 업로드 본문이 인증 검사 전에 수신됨 | 대용량 요청으로 디스크 사용 | 리버스 프록시에서 body 크기 제한 |
| 정면 2D 지표, 임상 검증 없음 | 의미 과대 해석 | 측면·영상 지표, 기준 데이터와 대조 검증 |

## 7. 다음 단계

1. 영상 입력: VIDEO 모드로 프레임별 추적, 스쿼트 같은 동작의 각도 변화 곡선
2. 지표 확장: 측면 자세(거북목·골반 전방경사), 정상 범위와 비교
3. 리포트: 이전 측정 대비 변화, 부위별 운동 가이드 연결
4. 관측성: 분석 소요 시간, retake 비율(키오스크별)을 모니터링해서 현장 촬영 환경 문제를 찾기
