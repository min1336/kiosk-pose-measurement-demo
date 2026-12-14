// 키오스크 화면. 가이드는 브라우저(엣지)에서 실시간, 최종 판정은 서버에서.
// MediaPipe JS/WASM은 외부 CDN이 아니라 이 서버에서 서빙한다 (scripts/fetch_assets.py, sha256 검증).
import { FilesetResolver, PoseLandmarker, DrawingUtils }
  from "/static/vendor/tasks-vision-1.4.0/vision_bundle.mjs";

const METRIC_LABELS = {
  left_knee_valgus: "왼무릎 정렬 (+안쪽 / −바깥쪽)",
  right_knee_valgus: "오른무릎 정렬 (+안쪽 / −바깥쪽)",
  knee_valgus_asymmetry: "무릎 정렬 좌우 차이",
  shoulder_tilt: "어깨 기울기 (+면 왼쪽이 낮음)",
  pelvic_tilt: "골반 기울기 (+면 왼쪽이 낮음)",
};
const STATUS_TEXT = {
  pending: "분석 대기", processing: "분석 중", done: "측정 완료", retake: "재측정 필요", failed: "분석 실패",
};
const LANDMARK_KO = {
  left_shoulder: "왼쪽 어깨", right_shoulder: "오른쪽 어깨", left_hip: "왼쪽 골반", right_hip: "오른쪽 골반",
  left_knee: "왼쪽 무릎", right_knee: "오른쪽 무릎", left_ankle: "왼쪽 발목", right_ankle: "오른쪽 발목",
};

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const guideEl = $("guide");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let config;             // 서버 품질 기준 (/v1/config)
let landmarker, drawer;
let guideOk = false, busy = false;
// 개인정보 이월 방지: 대상자는 메모리에만 둔다. 새로고침·다음 사람이면 사라진다.
let subject = null;

// API 키는 이 탭에서만 유지 (localStorage에 영구 저장하지 않음).
// 운영에서는 기관 키 대신 키오스크 전용·업로드 전용·단기 디바이스 토큰을 써야 한다.
$("apiKey").value = sessionStorage.getItem("mmom.apiKey") || "";
$("apiKey").addEventListener("change", (e) => sessionStorage.setItem("mmom.apiKey", e.target.value.trim()));

async function api(path, options = {}) {
  const res = await fetch(path, { ...options,
    headers: { "X-API-Key": $("apiKey").value.trim(), ...(options.headers || {}) } });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join(", ") : body.detail;
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return body;
}

// ---------- 실시간 가이드 ----------
// 서버 assess_quality와 같은 검사(visibility, x·y 화면 안, 정면) + 가이드 전용 검사(거리, 중앙).
function serverGateReasons(lms) {
  const out = [];
  for (const [name, idx] of Object.entries(config.key_landmarks)) {
    const p = lms[idx];
    if (p.visibility < config.min_visibility) out.push(name);
    else if (p.x < 0 || p.x > 1 || p.y < 0 || p.y > 1) out.push(name);
  }
  return out;
}

// 서버 facing_problem과 같은 규칙. 비거울 원본 좌표 기준 + 픽셀 비율로 계산한다.
function isFacingCamera(lms) {
  const k = config.key_landmarks, W = video.videoWidth, H = video.videoHeight;
  const px = (i) => [lms[i].x * W, lms[i].y * H];
  const [ls, rs, lh, rh] = [k.left_shoulder, k.right_shoulder, k.left_hip, k.right_hip].map(px);
  if (ls[0] <= rs[0] || lh[0] <= rh[0]) return false;
  const torso = Math.abs((lh[1] + rh[1]) / 2 - (ls[1] + rs[1]) / 2);
  return torso > 0 && Math.hypot(ls[0] - rs[0], ls[1] - rs[1]) / torso >= config.min_frontal_width_ratio;
}

function evaluateGuide(lms) {
  if (!lms) return { ok: false, msg: "카메라 앞에 서 주세요" };
  const bad = serverGateReasons(lms);
  if (bad.some((n) => n.includes("ankle") || n.includes("knee")))
    return { ok: false, msg: "한두 걸음 뒤로 — 발끝까지 보이게" };
  if (bad.length) return { ok: false, msg: `${LANDMARK_KO[bad[0]]}이(가) 가려졌거나 화면 밖이에요` };
  if (!isFacingCamera(lms)) return { ok: false, msg: "카메라를 정면으로 봐 주세요" };
  const k = config.key_landmarks;
  const top = Math.min(lms[k.left_shoulder].y, lms[k.right_shoulder].y);
  const bottom = Math.max(lms[k.left_ankle].y, lms[k.right_ankle].y);
  if (bottom - top > 0.85) return { ok: false, msg: "조금 뒤로 물러나 주세요" };
  const cx = (lms[k.left_hip].x + lms[k.right_hip].x) / 2;
  if (cx < 0.3 || cx > 0.7) return { ok: false, msg: "화면 가운데로 이동해 주세요" };
  return { ok: true, msg: "좋아요! 그대로 정면을 보고 서 주세요" };
}

let last = performance.now(), frames = 0;
function loop() {
  try {
    if (video.readyState >= 2) {
      const result = landmarker.detectForVideo(video, performance.now());
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const lms = result.landmarks[0];
      if (lms) {
        drawer.drawConnectors(lms, PoseLandmarker.POSE_CONNECTIONS, { color: "#3ecf8e", lineWidth: 3 });
        drawer.drawLandmarks(lms, {
          radius: 4, lineWidth: 1, color: "#0f1412",
          fillColor: (d) => ((d.from?.visibility ?? 1) >= config.min_visibility ? "#3ecf8e" : "#f25c54"),
        });
      }
      const g = evaluateGuide(lms);
      guideOk = g.ok;
      if (!busy) {
        guideEl.textContent = g.msg;
        guideEl.className = `guide ${g.ok ? "ok" : "warn"}`;
      }
      frames++;
      const now = performance.now();
      if (now - last > 1000) { $("fps").textContent = `${frames} fps · edge`; frames = 0; last = now; }
    }
  } catch (e) {
    // 한 프레임 오류로 가이드 전체가 멈추지 않게 하고 다음 프레임을 계속 처리한다
    console.error("guide frame error", e);
  }
  $("btnMeasure").disabled = busy || !guideOk || !subject;
  $("btnSubject").disabled = $("btnNext").disabled = busy;  // 측정 중 대상자 변경 금지
  requestAnimationFrame(loop);
}

async function createLandmarker(vision, delegate) {
  return PoseLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: "/models/pose_landmarker_lite.task", delegate },
    runningMode: "VIDEO", numPoses: 1,
  });
}

async function init() {
  guideEl.textContent = "설정 불러오는 중…";
  config = await (await fetch("/v1/config")).json();
  $("modelInfo").textContent = `model ${config.model_version} · metrics ${config.metrics_version}`;

  guideEl.textContent = "모델 불러오는 중…";
  const vision = await FilesetResolver.forVisionTasks("/static/vendor/tasks-vision-1.4.0/wasm");
  try {
    landmarker = await createLandmarker(vision, "GPU");
  } catch (e) {
    console.warn("GPU delegate 실패, CPU로 전환", e);  // GPU 없는 키오스크 대비
    landmarker = await createLandmarker(vision, "CPU");
  }
  drawer = new DrawingUtils(ctx);

  guideEl.textContent = "카메라 권한을 허용해 주세요";
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 960 }, facingMode: "user" }, audio: false });
  video.srcObject = stream;
  await video.play();
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  loop();
}

// ---------- 대상자 선택 / 다음 사람 ----------
function resetForNextPerson() {
  subject = null;
  $("externalRef").value = "";
  $("subjectStatus").textContent = "";
  $("measureStatus").textContent = "";
  $("result").replaceChildren();
  $("btnNext").hidden = true;
  renderHistory(null);
}

$("btnSubject").addEventListener("click", async () => {
  const ref = $("externalRef").value.trim();
  if (!ref) { $("subjectStatus").textContent = "대상자 번호를 입력해 주세요"; return; }
  try {
    const form = new FormData(); form.append("external_ref", ref);
    const s = await api("/v1/subjects", { method: "POST", body: form });
    subject = { id: s.id, ref };
    $("subjectStatus").textContent = `측정 대상자: ${ref}`;
    $("btnNext").hidden = false;
    await loadHistory();
  } catch (e) { $("subjectStatus").textContent = `대상자 선택 실패: ${e.message}`; }
});

$("btnNext").addEventListener("click", resetForNextPerson);

// ---------- 측정: 캡처 → 업로드(멱등 키) → 결과 폴링 ----------
function captureFrame() {
  const c = document.createElement("canvas"); // 거울 반전 없는 원본 프레임 = 서버 좌표계
  c.width = video.videoWidth; c.height = video.videoHeight;
  c.getContext("2d").drawImage(video, 0, 0);
  return new Promise((r) => c.toBlob(r, "image/jpeg", 0.92));
}

async function uploadWithRetry(blob, subjectId, key) {
  for (let attempt = 1; ; attempt++) {
    const form = new FormData();
    form.append("image", blob, "capture.jpg");
    form.append("subject_id", subjectId);
    form.append("kiosk_id", "web-kiosk-1");
    try {
      // 같은 Idempotency-Key로 재전송하면 서버는 새 세션을 만들지 않고 기존 세션을 돌려준다
      return await api("/v1/sessions", { method: "POST", body: form, headers: { "Idempotency-Key": key } });
    } catch (e) {
      if (attempt >= 3 || !(e instanceof TypeError)) throw e;  // 네트워크 오류만 재시도
      await sleep(500 * attempt);
    }
  }
}

$("btnMeasure").addEventListener("click", async () => {
  if (busy || !subject) return;  // 더블클릭으로 측정이 두 번 시작되지 않게
  busy = true;
  $("btnMeasure").disabled = $("btnSubject").disabled = $("btnNext").disabled = true;
  const measuringFor = subject;  // 이후로는 이 대상자로만 업로드한다
  $("result").replaceChildren();
  try {
    for (const n of [3, 2, 1]) { $("countdown").textContent = n; await sleep(1000); }
    $("countdown").textContent = "";
    if (!guideOk) {  // 카운트다운 중 자세가 무너졌으면 촬영하지 않는다
      $("measureStatus").textContent = "자세가 바뀌었어요. 다시 시도해 주세요.";
      return;
    }
    guideEl.textContent = "분석 중…"; guideEl.className = "guide ok";
    const created = await uploadWithRetry(await captureFrame(), measuringFor.id, crypto.randomUUID());
    $("measureStatus").textContent = "서버 분석 중…";
    let s = created;
    for (let i = 0; i < 60 && (s.status === "pending" || s.status === "processing"); i++) {
      await sleep(500); s = await api(`/v1/sessions/${created.id}`);
    }
    if (subject !== measuringFor) return;  // 그 사이 다음 사람으로 넘어갔으면 표시하지 않는다
    const history = await loadHistory();
    renderResult(s, history.find((h) => h.status === "done" && h.id !== s.id));
  } catch (e) {
    $("measureStatus").textContent = `오류: ${e.message}`;
  } finally { busy = false; }
});

function renderResult(s, prev) {
  $("measureStatus").textContent = `세션 ${s.id.slice(0, 8)}`;
  const wrap = document.createElement("div");
  const badge = document.createElement("span");
  badge.className = `badge b-${s.status}`; badge.textContent = STATUS_TEXT[s.status] ?? s.status;
  wrap.append(badge);
  if (s.status === "done") {
    const table = document.createElement("table");
    for (const [k, label] of Object.entries(METRIC_LABELS)) {
      const tr = table.insertRow();
      tr.insertCell().textContent = label;
      const td = tr.insertCell();
      const v = s.metrics[k];
      td.textContent = typeof v === "number" ? `${v.toFixed(1)}°` : "—";
      // 같은 공식·같은 모델끼리만 비교한다
      const comparable = prev?.metrics && typeof prev.metrics[k] === "number" && typeof v === "number"
        && prev.metrics_version === s.metrics_version && prev.model_version === s.model_version;
      if (comparable) {
        const d = s.metrics[k] - prev.metrics[k];
        const span = document.createElement("span");
        span.className = "delta"; span.textContent = `${d >= 0 ? "+" : ""}${d.toFixed(1)}`;
        td.append(span);
      }
    }
    wrap.append(table);
  } else if (s.status === "pending" || s.status === "processing") {
    const p = document.createElement("p"); p.className = "note";
    p.textContent = "분석이 지연되고 있어요. 잠시 후 측정 이력에서 결과를 확인해 주세요.";
    wrap.append(p);
  } else if (s.retake_reasons?.length) {
    const ul = document.createElement("ul"); ul.className = "reasons";
    for (const r of s.retake_reasons) { const li = document.createElement("li"); li.textContent = r; ul.append(li); }
    wrap.append(ul);
  } else if (s.error) {
    const p = document.createElement("p"); p.className = "note"; p.textContent = `오류 유형: ${s.error}`;
    wrap.append(p);
  }
  $("result").replaceChildren(wrap);
}

function renderHistory(rows) {
  const li = (text) => {
    const el = document.createElement("li");
    const span = document.createElement("span"); span.className = "note"; span.textContent = text;
    el.append(span); return el;
  };
  if (!rows) { $("history").replaceChildren(li("대상자를 선택하면 표시됩니다.")); return; }
  if (!rows.length) { $("history").replaceChildren(li("아직 측정 이력이 없습니다.")); return; }
  $("history").replaceChildren(...rows.slice(0, 8).map((r) => {
    const el = document.createElement("li");
    const t = document.createElement("span");
    t.textContent = new Date(r.created_at).toLocaleTimeString("ko-KR");  // 서버가 UTC 오프셋 포함
    const b = document.createElement("span");
    b.className = `badge b-${r.status}`; b.textContent = STATUS_TEXT[r.status] ?? r.status;
    el.append(t, b); return el;
  }));
}

async function loadHistory() {
  if (!subject) { renderHistory(null); return []; }
  try {
    const rows = await api(`/v1/subjects/${subject.id}/sessions`);
    renderHistory(rows);
    return rows;
  } catch (e) {
    $("history").replaceChildren(Object.assign(document.createElement("li"),
      { textContent: `이력 조회 실패: ${e.message}` }));
    return [];
  }
}

renderHistory(null);
init().catch((e) => {
  guideEl.textContent = e.name === "NotAllowedError"
    ? "카메라 권한이 거부되었어요. 주소창에서 허용해 주세요."
    : `카메라/모델 초기화 실패: ${e.message}`;
});
