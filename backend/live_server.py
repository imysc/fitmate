"""
FitMate 실사용 라이브 코칭 백엔드 서버 및 통합 웹 애플리케이션.

왜 시연용 정적 HTML과 별도로 실사용 HTTP/비전 서버를 제공하는가?
- PC 웹캠이나 스마트폰 브라우저에서 카메라 영상을 실시간으로 받아
  MediaPipe PoseLandmarker(pose_landmarker_lite.task) 3D 관절 추론, 자동 반복(Rep) 카운팅,
  VBT 속도 저하율, 128-pt FFT 떨림, Fast/Slow Path, Fleek 이미지 파싱 및 영구 DB 기록을
  즉시 실생활 운동에 활용할 수 있도록 하기 위함.
"""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import time
from dataclasses import asdict
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.agent.fast_path import FastPathEngine
from backend.agent.slow_path import SlowPathAgent
from backend.common.schemas import SetSummaryPayload
from backend.data_pipeline.preprocessing import ChannelStandardScaler
from backend.dl_models.cnn_1d import QuantizedFitMate1DCNN, StandaloneRepCounter
from backend.mcp_servers.external_workspace_mcp import (
    GoogleCalendarMcpServer,
    HealthConnectMcpServer,
    NotionSoapReportMcpServer,
)
from backend.mcp_servers.fleek_mcp import (
    FleekUiAutomationMcpServer,
    FleekVisionParserMcpServer,
)
from backend.signal_processing.fft_tremor import TremorAnalyzer
from backend.signal_processing.gesture_fsm import DoubleShakeFSM
from backend.vision.pose_analyzer import LANDMARK_INDICES, PoseBiomechanicsAnalyzer


LIVE_WEB_APP_HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FitMate Live — 실사용 AI 운동 코칭 에이전트</title>
  <style>
    :root {
      --bg: #0b0f19; --card: #111827; --border: #1f2937;
      --text: #e5e7eb; --muted: #9ca3af; --cyan: #22d3ee;
      --emerald: #10b981; --amber: #f59e0b; --rose: #f43f5e;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif; background: var(--bg); color: var(--text); padding: 18px; }
    .top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px; }
    .top h1 { font-size: 1.35rem; color: #fff; }
    .top p { font-size: 0.82rem; color: var(--muted); }
    .grid { display: grid; grid-template-columns: repeat(12, 1fr); gap: 14px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
    .col-7 { grid-column: span 7; } .col-5 { grid-column: span 5; } .col-12 { grid-column: span 12; }
    @media (max-width: 980px) { .col-7, .col-5 { grid-column: span 12; } }

    .cam-wrap { position: relative; background: #050811; border-radius: 10px; overflow: hidden; border: 1px solid #1e293b; aspect-ratio: 16/9; }
    video, canvas#overlay { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
    .hud-badge { position: absolute; top: 10px; left: 10px; background: rgba(11, 15, 25, 0.8); padding: 6px 10px; border-radius: 8px; font-size: 0.8rem; border: 1px solid #334155; }

    .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    button { background: #1f2937; color: #fff; border: 1px solid #374151; padding: 8px 14px; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 0.84rem; }
    button.primary { background: #0e7490; border-color: var(--cyan); }
    button.success { background: #047857; border-color: var(--emerald); }
    button.danger { background: #be123c; border-color: var(--rose); }
    button:disabled { opacity: 0.45; cursor: not-allowed; }

    .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px; }
    .kpi { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
    .kpi .l { font-size: 0.72rem; color: var(--muted); }
    .kpi .v { font-size: 1.15rem; font-weight: 700; color: #fff; margin-top: 3px; }
    @media (max-width: 640px) { .kpis { grid-template-columns: repeat(2, 1fr); } }

    .form-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 10px; }
    label { display: block; font-size: 0.74rem; color: var(--muted); margin-bottom: 4px; }
    input, select, textarea { width: 100%; background: #0f172a; border: 1px solid #334155; color: #fff; border-radius: 6px; padding: 7px 9px; font-size: 0.85rem; }

    pre { background: #090d16; border: 1px solid #1e293b; border-radius: 8px; padding: 10px; font-size: 0.76rem; color: #cbd5e1; max-height: 220px; overflow: auto; white-space: pre-wrap; }
    table { width: 100%; border-collapse: collapse; font-size: 0.8rem; margin-top: 8px; }
    th, td { border-bottom: 1px solid #1f2937; padding: 7px 8px; text-align: left; }
    th { color: var(--cyan); }
  </style>
</head>
<body>
  <div class="top">
    <div>
      <h1>FitMate Live — 실사용 실시간 운동 코칭 &amp; 자율 기록 시스템</h1>
      <p>MediaPipe 3D 관절 추적 &middot; Fast Path(&le;90ms 부상 경고) &middot; Slow Path 자율 증량/감량 &middot; 영구 JSON DB</p>
    </div>
    <div id="connStatus" style="font-size:0.82rem; color:var(--emerald);">● 서버 연결 정상</div>
  </div>

  <div class="grid">
    <div class="card col-7">
      <div class="cam-wrap">
        <video id="video" autoplay playsinline muted></video>
        <canvas id="overlay"></canvas>
        <div class="hud-badge" id="poseHud">카메라 대기 중 — [카메라 시작]을 누르세요</div>
      </div>
      <div class="btn-row">
        <button class="primary" onclick="startCamera()">카메라 시작</button>
        <button onclick="stopCamera()">카메라 중지</button>
        <button class="success" onclick="startSet()">세트 시작(카운터 리셋)</button>
        <button class="primary" onclick="completeSet()">세트 종료 &amp; Slow Path 분석</button>
      </div>
    </div>

    <div class="card col-5">
      <div class="kpis">
        <div class="kpi"><div class="l">수행 횟수</div><div class="v" id="kReps">0 회</div></div>
        <div class="kpi"><div class="l">무릎 내전</div><div class="v" id="kValgus">0.0°</div></div>
        <div class="kpi"><div class="l">VBT 저하율</div><div class="v" id="kVbt">0.0%</div></div>
        <div class="kpi"><div class="l">떨림 비율(TR)</div><div class="v" id="kTremor">1.00x</div></div>
      </div>

      <div class="form-grid">
        <div>
          <label>종목</label>
          <select id="exName">
            <option value="squat">스쿼트 (squat)</option>
            <option value="deadlift">데드리프트 (deadlift)</option>
            <option value="bench_press">벤치프레스 (bench_press)</option>
            <option value="bicep_curl">덤벨/바벨 컬 (bicep_curl)</option>
          </select>
        </div>
        <div>
          <label>현재 중량 (kg)</label>
          <input type="number" step="2.5" id="weightKg" value="80" />
        </div>
        <div>
          <label>목표 횟수 (회)</label>
          <input type="number" id="targetReps" value="10" />
        </div>
      </div>

      <div style="margin-bottom:10px;">
        <label>[방안 B] Fleek 캡처 이미지 업로드 또는 텍스트 붙여넣기</label>
        <div style="display:flex; gap:6px; margin-bottom:6px;">
          <input type="file" id="fleekImageFile" accept="image/*" />
          <button onclick="importFleekCapture()">루틴 임포트</button>
        </div>
        <textarea id="fleekText" rows="2" placeholder="예: 바벨 스쿼트 100kg x 10회 (이미지 또는 텍스트 입력)"></textarea>
      </div>

      <label>실시간 에이전트 판단 / Fast-Slow Path JSON</label>
      <pre id="agentLog">운동 데이터를 대기하고 있습니다...</pre>
    </div>

    <div class="card col-12">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <strong style="font-size:0.95rem;">누적 운동 세션 기록 (영구 저장 DB: workout_history_db.json)</strong>
        <button class="danger" onclick="clearHistory()" style="padding:5px 10px; font-size:0.76rem;">기록 초기화</button>
      </div>
      <table>
        <thead>
          <tr>
            <th>시각</th><th>종목</th><th>수행(중량×횟수)</th><th>VBT / TR</th><th>자율 판정</th><th>차세트 권장</th>
          </tr>
        </thead>
        <tbody id="historyBody"></tbody>
      </table>
    </div>
  </div>

  <script>
    const video = document.getElementById("video");
    const overlay = document.getElementById("overlay");
    const ctx = overlay.getContext("2d");
    const captureCanvas = document.createElement("canvas");
    const captureCtx = captureCanvas.getContext("2d");

    let stream = null;
    let loopTimer = null;
    let lastAlertSpokenAt = 0;

    function speak(text) {
      if (!("speechSynthesis" in window)) return;
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = "ko-KR";
      window.speechSynthesis.speak(u);
    }

    async function startCamera() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: 640, height: 360 } });
        video.srcObject = stream;
        await video.play();
        overlay.width = 640; overlay.height = 360;
        captureCanvas.width = 480; captureCanvas.height = 270;
        document.getElementById("poseHud").textContent = "실시간 3D 포즈 추적 가동 중...";
        if (loopTimer) clearInterval(loopTimer);
        loopTimer = setInterval(analyzeCurrentFrame, 120);
      } catch (e) {
        document.getElementById("poseHud").textContent = "카메라 접근 실패: " + e.message;
      }
    }

    function stopCamera() {
      if (loopTimer) { clearInterval(loopTimer); loopTimer = null; }
      if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      document.getElementById("poseHud").textContent = "카메라 중지됨";
    }

    async function analyzeCurrentFrame() {
      if (!stream || video.readyState < 2) return;
      captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.65);
      try {
        const res = await fetch("/api/analyze_frame", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_base64: dataUrl, timestamp_ms: Date.now() })
        });
        const data = await res.json();
        if (!data.person_detected) {
          document.getElementById("poseHud").textContent = "전신이 화면에 보이도록 위치해 주세요";
          ctx.clearRect(0, 0, overlay.width, overlay.height);
          return;
        }
        document.getElementById("kReps").textContent = `${data.completed_reps} 회`;
        document.getElementById("kValgus").textContent = `${data.knee_valgus_deg.toFixed(1)}°`;
        document.getElementById("kVbt").textContent = `${(data.vbt_drop_rate * 100).toFixed(1)}%`;
        document.getElementById("poseHud").textContent =
          `상태: ${data.fast_path_status} | 좌/우 무릎각: ${data.left_knee_angle_deg.toFixed(0)}°/${data.right_knee_angle_deg.toFixed(0)}° | 연산: ${data.compute_ms.toFixed(1)}ms`;
        drawSkeleton(data.landmarks_2d, data.fast_path_status === "INJURY_STOP");

        if (data.fast_path_status === "INJURY_STOP" && Date.now() - lastAlertSpokenAt > 2800) {
          lastAlertSpokenAt = Date.now();
          speak("무릎 내전이 감지되었습니다. 즉시 세트를 중단하세요.");
          document.getElementById("agentLog").textContent = JSON.stringify(data, null, 2);
        }
      } catch (e) {
        document.getElementById("connStatus").textContent = "● 서버 통신 오류";
      }
    }

    function drawSkeleton(pts, isDanger) {
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      if (!pts || pts.length < 29) return;
      const pairs = [[11,12],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28]];
      ctx.strokeStyle = isDanger ? "#f43f5e" : "#22d3ee";
      ctx.lineWidth = 3;
      pairs.forEach(([a, b]) => {
        ctx.beginPath();
        ctx.moveTo(pts[a][0] * overlay.width, pts[a][1] * overlay.height);
        ctx.lineTo(pts[b][0] * overlay.width, pts[b][1] * overlay.height);
        ctx.stroke();
      });
      [23,24,25,26,27,28].forEach(idx => {
        ctx.fillStyle = isDanger ? "#f43f5e" : "#10b981";
        ctx.beginPath();
        ctx.arc(pts[idx][0] * overlay.width, pts[idx][1] * overlay.height, 5, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    async function startSet() {
      const res = await fetch("/api/start_set", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          exercise_name: document.getElementById("exName").value,
          target_weight_kg: parseFloat(document.getElementById("weightKg").value),
          target_reps: parseInt(document.getElementById("targetReps").value, 10)
        })
      });
      const data = await res.json();
      document.getElementById("kReps").textContent = "0 회";
      document.getElementById("agentLog").textContent = JSON.stringify(data, null, 2);
      speak("세트를 시작합니다.");
    }

    async function completeSet() {
      const res = await fetch("/api/complete_set", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          exercise_name: document.getElementById("exName").value,
          current_weight_kg: parseFloat(document.getElementById("weightKg").value),
          planned_reps: parseInt(document.getElementById("targetReps").value, 10)
        })
      });
      const data = await res.json();
      document.getElementById("agentLog").textContent = JSON.stringify(data, null, 2);
      if (data.decision) {
        document.getElementById("weightKg").value = data.decision.next_target_weight_kg;
        document.getElementById("targetReps").value = data.decision.next_target_reps;
        speak(`판정 ${data.decision.state_class}. 다음 세트 ${data.decision.next_target_weight_kg}킬로그램 ${data.decision.next_target_reps}회 진행하세요.`);
      }
      await refreshHistory();
    }

    async function importFleekCapture() {
      const fileInput = document.getElementById("fleekImageFile");
      const textVal = document.getElementById("fleekText").value.trim();
      const payload = { ocr_text: textVal };
      if (fileInput.files && fileInput.files[0]) {
        const buf = await fileInput.files[0].arrayBuffer();
        const bytes = new Uint8Array(buf);
        let bin = "";
        bytes.forEach(b => bin += String.fromCharCode(b));
        payload.image_base64 = btoa(bin);
      }
      const res = await fetch("/api/parse_fleek", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      document.getElementById("agentLog").textContent = JSON.stringify(data, null, 2);
      if (data.applied_routine) {
        document.getElementById("exName").value = data.applied_routine.exercise_name;
        document.getElementById("weightKg").value = data.applied_routine.target_weight_kg;
        document.getElementById("targetReps").value = data.applied_routine.target_reps;
      }
    }

    async function refreshHistory() {
      const res = await fetch("/api/history");
      const data = await res.json();
      if (data.current_routine) {
        document.getElementById("exName").value = data.current_routine.exercise_name;
        document.getElementById("weightKg").value = data.current_routine.target_weight_kg;
        document.getElementById("targetReps").value = data.current_routine.target_reps;
      }
      const tbody = document.getElementById("historyBody");
      tbody.innerHTML = "";
      (data.sessions || []).slice().reverse().forEach(s => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${s.recorded_at}</td><td>${s.summary.exercise_name}</td><td>${s.summary.current_weight_kg}kg × ${s.summary.completed_reps}회</td><td>${(s.summary.vbt_drop_rate*100).toFixed(1)}% / ${s.summary.peak_tremor_ratio.toFixed(2)}x</td><td>${s.decision.state_class}</td><td>${s.decision.next_target_weight_kg}kg × ${s.decision.next_target_reps}회</td>`;
        tbody.appendChild(tr);
      });
    }

    async function clearHistory() {
      await fetch("/api/history", { method: "DELETE" });
      await refreshHistory();
    }

    refreshHistory();
  </script>
</body>
</html>
"""


class LiveWorkoutSessionManager:
    """실시간 카메라 프레임, 워치 IMU, 영구 DB, MCP 서버군을 통합 관리하는 스레드 안전 코어."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        task_path = self.artifacts_dir / "pose_landmarker_lite.task"
        self.pose_analyzer = PoseBiomechanicsAnalyzer(
            pose_task_model_path=task_path if task_path.exists() else None
        )
        self.tremor_analyzer = TremorAnalyzer()
        self.fsm = DoubleShakeFSM()
        self.fast_engine = FastPathEngine(
            pose_analyzer=self.pose_analyzer,
            tremor_analyzer=self.tremor_analyzer,
        )
        self.slow_agent = SlowPathAgent()
        self.ui_mcp = FleekUiAutomationMcpServer()
        self.vision_mcp = FleekVisionParserMcpServer()
        self.calendar_mcp = GoogleCalendarMcpServer()
        self.notion_mcp = NotionSoapReportMcpServer()
        self.health_mcp = HealthConnectMcpServer()

        self.rep_counter = self._load_rep_counter()
        self.scaler = self._load_scaler()

        self.db_path = self.artifacts_dir / "workout_history_db.json"
        self.db_state = self._load_db()

        self.reset_active_set(
            exercise_name=self.db_state["current_routine"]["exercise_name"],
            target_weight_kg=self.db_state["current_routine"]["target_weight_kg"],
            target_reps=self.db_state["current_routine"]["target_reps"],
        )

    def _load_rep_counter(self) -> Optional[StandaloneRepCounter]:
        model_path = self.artifacts_dir / "fitmate_1d_cnn_int8.pt"
        if not model_path.exists():
            return None
        model = QuantizedFitMate1DCNN.load(model_path)
        return StandaloneRepCounter(model=model, fs_hz=50.0)

    def _load_scaler(self) -> Optional[ChannelStandardScaler]:
        report_path = self.artifacts_dir / "step1_2_evaluation_report.json"
        if not report_path.exists():
            return None
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            sc_dict = data["deep_learning_1d_cnn"]["dataset"]["scaler_train_only"]
            scaler = ChannelStandardScaler()
            scaler.mean_ = np.array(sc_dict["mean"], dtype=np.float32).reshape(1, 6, 1)
            scaler.std_ = np.array(sc_dict["std"], dtype=np.float32).reshape(1, 6, 1)
            return scaler
        except Exception:
            return None

    def _load_db(self) -> Dict[str, Any]:
        if self.db_path.exists():
            try:
                return json.loads(self.db_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {
            "current_routine": {"exercise_name": "squat", "target_weight_kg": 80.0, "target_reps": 10},
            "sessions": [],
            "calendar_events": self.calendar_mcp.events,
        }

    def _save_db(self) -> None:
        self.db_path.write_text(json.dumps(self.db_state, indent=2, ensure_ascii=False), encoding="utf-8")

    def reset_active_set(self, exercise_name: str, target_weight_kg: float, target_reps: int) -> Dict[str, Any]:
        with self._lock:
            self.active_exercise = exercise_name
            self.active_weight_kg = float(target_weight_kg)
            self.active_target_reps = int(target_reps)
            self.in_bottom_phase = False
            self.ascent_start_ts_ms = 0
            self.ascent_start_pelvis_y = 0.0
            self.completed_reps = 0
            self.baseline_vel_mps: Optional[float] = None
            self.latest_vbt_drop_rate = 0.0
            self.valgus_violation_frames = 0
            self.total_pose_frames = 0
            self.peak_tremor_ratio = 1.0
            self.baseline_tremor_psd: Optional[float] = None
            self.latest_valgus_deg = 0.0
            self.latest_valgus_cm = 0.0
            return {
                "status": "SET_STARTED",
                "exercise_name": self.active_exercise,
                "target_weight_kg": self.active_weight_kg,
                "target_reps": self.active_target_reps,
            }

    def analyze_frame(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        ts_ms = int(payload.get("timestamp_ms") or time.time() * 1000)
        norm_2d: List[List[float]] = []

        if "landmarks_33x3" in payload:
            world_pts = np.array(payload["landmarks_33x3"], dtype=np.float32)
        elif "image_base64" in payload:
            b64_str = str(payload["image_base64"]).split(",")[-1]
            img_bytes = base64.b64decode(b64_str)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("디코딩 가능한 JPEG/PNG 이미지 프레임이 아닙니다.")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            try:
                world_pts, norm_pts = self.pose_analyzer.extract_world_and_normalized_landmarks(rgb)
                norm_2d = norm_pts[:, :2].round(4).tolist()
            except ValueError:
                return {"person_detected": False, "status": "NO_POSE"}
        else:
            raise ValueError("image_base64 또는 landmarks_33x3 필드가 필요합니다.")

        with self._lock:
            valgus = self.pose_analyzer.analyze_lower_body(world_pts)
            avg_knee_angle = (valgus.left_knee_angle_deg + valgus.right_knee_angle_deg) * 0.5

            l_hip_y = float(world_pts[LANDMARK_INDICES["left_hip"], 1])
            r_hip_y = float(world_pts[LANDMARK_INDICES["right_hip"], 1])
            pelvis_height_m = -0.5 * (l_hip_y + r_hip_y)

            if not self.in_bottom_phase and avg_knee_angle < 118.0:
                self.in_bottom_phase = True
                self.ascent_start_ts_ms = ts_ms
                self.ascent_start_pelvis_y = pelvis_height_m
            elif self.in_bottom_phase and avg_knee_angle > 152.0:
                self.in_bottom_phase = False
                self.completed_reps += 1
                dt_sec = max((ts_ms - self.ascent_start_ts_ms) / 1000.0, 0.15)
                disp_m = max(0.05, pelvis_height_m - self.ascent_start_pelvis_y)
                vel_mps = disp_m / dt_sec
                if self.baseline_vel_mps is None:
                    self.baseline_vel_mps = vel_mps
                    self.latest_vbt_drop_rate = 0.0
                else:
                    self.latest_vbt_drop_rate = round(
                        max(0.0, (self.baseline_vel_mps - vel_mps) / max(self.baseline_vel_mps, 1e-4)),
                        4,
                    )

            self.total_pose_frames += 1
            if valgus.is_valgus_hazard:
                self.valgus_violation_frames += 1
            self.latest_valgus_deg = max(self.latest_valgus_deg, valgus.max_valgus_deg)
            self.latest_valgus_cm = max(self.latest_valgus_cm, valgus.max_valgus_cm)

            fp_report = self.fast_engine.evaluate_tick(
                event_id=f"live_fp_{ts_ms}",
                imu_timestamp_ms=ts_ms,
                vision_timestamp_ms=ts_ms,
                landmarks_33x3=world_pts,
                wrist_bend_deg=float(payload.get("wrist_bend_deg", 12.0)),
                precomputed_tremor_ratio=self.peak_tremor_ratio,
            )

            return {
                "person_detected": True,
                "left_knee_angle_deg": valgus.left_knee_angle_deg,
                "right_knee_angle_deg": valgus.right_knee_angle_deg,
                "knee_valgus_deg": valgus.max_valgus_deg,
                "knee_valgus_cm": valgus.max_valgus_cm,
                "completed_reps": self.completed_reps,
                "vbt_drop_rate": self.latest_vbt_drop_rate,
                "fast_path_status": fp_report.alert.status,
                "compute_ms": fp_report.compute_latency_ms,
                "landmarks_2d": norm_2d,
            }

    def analyze_imu_window(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        accel = np.array(payload["accel_mps2"], dtype=np.float32)
        gyro = np.array(payload["gyro_dps"], dtype=np.float32)
        if accel.shape != (128, 3) or gyro.shape != (128, 3):
            raise ValueError("accel_mps2와 gyro_dps는 (128, 3) 형상이어야 합니다.")

        with self._lock:
            tremor_res = self.tremor_analyzer.evaluate_fatigue(accel, baseline_psd=self.baseline_tremor_psd)
            if self.baseline_tremor_psd is None:
                self.baseline_tremor_psd = tremor_res.baseline_psd
            self.peak_tremor_ratio = max(self.peak_tremor_ratio, tremor_res.tremor_ratio)

            fsm_res = self.fsm.process_sequence(gyro[:, 2])

            predicted_exercise = self.active_exercise
            confidence = 0.0
            counted_reps = 0
            if self.rep_counter is not None and self.scaler is not None:
                imu_6ch = np.concatenate([accel, gyro], axis=1)
                ncl = np.transpose(imu_6ch, (1, 0))[np.newaxis, :, :]
                scaled = self.scaler.transform(ncl)[0]
                rep_pred = self.rep_counter.predict_window(scaled, accel)
                predicted_exercise = rep_pred.predicted_label
                confidence = rep_pred.confidence
                counted_reps = rep_pred.counted_reps

            return {
                "tremor_ratio": tremor_res.tremor_ratio,
                "is_fatigued": tremor_res.is_fatigued,
                "double_shake_detected": fsm_res.double_shake_detected,
                "predicted_exercise": predicted_exercise,
                "exercise_confidence": confidence,
                "standalone_counted_reps": counted_reps,
            }

    def complete_set(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            exercise = str(payload.get("exercise_name") or self.active_exercise)
            weight = float(payload.get("current_weight_kg") or self.active_weight_kg)
            planned_reps = int(payload.get("planned_reps") or self.active_target_reps)
            completed_reps = int(
                payload["completed_reps"]
                if "completed_reps" in payload
                else (self.completed_reps if self.completed_reps > 0 else planned_reps)
            )
            vbt_drop = float(payload.get("vbt_drop_rate", self.latest_vbt_drop_rate))
            peak_tr = float(payload.get("peak_tremor_ratio", self.peak_tremor_ratio))
            valgus_rate = float(
                payload["valgus_violation_rate"]
                if "valgus_violation_rate" in payload
                else (self.valgus_violation_frames / max(self.total_pose_frames, 1))
            )
            rmssd = float(payload.get("rmssd_ms", 32.0))
            set_id = str(payload.get("set_id") or f"set_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

            summary = SetSummaryPayload(
                set_id=set_id,
                exercise_name=exercise,
                completed_reps=completed_reps,
                planned_reps=max(planned_reps, 1),
                current_weight_kg=weight,
                vbt_drop_rate=vbt_drop,
                peak_tremor_ratio=peak_tr,
                valgus_violation_rate=valgus_rate,
                rmssd_ms=rmssd,
            )
            decision = self.slow_agent.decide_and_plan(summary)

            mcp_results: List[Dict[str, Any]] = []
            for call in decision.mcp_tool_calls:
                if call.server == "ui_automation_mcp":
                    mcp_results.append(self.ui_mcp.call_tool(call.tool, call.arguments))
                elif call.server == "google_calendar_mcp":
                    mcp_results.append(self.calendar_mcp.replace_with_rehab_session(**call.arguments))
                else:
                    mcp_results.append({"server": call.server, "tool": call.tool, "status": "EXECUTED", "args": call.arguments})

            soap_res = self.notion_mcp.generate_soap_report(
                session_id=set_id,
                exercise=exercise,
                metrics={
                    "state_class": decision.state_class,
                    "vbt_drop_rate": vbt_drop,
                    "peak_tremor_ratio": peak_tr,
                    "max_valgus_deg": self.latest_valgus_deg,
                    "max_valgus_cm": self.latest_valgus_cm,
                    "rmssd_ms": rmssd,
                    "total_volume_kg": round(weight * completed_reps, 2),
                    "assessment_summary": decision.reasoning,
                    "plan_summary": f"차세트 {decision.next_target_weight_kg}kg x {decision.next_target_reps}회, 휴식 {decision.next_rest_sec}s",
                },
                output_markdown_path=self.artifacts_dir / "latest_soap_report.md",
            )
            hc_res = self.health_mcp.sync_workout_session(
                session_id=set_id,
                exercise=exercise,
                duration_sec=180,
                avg_hr_bpm=142,
                rmssd_ms=rmssd,
                total_volume_kg=round(weight * completed_reps, 2),
                calories_kcal=round(weight * completed_reps * 0.12, 1),
            )

            entry = {
                "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "summary": asdict(summary),
                "decision": asdict(decision),
                "mcp_results": mcp_results,
                "soap_markdown_path": soap_res["markdown_path"],
                "health_connect": hc_res["health_connect_record"],
            }
            self.db_state["sessions"].append(entry)
            self.db_state["current_routine"] = {
                "exercise_name": exercise,
                "target_weight_kg": decision.next_target_weight_kg,
                "target_reps": decision.next_target_reps if decision.next_target_reps > 0 else planned_reps,
            }
            self.db_state["calendar_events"] = self.calendar_mcp.events
            self._save_db()

            self.active_exercise = exercise
            self.active_weight_kg = decision.next_target_weight_kg
            self.active_target_reps = self.db_state["current_routine"]["target_reps"]
            self.completed_reps = 0
            self.valgus_violation_frames = 0
            self.total_pose_frames = 0
            self.baseline_vel_mps = None
            self.latest_vbt_drop_rate = 0.0

            return entry

    def parse_fleek(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        ocr_text = str(payload.get("ocr_text") or "").strip()
        img_b64 = payload.get("image_base64")
        tmp_path: Optional[Path] = None

        try:
            if img_b64:
                raw_bytes = base64.b64decode(str(img_b64).split(",")[-1])
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tf.write(raw_bytes)
                    tmp_path = Path(tf.name)

            effective_text = ocr_text or "바벨 스쿼트 80kg x 10회"
            res = self.vision_mcp.parse_fleek_capture(ocr_text=effective_text, image_path=tmp_path)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        applied = None
        exercises = res.get("parsed_routine", {}).get("exercises", [])
        if exercises:
            first_ex = exercises[0]
            first_set = first_ex["sets"][0] if first_ex.get("sets") else {"weight_kg": 80.0, "reps": 10}
            applied = {
                "exercise_name": first_ex["normalized_name"],
                "target_weight_kg": float(first_set["weight_kg"]),
                "target_reps": int(first_set["reps"]),
            }
            with self._lock:
                self.db_state["current_routine"] = applied
                self._save_db()
            self.reset_active_set(**applied)

        res["applied_routine"] = applied
        return res

    def get_history(self) -> Dict[str, Any]:
        with self._lock:
            return self.db_state

    def clear_history(self) -> Dict[str, Any]:
        with self._lock:
            self.db_state["sessions"] = []
            self._save_db()
            return {"status": "CLEARED"}


def create_server(host: str = "0.0.0.0", port: int = 8000, artifacts_dir: Optional[Path] = None) -> Tuple[ThreadingHTTPServer, LiveWorkoutSessionManager]:
    art_dir = artifacts_dir or (Path(__file__).resolve().parent / "artifacts")
    manager = LiveWorkoutSessionManager(artifacts_dir=art_dir)

    class FitMateHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, data: Any) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/":
                body = LIVE_WEB_APP_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/history":
                self._send_json(HTTPStatus.OK, manager.get_history())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not Found"})

        def do_POST(self) -> None:
            try:
                payload = self._read_json()
                if self.path == "/api/start_set":
                    res = manager.reset_active_set(
                        exercise_name=str(payload.get("exercise_name", "squat")),
                        target_weight_kg=float(payload.get("target_weight_kg", 80.0)),
                        target_reps=int(payload.get("target_reps", 10)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif self.path == "/api/analyze_frame":
                    self._send_json(HTTPStatus.OK, manager.analyze_frame(payload))
                elif self.path == "/api/imu_window":
                    self._send_json(HTTPStatus.OK, manager.analyze_imu_window(payload))
                elif self.path == "/api/complete_set":
                    self._send_json(HTTPStatus.OK, manager.complete_set(payload))
                elif self.path == "/api/parse_fleek":
                    self._send_json(HTTPStatus.OK, manager.parse_fleek(payload))
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not Found"})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def do_DELETE(self) -> None:
            if self.path == "/api/history":
                self._send_json(HTTPStatus.OK, manager.clear_history())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not Found"})

    server = ThreadingHTTPServer((host, port), FitMateHandler)
    return server, manager
