"""
FitMate 실사용 라이브 코칭 서버 구동 및 종단간 HTTP API 셀프테스트 엔트리포인트.

사용법:
- 실사용 서버 실행: python run_live_fitmate.py
- HTTP API 셀프테스트: python run_live_fitmate.py --self-test
"""

from __future__ import annotations

import argparse
import base64
import json
import socket
import sys
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.live_server import create_server


def _find_available_port(start_port: int = 8000, max_tries: int = 100) -> int:
    for p in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise RuntimeError("가용 포트를 찾지 못했습니다.")


def _make_standing_squat_landmarks(knee_angle_bend_z: float, valgus_dx: float = 0.0) -> list:
    """스쿼트 깊이(z 변위)에 따라 무릎 굴곡각과 골반 높이가 실제로 변하는 33관절 시퀀스를 생성한다."""
    pts = np.zeros((33, 3), dtype=np.float32)
    hip_y = -0.90 + knee_angle_bend_z * 1.1
    pts[23] = [-0.15, hip_y, 0.0]
    pts[25] = [-0.15 + valgus_dx, -0.50, 0.02 + knee_angle_bend_z]
    pts[27] = [-0.15, -0.05, 0.0]

    pts[24] = [0.15, hip_y, 0.0]
    pts[26] = [0.15 - valgus_dx, -0.50, 0.02 + knee_angle_bend_z]
    pts[28] = [0.15, -0.05, 0.0]
    return pts.tolist()


def run_self_test() -> int:
    artifacts_dir = ROOT_DIR / "backend" / "artifacts"
    port = _find_available_port(18000)
    server, _ = create_server(host="127.0.0.1", port=port, artifacts_dir=artifacts_dir)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def _req(method: str, path: str, body: dict | None = None) -> tuple[int, str]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8")

    try:
        st_home, html = _req("GET", "/")
        assert st_home == 200 and "FitMate Live" in html

        st_start, start_raw = _req("POST", "/api/start_set", {"exercise_name": "squat", "target_weight_kg": 100.0, "target_reps": 8})
        assert st_start == 200 and json.loads(start_raw)["status"] == "SET_STARTED"

        # 실제 OpenCV JPEG 프레임으로 pose_landmarker_lite.task 추론 파이프라인 검증
        dummy_img = np.zeros((240, 320, 3), dtype=np.uint8)
        ok_enc, jpg_buf = cv2.imencode(".jpg", dummy_img)
        assert ok_enc
        img_b64 = base64.b64encode(jpg_buf.tobytes()).decode("ascii")
        st_img, img_raw = _req("POST", "/api/analyze_frame", {"image_base64": img_b64, "timestamp_ms": 1000})
        assert st_img == 200 and json.loads(img_raw)["person_detected"] is False

        seq = [
            (0.02, 0.00, 1000),
            (0.32, 0.01, 1600),
            (0.02, 0.00, 2200),
            (0.34, 0.11, 2900),
            (0.02, 0.00, 3700),
        ]
        last_pose_res = {}
        hazard_detected = False
        for bend_z, valgus_dx, ts in seq:
            st_p, p_raw = _req(
                "POST",
                "/api/analyze_frame",
                {"landmarks_33x3": _make_standing_squat_landmarks(bend_z, valgus_dx), "timestamp_ms": ts},
            )
            assert st_p == 200
            last_pose_res = json.loads(p_raw)
            if last_pose_res["fast_path_status"] == "INJURY_STOP":
                hazard_detected = True

        assert last_pose_res["completed_reps"] == 2
        assert hazard_detected is True

        t = np.arange(128) / 50.0
        accel = np.column_stack([0.6 * np.sin(2 * np.pi * 1.1 * t), np.zeros(128), 9.81 + 3.6 * np.sin(2 * np.pi * 1.1 * t)]).tolist()
        gyro = np.zeros((128, 3)).tolist()
        gyro[15][2] = 480.0; gyro[16][2] = 480.0
        gyro[30][2] = -470.0; gyro[31][2] = -470.0
        st_imu, imu_raw = _req("POST", "/api/imu_window", {"accel_mps2": accel, "gyro_dps": gyro})
        imu_res = json.loads(imu_raw)
        assert st_imu == 200 and imu_res["double_shake_detected"] is True

        st_comp, comp_raw = _req("POST", "/api/complete_set", {"exercise_name": "squat", "current_weight_kg": 100.0, "planned_reps": 8})
        comp_res = json.loads(comp_raw)
        assert st_comp == 200 and comp_res["decision"]["state_class"] in {"INJURY_STOP", "AUTONOMOUS_DELOAD", "AUTONOMOUS_OVERLOAD", "NORMAL_MAINTAIN"}

        st_fl, fl_raw = _req("POST", "/api/parse_fleek", {"ocr_text": "데드리프트\n세트 1: 120kg x 5회"})
        fl_res = json.loads(fl_raw)
        assert st_fl == 200 and fl_res["applied_routine"]["exercise_name"] == "deadlift"

        st_hist, hist_raw = _req("GET", "/api/history")
        hist_res = json.loads(hist_raw)
        db_file = artifacts_dir / "workout_history_db.json"
        assert st_hist == 200 and db_file.exists() and len(hist_res["sessions"]) >= 1

        report = {
            "self_test_passed": True,
            "endpoints_verified": ["GET /", "POST /api/start_set", "POST /api/analyze_frame", "POST /api/imu_window", "POST /api/complete_set", "POST /api/parse_fleek", "GET /api/history"],
            "pose_reps_counted": last_pose_res["completed_reps"],
            "fast_path_hazard_triggered": hazard_detected,
            "imu_double_shake_detected": imu_res["double_shake_detected"],
            "complete_set_state": comp_res["decision"]["state_class"],
            "fleek_applied_routine": fl_res["applied_routine"],
            "persisted_db_path": str(db_file),
            "persisted_session_count": len(hist_res["sessions"]),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="FitMate 실사용 라이브 코칭 서버")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--self-test", action="store_true", help="실제 HTTP 요청으로 전 엔드포인트 동작 검증 후 종료")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    port = _find_available_port(args.port)
    server, _ = create_server(host=args.host, port=port)
    print(f"FitMate Live 서버 실행 중: http://127.0.0.1:{port} (종료: Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n서버를 종료합니다.")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
