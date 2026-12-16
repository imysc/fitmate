"""
Galaxy Watch 7 실측 50Hz IMU CSV 로그를 Multi-Task 1D-CNN 학습용 .npy 데이터셋으로 변환하는 임포터.

왜 별도 임포터와 ADB 자동 추출 기능을 제공하는가?
- 사용자가 Galaxy Watch 7에서 [실데이터 녹화] 버튼으로 수집한 본인 팔 길이·착용 위치·센서 노이즈가 반영된
  CSV 파일을 data/watch_real_raw/로 회수하고, 128샘플 슬라이딩 윈도우(stride=64)로 변환해
  기존 데이터셋과 결합·재학습할 수 있도록 원스톱 파이프라인을 제공하기 위함.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.data_pipeline.preprocessing import compute_filtered_svm
from scipy.signal import find_peaks


def pull_watch_logs_via_adb(
    raw_dir: Path,
    adb_path: str = r"C:\CookAndroid\SDK\platform-tools\adb.exe",
) -> List[str]:
    """연결된 스마트폰/워치의 앱 내부 저장소(watch_imu_logs/)에서 실측 CSV 파일을 회수한다."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    pulled: List[str] = []
    if not Path(adb_path).exists():
        return pulled

    res = subprocess.run([adb_path, "devices"], capture_output=True, text=True, check=False)
    serials = [
        line.split()[0]
        for line in res.stdout.splitlines()[1:]
        if line.strip() and "\tdevice" in line
    ]
    for serial in serials:
        ls_cmd = [
            adb_path, "-s", serial, "shell",
            "run-as com.fitmate.mobile ls files/watch_imu_logs 2>/dev/null",
        ]
        ls_res = subprocess.run(ls_cmd, capture_output=True, text=True, check=False)
        for fname in ls_res.stdout.splitlines():
            fname = fname.strip()
            if not fname.endswith(".csv"):
                continue
            cat_cmd = [
                adb_path, "-s", serial, "shell",
                f"run-as com.fitmate.mobile cat files/watch_imu_logs/{fname}",
            ]
            cat_res = subprocess.run(cat_cmd, capture_output=True, text=True, check=False)
            if cat_res.returncode == 0 and cat_res.stdout.strip():
                out_file = raw_dir / fname
                out_file.write_text(cat_res.stdout, encoding="utf-8")
                pulled.append(str(out_file))
    return pulled


def _resample_session_to_50hz(
    timestamps_ms: np.ndarray,
    imu_6ch: np.ndarray,
    ex_labels: np.ndarray,
    risk_labels: np.ndarray,
    target_fs_hz: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Galaxy Watch 7 센서가 요청 주기(50Hz)와 다른 실제 주기(예: 100Hz)로 기록되더라도
    타임스탬프 기반 선형 보간으로 정확히 50Hz(20ms 균일 격자) 시계열로 정규화한다.
    """
    if len(timestamps_ms) < 2:
        return imu_6ch, ex_labels, risk_labels

    # 단조 증가 타임스탬프 보정 (동일 ms 중복 행 제거)
    t_rel = timestamps_ms.astype(np.float64) - float(timestamps_ms[0])
    _, unique_idx = np.unique(t_rel, return_index=True)
    t_u = t_rel[unique_idx]
    imu_u = imu_6ch[unique_idx]
    ex_u = ex_labels[unique_idx]
    rk_u = risk_labels[unique_idx]

    duration_ms = float(t_u[-1])
    step_ms = 1000.0 / target_fs_hz
    if duration_ms < step_ms * 10:
        return imu_u, ex_u, rk_u

    grid_t = np.arange(0.0, duration_ms + 1e-6, step_ms, dtype=np.float64)
    resampled_imu = np.empty((len(grid_t), 6), dtype=np.float32)
    for ch in range(6):
        resampled_imu[:, ch] = np.interp(grid_t, t_u, imu_u[:, ch]).astype(np.float32)

    nearest_idx = np.clip(np.searchsorted(t_u, grid_t, side="left"), 0, len(t_u) - 1)
    return resampled_imu, ex_u[nearest_idx], rk_u[nearest_idx]


def convert_watch_csvs_to_npy(
    raw_dir: Path,
    output_dir: Path,
    window_size: int = 128,
    stride: int = 64,
    target_fs_hz: float = 50.0,
    subject_id: str = "real_watch_user",
) -> Dict[str, Any]:
    """data/watch_real_raw/*.csv 파일들을 50Hz 정규화 후 (N, 128, 6) 윈도우 + 종목/위험 라벨 .npy로 변환한다."""
    csv_files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    windows: List[np.ndarray] = []
    labels: List[int] = []
    risk_labels: List[int] = []
    rep_counts: List[int] = []
    subject_ids: List[str] = []
    session_ids: List[str] = []

    for csv_path in csv_files:
        rows_ts: List[int] = []
        rows_imu: List[List[float]] = []
        rows_ex: List[int] = []
        rows_risk: List[int] = []

        with csv_path.open("r", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                try:
                    rows_ts.append(int(row["timestamp_ms"]))
                    rows_imu.append([
                        float(row["ax"]), float(row["ay"]), float(row["az"]),
                        float(row["gx"]), float(row["gy"]), float(row["gz"]),
                    ])
                    rows_ex.append(int(row["exercise_label"]))
                    rows_risk.append(int(row.get("risk_label", 0)))
                except (KeyError, ValueError):
                    continue

        if len(rows_imu) < 32:
            continue

        arr, ex_arr, risk_arr = _resample_session_to_50hz(
            np.asarray(rows_ts, dtype=np.int64),
            np.asarray(rows_imu, dtype=np.float32),
            np.asarray(rows_ex, dtype=np.int64),
            np.asarray(rows_risk, dtype=np.int64),
            target_fs_hz=target_fs_hz,
        )
        if len(arr) < window_size:
            continue

        for start in range(0, len(arr) - window_size + 1, stride):
            win = arr[start : start + window_size]
            ex_id = int(np.bincount(ex_arr[start : start + window_size]).argmax())
            risk_id = 0 if ex_id == 0 else int(np.bincount(risk_arr[start : start + window_size]).argmax())

            if ex_id == 0:
                reps = 0
            else:
                filtered = compute_filtered_svm(win[:, :3], fs_hz=target_fs_hz, lowcut_hz=0.2, highcut_hz=4.0)
                peaks, _ = find_peaks(filtered, height=0.40, prominence=1.10, distance=24)
                reps = int(len(peaks))

            windows.append(win)
            labels.append(ex_id)
            risk_labels.append(risk_id)
            rep_counts.append(reps)
            subject_ids.append(subject_id)
            session_ids.append(csv_path.stem)

    summary: Dict[str, Any] = {
        "raw_dir": str(raw_dir),
        "output_dir": str(output_dir),
        "target_fs_hz": target_fs_hz,
        "csv_files_found": len(csv_files),
        "total_windows": len(windows),
    }

    if windows:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "windows.npy", np.stack(windows, axis=0).astype(np.float32))
        np.save(output_dir / "labels.npy", np.asarray(labels, dtype=np.int64))
        np.save(output_dir / "risk_labels.npy", np.asarray(risk_labels, dtype=np.int64))
        np.save(output_dir / "rep_counts.npy", np.asarray(rep_counts, dtype=np.int64))
        np.save(output_dir / "subject_ids.npy", np.asarray(subject_ids))
        np.save(output_dir / "session_ids.npy", np.asarray(session_ids))
        (output_dir / "conversion_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Galaxy Watch 7 실측 IMU CSV 임포터 및 재학습 연동기")
    parser.add_argument("--pull-adb", action="store_true", help="ADB 연결된 기기에서 실측 CSV 자동 회수")
    parser.add_argument("--retrain", action="store_true", help="변환 완료 후 Multi-Task 1D-CNN 즉시 재학습 및 Wear 익스포트")
    args = parser.parse_args()

    raw_dir = ROOT_DIR / "data" / "watch_real_raw"
    out_dir = ROOT_DIR / "data" / "watch_real_converted"

    pulled = pull_watch_logs_via_adb(raw_dir) if args.pull_adb else []
    summary = convert_watch_csvs_to_npy(raw_dir, out_dir)
    summary["pulled_files"] = pulled

    if args.retrain:
        from backend.dl_models.export_wear_weights import export_wear_model
        from backend.dl_models.train_eval import train_and_evaluate

        artifacts_dir = ROOT_DIR / "backend" / "artifacts"
        wear_asset = ROOT_DIR / "mobile_wear" / "wear_os_app" / "src" / "main" / "assets" / "fitmate_1d_cnn_int8.json"
        train_rep = train_and_evaluate(
            artifacts_dir=artifacts_dir,
            mm_fit_dir=ROOT_DIR / "data" / "mm_fit" if (ROOT_DIR / "data" / "mm_fit").exists() else None,
            watch_real_dir=out_dir if out_dir.exists() else None,
        )
        exp_rep = export_wear_model(artifacts_dir=artifacts_dir, wear_asset_path=wear_asset)
        summary["retrain_metrics"] = train_rep["test_metrics"]
        summary["wear_export"] = exp_rep

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
