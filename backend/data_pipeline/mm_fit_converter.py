"""
공개 MM-Fit 원본 데이터셋(*_sw_l_acc.npy, *_sw_l_gyr.npy, *_labels.csv)을
FitMate 1D-CNN 학습 규격(50Hz, 128샘플, 6축 IMU .npy 세트)으로 변환하는 모듈.

왜 타임스탬프 기반 50Hz 재샘플링 및 선형 보간을 수행하는가?
- MM-Fit 원본 스마트워치 가속도계와 자이로스코프는 비동기 주기(예: ~100Hz, 미세 지터 포함)로
  기록되므로, Wear OS 50Hz(20ms) 고정 윈도우(128샘플)와 FFT 주파수 해상도(50/128Hz)를
  일치시키기 위해 공통 50Hz 시간축으로 보간 정렬해야 함.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


ACTIVITY_TO_CLASS_ID: Dict[str, int] = {
    "non_exercise": 0,
    "non_exercise_shake": 0,
    "idle": 0,
    "squat": 1,
    "squats": 1,
    "bench_press": 2,
    "pushups": 2,
    "deadlift": 3,
    "deadlifts": 3,
    "dumbbell_rows": 3,
    "bicep_curl": 4,
    "bicep_curls": 4,
    "dumbbell_shoulder_press": 4,
}


@dataclass
class ConversionSummary:
    """MM-Fit 원시 데이터 -> FitMate .npy 변환 요약."""

    raw_dir: str
    output_dir: str
    subjects_processed: List[str]
    total_windows: int
    class_counts: Dict[int, int]
    output_files: List[str]


def _extract_time_and_xyz(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    MM-Fit 4열([t_ms, x, y, z]) 또는 5열([frame, t_ms, x, y, z]) 배열에서
    타임스탬프(ms)와 3축 신호를 분리한다.
    """
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"지원하지 않는 센서 배열 형상입니다: {arr.shape}")
    if arr.shape[1] >= 5:
        t_ms = arr[:, 1].astype(np.float64)
        xyz = arr[:, 2:5].astype(np.float32)
    else:
        t_ms = arr[:, 0].astype(np.float64)
        xyz = arr[:, 1:4].astype(np.float32)

    # 단조 증가 정렬 및 중복 타임스탬프 제거
    order = np.argsort(t_ms)
    t_ms = t_ms[order]
    xyz = xyz[order]
    _, uniq_idx = np.unique(t_ms, return_index=True)
    return t_ms[uniq_idx], xyz[uniq_idx]


def _resample_to_50hz(
    acc_t_ms: np.ndarray,
    acc_xyz: np.ndarray,
    gyr_t_ms: np.ndarray,
    gyr_xyz: np.ndarray,
    target_fs_hz: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """가속도·자이로 3축 시계열을 교집합 시간 구간의 등간격 50Hz 격자로 정렬한다."""
    start_ms = max(float(acc_t_ms[0]), float(gyr_t_ms[0]))
    end_ms = min(float(acc_t_ms[-1]), float(gyr_t_ms[-1]))
    step_ms = 1000.0 / target_fs_hz
    if end_ms <= start_ms + step_ms * 128:
        raise ValueError("가속도와 자이로 공통 구간이 128샘플(2.56초)보다 짧습니다.")

    grid_t = np.arange(start_ms, end_ms, step_ms, dtype=np.float64)
    imu_6ch = np.zeros((len(grid_t), 6), dtype=np.float32)

    for axis in range(3):
        imu_6ch[:, axis] = np.interp(grid_t, acc_t_ms, acc_xyz[:, axis]).astype(np.float32)
        imu_6ch[:, 3 + axis] = np.interp(grid_t, gyr_t_ms, gyr_xyz[:, axis]).astype(np.float32)

    return grid_t, imu_6ch


class MmFitRawConverter:
    """MM-Fit 원시 서브디렉토리 트리를 FitMate 표준 .npy 데이터셋으로 변환한다."""

    def __init__(self, window_size: int = 128, target_fs_hz: float = 50.0) -> None:
        self.window_size = window_size
        self.target_fs_hz = target_fs_hz

    def convert(self, raw_root_dir: Path, output_dir: Path) -> ConversionSummary:
        raw_root = Path(raw_root_dir)
        out_dir = Path(output_dir)
        if not raw_root.exists():
            raise FileNotFoundError(f"MM-Fit 원본 디렉토리를 찾을 수 없습니다: {raw_root}")

        subject_dirs = sorted([d for d in raw_root.iterdir() if d.is_dir()])
        if not subject_dirs:
            raise ValueError(f"피험자 서브디렉토리가 없습니다: {raw_root}")

        all_windows: List[np.ndarray] = []
        all_labels: List[int] = []
        all_reps: List[int] = []
        all_subjects: List[str] = []
        processed_subjects: List[str] = []

        for subj_dir in subject_dirs:
            acc_files = sorted(subj_dir.glob("*_sw_*_acc.npy"))
            gyr_files = sorted(subj_dir.glob("*_sw_*_gyr.npy"))
            lbl_files = sorted(subj_dir.glob("*_labels.csv"))
            if not (acc_files and gyr_files and lbl_files):
                continue

            acc_t, acc_xyz = _extract_time_and_xyz(np.load(acc_files[0]))
            gyr_t, gyr_xyz = _extract_time_and_xyz(np.load(gyr_files[0]))
            grid_t, imu_6ch = _resample_to_50hz(acc_t, acc_xyz, gyr_t, gyr_xyz, self.target_fs_hz)

            with lbl_files[0].open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    act_raw = str(row["activity"]).strip().lower()
                    if act_raw not in ACTIVITY_TO_CLASS_ID:
                        continue
                    cls_id = ACTIVITY_TO_CLASS_ID[act_raw]
                    t0_ms = float(row["start_ms"])
                    t1_ms = float(row["end_ms"])
                    total_reps = int(row["reps"])

                    idx_start = int(np.searchsorted(grid_t, t0_ms, side="left"))
                    idx_end = int(np.searchsorted(grid_t, t1_ms, side="right"))
                    span = imu_6ch[idx_start:idx_end]
                    if len(span) < self.window_size:
                        continue

                    # 구간 내 128-샘플 슬라이딩 윈도우 분할 및 반복 횟수 비례 배분
                    n_chunks = len(span) // self.window_size
                    reps_per_chunk = int(round(total_reps / max(n_chunks, 1))) if cls_id != 0 else 0
                    for c in range(n_chunks):
                        chunk = span[c * self.window_size : (c + 1) * self.window_size]
                        all_windows.append(chunk)
                        all_labels.append(cls_id)
                        all_reps.append(reps_per_chunk)
                        all_subjects.append(subj_dir.name)

            processed_subjects.append(subj_dir.name)

        if not all_windows:
            raise RuntimeError(f"변환 가능한 유효 세그먼트를 추출하지 못했습니다: {raw_root}")

        out_dir.mkdir(parents=True, exist_ok=True)
        win_arr = np.stack(all_windows, axis=0).astype(np.float32)
        lbl_arr = np.array(all_labels, dtype=np.int64)
        rep_arr = np.array(all_reps, dtype=np.int64)
        sub_arr = np.array(all_subjects, dtype="<U16")

        files = [
            out_dir / "windows.npy",
            out_dir / "labels.npy",
            out_dir / "rep_counts.npy",
            out_dir / "subject_ids.npy",
        ]
        np.save(files[0], win_arr)
        np.save(files[1], lbl_arr)
        np.save(files[2], rep_arr)
        np.save(files[3], sub_arr)

        uniq, cnts = np.unique(lbl_arr, return_counts=True)
        class_counts = {int(k): int(v) for k, v in zip(uniq, cnts)}
        meta_path = out_dir / "conversion_summary.json"
        summary = ConversionSummary(
            raw_dir=str(raw_root),
            output_dir=str(out_dir),
            subjects_processed=processed_subjects,
            total_windows=int(len(win_arr)),
            class_counts=class_counts,
            output_files=[str(p) for p in files],
        )
        meta_path.write_text(json.dumps(summary.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary


def create_sample_mm_fit_raw_tree(raw_root_dir: Path, seed: int = 77) -> Path:
    """
    MM-Fit 원본 파일 구조(100Hz 비동기 *_sw_l_acc.npy, *_sw_l_gyr.npy, *_labels.csv)를
    로컬에 생성해 변환 파이프라인(MmFitRawConverter)과 실파일 로더를 종단간 검증한다.
    """
    rng = np.random.default_rng(seed)
    raw_root = Path(raw_root_dir)
    raw_root.mkdir(parents=True, exist_ok=True)

    activity_names = ["non_exercise", "squats", "bench_press", "deadlifts", "bicep_curls"]
    fs_raw = 100.0  # MM-Fit 스마트워치 100Hz 원시 샘플링 모사
    seg_sec = 2.56
    n_seg_samples = int(round(seg_sec * fs_raw))  # 256샘플 @ 100Hz -> 128샘플 @ 50Hz

    for s_idx in range(1, 4):
        subj_id = f"w{s_idx:02d}"
        subj_dir = raw_root / subj_id
        subj_dir.mkdir(parents=True, exist_ok=True)

        acc_chunks: List[np.ndarray] = []
        gyr_chunks: List[np.ndarray] = []
        csv_rows: List[Dict[str, object]] = []
        cursor_ms = 0.0

        for act_name in activity_names:
            for _ in range(50):  # 피험자당 클래스당 50세그먼트 -> 총 750세그먼트
                t_local = np.arange(n_seg_samples, dtype=np.float64) / fs_raw
                t_acc_ms = cursor_ms + t_local * 1000.0
                # 실제 워치 센서처럼 자이로 타임스탬프에 3ms 미세 오프셋 부여
                t_gyr_ms = t_acc_ms + 3.0

                if act_name == "non_exercise":
                    reps = 0
                    freq = rng.uniform(2.8, 4.6)
                    ax = 2.6 * np.sin(2 * np.pi * freq * t_local)
                    ay = 2.2 * np.cos(2 * np.pi * freq * 1.1 * t_local)
                    az = 9.81 + 1.4 * np.sin(2 * np.pi * freq * 0.8 * t_local)
                    gx = 140.0 * np.sin(2 * np.pi * freq * t_local)
                    gy = 140.0 * np.cos(2 * np.pi * freq * t_local)
                    gz = 190.0 * np.sin(2 * np.pi * freq * 1.2 * t_local)
                else:
                    reps = int(rng.choice([2, 3]))
                    usable = seg_sec - 0.32
                    freq = (reps / usable) * rng.uniform(0.96, 1.02)
                    ts = t_local - 0.16
                    mask = (ts >= 0.0) & (ts <= reps / freq)
                    taper = np.ones_like(t_local)
                    taper[:8] = np.linspace(0.0, 1.0, 8)
                    taper[-8:] = np.linspace(1.0, 0.0, 8)
                    pulse = np.where(mask, -np.cos(2 * np.pi * freq * ts) + 0.16 * np.sin(4 * np.pi * freq * ts), 0.0) * taper

                    if act_name == "squats":
                        ax = 0.7 + 0.6 * pulse
                        ay = -1.1 + 0.5 * np.cos(2 * np.pi * freq * ts) * mask
                        az = 9.75 + 3.8 * pulse
                        gx, gy, gz = 18.0 * pulse, 20.0 * pulse, 12.0 * pulse
                    elif act_name == "bench_press":
                        ax = -3.1 + 1.2 * pulse
                        ay = 6.5 + 3.4 * pulse
                        az = 6.6 + 2.3 * pulse
                        gx, gy, gz = 45.0 * pulse, 30.0 * pulse, 36.0 * pulse
                    elif act_name == "deadlifts":
                        ax = -8.9 - 4.1 * pulse
                        ay = 2.6 + 1.1 * pulse
                        az = 3.1 + 1.2 * pulse
                        gx, gy, gz = 28.0 * pulse, 52.0 * pulse, 20.0 * pulse
                    else:  # bicep_curls
                        theta = np.where(mask, 0.9 * (1.0 - np.cos(2 * np.pi * freq * ts)), 0.0)
                        omega = np.where(mask, 0.9 * (2 * np.pi * freq) * np.sin(2 * np.pi * freq * ts) * (180.0 / np.pi), 0.0)
                        mag = 9.81 + 3.5 * pulse
                        ax = mag * (-np.cos(theta))
                        ay = 1.2 + 0.5 * pulse
                        az = mag * np.sin(theta)
                        gx, gy, gz = 35.0 * pulse, omega, 38.0 * pulse

                acc_noise = rng.normal(0.0, 0.18, size=(n_seg_samples, 3))
                gyr_noise = rng.normal(0.0, 4.0, size=(n_seg_samples, 3))
                acc_mat = np.column_stack([t_acc_ms, ax + acc_noise[:, 0], ay + acc_noise[:, 1], az + acc_noise[:, 2]])
                gyr_mat = np.column_stack([t_gyr_ms, gx + gyr_noise[:, 0], gy + gyr_noise[:, 1], gz + gyr_noise[:, 2]])

                acc_chunks.append(acc_mat)
                gyr_chunks.append(gyr_mat)
                csv_rows.append(
                    {
                        "start_ms": round(cursor_ms, 2),
                        "end_ms": round(cursor_ms + (n_seg_samples - 1) * (1000.0 / fs_raw), 2),
                        "reps": reps,
                        "activity": act_name,
                    }
                )
                cursor_ms += n_seg_samples * (1000.0 / fs_raw)

        np.save(subj_dir / f"{subj_id}_sw_l_acc.npy", np.vstack(acc_chunks).astype(np.float64))
        np.save(subj_dir / f"{subj_id}_sw_l_gyr.npy", np.vstack(gyr_chunks).astype(np.float64))
        with (subj_dir / f"{subj_id}_labels.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["start_ms", "end_ms", "reps", "activity"])
            writer.writeheader()
            writer.writerows(csv_rows)

    return raw_root
