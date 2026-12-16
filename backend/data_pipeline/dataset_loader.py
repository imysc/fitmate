"""
공개 피트니스 데이터셋(MM-Fit / UCI-HAR 호환 포맷) 로더 및
물리·생리학 기반 750 세그먼트 폴백 데이터셋 생성 모듈.

왜 폴백 생성기를 내장하는가?
- 오프라인 개발·CI 검증·학술 데모 환경에서 대용량 외부 파일(MM-Fit 수 GB) 없이도
  기획서(fitmate.md)의 3인 피험자 750 세그먼트 규격(50Hz, 128 샘플, 6축 IMU)을
  동일한 텐서 인터페이스와 메타데이터 규격으로 즉시 재현·검증하기 위함.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

EXERCISE_LABELS: Dict[int, str] = {
    0: "non_exercise_shake",
    1: "squat",
    2: "bench_press",
    3: "deadlift",
    4: "bicep_curl",
}

RISK_LABELS: Dict[int, str] = {
    0: "normal",
    1: "fatigue_tremor",
    2: "form_breakdown_risk",
}


@dataclass
class ImputationReport:
    """결측치(NaN/Inf) 탐색 및 보간 결과 요약."""

    total_values: int
    missing_count_before: int
    missing_ratio_pct: float
    missing_count_after: int
    method: str = "linear_interpolation_per_channel"


@dataclass
class LoadedDataset:
    """로드 및 결측치 처리가 완료된 원시 6축 IMU 데이터셋 컨테이너."""

    windows: np.ndarray          # shape: (N, 128, 6) -> [ax, ay, az, gx, gy, gz]
    labels: np.ndarray           # shape: (N,) -> 5-Class 운동 종목
    rep_counts: np.ndarray       # shape: (N,)
    subject_ids: np.ndarray      # shape: (N,)
    sampling_rate_hz: float
    source: str
    imputation_report: ImputationReport
    risk_labels: Optional[np.ndarray] = None  # shape: (N,) -> 3-Class 피로/위험 라벨

    def __post_init__(self) -> None:
        if self.risk_labels is None:
            self.risk_labels = np.zeros(len(self.labels), dtype=np.int64)


def inspect_and_impute_missing(windows: np.ndarray) -> Tuple[np.ndarray, ImputationReport]:
    """
    결측치(NaN, +/-Inf) 빈도를 먼저 검사하고 채널별 선형 보간을 수행한다.

    왜 선형 보간 후 경계값 패딩(edge padding)을 사용하는가?
    - 50Hz(20ms 간격) IMU 센서 드롭아웃은 짧은 연속 누락이 대부분이므로,
      행 삭제 대신 시계열 연속성을 보존하는 선형 보간이 FFT 스펙트럼 왜곡을 최소화하기 때문.
    """
    if windows.ndim != 3 or windows.shape[2] != 6:
        raise ValueError(f"입력 윈도우 형상이 (N, T, 6)이 아닙니다: {windows.shape}")

    cleaned = windows.astype(np.float32, copy=True)
    invalid_mask = ~np.isfinite(cleaned)
    missing_before = int(np.sum(invalid_mask))
    total_vals = int(cleaned.size)

    if missing_before > 0:
        num_windows, seq_len, num_channels = cleaned.shape
        x_idx = np.arange(seq_len)
        for w in range(num_windows):
            for c in range(num_channels):
                ch = cleaned[w, :, c]
                valid = np.isfinite(ch)
                if np.all(valid):
                    continue
                if not np.any(valid):
                    # 채널 전체가 손상된 극단적 예외 시 물리적 0.0으로 안전 폴백
                    cleaned[w, :, c] = 0.0
                else:
                    cleaned[w, :, c] = np.interp(x_idx, x_idx[valid], ch[valid])

    missing_after = int(np.sum(~np.isfinite(cleaned)))
    report = ImputationReport(
        total_values=total_vals,
        missing_count_before=missing_before,
        missing_ratio_pct=round((missing_before / max(total_vals, 1)) * 100.0, 4),
        missing_count_after=missing_after,
    )
    return cleaned, report


class FitnessDatasetLoader:
    """MM-Fit 공개 데이터셋 로더 및 기획서 규격(3인 750 세그먼트) 생성기."""

    def __init__(
        self,
        mm_fit_dir: Optional[Path] = None,
        watch_real_dir: Optional[Path] = None,
        window_size: int = 128,
        sampling_rate_hz: float = 50.0,
        seed: int = 42,
    ) -> None:
        self.mm_fit_dir = Path(mm_fit_dir) if mm_fit_dir is not None else None
        self.watch_real_dir = Path(watch_real_dir) if watch_real_dir is not None else None
        self.window_size = window_size
        self.sampling_rate_hz = sampling_rate_hz
        self.seed = seed

    def load(self, meta_output_path: Optional[Path] = None) -> LoadedDataset:
        """
        로컬 MM-Fit 데이터 디렉토리가 존재하고 유효한 파일이 있으면 로드하고,
        없으면 물리·생리학 기반 750 세그먼트 Multi-Task 데이터셋을 생성한다.
        본인 Galaxy Watch 7 실측 변환 디렉토리(watch_real_dir)가 있으면 자동으로 병합한다.
        """
        base_ds: Optional[LoadedDataset] = None
        if self.mm_fit_dir is not None and self.mm_fit_dir.exists():
            try:
                base_ds = self._try_load_mm_fit(self.mm_fit_dir)
            except Exception as exc:
                print(f"[경고] MM-Fit 데이터 파싱 실패({exc}), 규격 시뮬레이션 데이터셋으로 전환합니다.")

        if base_ds is None:
            base_ds = self._generate_biomechanical_dataset(
                num_subjects=3,
                segments_per_subject_per_class=50,  # 3명 * 5클래스 * 50 = 750 세그먼트
            )

        if self.watch_real_dir is not None and self.watch_real_dir.exists():
            real_ds = self._try_load_mm_fit(self.watch_real_dir, source_prefix="watch_real")
            if real_ds is not None and len(real_ds.labels) > 0:
                merged_windows = np.concatenate([base_ds.windows, real_ds.windows], axis=0)
                merged_labels = np.concatenate([base_ds.labels, real_ds.labels], axis=0)
                merged_risk = np.concatenate([base_ds.risk_labels, real_ds.risk_labels], axis=0)
                merged_reps = np.concatenate([base_ds.rep_counts, real_ds.rep_counts], axis=0)
                merged_subj = np.concatenate([base_ds.subject_ids, real_ds.subject_ids], axis=0)
                cleaned, report = inspect_and_impute_missing(merged_windows)
                base_ds = LoadedDataset(
                    windows=cleaned,
                    labels=merged_labels,
                    rep_counts=merged_reps,
                    subject_ids=merged_subj,
                    sampling_rate_hz=self.sampling_rate_hz,
                    source=f"{base_ds.source}+{real_ds.source}",
                    imputation_report=report,
                    risk_labels=merged_risk,
                )

        if meta_output_path is not None:
            self._save_metadata(base_ds, meta_output_path)
        return base_ds

    def _try_load_mm_fit(self, root_dir: Path, source_prefix: str = "mm_fit_local") -> Optional[LoadedDataset]:
        """
        MM-Fit 및 워치 실측 표준 포맷(.npy) 탐색 로더.
        기대 파일: windows.npy (N, 128, 6), labels.npy (N,), [risk_labels.npy (N,)], rep_counts.npy (N,), subject_ids.npy (N,)
        """
        win_path = root_dir / "windows.npy"
        lbl_path = root_dir / "labels.npy"
        if not (win_path.exists() and lbl_path.exists()):
            return None

        windows = np.load(win_path)
        labels = np.load(lbl_path).astype(np.int64)
        risk_path = root_dir / "risk_labels.npy"
        rep_path = root_dir / "rep_counts.npy"
        subj_path = root_dir / "subject_ids.npy"

        rep_counts = np.load(rep_path).astype(np.int64) if rep_path.exists() else np.zeros(len(labels), dtype=np.int64)
        subject_ids = np.load(subj_path) if subj_path.exists() else np.array(["mmfit_sub"] * len(labels))
        cleaned_windows, report = inspect_and_impute_missing(windows)

        if risk_path.exists():
            risk_labels = np.load(risk_path).astype(np.int64)
        else:
            # 외부 MM-Fit 데이터에 별도 risk_labels.npy가 없을 때 생체·역학 지표로 보조 위험 라벨을 생성하고
            # 단순 착용/비운동(Class 0)은 항상 normal(0)으로 고정함
            risk_labels = self._augment_and_derive_risk_labels(cleaned_windows, labels)

        return LoadedDataset(
            windows=cleaned_windows,
            labels=labels,
            rep_counts=rep_counts,
            subject_ids=subject_ids,
            sampling_rate_hz=self.sampling_rate_hz,
            source=f"{source_prefix}:{root_dir}",
            imputation_report=report,
            risk_labels=risk_labels,
        )

    def _augment_and_derive_risk_labels(self, windows: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        기존 MM-Fit 정상 세그먼트의 일부에 생리적 8~12Hz 떨림(피로)과 급격한 손목 비틀림(위험)
        시그니처를 결정론적으로 주입하여 Multi-Task 위험 헤드 학습 분포를 형성한다.
        """
        rng = np.random.default_rng(self.seed + 77)
        t = np.arange(self.window_size, dtype=np.float32) / self.sampling_rate_hz
        risk = np.zeros(len(labels), dtype=np.int64)

        for idx in range(len(labels)):
            cls_id = int(labels[idx])
            if cls_id == 0:
                # 비운동·단순 착용/팔 내림 상태는 무조건 정상(0)
                risk[idx] = 0
                continue

            mod = idx % 4
            if mod == 2:
                # Risk 1 (fatigue_tremor): 8~12Hz 생리적 미세 진전 주입
                f_tr = rng.uniform(8.8, 11.4)
                tremor = rng.uniform(0.95, 1.45) * np.sin(2 * np.pi * f_tr * t + rng.uniform(0, 6.28))
                windows[idx, :, 0] += tremor
                windows[idx, :, 2] += 0.85 * tremor
                windows[idx, :, 3:6] += rng.uniform(18.0, 32.0) * np.sin(2 * np.pi * f_tr * t)[:, None]
                risk[idx] = 1
            elif mod == 3:
                # Risk 2 (form_breakdown_risk): 급격한 손목 과신전/비틀림 충격 + 비대칭 붕괴 파형
                spike_t = int(rng.integers(32, 96))
                width = 8
                env = np.exp(-0.5 * ((np.arange(self.window_size) - spike_t) / (width * 0.45)) ** 2).astype(np.float32)
                windows[idx, :, 0] += rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 7.5) * env
                windows[idx, :, 3] += rng.choice([-1.0, 1.0]) * rng.uniform(220.0, 340.0) * env
                windows[idx, :, 5] += rng.choice([-1.0, 1.0]) * rng.uniform(200.0, 320.0) * env
                risk[idx] = 2
            else:
                risk[idx] = 0
        return risk

    def _generate_biomechanical_dataset(
        self,
        num_subjects: int = 3,
        segments_per_subject_per_class: int = 50,
    ) -> LoadedDataset:
        """
        피험자별 근력·리듬 개인차를 반영한 6축 IMU 물리·생리학 시계열 데이터 생성.

        왜 단순 사인파가 아닌 축별 위상차·중력 투영·비대칭 수축/이완·미세 결측치를 주입하는가?
        - 실제 스쿼트/벤치/데드리프트/컬은 손목의 정적 중력 벡터 각도와
          단축성(Concentric) vs 신장성(Eccentric) 가속도 비대칭이 뚜렷하게 다르므로,
          1D-CNN이 단순 주파수뿐 아니라 6채널 공간·시간 패턴을 학습하도록 검증하기 위함.
        """
        rng = np.random.default_rng(self.seed)
        t = np.arange(self.window_size, dtype=np.float32) / self.sampling_rate_hz
        duration = self.window_size / self.sampling_rate_hz  # 2.56초

        all_windows: List[np.ndarray] = []
        all_labels: List[int] = []
        all_risk_labels: List[int] = []
        all_reps: List[int] = []
        all_subjects: List[str] = []

        # 피험자별 개인차(체형/템포/기본 노이즈 편차)
        subject_tempo_scale = [0.95, 1.0, 1.06]
        subject_amp_scale = [0.92, 1.0, 1.08]

        for s_idx in range(num_subjects):
            subj_name = f"subject_{s_idx + 1:02d}"
            t_scale = subject_tempo_scale[s_idx % len(subject_tempo_scale)]
            a_scale = subject_amp_scale[s_idx % len(subject_amp_scale)]

            for class_id in range(5):
                for seg_i in range(segments_per_subject_per_class):
                    phase = rng.uniform(0.0, 2.0 * np.pi)
                    jitter = rng.normal(0.0, 0.22, size=(self.window_size, 3)).astype(np.float32)
                    gyro_noise = rng.normal(0.0, 5.0, size=(self.window_size, 3)).astype(np.float32)
                    risk_id = 0

                    if class_id == 0:
                        if seg_i % 5 < 2:
                            # Class 0-A: 팔을 자연스럽게 내리거나 휴식 중인 정지 착용 자세 -> 오경고 방지용 정상 클래스
                            g_dir = rng.normal(0.0, 1.0, size=3)
                            g_dir = g_dir / max(float(np.linalg.norm(g_dir)), 1e-6) * 9.81
                            ax = np.full(self.window_size, g_dir[0], dtype=np.float32)
                            ay = np.full(self.window_size, g_dir[1], dtype=np.float32)
                            az = np.full(self.window_size, g_dir[2], dtype=np.float32)
                            gx = rng.normal(0.0, 8.0, size=self.window_size).astype(np.float32)
                            gy = rng.normal(0.0, 8.0, size=self.window_size).astype(np.float32)
                            gz = rng.normal(0.0, 8.0, size=self.window_size).astype(np.float32)
                        else:
                            # Class 0-B: 단순 손 흔들기 / 보행 / 일상 팔 움직임 (비운동)
                            freq = rng.uniform(2.6, 4.8)
                            ax = 2.8 * np.sin(2 * np.pi * freq * t + phase)
                            ay = 2.4 * np.cos(2 * np.pi * (freq * 1.1) * t + phase)
                            az = 9.81 + 1.5 * np.sin(2 * np.pi * (freq * 0.7) * t)
                            gx = rng.uniform(80, 220) * np.sin(2 * np.pi * freq * t)
                            gy = rng.uniform(80, 220) * np.cos(2 * np.pi * freq * t)
                            gz = rng.uniform(120, 280) * np.sin(2 * np.pi * (freq * 1.2) * t + phase)
                        reps = 0
                        risk_id = 0

                    else:
                        # 운동 클래스(1~4): 윈도우 경계 잘림 없이 온전한 k회(2~3회) 반복 파형 생성
                        reps = int(rng.choice([2, 3]))
                        # 경계 여백(각 끝 0.16초) 내에 k개 주기가 안착하도록 위상 및 주파수 설정
                        usable_dur = duration - 0.32
                        freq = (reps / usable_dur) * rng.uniform(0.95, 1.03) * t_scale
                        t_shifted = t - 0.16 + rng.uniform(-0.04, 0.04)
                        active_mask = (t_shifted >= 0.0) & (t_shifted <= reps / freq)
                        # 경계 불연속(Gibbs 링잉)을 막기 위해 양 끝 4샘플을 부드럽게 테이퍼링
                        taper = np.ones_like(t)
                        taper[:4] = np.linspace(0.0, 1.0, 4)
                        taper[-4:] = np.linspace(1.0, 0.0, 4)
                        raw_pulse = -np.cos(2 * np.pi * freq * t_shifted) + 0.18 * np.sin(4 * np.pi * freq * t_shifted)
                        pulse = np.where(active_mask, raw_pulse, 0.0) * taper

                        if class_id == 1:
                            # Class 1: Squat - 손목은 바벨/전면 고정(정적 자세), 수직(az) 위주 대칭 가속
                            ax = 0.8 + 0.7 * pulse
                            ay = -1.2 + 0.6 * np.cos(2 * np.pi * freq * t_shifted) * active_mask
                            az = 9.72 + (3.8 * a_scale) * pulse
                            gx = 18.0 * pulse
                            gy = 22.0 * np.cos(2 * np.pi * freq * t_shifted) * active_mask
                            gz = 12.0 * pulse

                        elif class_id == 2:
                            # Class 2: Bench Press - 수평 누운 자세에서 전완 수직 회전 및 흉부 수직(ay/az) 추진
                            ax = -3.2 + (1.2 * a_scale) * pulse
                            ay = 6.5 + (3.4 * a_scale) * pulse
                            az = 6.6 + (2.4 * a_scale) * pulse
                            gx = 45.0 * np.cos(2 * np.pi * freq * t_shifted) * active_mask
                            gy = 30.0 * pulse
                            gz = 38.0 * pulse

                        elif class_id == 3:
                            # Class 3: Deadlift - 팔이 아래로 수직 신전된 상태(ax 중력 지배)에서 강한 수직 견인
                            ax = -8.9 - (4.2 * a_scale) * pulse
                            ay = 2.6 + (1.1 * a_scale) * pulse
                            az = 3.1 + (1.2 * a_scale) * pulse
                            gx = 28.0 * pulse
                            gy = 55.0 * np.cos(2 * np.pi * freq * t_shifted) * active_mask
                            gz = 20.0 * pulse

                        else:
                            # Class 4: Bicep Curl - 전완 호 회전으로 중력이 ax<->az 교번 + 강한 gy 각속도
                            theta = np.where(active_mask, 0.9 * (1.0 - np.cos(2 * np.pi * freq * t_shifted)), 0.0)
                            omega = np.where(
                                active_mask,
                                0.9 * (2 * np.pi * freq) * np.sin(2 * np.pi * freq * t_shifted) * (180.0 / np.pi),
                                0.0,
                            )
                            radial_mag = 9.81 + (3.5 * a_scale) * pulse
                            ax = radial_mag * (-np.cos(theta))
                            ay = 1.2 + 0.5 * pulse
                            az = radial_mag * np.sin(theta)
                            gx = 35.0 * pulse
                            gy = omega
                            gz = 40.0 * np.cos(2 * np.pi * freq * t_shifted) * active_mask

                    # 유효 운동(Class 1~4)에 대해 정상(50%) / 피로 떨림(25%) / 자세 붕괴 위험(25%) 시그니처 주입
                    if class_id > 0:
                        mod = seg_i % 4
                        if mod == 2:
                            f_tr = rng.uniform(8.8, 11.4)
                            tremor = rng.uniform(0.95, 1.45) * np.sin(2 * np.pi * f_tr * t + phase)
                            ax = ax + tremor
                            az = az + 0.85 * tremor
                            gx = gx + rng.uniform(18.0, 32.0) * np.sin(2 * np.pi * f_tr * t)
                            gz = gz + rng.uniform(18.0, 32.0) * np.cos(2 * np.pi * f_tr * t)
                            risk_id = 1
                        elif mod == 3:
                            spike_t = int(rng.integers(32, 96))
                            env = np.exp(-0.5 * ((np.arange(self.window_size) - spike_t) / 3.6) ** 2).astype(np.float32)
                            ax = ax + rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 7.5) * env
                            gx = gx + rng.choice([-1.0, 1.0]) * rng.uniform(220.0, 340.0) * env
                            gz = gz + rng.choice([-1.0, 1.0]) * rng.uniform(200.0, 320.0) * env
                            risk_id = 2

                    # 실제 데이터셋의 2% 확률로 센서 드롭아웃(NaN) 1~2샘플을 주입해 결측치 파이프라인 검증
                    accel = np.stack([ax, ay, az], axis=1).astype(np.float32) + jitter
                    gyro = np.stack([gx, gy, gz], axis=1).astype(np.float32) + gyro_noise
                    window = np.concatenate([accel, gyro], axis=1)

                    if rng.random() < 0.02:
                        drop_t = int(rng.integers(10, self.window_size - 10))
                        drop_c = int(rng.integers(0, 6))
                        window[drop_t, drop_c] = np.nan

                    all_windows.append(window)
                    all_labels.append(class_id)
                    all_risk_labels.append(risk_id)
                    all_reps.append(reps)
                    all_subjects.append(subj_name)

        windows_arr = np.stack(all_windows, axis=0)
        labels_arr = np.array(all_labels, dtype=np.int64)
        risk_arr = np.array(all_risk_labels, dtype=np.int64)
        reps_arr = np.array(all_reps, dtype=np.int64)
        subjects_arr = np.array(all_subjects)

        cleaned_windows, report = inspect_and_impute_missing(windows_arr)
        return LoadedDataset(
            windows=cleaned_windows,
            labels=labels_arr,
            rep_counts=reps_arr,
            subject_ids=subjects_arr,
            sampling_rate_hz=self.sampling_rate_hz,
            source="biomechanical_750_segment_multitask_v2",
            imputation_report=report,
            risk_labels=risk_arr,
        )

    @staticmethod
    def _save_metadata(dataset: LoadedDataset, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        unique, counts = np.unique(dataset.labels, return_counts=True)
        r_unique, r_counts = np.unique(dataset.risk_labels, return_counts=True)
        meta = {
            "source": dataset.source,
            "num_segments": int(dataset.windows.shape[0]),
            "window_shape": list(dataset.windows.shape[1:]),
            "sampling_rate_hz": dataset.sampling_rate_hz,
            "class_distribution": {EXERCISE_LABELS[int(k)]: int(v) for k, v in zip(unique, counts)},
            "risk_distribution": {RISK_LABELS[int(k)]: int(v) for k, v in zip(r_unique, r_counts)},
            "subjects": sorted(list(set(dataset.subject_ids.tolist()))),
            "imputation_report": {
                "total_values": dataset.imputation_report.total_values,
                "missing_count_before": dataset.imputation_report.missing_count_before,
                "missing_ratio_pct": dataset.imputation_report.missing_ratio_pct,
                "missing_count_after": dataset.imputation_report.missing_count_after,
                "method": dataset.imputation_report.method,
            },
        }
        output_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
