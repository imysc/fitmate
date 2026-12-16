"""
Fast Path(반사 신경 루프: <= 90ms) 실시간 멀티모달 부상 차단 엔진.

왜 Fast Path에서 SLLM 추론을 완전히 배제하는가?
- Gemma-2-2B-IT INT4 추론(약 850ms)을 실시간 루프에 포함하면 부상 위험 동작 발생 후
  세트 강제 중단 골든타임(<= 300ms)을 초과하므로, 기하학적 벡터 연산(무릎 내전)과
  순수 신호처리(128-pt FFT, 손목 꺾임각)만 결합해 <= 90ms 내 즉각 개입하기 위함.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from backend.common.schemas import FastPathAlert
from backend.signal_processing.fft_tremor import TremorAnalyzer
from backend.vision.pose_analyzer import PoseBiomechanicsAnalyzer


@dataclass
class FastPathTelemetryReport:
    """Fast Path 단건 판정 결과 및 동기화/지연시간 예산 리포트."""

    alert: FastPathAlert
    sync_skew_ms: float
    sync_within_budget: bool  # 기기간 센서 동기화 < 10ms
    compute_latency_ms: float
    estimated_e2e_ms: float   # BLE(15ms) + compute_latency_ms + Haptic/Audio 송출(50ms)


class FastPathEngine:
    """워치 50Hz IMU + 스마트폰 30fps 3D 관절 좌표를 융합하는 90ms 부상 차단 엔진."""

    def __init__(
        self,
        pose_analyzer: Optional[PoseBiomechanicsAnalyzer] = None,
        tremor_analyzer: Optional[TremorAnalyzer] = None,
        wrist_bend_threshold_deg: float = 45.0,
        max_sync_skew_ms: float = 10.0,
        ble_transport_budget_ms: float = 15.0,
        haptic_dispatch_budget_ms: float = 50.0,
    ) -> None:
        self.pose_analyzer = pose_analyzer or PoseBiomechanicsAnalyzer()
        self.tremor_analyzer = tremor_analyzer or TremorAnalyzer()
        self.wrist_bend_threshold_deg = wrist_bend_threshold_deg
        self.max_sync_skew_ms = max_sync_skew_ms
        self.ble_transport_budget_ms = ble_transport_budget_ms
        self.haptic_dispatch_budget_ms = haptic_dispatch_budget_ms

    def evaluate_tick(
        self,
        event_id: str,
        imu_timestamp_ms: int,
        vision_timestamp_ms: int,
        landmarks_33x3: np.ndarray,
        wrist_bend_deg: float,
        accel_window_128x3: Optional[np.ndarray] = None,
        baseline_tremor_psd: Optional[float] = None,
        precomputed_tremor_ratio: float = 1.0,
    ) -> FastPathTelemetryReport:
        """
        기기간 타임스탬프 오차를 검증하고 3D 관절 이탈·손목 꺾임·미세 떨림을 통합 판정한다.
        """
        t_start = time.perf_counter()

        sync_skew_ms = float(abs(imu_timestamp_ms - vision_timestamp_ms))
        sync_ok = sync_skew_ms < self.max_sync_skew_ms

        valgus = self.pose_analyzer.analyze_lower_body(landmarks_33x3)

        if accel_window_128x3 is not None:
            tremor_res = self.tremor_analyzer.evaluate_fatigue(
                accel_window_128x3,
                baseline_psd=baseline_tremor_psd,
            )
            tremor_ratio = tremor_res.tremor_ratio
        else:
            tremor_ratio = float(precomputed_tremor_ratio)

        wrist_hazard = abs(float(wrist_bend_deg)) >= self.wrist_bend_threshold_deg
        is_injury_stop = valgus.is_valgus_hazard or wrist_hazard

        actions = []
        if is_injury_stop:
            reason = (
                f"무릎 내전 이탈({valgus.max_valgus_deg}°, {valgus.max_valgus_cm}cm)"
                if valgus.is_valgus_hazard
                else f"손목 과신전/꺾임({abs(wrist_bend_deg):.1f}°)"
            )
            actions = [
                {"target": "wear_os", "command": "HAPTIC_LONG_WARNING", "duration_ms": 800},
                {"target": "earbuds", "command": "TTS_ALERT", "text": f"급성 부상 위험({reason}). 즉시 세트를 중단하세요."},
            ]

        compute_ms = (time.perf_counter() - t_start) * 1000.0
        estimated_e2e_ms = self.ble_transport_budget_ms + compute_ms + self.haptic_dispatch_budget_ms

        alert = FastPathAlert(
            event_id=event_id,
            timestamp_ms=max(imu_timestamp_ms, vision_timestamp_ms),
            status="INJURY_STOP" if is_injury_stop else "NORMAL",
            knee_valgus_deg=valgus.max_valgus_deg,
            knee_valgus_cm=valgus.max_valgus_cm,
            wrist_bend_deg=round(abs(float(wrist_bend_deg)), 2),
            tremor_ratio=round(tremor_ratio, 4),
            latency_ms=round(estimated_e2e_ms, 3),
            actions=actions,
        )
        alert.validate()

        return FastPathTelemetryReport(
            alert=alert,
            sync_skew_ms=round(sync_skew_ms, 3),
            sync_within_budget=sync_ok,
            compute_latency_ms=round(compute_ms, 4),
            estimated_e2e_ms=round(estimated_e2e_ms, 3),
        )
