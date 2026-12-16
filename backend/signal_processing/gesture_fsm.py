"""
손목 2회 털기(|ω_z| >= 400°/s) 노터치 세트 개시 유한 상태 기계(FSM) 모듈.

왜 딥러닝 모델이 아닌 4-상태 FSM으로 제스처를 검출하는가?
- 세트 시작 트리거는 상시 대기(Always-on) 상태에서 워치 CPU 점유율 < 1%로 동작해야 하며,
  단순 충격(1회 피크)과 일반 회전 운동(임계치 미만 지속 회전)을 명확한 시간 창과
  히스테리시스(Hysteresis)로 배제해야 95% 이상의 오작동 없는 신뢰도를 확보할 수 있기 때문.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List

import numpy as np


class FsmState(str, Enum):
    IDLE = "IDLE"
    FIRST_PULSE_ACTIVE = "FIRST_PULSE_ACTIVE"
    WAIT_SECOND_PULSE = "WAIT_SECOND_PULSE"
    COOLDOWN = "COOLDOWN"


@dataclass
class GestureResult:
    """윈도우 또는 시퀀스 단위 손목 2회 털기 제스처 인식 결과."""

    double_shake_detected: bool
    trigger_indices: List[int]
    peak_abs_omega_z_dps: float
    final_state: str


class DoubleShakeFSM:
    """자이로 Z축 각속도(|ω_z| >= 400°/s) 펄스 쌍 검출 유한 상태 기계."""

    def __init__(
        self,
        threshold_dps: float = 400.0,
        valley_dps: float = 180.0,
        min_gap_samples: int = 3,     # 50Hz 기준 60ms 최소 분리 간격
        max_gap_samples: int = 45,    # 50Hz 기준 900ms 이내 두 번째 펄스 허용
        max_pulse_samples: int = 15,  # 50Hz 기준 300ms 초과 지속 회전은 충격이 아님
        cooldown_samples: int = 25,   # 트리거 직후 500ms 재발동 차단
    ) -> None:
        if threshold_dps <= valley_dps:
            raise ValueError("히스테리시스 확보를 위해 threshold_dps는 valley_dps보다 커야 합니다.")
        self.threshold_dps = threshold_dps
        self.valley_dps = valley_dps
        self.min_gap_samples = min_gap_samples
        self.max_gap_samples = max_gap_samples
        self.max_pulse_samples = max_pulse_samples
        self.cooldown_samples = cooldown_samples

        self.reset()

    def reset(self) -> None:
        self.state = FsmState.IDLE
        self._pulse_len = 0
        self._gap_len = 0
        self._cooldown_left = 0

    def step(self, omega_z_dps: float) -> bool:
        """단일 50Hz 샘플(20ms 주기)을 입력받아 세트 개시 트리거 여부를 반환한다."""
        mag = abs(float(omega_z_dps))
        triggered = False

        if self.state == FsmState.IDLE:
            if mag >= self.threshold_dps:
                self.state = FsmState.FIRST_PULSE_ACTIVE
                self._pulse_len = 1

        elif self.state == FsmState.FIRST_PULSE_ACTIVE:
            if mag < self.valley_dps:
                self.state = FsmState.WAIT_SECOND_PULSE
                self._gap_len = 1
            else:
                self._pulse_len += 1
                if self._pulse_len > self.max_pulse_samples:
                    # 임펄스(털기)가 아닌 지속 회전으로 판단해 리셋
                    self.state = FsmState.IDLE
                    self._pulse_len = 0

        elif self.state == FsmState.WAIT_SECOND_PULSE:
            if mag >= self.threshold_dps:
                if self._gap_len >= self.min_gap_samples:
                    triggered = True
                    self.state = FsmState.COOLDOWN
                    self._cooldown_left = self.cooldown_samples
                else:
                    # 첫 번째 펄스의 반동 바운스로 간주해 무시
                    self.state = FsmState.IDLE
            else:
                self._gap_len += 1
                if self._gap_len > self.max_gap_samples:
                    self.state = FsmState.IDLE
                    self._gap_len = 0

        elif self.state == FsmState.COOLDOWN:
            self._cooldown_left -= 1
            if self._cooldown_left <= 0 and mag < self.valley_dps:
                self.state = FsmState.IDLE

        return triggered

    def process_sequence(self, omega_z_series: np.ndarray) -> GestureResult:
        """시계열 자이로 Z축 배열 전체를 순회하며 노터치 세트 개시 발생 위치를 검출한다."""
        if omega_z_series.ndim != 1 or omega_z_series.size == 0:
            raise ValueError("omega_z_series는 비어 있지 않은 1차원 배열이어야 합니다.")

        self.reset()
        triggers: List[int] = []
        for idx, val in enumerate(omega_z_series):
            if self.step(float(val)):
                triggers.append(idx)

        return GestureResult(
            double_shake_detected=len(triggers) > 0,
            trigger_indices=triggers,
            peak_abs_omega_z_dps=round(float(np.max(np.abs(omega_z_series))), 2),
            final_state=self.state.value,
        )
