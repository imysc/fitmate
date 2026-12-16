"""
128-Point RFFT 기반 8~12Hz 생리적 미세 떨림(Physiological Tremor) 분석 모듈.

왜 8~12Hz 주파수 대역의 파워 스펙트럼 밀도(PSD) 비율을 사용하는가?
- 근육의 동적 운동 주기는 0.2~4.0Hz에 집중되지만, 근피로가 임계치에 달해 운동 단위(Motor Unit)
  동기화가 깨지면 8~12Hz 대역의 생리적 미세 진전이 급격히 증가함.
- 카메라 비전으로는 포착되지 않는 이 미세 진전을 워치 50Hz 가속도계로 검출해
  무개입 자율 감량(Autonomous Deload)의 핵심 생체 트리거로 활용함.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class TremorResult:
    """128-pt FFT 근육 떨림 분석 결과."""

    baseline_psd: float
    current_psd: float
    tremor_ratio: float
    is_fatigued: bool
    peak_tremor_freq_hz: float


class TremorAnalyzer:
    """50Hz 3축 가속도 윈도우(128 샘플)에서 8~12Hz 떨림 비율({{ tremor_ratio }})을 계산한다."""

    def __init__(
        self,
        fs_hz: float = 50.0,
        n_fft: int = 128,
        band_low_hz: float = 8.0,
        band_high_hz: float = 12.0,
        fatigue_ratio_threshold: float = 2.0,
    ) -> None:
        if n_fft <= 0 or fs_hz <= 0:
            raise ValueError("fs_hz와 n_fft는 양수여야 합니다.")
        if not (0.0 < band_low_hz < band_high_hz <= fs_hz / 2.0):
            raise ValueError("떨림 분석 대역이 나이퀴스트 한계를 벗어났습니다.")

        self.fs_hz = fs_hz
        self.n_fft = n_fft
        self.band_low_hz = band_low_hz
        self.band_high_hz = band_high_hz
        self.fatigue_ratio_threshold = fatigue_ratio_threshold

        self._window = np.hanning(self.n_fft).astype(np.float64)
        self._freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / self.fs_hz)
        self._band_mask = (self._freqs >= self.band_low_hz) & (self._freqs <= self.band_high_hz)
        self._df = self.fs_hz / self.n_fft

    def compute_tremor_psd(self, accel_window: np.ndarray) -> tuple[float, float]:
        """
        (128, 3) 3축 가속도에서 SVM을 구하고 8~12Hz 대역 통합 PSD 및 피크 주파수를 반환한다.

        왜 DC 오프셋 제거 후 Hanning Window를 곱하는가?
        - 중력(약 9.81 m/s^2) DC 성분이 남아있으면 사각 창 스펙트럼 누설(Spectral Leakage)로 인해
          고주파 대역 PSD가 오염되기 때문.
        """
        if accel_window.shape != (self.n_fft, 3):
            raise ValueError(f"accel_window는 ({self.n_fft}, 3) 형상이어야 합니다: {accel_window.shape}")

        svm = np.linalg.norm(accel_window.astype(np.float64), axis=1)
        svm_ac = svm - np.mean(svm)
        windowed = svm_ac * self._window

        fft_vals = np.fft.rfft(windowed, n=self.n_fft)
        # 단측(One-sided) PSD 정규화: 창 함수 에너지 보정 포함
        psd = (np.abs(fft_vals) ** 2) / (self.fs_hz * np.sum(self._window**2))
        if len(psd) > 2:
            psd[1:-1] *= 2.0

        band_psd = psd[self._band_mask]
        band_freqs = self._freqs[self._band_mask]
        band_power = float(np.sum(band_psd) * self._df)
        peak_freq = float(band_freqs[int(np.argmax(band_psd))]) if band_psd.size > 0 else 0.0
        return band_power, peak_freq

    def evaluate_fatigue(
        self,
        accel_window: np.ndarray,
        baseline_psd: Optional[float] = None,
    ) -> TremorResult:
        """세트 초반 기준치(baseline_psd) 대비 현재 윈도우의 떨림 비율({{ tremor_ratio }})을 판정한다."""
        current_psd, peak_freq = self.compute_tremor_psd(accel_window)
        ref_psd = current_psd if baseline_psd is None else float(baseline_psd)
        tremor_ratio = current_psd / max(ref_psd, 1e-8)
        is_fatigued = tremor_ratio >= self.fatigue_ratio_threshold

        return TremorResult(
            baseline_psd=round(ref_psd, 6),
            current_psd=round(current_psd, 6),
            tremor_ratio=round(tremor_ratio, 4),
            is_fatigued=bool(is_fatigued),
            peak_tremor_freq_hz=round(peak_freq, 3),
        )
