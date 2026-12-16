"""
3차 버터워스 대역통과 필터(0.2~4.0Hz) 및
Data Leakage 방지용 선분할 채널 정규화(Strict Split-Before-Scale) 모듈.

왜 반드시 Train/Val/Test 분할을 먼저 수행한 뒤 Scaler를 fitting하는가?
- 전체 데이터셋의 평균/표준편차를 먼저 계산하면 Test/Validation 분포 정보가
  학습 피처 스케일에 누설(Data Leakage)되어 실제 온디바이스 일반화 성능이 과대평가되기 때문.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.signal import butter, filtfilt

from backend.data_pipeline.dataset_loader import LoadedDataset


def apply_butterworth_bandpass(
    signal_data: np.ndarray,
    lowcut_hz: float = 0.2,
    highcut_hz: float = 4.0,
    fs_hz: float = 50.0,
    order: int = 3,
    axis: int = -1,
) -> np.ndarray:
    """
    3차 버터워스 대역통과 필터(0.2~4.0Hz)로 중력 DC 성분과 고주파 떨림을 제거한다.

    왜 filtfilt(Zero-Phase Filtering)를 사용하는가?
    - 일반 lfilter는 위상 지연(Phase Lag)이 발생해 카운팅 피크 시점이 밀리지만,
      전후방 이중 필터링(filtfilt)은 위상 왜곡 없이 128 샘플 윈도우의 피크 위치를 보존하기 때문.
    """
    if signal_data.size == 0:
        raise ValueError("빈 신호 배열에는 버터워스 필터를 적용할 수 없습니다.")
    nyq = 0.5 * fs_hz
    low = lowcut_hz / nyq
    high = highcut_hz / nyq
    if not (0.0 < low < high < 1.0):
        raise ValueError(f"차단 주파수 범위가 나이퀴스트 주파수({nyq}Hz)에 부적합합니다.")

    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal_data, axis=axis).astype(np.float32)


def compute_filtered_svm(
    accel_window: np.ndarray,
    fs_hz: float = 50.0,
    lowcut_hz: float = 0.2,
    highcut_hz: float = 4.0,
) -> np.ndarray:
    """
    3축 가속도(N, 3)에서 합성 벡터 크기(SVM)를 계산한 뒤 중력 성분을 대역통과 필터로 제거한다.

    왜 각 축별 필터링 후 노름(|a|)을 취하지 않고, SVM 산출 후 대역통과 필터를 거는가?
    - 각 축을 먼저 필터링하고 절댓값 노름을 취하면 음/양 반주기가 모두 양수로 접혀(Frequency Doubling)
      1회 반복(Rep)당 피크가 2개로 중복 검출되기 때문. SVM_raw에서 중력 DC를 제거하면 1회당 1피크가 유지됨.
    """
    if accel_window.ndim != 2 or accel_window.shape[1] != 3:
        raise ValueError(f"accel_window는 (T, 3) 형상이어야 합니다: {accel_window.shape}")
    svm_raw = np.linalg.norm(accel_window, axis=1)
    return apply_butterworth_bandpass(svm_raw, lowcut_hz=lowcut_hz, highcut_hz=highcut_hz, fs_hz=fs_hz, order=3, axis=0)


class ChannelStandardScaler:
    """채널별(6축 IMU) 평균·표준편차를 Train 데이터에서만 계산해 정규화하는 스케일러."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None  # shape: (1, 6, 1)
        self.std_: np.ndarray | None = None   # shape: (1, 6, 1)

    def fit(self, x_train_ncl: np.ndarray) -> "ChannelStandardScaler":
        if x_train_ncl.ndim != 3 or x_train_ncl.shape[1] != 6:
            raise ValueError(f"입력이 (N, 6, L) 형상이어야 합니다: {x_train_ncl.shape}")
        self.mean_ = np.mean(x_train_ncl, axis=(0, 2), keepdims=True).astype(np.float32)
        std = np.std(x_train_ncl, axis=(0, 2), keepdims=True).astype(np.float32)
        self.std_ = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return self

    def transform(self, x_ncl: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("ChannelStandardScaler.fit()을 먼저 호출해야 합니다.")
        return ((x_ncl - self.mean_) / self.std_).astype(np.float32)

    def to_dict(self) -> Dict[str, list]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler가 아직 학습되지 않았습니다.")
        return {
            "mean": self.mean_.reshape(-1).tolist(),
            "std": self.std_.reshape(-1).tolist(),
        }


@dataclass
class SplitDatasets:
    """선분할 및 Train 기준 정규화가 완료된 학습/검증/테스트 데이터 컨테이너."""

    x_train: np.ndarray  # (N_train, 6, 128) - 정규화 완료
    y_train: np.ndarray
    reps_train: np.ndarray
    raw_train: np.ndarray  # (N_train, 128, 6) - 필터링/카운팅 원시 단위 보존

    x_val: np.ndarray
    y_val: np.ndarray
    reps_val: np.ndarray
    raw_val: np.ndarray

    x_test: np.ndarray
    y_test: np.ndarray
    reps_test: np.ndarray
    raw_test: np.ndarray

    scaler: ChannelStandardScaler

    risk_train: np.ndarray | None = None
    risk_val: np.ndarray | None = None
    risk_test: np.ndarray | None = None


def strict_train_val_test_split(
    dataset: LoadedDataset,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> SplitDatasets:
    """
    (종목, 위험도) 복합 클래스 비율을 유지하는 층화 분할(Stratified Split)을 먼저 수행한 뒤,
    오직 Train 세트에서만 Scaler를 fit하여 Val/Test를 변환한다.
    """
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio와 val_ratio의 합은 1.0 미만이어야 합니다.")

    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    risk_arr = dataset.risk_labels if dataset.risk_labels is not None else np.zeros(len(dataset.labels), dtype=np.int64)
    strat_keys = dataset.labels * 10 + risk_arr

    for key in np.unique(strat_keys):
        cls_indices = np.where(strat_keys == key)[0]
        rng.shuffle(cls_indices)
        n = len(cls_indices)
        n_train = max(1, int(round(n * train_ratio))) if n >= 3 else max(1, n - 1)
        n_val = int(round(n * val_ratio)) if n >= 3 else 0
        if n_train + n_val >= n and n >= 2:
            n_val = max(0, n - n_train - 1)

        train_idx.extend(cls_indices[:n_train].tolist())
        val_idx.extend(cls_indices[n_train : n_train + n_val].tolist())
        test_idx.extend(cls_indices[n_train + n_val :].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    # PyTorch Conv1d 표준 형상인 (N, Channels=6, Length=128)로 전치
    def _to_ncl(idx: list[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raw = dataset.windows[idx]
        ncl = np.transpose(raw, (0, 2, 1)).astype(np.float32)
        return ncl, dataset.labels[idx], risk_arr[idx], dataset.rep_counts[idx], raw

    tr_ncl, y_tr, r_tr, reps_tr, raw_tr = _to_ncl(train_idx)
    va_ncl, y_va, r_va, reps_va, raw_va = _to_ncl(val_idx)
    te_ncl, y_te, r_te, reps_te, raw_te = _to_ncl(test_idx)

    # Data Leakage 차단을 위해 오직 Train 데이터로만 통계량 산출
    scaler = ChannelStandardScaler().fit(tr_ncl)

    return SplitDatasets(
        x_train=scaler.transform(tr_ncl),
        y_train=y_tr,
        reps_train=reps_tr,
        raw_train=raw_tr,
        x_val=scaler.transform(va_ncl),
        y_val=y_va,
        reps_val=reps_va,
        raw_val=raw_va,
        x_test=scaler.transform(te_ncl),
        y_test=y_te,
        reps_test=reps_te,
        raw_test=raw_te,
        scaler=scaler,
        risk_train=r_tr,
        risk_val=r_va,
        risk_test=r_te,
    )
