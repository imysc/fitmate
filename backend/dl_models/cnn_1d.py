"""
Wear OS 온디바이스 탑재용 초경량 1D-CNN(FitMate1DCNN),
BatchNorm Folding 기반 대칭 INT8 양자화 래퍼(QuantizedFitMate1DCNN),
및 버터워스 피크 검출 결합형 단독 횟수 카운터(StandaloneRepCounter).

왜 PyTorch 기본 동적/정적 백엔드(qnnpack/fbgemm) 외에 명시적 채널별 대칭 INT8 양자화를 구현했는가?
- Windows/Linux/ARM 등 플랫폼별 양자화 백엔드 가용성 편차 없이 가중치를 실제 1바이트(int8)로
  압축(< 250KB)하고, Galaxy Watch 7 NPU/TFLite INT8 이식 시와 동일한 수치 오차를 정확히 검증하기 위함.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

from backend.data_pipeline.dataset_loader import EXERCISE_LABELS, RISK_LABELS
from backend.data_pipeline.preprocessing import compute_filtered_svm


class FitMate1DCNN(nn.Module):
    """
    6축 IMU (Batch, 6, 128) 윈도우에서 운동 종목(5클래스)과 피로/자세 위험(3클래스)을
    단일 경량 백본으로 동시 추론하는 Multi-Task 1D-CNN.
    """

    def __init__(self, in_channels: int = 6, num_classes: int = 5, num_risk_classes: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 24, kernel_size=7, padding=3, bias=True)
        self.bn1 = nn.BatchNorm1d(24)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        self.conv2 = nn.Conv1d(24, 48, kernel_size=5, padding=2, bias=True)
        self.bn2 = nn.BatchNorm1d(48)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        self.conv3 = nn.Conv1d(48, 64, kernel_size=3, padding=1, bias=True)
        self.bn3 = nn.BatchNorm1d(64)
        self.gap = nn.AdaptiveAvgPool1d(1)

        self.dropout = nn.Dropout(p=0.15)
        self.fc = nn.Linear(64, num_classes)
        self.fc_risk = nn.Linear(64, num_risk_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.gap(F.relu(self.bn3(self.conv3(x))))
        return self.dropout(torch.flatten(x, start_dim=1))

    def forward_multitask(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_features(x)
        return self.fc(feat), self.fc_risk(feat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))


def _fold_conv_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    추론 시 Conv1d + BatchNorm1d 연산을 단일 Conv 가중치/편향으로 결합(Folding)한다.
    왜 Folding 후 양자화하는가?
    - BN 파라미터를 별도로 두지 않고 단일 선형 연산으로 합쳐야 INT8 양자화 오차와 모델 크기를 동시에 줄일 수 있음.
    """
    with torch.no_grad():
        w = conv.weight.detach().clone()
        b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels)
        gamma = bn.weight.detach()
        beta = bn.beta if hasattr(bn, "beta") else bn.bias.detach()
        mean = bn.running_mean.detach()
        var = bn.running_var.detach()
        eps = bn.eps

        scale_factor = gamma / torch.sqrt(var + eps)
        w_folded = w * scale_factor.view(-1, 1, 1)
        b_folded = (b - mean) * scale_factor + beta
    return w_folded, b_folded


def _symmetric_int8_quantize_per_channel(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """출력 채널별 최대 절댓값 기반 대칭 INT8(-127~127) 양자화를 수행한다."""
    with torch.no_grad():
        flat = weight.view(weight.shape[0], -1)
        max_abs = torch.max(torch.abs(flat), dim=1).values
        scale = torch.clamp(max_abs / 127.0, min=1e-8).to(torch.float32)

        broadcast_shape = [weight.shape[0]] + [1] * (weight.ndim - 1)
        q_weight = torch.round(weight / scale.view(*broadcast_shape)).clamp(-127, 127).to(torch.int8)
    return q_weight, scale


class QuantizedFitMate1DCNN(nn.Module):
    """
    INT8 가중치(int8 텐서 + 채널 스케일)로 직렬화 및 추론을 수행하는 워치 탑재용 경량 모델.
    """

    def __init__(self, quantized_payload: Dict[str, torch.Tensor]) -> None:
        super().__init__()
        for name, tensor in quantized_payload.items():
            self.register_buffer(name, tensor)

    @classmethod
    def from_fp32_model(cls, fp32_model: FitMate1DCNN) -> "QuantizedFitMate1DCNN":
        fp32_model.eval()
        payload: Dict[str, torch.Tensor] = {}

        for idx, (conv, bn) in enumerate(
            [(fp32_model.conv1, fp32_model.bn1), (fp32_model.conv2, fp32_model.bn2), (fp32_model.conv3, fp32_model.bn3)],
            start=1,
        ):
            w_fold, b_fold = _fold_conv_bn(conv, bn)
            w_int8, scale = _symmetric_int8_quantize_per_channel(w_fold)
            payload[f"conv{idx}_w_int8"] = w_int8
            payload[f"conv{idx}_scale"] = scale
            payload[f"conv{idx}_b"] = b_fold.to(torch.float32)

        fc_w_int8, fc_scale = _symmetric_int8_quantize_per_channel(fp32_model.fc.weight.detach())
        payload["fc_w_int8"] = fc_w_int8
        payload["fc_scale"] = fc_scale
        payload["fc_b"] = fp32_model.fc.bias.detach().to(torch.float32)

        fcr_w_int8, fcr_scale = _symmetric_int8_quantize_per_channel(fp32_model.fc_risk.weight.detach())
        payload["fc_risk_w_int8"] = fcr_w_int8
        payload["fc_risk_scale"] = fcr_scale
        payload["fc_risk_b"] = fp32_model.fc_risk.bias.detach().to(torch.float32)
        return cls(payload)

    def save(self, path: Path) -> float:
        """양자화 텐서만 직렬화 저장하고 실제 파일 크기(KB)를 반환한다."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        return path.stat().st_size / 1024.0

    @classmethod
    def load(cls, path: Path) -> "QuantizedFitMate1DCNN":
        state = torch.load(path, map_location="cpu", weights_only=True)
        return cls(state)

    @staticmethod
    def _dequantize(w_int8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        shape = [w_int8.shape[0]] + [1] * (w_int8.ndim - 1)
        return w_int8.to(torch.float32) * scale.view(*shape)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        w1 = self._dequantize(self.conv1_w_int8, self.conv1_scale)
        x = F.max_pool1d(F.relu(F.conv1d(x, w1, self.conv1_b, padding=3)), kernel_size=2)

        w2 = self._dequantize(self.conv2_w_int8, self.conv2_scale)
        x = F.max_pool1d(F.relu(F.conv1d(x, w2, self.conv2_b, padding=2)), kernel_size=2)

        w3 = self._dequantize(self.conv3_w_int8, self.conv3_scale)
        x = F.adaptive_avg_pool1d(F.relu(F.conv1d(x, w3, self.conv3_b, padding=1)), output_size=1)
        return torch.flatten(x, start_dim=1)

    def forward_multitask(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_features(x)
        w_fc = self._dequantize(self.fc_w_int8, self.fc_scale)
        ex_logits = F.linear(feat, w_fc, self.fc_b)
        if hasattr(self, "fc_risk_w_int8"):
            w_fcr = self._dequantize(self.fc_risk_w_int8, self.fc_risk_scale)
            risk_logits = F.linear(feat, w_fcr, self.fc_risk_b)
        else:
            risk_logits = torch.zeros((feat.shape[0], len(RISK_LABELS)), dtype=torch.float32)
        return ex_logits, risk_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ex_logits, _ = self.forward_multitask(x)
        return ex_logits


@dataclass
class RepCountPrediction:
    """단독 1D-CNN + 버터워스 피크 검출 카운팅 결과."""

    predicted_class_id: int
    predicted_label: str
    confidence: float
    valid_exercise_prob: float
    counted_reps: int
    peak_indices: List[int]


class StandaloneRepCounter:
    """
    워치 단독 모드(카메라 Off)에서 단순 손 흔들기(Class 0)를 배제하고
    유효 운동의 반복 횟수(Rep)를 카운팅하는 하이브리드 추론기.
    """

    def __init__(
        self,
        model: nn.Module,
        fs_hz: float = 50.0,
        valid_prob_threshold: float = 0.50,
        peak_height: float = 0.40,
        peak_prominence: float = 1.10,
        min_rep_distance_samples: int = 24,
    ) -> None:
        self.model = model
        self.model.eval()
        self.fs_hz = fs_hz
        self.valid_prob_threshold = valid_prob_threshold
        self.peak_height = peak_height
        self.peak_prominence = peak_prominence
        self.min_rep_distance_samples = min_rep_distance_samples

    def predict_window(self, scaled_window_ncl: np.ndarray, raw_accel_t3: np.ndarray) -> RepCountPrediction:
        """
        정규화된 (6, 128) 텐서로 운동 종목을 판별하고,
        유효 운동일 때만 3차 버터워스(0.2~4.0Hz) 정제 SVM에서 반복 횟수를 카운팅한다.
        """
        if scaled_window_ncl.shape != (6, 128):
            raise ValueError(f"scaled_window_ncl 형상은 (6, 128)이어야 합니다: {scaled_window_ncl.shape}")
        if raw_accel_t3.shape != (128, 3):
            raise ValueError(f"raw_accel_t3 형상은 (128, 3)이어야 합니다: {raw_accel_t3.shape}")

        with torch.no_grad():
            tensor_in = torch.from_numpy(scaled_window_ncl).unsqueeze(0).to(torch.float32)
            logits = self.model(tensor_in)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_id = int(np.argmax(probs))
        confidence = float(probs[pred_id])
        valid_exercise_prob = float(1.0 - probs[0])

        # Class 0(비운동 손 흔들기)으로 판정되면 가속도 피크가 있어도 카운팅을 원천 차단함
        if pred_id == 0 or valid_exercise_prob < self.valid_prob_threshold:
            return RepCountPrediction(
                predicted_class_id=pred_id,
                predicted_label=EXERCISE_LABELS[pred_id],
                confidence=round(confidence, 4),
                valid_exercise_prob=round(valid_exercise_prob, 4),
                counted_reps=0,
                peak_indices=[],
            )

        filtered_svm = compute_filtered_svm(raw_accel_t3, fs_hz=self.fs_hz, lowcut_hz=0.2, highcut_hz=4.0)
        peaks, _ = find_peaks(
            filtered_svm,
            height=self.peak_height,
            prominence=self.peak_prominence,
            distance=self.min_rep_distance_samples,
        )

        return RepCountPrediction(
            predicted_class_id=pred_id,
            predicted_label=EXERCISE_LABELS[pred_id],
            confidence=round(confidence, 4),
            valid_exercise_prob=round(valid_exercise_prob, 4),
            counted_reps=int(len(peaks)),
            peak_indices=[int(p) for p in peaks],
        )
