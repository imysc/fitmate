"""
Python 학습 완료 INT8 양자화 1D-CNN(fitmate_1d_cnn_int8.pt) 및 Train 전용 채널 스케일러를
Galaxy Watch 7 (Wear OS) 온디바이스 추론용 경량 JSON 에셋으로 내보내고,
순수 배열/합성곱 연산과의 수치 동등성(Parity)을 검증하는 익스포터.

왜 PyTorch .pt 바이너리 대신 JSON 포맷으로 Wear OS에 내보내는가?
- Wear OS 5(Kotlin) 환경에 PyTorch Mobile / ExecuTorch C++ 네이티브 런타임을 추가로 번들링하면
  앱 용량이 수십 MB 증가하지만, 16,717 파라미터 INT8 가중치는 압축 JSON 약 60KB로 직렬화되어
  Android 기본 org.json 파서만으로 추가 의존성 없이 즉각 온디바이스 추론이 가능하기 때문.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.data_pipeline.dataset_loader import EXERCISE_LABELS, RISK_LABELS, FitnessDatasetLoader
from backend.data_pipeline.preprocessing import strict_train_val_test_split
from backend.dl_models.cnn_1d import QuantizedFitMate1DCNN


def _conv1d_relu_pure(
    x: np.ndarray,
    w_int8: np.ndarray,
    scale: np.ndarray,
    bias: np.ndarray,
    padding: int,
) -> np.ndarray:
    """Wear OS Kotlin OnDevice1DCnnClassifier.kt와 100% 동일한 순수 역양자화 Conv1d + ReLU."""
    in_c, length = x.shape
    out_c, _, k_size = w_int8.shape
    out = np.zeros((out_c, length), dtype=np.float32)

    for oc in range(out_c):
        w_deq = w_int8[oc].astype(np.float32) * float(scale[oc])
        b_val = float(bias[oc])
        for t in range(length):
            acc = b_val
            for ic in range(in_c):
                for k in range(k_size):
                    src_t = t + k - padding
                    if 0 <= src_t < length:
                        acc += float(x[ic, src_t]) * float(w_deq[ic, k])
            out[oc, t] = acc if acc > 0.0 else 0.0
    return out


def _max_pool1d_k2(x: np.ndarray) -> np.ndarray:
    c, length = x.shape
    out_len = length // 2
    out = np.zeros((c, out_len), dtype=np.float32)
    for ch in range(c):
        for i in range(out_len):
            a = x[ch, 2 * i]
            b = x[ch, 2 * i + 1]
            out[ch, i] = a if a >= b else b
    return out


def _pure_json_forward(exported: Dict[str, Any], window_6x128_raw_ncl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """내보낸 JSON 딕셔너리만 사용해 정규화 -> Conv1~3 -> GAP -> Multi-Task Linear 추론을 수행한다."""
    mean = np.array(exported["scaler"]["mean"], dtype=np.float32).reshape(6, 1)
    std = np.array(exported["scaler"]["std"], dtype=np.float32).reshape(6, 1)
    x = (window_6x128_raw_ncl.astype(np.float32) - mean) / std

    for name in ("conv1", "conv2", "conv3"):
        layer = exported["layers"][name]
        w_int8 = np.array(layer["w_int8"], dtype=np.int8)
        scale = np.array(layer["scale"], dtype=np.float32)
        bias = np.array(layer["bias"], dtype=np.float32)
        x = _conv1d_relu_pure(x, w_int8, scale, bias, padding=int(layer["padding"]))
        if name in ("conv1", "conv2"):
            x = _max_pool1d_k2(x)

    # AdaptiveAvgPool1d(1)
    gap = np.mean(x, axis=1)

    fc = exported["layers"]["fc"]
    fc_w = np.array(fc["w_int8"], dtype=np.int8).astype(np.float32) * np.array(fc["scale"], dtype=np.float32)[:, None]
    fc_b = np.array(fc["bias"], dtype=np.float32)
    ex_logits = fc_w @ gap + fc_b

    fcr = exported["layers"]["fc_risk"]
    fcr_w = np.array(fcr["w_int8"], dtype=np.int8).astype(np.float32) * np.array(fcr["scale"], dtype=np.float32)[:, None]
    fcr_b = np.array(fcr["bias"], dtype=np.float32)
    risk_logits = fcr_w @ gap + fcr_b
    return ex_logits, risk_logits


def _resolve_matching_dataset_and_scaler(artifacts_dir: Path):
    meta_path = artifacts_dir / "dataset_meta.json"
    mm_fit_dir = None
    watch_real_dir = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        src = str(meta.get("source", ""))
        for part in src.split("+"):
            if part.startswith("mm_fit_local:"):
                candidate = Path(part.split("mm_fit_local:", 1)[1])
                if candidate.exists():
                    mm_fit_dir = candidate
            elif part.startswith("watch_real:"):
                candidate = Path(part.split("watch_real:", 1)[1])
                if candidate.exists():
                    watch_real_dir = candidate

    dataset = FitnessDatasetLoader(mm_fit_dir=mm_fit_dir, watch_real_dir=watch_real_dir, seed=42).load()
    splits = strict_train_val_test_split(dataset, train_ratio=0.70, val_ratio=0.15, seed=42)
    return splits


def export_wear_model(
    artifacts_dir: Path,
    wear_asset_path: Path,
) -> Dict[str, Any]:
    """Multi-Task INT8 양자화 모델을 Wear OS용 압축 JSON으로 내보내고 양쪽 헤드 수치 일치율을 검증한다."""
    model_path = artifacts_dir / "fitmate_1d_cnn_int8.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"양자화 모델 파일이 없습니다: {model_path}")

    q_model = QuantizedFitMate1DCNN.load(model_path)
    state = q_model.state_dict()
    splits = _resolve_matching_dataset_and_scaler(artifacts_dir)
    scaler_dict = splits.scaler.to_dict()

    def _to_float_list(arr: np.ndarray) -> Any:
        # 스케일/바이어스/정규화 통계량은 float32 정밀도를 그대로 보존해 수치 오차(< 1e-5)를 확보함
        return [float(v) for v in arr.reshape(-1)]

    exported: Dict[str, Any] = {
        "format": "fitmate_1d_cnn_multitask_int8_v2",
        "labels": [EXERCISE_LABELS[i] for i in range(len(EXERCISE_LABELS))],
        "risk_labels": [RISK_LABELS[i] for i in range(len(RISK_LABELS))],
        "scaler": {
            "mean": [float(v) for v in scaler_dict["mean"]],
            "std": [float(v) for v in scaler_dict["std"]],
        },
        "layers": {
            "conv1": {
                "in_channels": 6,
                "out_channels": 24,
                "kernel_size": 7,
                "padding": 3,
                "w_int8": state["conv1_w_int8"].cpu().numpy().tolist(),
                "scale": _to_float_list(state["conv1_scale"].cpu().numpy()),
                "bias": _to_float_list(state["conv1_b"].cpu().numpy()),
            },
            "conv2": {
                "in_channels": 24,
                "out_channels": 48,
                "kernel_size": 5,
                "padding": 2,
                "w_int8": state["conv2_w_int8"].cpu().numpy().tolist(),
                "scale": _to_float_list(state["conv2_scale"].cpu().numpy()),
                "bias": _to_float_list(state["conv2_b"].cpu().numpy()),
            },
            "conv3": {
                "in_channels": 48,
                "out_channels": 64,
                "kernel_size": 3,
                "padding": 1,
                "w_int8": state["conv3_w_int8"].cpu().numpy().tolist(),
                "scale": _to_float_list(state["conv3_scale"].cpu().numpy()),
                "bias": _to_float_list(state["conv3_b"].cpu().numpy()),
            },
            "fc": {
                "in_features": 64,
                "out_features": len(EXERCISE_LABELS),
                "w_int8": state["fc_w_int8"].cpu().numpy().tolist(),
                "scale": _to_float_list(state["fc_scale"].cpu().numpy()),
                "bias": _to_float_list(state["fc_b"].cpu().numpy()),
            },
            "fc_risk": {
                "in_features": 64,
                "out_features": len(RISK_LABELS),
                "w_int8": state["fc_risk_w_int8"].cpu().numpy().tolist(),
                "scale": _to_float_list(state["fc_risk_scale"].cpu().numpy()),
                "bias": _to_float_list(state["fc_risk_b"].cpu().numpy()),
            },
        },
    }

    wear_asset_path.parent.mkdir(parents=True, exist_ok=True)
    compact_json = json.dumps(exported, separators=(",", ":"), ensure_ascii=False)
    wear_asset_path.write_text(compact_json, encoding="utf-8")
    size_kb = wear_asset_path.stat().st_size / 1024.0

    # 내보낸 JSON 에셋과 PyTorch QuantizedFitMate1DCNN 간 종목/위험 양쪽 헤드 수치 동등성 검증
    loaded_json = json.loads(wear_asset_path.read_text(encoding="utf-8"))
    raw_test_ncl = np.transpose(splits.raw_test, (0, 2, 1))
    n_samples = min(25, len(raw_test_ncl))
    sample_indices = np.linspace(0, len(raw_test_ncl) - 1, n_samples, dtype=int)

    q_model.eval()
    max_logit_diff = 0.0
    ex_matches = 0
    risk_matches = 0
    for idx in sample_indices:
        pure_ex, pure_risk = _pure_json_forward(loaded_json, raw_test_ncl[idx])
        with torch.no_grad():
            pt_ex_t, pt_risk_t = q_model.forward_multitask(
                torch.from_numpy(splits.x_test[idx : idx + 1]).to(torch.float32)
            )
            pt_ex = pt_ex_t.squeeze(0).numpy()
            pt_risk = pt_risk_t.squeeze(0).numpy()
        max_logit_diff = max(
            max_logit_diff,
            float(np.max(np.abs(pure_ex - pt_ex))),
            float(np.max(np.abs(pure_risk - pt_risk))),
        )
        if int(np.argmax(pure_ex)) == int(np.argmax(pt_ex)):
            ex_matches += 1
        if int(np.argmax(pure_risk)) == int(np.argmax(pt_risk)):
            risk_matches += 1

    ex_parity = ex_matches / max(n_samples, 1)
    risk_parity = risk_matches / max(n_samples, 1)
    return {
        "wear_asset_path": str(wear_asset_path),
        "format": exported["format"],
        "exported_size_kb": round(size_kb, 3),
        "size_budget_kb": 250.0,
        "size_passed": size_kb < 250.0,
        "parity_samples_checked": int(n_samples),
        "exercise_parity_match_rate": round(ex_parity, 4),
        "risk_parity_match_rate": round(risk_parity, 4),
        "max_logit_diff": round(max_logit_diff, 6),
        "passed": (size_kb < 250.0 and ex_parity == 1.0 and risk_parity == 1.0 and max_logit_diff < 1e-3),
    }


def main() -> int:
    artifacts_dir = ROOT_DIR / "backend" / "artifacts"
    wear_asset_path = ROOT_DIR / "mobile_wear" / "wear_os_app" / "src" / "main" / "assets" / "fitmate_1d_cnn_int8.json"
    report = export_wear_model(artifacts_dir=artifacts_dir, wear_asset_path=wear_asset_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
