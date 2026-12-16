"""
FitMate1DCNN 학습, Validation 기반 모델 선택, 대칭 INT8 양자화,
Test 세트 다차원 정량 평가(Accuracy, Macro-F1, Confusion Matrix, 단독 카운팅 정확도, Latency) 모듈.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from backend.data_pipeline.dataset_loader import EXERCISE_LABELS, RISK_LABELS, FitnessDatasetLoader
from backend.data_pipeline.preprocessing import strict_train_val_test_split
from backend.dl_models.cnn_1d import FitMate1DCNN, QuantizedFitMate1DCNN, StandaloneRepCounter


def _compute_confusion_matrix_and_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 5,
) -> Tuple[List[List[int]], float]:
    """외부 의존성(sklearn) 없이 Confusion Matrix와 Macro F1-Score를 정확히 계산한다."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    f1_scores: List[float] = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)

    return cm.tolist(), float(np.mean(f1_scores))


def _evaluate_classifier(
    model: nn.Module,
    x_data: np.ndarray,
    y_true: np.ndarray,
    r_true: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    model.eval()
    with torch.no_grad():
        ex_logits, risk_logits = model.forward_multitask(torch.from_numpy(x_data).to(torch.float32))
        preds = torch.argmax(ex_logits, dim=1).cpu().numpy()
        risk_preds = torch.argmax(risk_logits, dim=1).cpu().numpy()

    accuracy = float(np.mean(preds == y_true))
    cm, macro_f1 = _compute_confusion_matrix_and_f1(y_true, preds, num_classes=len(EXERCISE_LABELS))

    out: Dict[str, Any] = {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "predictions": preds,
    }
    if r_true is not None:
        r_acc = float(np.mean(risk_preds == r_true))
        r_cm, r_f1 = _compute_confusion_matrix_and_f1(r_true, risk_preds, num_classes=len(RISK_LABELS))
        out["risk_accuracy"] = round(r_acc, 4)
        out["risk_macro_f1"] = round(r_f1, 4)
        out["risk_confusion_matrix"] = r_cm
    return out


def _benchmark_latency_ms(model: nn.Module, sample_x: np.ndarray, runs: int = 200) -> float:
    """단일 128-샘플 윈도우에 대한 Multi-Task CPU 평균 추론 지연시간(ms)을 측정한다."""
    model.eval()
    x_tensor = torch.from_numpy(sample_x[:1]).to(torch.float32)
    with torch.no_grad():
        for _ in range(20):  # 워밍업
            _ = model.forward_multitask(x_tensor)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model.forward_multitask(x_tensor)
        elapsed_ms = ((time.perf_counter() - start) / runs) * 1000.0
    return round(elapsed_ms, 4)


def train_and_evaluate(
    artifacts_dir: Path,
    mm_fit_dir: Optional[Path] = None,
    watch_real_dir: Optional[Path] = None,
    epochs: int = 45,
    batch_size: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    데이터 로드(실측 워치 CSV 병합 지원) -> 선분할 및 Train 기준 스케일링 -> Multi-Task 1D-CNN 학습 ->
    INT8 양자화(< 250KB) -> Test 세트 종목·위험 분류 및 단독 카운팅 정량 평가 전체 파이프라인 실행.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    meta_path = artifacts_dir / "dataset_meta.json"
    model_path = artifacts_dir / "fitmate_1d_cnn_int8.pt"

    if watch_real_dir is None:
        auto_real = artifacts_dir.parents[1] / "data" / "watch_real_converted"
        if auto_real.exists():
            watch_real_dir = auto_real

    loader = FitnessDatasetLoader(mm_fit_dir=mm_fit_dir, watch_real_dir=watch_real_dir, seed=seed)
    dataset = loader.load(meta_output_path=meta_path)
    splits = strict_train_val_test_split(dataset, train_ratio=0.70, val_ratio=0.15, seed=seed)

    train_ds = TensorDataset(
        torch.from_numpy(splits.x_train),
        torch.from_numpy(splits.y_train),
        torch.from_numpy(splits.risk_train),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = FitMate1DCNN(in_channels=6, num_classes=len(EXERCISE_LABELS), num_risk_classes=len(RISK_LABELS))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_score = -1.0
    best_val_acc = 0.0
    best_val_risk_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by_ex, by_risk in train_loader:
            optimizer.zero_grad()
            ex_logits, risk_logits = model.forward_multitask(bx)
            # 종목 분류와 피로/위험 상태 분류를 동시 최적화하는 Multi-Task 결합 손실
            loss = criterion(ex_logits, by_ex) + 0.8 * criterion(risk_logits, by_risk)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_metrics = _evaluate_classifier(model, splits.x_val, splits.y_val, splits.risk_val)
        combined = 0.6 * val_metrics["accuracy"] + 0.4 * val_metrics["risk_accuracy"]
        if combined >= best_val_score:
            best_val_score = combined
            best_val_acc = val_metrics["accuracy"]
            best_val_risk_acc = val_metrics["risk_accuracy"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    model.load_state_dict(best_state)
    fp32_test = _evaluate_classifier(model, splits.x_test, splits.y_test, splits.risk_test)
    fp32_latency_ms = _benchmark_latency_ms(model, splits.x_test)

    # INT8 양자화 변환, 디스크 저장(<250KB 확인) 및 재로드 추론 검증
    q_model = QuantizedFitMate1DCNN.from_fp32_model(model)
    model_size_kb = q_model.save(model_path)
    q_model_reloaded = QuantizedFitMate1DCNN.load(model_path)

    int8_test = _evaluate_classifier(q_model_reloaded, splits.x_test, splits.y_test, splits.risk_test)
    int8_latency_ms = _benchmark_latency_ms(q_model_reloaded, splits.x_test)

    # 워치 단독 카운팅(StandaloneRepCounter) 정확도 평가
    rep_counter = StandaloneRepCounter(model=q_model_reloaded, fs_hz=dataset.sampling_rate_hz)
    exact_rep_matches = 0
    abs_errors: List[int] = []
    shake_rejection_total = 0
    shake_rejection_correct = 0

    for i in range(len(splits.x_test)):
        pred = rep_counter.predict_window(splits.x_test[i], splits.raw_test[i, :, :3])
        true_rep = int(splits.reps_test[i])
        true_lbl = int(splits.y_test[i])

        if pred.counted_reps == true_rep:
            exact_rep_matches += 1
        abs_errors.append(abs(pred.counted_reps - true_rep))

        if true_lbl == 0:
            shake_rejection_total += 1
            if pred.counted_reps == 0:
                shake_rejection_correct += 1

    n_test = len(splits.x_test)
    rep_counting_accuracy = exact_rep_matches / max(n_test, 1)
    rep_mae = float(np.mean(abs_errors)) if abs_errors else 0.0
    shake_rejection_rate = shake_rejection_correct / max(shake_rejection_total, 1)

    param_count = int(sum(p.numel() for p in model.parameters()))
    fp32_size_kb = round((param_count * 4) / 1024.0, 3)

    return {
        "dataset": {
            "source": dataset.source,
            "total_segments": int(dataset.windows.shape[0]),
            "split_counts": {
                "train": int(len(splits.x_train)),
                "val": int(len(splits.x_val)),
                "test": int(len(splits.x_test)),
            },
            "scaler_train_only": splits.scaler.to_dict(),
            "imputation": {
                "missing_before": dataset.imputation_report.missing_count_before,
                "missing_after": dataset.imputation_report.missing_count_after,
                "missing_ratio_pct": dataset.imputation_report.missing_ratio_pct,
            },
        },
        "model": {
            "architecture": "FitMateMultiTask1DCNN",
            "tasks": ["exercise_5class", "risk_fatigue_3class"],
            "total_parameters": param_count,
            "best_val_epoch": best_epoch,
            "best_val_accuracy": best_val_acc,
            "best_val_risk_accuracy": best_val_risk_acc,
            "fp32_est_size_kb": fp32_size_kb,
            "quantized_model_path": str(model_path),
            "quantized_size_kb": round(model_size_kb, 3),
            "size_budget_kb": 250.0,
            "size_passed": model_size_kb < 250.0,
        },
        "test_metrics": {
            "fp32_accuracy": fp32_test["accuracy"],
            "fp32_macro_f1": fp32_test["macro_f1"],
            "fp32_risk_accuracy": fp32_test["risk_accuracy"],
            "fp32_risk_macro_f1": fp32_test["risk_macro_f1"],
            "fp32_latency_ms": fp32_latency_ms,
            "int8_accuracy": int8_test["accuracy"],
            "int8_macro_f1": int8_test["macro_f1"],
            "int8_confusion_matrix": int8_test["confusion_matrix"],
            "int8_risk_accuracy": int8_test["risk_accuracy"],
            "int8_risk_macro_f1": int8_test["risk_macro_f1"],
            "int8_risk_confusion_matrix": int8_test["risk_confusion_matrix"],
            "int8_latency_ms": int8_latency_ms,
            "standalone_rep_counting_accuracy": round(rep_counting_accuracy, 4),
            "standalone_rep_mae": round(rep_mae, 4),
            "non_exercise_shake_rejection_rate": round(shake_rejection_rate, 4),
            "accuracy_passed": (
                int8_test["accuracy"] >= 0.96
                and int8_test["risk_accuracy"] >= 0.90
                and rep_counting_accuracy >= 0.96
            ),
        },
    }
