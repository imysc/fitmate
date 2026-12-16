"""
FitMate Step 1~2 통합 파이프라인 검증 및 정량 벤치마크 실행 스크립트.

검증 항목:
1. 데이터셋 로드(750 세그먼트), 결측치(NaN) 검사 및 선형 보간, Train/Val/Test 선분할 스케일링 무결성
2. 128-pt RFFT 기반 8~12Hz 근육 떨림 비율({{ tremor_ratio }}) 정상 vs 피로 상태 100% 분리 검증
3. 손목 2회 털기(|ω_z| >= 400°/s) 유한 상태 기계(FSM) 노터치 세트 개시 인식률 (>= 95%) 검증
4. FitMate1DCNN 학습, INT8 양자화 모델 크기(< 250KB) 및 워치 단독 분류·카운팅 정확도(>= 96%) 검증
5. 표준 JSON 스키마 직렬화 무결성 검증 및 최종 리포트(step1_2_evaluation_report.json) 저장
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.common.schemas import ImuWindowPayload, SignalAnalysisResult
from backend.dl_models.train_eval import train_and_evaluate
from backend.signal_processing.fft_tremor import TremorAnalyzer
from backend.signal_processing.gesture_fsm import DoubleShakeFSM


def verify_fft_tremor() -> dict:
    """정상 근육 상태 vs 8~12Hz 생리적 미세 떨림 주입 피로 상태 판별 검증."""
    rng = np.random.default_rng(101)
    analyzer = TremorAnalyzer(fs_hz=50.0, n_fft=128, fatigue_ratio_threshold=2.0)
    t = np.arange(128, dtype=np.float64) / 50.0

    # 세트 초반 기준(Baseline): 1.2Hz 운동 동적 신호 + 미약한 10Hz 기저 진전(0.08 m/s^2)
    base_sig = lambda amp: np.stack(
        [
            0.6 * np.sin(2 * np.pi * 1.2 * t) + amp * np.sin(2 * np.pi * 10.2 * t),
            0.4 * np.cos(2 * np.pi * 1.2 * t),
            9.81 + 3.2 * np.sin(2 * np.pi * 1.2 * t) + amp * np.cos(2 * np.pi * 9.8 * t),
        ],
        axis=1,
    ) + rng.normal(0.0, 0.03, size=(128, 3))

    baseline_psd, _ = analyzer.compute_tremor_psd(base_sig(0.08))

    normal_trials = 30
    fatigue_trials = 30
    normal_correct = 0
    fatigue_correct = 0
    sample_normal_ratio = 0.0
    sample_fatigue_ratio = 0.0

    for i in range(normal_trials):
        res = analyzer.evaluate_fatigue(base_sig(rng.uniform(0.07, 0.10)), baseline_psd=baseline_psd)
        if not res.is_fatigued:
            normal_correct += 1
        if i == 0:
            sample_normal_ratio = res.tremor_ratio

    for i in range(fatigue_trials):
        res = analyzer.evaluate_fatigue(base_sig(rng.uniform(0.24, 0.36)), baseline_psd=baseline_psd)
        if res.is_fatigued:
            fatigue_correct += 1
        if i == 0:
            sample_fatigue_ratio = res.tremor_ratio

    detection_accuracy = (normal_correct + fatigue_correct) / (normal_trials + fatigue_trials)
    return {
        "baseline_psd": round(baseline_psd, 6),
        "sample_normal_tremor_ratio": sample_normal_ratio,
        "sample_fatigue_tremor_ratio": sample_fatigue_ratio,
        "normal_specificity": round(normal_correct / normal_trials, 4),
        "fatigue_sensitivity": round(fatigue_correct / fatigue_trials, 4),
        "overall_accuracy": round(detection_accuracy, 4),
        "passed": detection_accuracy == 1.0,
    }


def verify_double_shake_fsm() -> dict:
    """손목 2회 털기(|ω_z| >= 400°/s) 양성/음성(단일 충격, 지속 회전, 일반 운동) 인식률 검증."""
    rng = np.random.default_rng(202)
    fsm = DoubleShakeFSM(threshold_dps=400.0)

    positive_cases = 50
    negative_cases = 50
    tp = 0
    tn = 0

    for _ in range(positive_cases):
        seq = rng.normal(0.0, 25.0, size=128)
        p1 = int(rng.integers(15, 45))
        gap = int(rng.integers(8, 25))
        p2 = p1 + gap
        # 두 번의 짧은 손목 털기 펄스(|ω_z| = 430 ~ 620 °/s) 주입
        amp1 = rng.choice([-1.0, 1.0]) * rng.uniform(430.0, 620.0)
        amp2 = rng.choice([-1.0, 1.0]) * rng.uniform(430.0, 620.0)
        seq[p1 : p1 + 3] = amp1
        seq[p2 : p2 + 3] = amp2
        if fsm.process_sequence(seq).double_shake_detected:
            tp += 1

    for idx in range(negative_cases):
        seq = rng.normal(0.0, 35.0, size=128)
        if idx % 3 == 0:
            # 음성 유형 A: 단일 충격(1회만 500°/s 초과) -> 트리거 금지
            p1 = int(rng.integers(20, 80))
            seq[p1 : p1 + 3] = 520.0
        elif idx % 3 == 1:
            # 음성 유형 B: 지속 회전(> 350ms 연속 450°/s) -> 털기가 아니므로 트리거 금지
            seq[20:45] = 460.0
        else:
            # 음성 유형 C: 일반 고강도 운동 중 각속도(< 320°/s) -> 트리거 금지
            t = np.arange(128) / 50.0
            seq += 260.0 * np.sin(2 * np.pi * 1.3 * t)
        if not fsm.process_sequence(seq).double_shake_detected:
            tn += 1

    accuracy = (tp + tn) / (positive_cases + negative_cases)
    return {
        "true_positive_rate": round(tp / positive_cases, 4),
        "true_negative_rate": round(tn / negative_cases, 4),
        "overall_accuracy": round(accuracy, 4),
        "passed": accuracy >= 0.95,
    }


def verify_json_schema_integrity(dl_report: dict, fft_report: dict, fsm_report: dict) -> dict:
    """모듈 간 JSON 스키마 직렬화 및 유효성 검증."""
    t0 = time.perf_counter()
    payload = ImuWindowPayload(
        subject_id="subject_01",
        window_id="win_verify_001",
        sampling_rate_hz=50.0,
        accel_mps2=[[0.1, 0.2, 9.81]] * 128,
        gyro_dps=[[10.0, 15.0, 420.0]] * 128,
        timestamp_ms=1794919200000,
    )
    payload_json = payload.to_json()

    result = SignalAnalysisResult(
        window_id=payload.window_id,
        tremor_ratio=fft_report["sample_fatigue_tremor_ratio"],
        baseline_tremor_psd=fft_report["baseline_psd"],
        current_tremor_psd=round(fft_report["baseline_psd"] * fft_report["sample_fatigue_tremor_ratio"], 6),
        is_fatigued=True,
        double_shake_detected=True,
        predicted_exercise="squat",
        exercise_confidence=dl_report["test_metrics"]["int8_accuracy"],
        detected_reps=3,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
    result_json = result.to_json()
    return {
        "imu_payload_valid": len(json.loads(payload_json)["accel_mps2"]) == 128,
        "signal_result_valid": json.loads(result_json)["is_fatigued"] is True,
    }


def main() -> int:
    artifacts_dir = ROOT_DIR / "backend" / "artifacts"
    dl_report = train_and_evaluate(artifacts_dir=artifacts_dir, epochs=35, seed=42)
    fft_report = verify_fft_tremor()
    fsm_report = verify_double_shake_fsm()
    schema_report = verify_json_schema_integrity(dl_report, fft_report, fsm_report)

    all_passed = (
        dl_report["model"]["size_passed"]
        and dl_report["test_metrics"]["accuracy_passed"]
        and fft_report["passed"]
        and fsm_report["passed"]
        and schema_report["imu_payload_valid"]
        and schema_report["signal_result_valid"]
    )

    final_report = {
        "step": "Step 1 & Step 2 Verification",
        "overall_passed": all_passed,
        "deep_learning_1d_cnn": dl_report,
        "fft_tremor_analysis": fft_report,
        "double_shake_fsm": fsm_report,
        "json_schema_integrity": schema_report,
    }

    report_path = artifacts_dir / "step1_2_evaluation_report.json"
    report_path.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(final_report, indent=2, ensure_ascii=False))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
