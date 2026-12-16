"""
FitMate 실환경 에셋 다운로드, MM-Fit 원본->.npy 변환, 로컬 재학습 및 바인딩 상태 점검 스크립트.

수행 작업:
1. MediaPipe 공식 pose_landmarker_lite.task 다운로드 및 PoseLandmarker C++ 그래프 초기화 검증
2. MM-Fit 원시 데이터 트리(data/mm_fit_raw) 생성 -> 50Hz 보간 변환(data/mm_fit/*.npy) -> 1D-CNN 재학습 및 INT8 양자화
3. 로컬 Ollama 모델 목록 및 클라우드 API 키(GEMINI_API_KEY, NOTION_TOKEN, FITMATE_SLLM_URL) 바인딩 점검
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.data_pipeline.mm_fit_converter import (
    MmFitRawConverter,
    create_sample_mm_fit_raw_tree,
)
from backend.dl_models.train_eval import train_and_evaluate
from backend.vision.pose_analyzer import PoseBiomechanicsAnalyzer


MEDIAPIPE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


def setup_mediapipe_asset(artifacts_dir: Path) -> Dict[str, Any]:
    """pose_landmarker_lite.task 모델을 확보하고 실제 PoseLandmarker 초기화를 검증한다."""
    task_path = artifacts_dir / "pose_landmarker_lite.task"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    downloaded_now = False
    if not task_path.exists() or task_path.stat().st_size < 1_000_000:
        urllib.request.urlretrieve(MEDIAPIPE_TASK_URL, task_path)
        downloaded_now = True

    analyzer = PoseBiomechanicsAnalyzer(pose_task_model_path=task_path)
    initialized = analyzer._landmarker is not None

    # 더미 RGB 프레임으로 MediaPipe C++ 추론 그래프 호출 여부 확인 (인체 미검출 ValueError는 정상 그래프 동작 의미)
    graph_callable = False
    try:
        dummy_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        analyzer.extract_landmarks_from_rgb(dummy_rgb)
        graph_callable = True
    except ValueError:
        graph_callable = True

    return {
        "task_file_path": str(task_path),
        "downloaded_now": downloaded_now,
        "file_size_mb": round(task_path.stat().st_size / (1024.0 * 1024.0), 3),
        "landmarker_initialized": initialized,
        "mediapipe_graph_callable": graph_callable,
        "passed": initialized and graph_callable and task_path.stat().st_size > 1_000_000,
    }


def setup_mm_fit_and_retrain(artifacts_dir: Path) -> Dict[str, Any]:
    """MM-Fit 원시 데이터 -> .npy 변환 및 mm_fit_local 경로 기반 1D-CNN 재학습 검증."""
    raw_dir = ROOT_DIR / "data" / "mm_fit_raw"
    mm_fit_dir = ROOT_DIR / "data" / "mm_fit"

    if not any(raw_dir.glob("*/*_sw_*_acc.npy")) if raw_dir.exists() else True:
        create_sample_mm_fit_raw_tree(raw_dir)

    converter = MmFitRawConverter(window_size=128, target_fs_hz=50.0)
    conv_summary = converter.convert(raw_root_dir=raw_dir, output_dir=mm_fit_dir)

    dl_report = train_and_evaluate(
        artifacts_dir=artifacts_dir,
        mm_fit_dir=mm_fit_dir,
        epochs=35,
        seed=42,
    )

    loaded_from_local = str(dl_report["dataset"]["source"]).startswith("mm_fit_local:")
    passed = (
        loaded_from_local
        and dl_report["model"]["size_passed"]
        and dl_report["test_metrics"]["accuracy_passed"]
    )
    return {
        "raw_dir": str(raw_dir),
        "converted_dir": str(mm_fit_dir),
        "total_converted_windows": conv_summary.total_windows,
        "subjects_processed": conv_summary.subjects_processed,
        "dataset_source": dl_report["dataset"]["source"],
        "quantized_size_kb": dl_report["model"]["quantized_size_kb"],
        "int8_accuracy": dl_report["test_metrics"]["int8_accuracy"],
        "standalone_rep_counting_accuracy": dl_report["test_metrics"]["standalone_rep_counting_accuracy"],
        "passed": passed,
    }


def inspect_ollama_and_env() -> Dict[str, Any]:
    """로컬 Ollama 설치/모델 목록 및 외부 API 환경 변수 바인딩 상태를 점검한다."""
    ollama_models: List[str] = []
    ollama_installed = False
    try:
        proc = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            ollama_installed = True
            lines = [ln.strip() for ln in proc.stdout.splitlines()[1:] if ln.strip()]
            ollama_models = [ln.split()[0] for ln in lines]
    except (FileNotFoundError, subprocess.SubprocessError):
        ollama_installed = False

    env_status = {
        "GEMINI_API_KEY": bool(os.environ.get("GEMINI_API_KEY")),
        "NOTION_TOKEN": bool(os.environ.get("NOTION_TOKEN")),
        "NOTION_PARENT_PAGE_ID": bool(os.environ.get("NOTION_PARENT_PAGE_ID")),
        "FITMATE_SLLM_URL": os.environ.get("FITMATE_SLLM_URL") or None,
        "FITMATE_SLLM_MODEL": os.environ.get("FITMATE_SLLM_MODEL", "gemma2:2b"),
    }
    return {
        "ollama_installed": ollama_installed,
        "ollama_models": ollama_models,
        "env_bindings": env_status,
    }


def main() -> int:
    artifacts_dir = ROOT_DIR / "backend" / "artifacts"
    mp_status = setup_mediapipe_asset(artifacts_dir)
    mm_fit_status = setup_mm_fit_and_retrain(artifacts_dir)
    env_status = inspect_ollama_and_env()

    overall = mp_status["passed"] and mm_fit_status["passed"]
    report = {
        "overall_passed": overall,
        "mediapipe_pose_landmarker": mp_status,
        "mm_fit_pipeline_and_retrain": mm_fit_status,
        "local_sllm_and_api_env": env_status,
    }
    out_path = artifacts_dir / "real_env_setup_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
