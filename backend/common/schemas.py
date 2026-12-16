"""
FitMate 전 계층(Wear OS - Android - Python Core - MCP) 간
데이터 무결성 보장을 위한 표준 JSON 입출력 스키마 정의.

왜 dataclasses + 명시적 타입/범위 검증을 사용하는가?
- 외부 의존성(pydantic 등)이 없는 경량 실행 환경이나 엣지 배포 환경에서도
  표준 라이브러리만으로 동일한 JSON 규격 검증을 수행할 수 있게 하기 위함.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional


class SchemaValidationError(ValueError):
    """JSON 스키마 규격 또는 물리적 센서 범위 위반 시 발생하는 예외."""


@dataclass
class ImuWindowPayload:
    """Wear OS 50Hz 6축 IMU 윈도우 패킷 규격 (128 샘플 = 2.56초)."""

    subject_id: str
    window_id: str
    sampling_rate_hz: float
    accel_mps2: List[List[float]]  # shape: (N, 3) -> [ax, ay, az]
    gyro_dps: List[List[float]]  # shape: (N, 3) -> [gx, gy, gz]
    timestamp_ms: int
    schema_version: str = "1.0"

    def validate(self) -> None:
        if self.sampling_rate_hz <= 0:
            raise SchemaValidationError("sampling_rate_hz는 양수여야 합니다.")
        if len(self.accel_mps2) == 0 or len(self.accel_mps2) != len(self.gyro_dps):
            raise SchemaValidationError("가속도와 자이로 샘플 길이가 일치해야 하며 0보다 커야 합니다.")
        for sample in self.accel_mps2:
            if len(sample) != 3:
                raise SchemaValidationError("가속도 샘플은 3축 [ax, ay, az]이어야 합니다.")
        for sample in self.gyro_dps:
            if len(sample) != 3:
                raise SchemaValidationError("자이로 샘플은 3축 [gx, gy, gz]이어야 합니다.")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class SignalAnalysisResult:
    """Tier 1/2 신호처리(FFT 피로도 + FSM 제스처 + 1D-CNN 분류) JSON 출력 규격."""

    window_id: str
    tremor_ratio: float
    baseline_tremor_psd: float
    current_tremor_psd: float
    is_fatigued: bool
    double_shake_detected: bool
    predicted_exercise: str
    exercise_confidence: float
    detected_reps: int
    latency_ms: float
    schema_version: str = "1.0"

    def validate(self) -> None:
        if self.tremor_ratio < 0.0:
            raise SchemaValidationError("tremor_ratio는 음수일 수 없습니다.")
        if not (0.0 <= self.exercise_confidence <= 1.0):
            raise SchemaValidationError("exercise_confidence는 0.0~1.0 범위여야 합니다.")
        if self.detected_reps < 0:
            raise SchemaValidationError("detected_reps는 음수일 수 없습니다.")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class FastPathAlert:
    """90ms 이내 실시간 부상 차단을 위한 Fast Path 이벤트 JSON 규격."""

    event_id: str
    timestamp_ms: int
    status: Literal["NORMAL", "INJURY_STOP"]
    knee_valgus_deg: float
    knee_valgus_cm: float
    wrist_bend_deg: float
    tremor_ratio: float
    latency_ms: float
    actions: List[Dict[str, Any]] = field(default_factory=list)
    path_type: str = "FAST_PATH"
    schema_version: str = "1.0"

    def validate(self) -> None:
        if self.latency_ms < 0:
            raise SchemaValidationError("latency_ms는 0 이상이어야 합니다.")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class SetSummaryPayload:
    """세트 종료 후 Slow Path SLLM 에이전트에 전달되는 요약 지표 JSON 규격."""

    set_id: str
    exercise_name: str
    completed_reps: int
    planned_reps: int
    current_weight_kg: float
    vbt_drop_rate: float
    peak_tremor_ratio: float
    valgus_violation_rate: float
    rmssd_ms: float
    schema_version: str = "1.0"

    def validate(self) -> None:
        if self.completed_reps < 0 or self.planned_reps <= 0:
            raise SchemaValidationError("반복 횟수 값이 유효하지 않습니다.")
        if self.current_weight_kg < 0:
            raise SchemaValidationError("중량은 음수일 수 없습니다.")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class McpToolCall:
    """외부/로컬 MCP 서버에 전달되는 단일 Tool-Call JSON 규격."""

    server: str
    tool: str
    arguments: Dict[str, Any]


@dataclass
class AgentReplanDecision:
    """Slow Path 자율 에이전트의 루틴 재계획 및 MCP 실행 출력 규격."""

    set_id: str
    state_class: Literal["INJURY_STOP", "AUTONOMOUS_DELOAD", "AUTONOMOUS_OVERLOAD", "NORMAL_MAINTAIN"]
    next_rest_sec: int
    next_target_reps: int
    next_target_weight_kg: float
    reasoning: str
    mcp_tool_calls: List[McpToolCall] = field(default_factory=list)
    latency_ms: Optional[float] = None
    schema_version: str = "1.0"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)
