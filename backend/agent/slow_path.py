"""
Slow Path(자율 에이전트 추론 루프: <= 1.5s) 무개입 루틴 재계획 및 MCP Tool-Call 생성기.

왜 세트 종료 직후 휴식 진입 시점에만 Slow Path를 구동하는가?
- SLLM(Gemma-2-2B-IT INT4) 추론과 AccessibilityService 노드 제어는 약 1.2~1.5초가 소요되므로,
  실시간 운동 중에는 배제하고 세트 종료 직후 백그라운드에서 실행해 운동 몰입을 방해하지 않으면서
  사용자 음성/터치 개입 없이 감량(Deload)·증량(Overload)·중단(Injury Stop)을 자율 완결하기 위함.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from backend.common.schemas import AgentReplanDecision, McpToolCall, SetSummaryPayload


def _round_to_plate_increment(weight_kg: float, step_kg: float = 2.5) -> float:
    """실제 헬스장 원판 최소 단위(2.5kg)에 맞춰 권장 중량을 반올림한다."""
    if weight_kg <= 0:
        return 0.0
    return round(round(weight_kg / step_kg) * step_kg, 2)


class SlowPathAgent:
    """
    온디바이스 SLLM(Gemma-2-2B-IT INT4) 기반 무개입 루틴 재계획 및 다중 MCP 호출 생성 에이전트.
    로컬 SLLM 엔드포인트(FITMATE_SLLM_URL) 미설정 시 결정론적 정책 엔진으로 즉시 폴백한다.
    """

    def __init__(
        self,
        sllm_endpoint: Optional[str] = None,
        sllm_model: Optional[str] = None,
        timeout_sec: float = 12.0,
        latency_budget_ms: float = 1500.0,
        use_sllm: bool = True,
    ) -> None:
        self.use_sllm = use_sllm
        self.sllm_endpoint = (
            sllm_endpoint
            if sllm_endpoint is not None
            else os.environ.get("FITMATE_SLLM_URL", "http://127.0.0.1:11434/api/generate")
        )
        self.sllm_model = sllm_model or os.environ.get("FITMATE_SLLM_MODEL", "gemma2:2b")
        self.timeout_sec = timeout_sec
        self.latency_budget_ms = latency_budget_ms

    @staticmethod
    def build_gemma_tool_prompt(summary: SetSummaryPayload) -> str:
        """Gemma-2-2B-IT INT4가 수치 오차 없이 정확한 Tool-Call JSON을 생성하도록 구조화 프롬프트를 만든다."""
        summary.validate()
        state, rest_s, target_r, target_w, _ = SlowPathAgent._deterministic_policy(summary)
        return (
            "You are FitMate Zero-Intervention On-Device Coaching Agent.\n"
            "Given the workout telemetry and computed clinical state below, generate the exact JSON tool-call decision "
            "and a concise 1-sentence Korean coaching explanation for 'reasoning'.\n"
            f"Telemetry: {summary.to_json()}\n"
            f"Required JSON fields:\n"
            f"- state_class: \"{state}\"\n"
            f"- next_rest_sec: {rest_s}\n"
            f"- next_target_reps: {target_r}\n"
            f"- next_target_weight_kg: {target_w}\n"
            f"- reasoning: \"<concise Korean clinical coaching reason mentioning exercise and metrics>\"\n"
            "Return ONLY valid JSON."
        )

    def warmup(self) -> bool:
        """모델을 GPU/메모리에 사전 적재하여 본 실행 시 <= 1.5s 지연시간을 보장한다."""
        if not self.use_sllm or not self.sllm_endpoint:
            return False
        dummy = SetSummaryPayload(
            set_id="warmup",
            exercise_name="squat",
            completed_reps=10,
            planned_reps=10,
            current_weight_kg=60.0,
            vbt_drop_rate=0.05,
            peak_tremor_ratio=1.1,
            valgus_violation_rate=0.0,
            rmssd_ms=40.0,
        )
        return self._try_remote_sllm(dummy) is not None

    def _try_remote_sllm(self, summary: SetSummaryPayload) -> Optional[Dict[str, Any]]:
        """로컬 NPU/Ollama SLLM(Gemma-2-2B-IT INT4) HTTP 서버가 활성화된 경우 JSON 응답을 요청·검증한다."""
        if not self.use_sllm or not self.sllm_endpoint:
            return None
        payload = json.dumps(
            {
                "model": self.sllm_model,
                "prompt": self.build_gemma_tool_prompt(summary),
                "stream": False,
                "format": "json",
                "keep_alive": "10m",
                "options": {"temperature": 0.0, "num_predict": 160},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.sllm_endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        valid_states = {"INJURY_STOP", "AUTONOMOUS_DELOAD", "AUTONOMOUS_OVERLOAD", "NORMAL_MAINTAIN"}
        required_keys = {"state_class", "next_rest_sec", "next_target_reps", "next_target_weight_kg"}
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                # Ollama /api/generate 응답은 JSON 문자열을 response 필드에 담아 반환함
                if isinstance(raw, dict) and isinstance(raw.get("response"), str):
                    candidate = json.loads(raw["response"])
                else:
                    candidate = raw
                if (
                    isinstance(candidate, dict)
                    and required_keys.issubset(candidate.keys())
                    and str(candidate["state_class"]) in valid_states
                ):
                    return candidate
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
            return None
        return None

    def decide_and_plan(self, summary: SetSummaryPayload) -> AgentReplanDecision:
        """
        세트 요약 지표를 분석하여 상태 분류, 차기 세트 목표치 및 실행할 MCP Tool-Call 목록을 생성한다.
        """
        t_start = time.perf_counter()
        summary.validate()

        sllm_out = self._try_remote_sllm(summary)
        if sllm_out is not None:
            state_class = str(sllm_out["state_class"])
            next_rest_sec = int(sllm_out["next_rest_sec"])
            next_target_reps = int(sllm_out["next_target_reps"])
            next_target_weight_kg = float(sllm_out["next_target_weight_kg"])
            raw_reason = str(sllm_out.get("reasoning", "SLLM 추론 기반 자율 재계획"))
            reasoning = raw_reason if raw_reason.startswith("[Gemma-2-2B-IT INT4]") else f"[Gemma-2-2B-IT INT4] {raw_reason}"
        else:
            state_class, next_rest_sec, next_target_reps, next_target_weight_kg, reasoning = (
                self._deterministic_policy(summary)
            )

        mcp_calls = self._build_mcp_tool_calls(
            summary=summary,
            state_class=state_class,
            next_rest_sec=next_rest_sec,
            next_target_reps=next_target_reps,
            next_target_weight_kg=next_target_weight_kg,
        )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return AgentReplanDecision(
            set_id=summary.set_id,
            state_class=state_class,  # type: ignore[arg-type]
            next_rest_sec=next_rest_sec,
            next_target_reps=next_target_reps,
            next_target_weight_kg=next_target_weight_kg,
            reasoning=reasoning,
            mcp_tool_calls=mcp_calls,
            latency_ms=round(elapsed_ms, 4),
        )

    @staticmethod
    def _deterministic_policy(summary: SetSummaryPayload) -> tuple[str, int, int, float, str]:
        """기획서 2.3절 무개입 자율 재계획 매트릭스에 따른 결정론적 상태 판정."""
        # 1) 급성 부상 위험(Injury Stop): 세트 내 빈번한 관절 정렬 붕괴
        if summary.valgus_violation_rate >= 0.25:
            return (
                "INJURY_STOP",
                180,
                0,
                summary.current_weight_kg,
                f"관절 내전 이탈률({summary.valgus_violation_rate:.2f}) 임계치 초과로 당일 잔여 세트 중단 및 재활 전환",
            )

        # 2) 신경근 피로 누적(Autonomous Deload): FFT 떨림 >= 2.0배 또는 VBT 속도 >= 35% 감소
        if summary.peak_tremor_ratio >= 2.0 or summary.vbt_drop_rate >= 0.35:
            deload_weight = _round_to_plate_increment(summary.current_weight_kg * 0.90)
            deload_reps = max(4, round(summary.planned_reps * 0.70))
            return (
                "AUTONOMOUS_DELOAD",
                90,
                deload_reps,
                deload_weight,
                (
                    f"근피로 임계 도달(tremor_ratio={summary.peak_tremor_ratio:.2f}, "
                    f"vbt_drop_rate={summary.vbt_drop_rate:.2f}): 휴식 90s 연장 및 중량 -10%/횟수 감축"
                ),
            )

        # 3) 컨디션 호조(Autonomous Overload): 목표 완수 + VBT 저하율 < 10% + 관절 안정 >= 95%
        if (
            summary.completed_reps >= summary.planned_reps
            and summary.vbt_drop_rate < 0.10
            and summary.valgus_violation_rate < 0.05
            and summary.peak_tremor_ratio < 1.5
        ):
            overload_weight = round(summary.current_weight_kg + 2.5, 2)
            overload_reps = summary.planned_reps + 2
            return (
                "AUTONOMOUS_OVERLOAD",
                60,
                overload_reps,
                overload_weight,
                (
                    f"신경근 출력 최상(vbt_drop_rate={summary.vbt_drop_rate:.2f}, "
                    f"안정성={(1.0 - summary.valgus_violation_rate)*100:.1f}%): 목표 +2회 연장 및 차세트 +2.5kg 증량"
                ),
            )

        # 4) 정상 유지(Normal Maintain)
        return (
            "NORMAL_MAINTAIN",
            60,
            summary.planned_reps,
            summary.current_weight_kg,
            "목표 강도 및 생체역학 지표 정상 범위 유지",
        )

    @staticmethod
    def _build_mcp_tool_calls(
        summary: SetSummaryPayload,
        state_class: str,
        next_rest_sec: int,
        next_target_reps: int,
        next_target_weight_kg: float,
    ) -> List[McpToolCall]:
        """판정 상태에 대응하는 Fleek UI MCP, 오디오/타이머 MCP, 외부 캘린더 MCP 호출 생성."""
        calls: List[McpToolCall] = []

        if state_class == "INJURY_STOP":
            calls.append(
                McpToolCall(
                    server="ui_automation_mcp",
                    tool="fleek_abort_and_clear_remaining",
                    arguments={
                        "exercise": summary.exercise_name,
                        "completed_reps": summary.completed_reps,
                        "reason": "ACUTE_VALGUS_RISK",
                    },
                )
            )
            calls.append(
                McpToolCall(
                    server="google_calendar_mcp",
                    tool="replace_with_rehab_session",
                    arguments={
                        "exercise": summary.exercise_name,
                        "injury_signal": "knee_valgus",
                        "days_ahead": 3,
                    },
                )
            )
            calls.append(
                McpToolCall(
                    server="audio_timer_mcp",
                    tool="tts_coaching",
                    arguments={"text": "부상 예방을 위해 해당 부위 잔여 세트를 종료하고 냉찜질을 권장합니다."},
                )
            )
            return calls

        calls.append(
            McpToolCall(
                server="ui_automation_mcp",
                tool="fleek_record_and_adjust",
                arguments={
                    "exercise": summary.exercise_name,
                    "completed_weight_kg": summary.current_weight_kg,
                    "completed_reps": summary.completed_reps,
                    "next_weight_kg": next_target_weight_kg,
                    "next_reps": next_target_reps,
                },
            )
        )

        target_bpm = 72 if state_class == "AUTONOMOUS_DELOAD" else (130 if state_class == "AUTONOMOUS_OVERLOAD" else 118)
        calls.append(
            McpToolCall(
                server="media_timer_mcp",
                tool="set_rest_timer_and_bpm",
                arguments={"rest_sec": next_rest_sec, "target_bpm": target_bpm},
            )
        )

        if state_class == "AUTONOMOUS_DELOAD":
            tts_msg = f"근피로 감지로 다음 세트를 {next_target_weight_kg}kg, {next_target_reps}회로 감량하고 {next_rest_sec}초 휴식합니다."
        elif state_class == "AUTONOMOUS_OVERLOAD":
            tts_msg = f"수축 속도가 우수합니다. 플릭에 {next_target_weight_kg}kg 증량 및 보너스 {next_target_reps}회를 반영했습니다."
        else:
            tts_msg = f"{summary.completed_reps}회 완료 기록 후 {next_rest_sec}초 휴식을 시작합니다."

        calls.append(
            McpToolCall(
                server="audio_timer_mcp",
                tool="tts_coaching",
                arguments={"text": tts_msg},
            )
        )
        return calls
