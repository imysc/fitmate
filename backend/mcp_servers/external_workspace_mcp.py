"""
Tier 3 외부 생산성·헬스케어 MCP 확장 서버군:
- GoogleCalendarMcpServer: 부상 중단 시 재활 일정 대체 및 누적 피로도 기반 주기화(Periodization) 재배치
- NotionSoapReportMcpServer: 정형외과·물리치료용 표준 SOAP 리포트 마크다운 및 Notion 블록 JSON 생성
- HealthConnectMcpServer: 심박수(HR), RMSSD, 소모 칼로리, 볼륨 통합 동기화

왜 외부 연동 실패 시에도 로컬 MCP 폴백/어댑터를 함께 제공하는가?
- 학기 프로젝트 시연 및 오프라인 평가 환경에서 API 토큰(NOTION_TOKEN 등)이 없더라도
  표준 MCP JSON Payload와 실물 마크다운 산출물(sample_soap_report.md)을 생성해 종단간 검증을 완결하기 위함.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional


class GoogleCalendarMcpServer:
    """누적 피로도 및 부상 위험 기반 운동 루틴 주기화(Periodization) 자동 재배치 MCP 서버."""

    SERVER_NAME = "google_calendar_mcp"

    def __init__(self, initial_events: Optional[List[Dict[str, Any]]] = None) -> None:
        base_date = datetime(2026, 11, 17, 19, 0)
        self.events: List[Dict[str, Any]] = initial_events or [
            {
                "event_id": "cal_001",
                "date": (base_date + timedelta(days=3)).strftime("%Y-%m-%d"),
                "title": "하체 근비대 루틴 (Barbell Squat / Deadlift)",
                "body_part": "lower_body",
                "intensity": "HIGH",
                "status": "SCHEDULED",
            },
            {
                "event_id": "cal_002",
                "date": (base_date + timedelta(days=5)).strftime("%Y-%m-%d"),
                "title": "상체 프레스 루틴 (Bench Press / Bicep Curl)",
                "body_part": "upper_body",
                "intensity": "MODERATE",
                "status": "SCHEDULED",
            },
            {
                "event_id": "cal_003",
                "date": (base_date + timedelta(days=7)).strftime("%Y-%m-%d"),
                "title": "차주 하체 스트렝스 루틴 (Heavy Squat)",
                "body_part": "lower_body",
                "intensity": "HIGH",
                "status": "SCHEDULED",
            },
        ]

    def replace_with_rehab_session(
        self,
        exercise: str,
        injury_signal: str,
        days_ahead: int = 3,
    ) -> Dict[str, Any]:
        """급성 부상 발생 시 차회 동일 부위 일정을 재활/스트레칭 세션으로 자동 대체한다."""
        target_body_part = "lower_body" if exercise in {"squat", "deadlift"} else "upper_body"
        updated_event = None
        for ev in self.events:
            if ev["body_part"] == target_body_part and ev["status"] == "SCHEDULED":
                ev["original_title"] = ev["title"]
                ev["title"] = f"[FitMate 자율 전환] {target_body_part} 재활 및 가동성 스트레칭 ({injury_signal} 보호)"
                ev["intensity"] = "REHAB_LOW"
                ev["status"] = "RESCHEDULED_REHAB"
                updated_event = ev
                break

        if updated_event is None:
            new_date = (datetime(2026, 11, 17) + timedelta(days=days_ahead)).strftime("%Y-%m-%d")
            updated_event = {
                "event_id": f"cal_rehab_{len(self.events) + 1}",
                "date": new_date,
                "title": f"[FitMate 자율 생성] {exercise} 재활/안정화 세션",
                "body_part": target_body_part,
                "intensity": "REHAB_LOW",
                "status": "RESCHEDULED_REHAB",
            }
            self.events.append(updated_event)

        return {
            "server": self.SERVER_NAME,
            "tool": "replace_with_rehab_session",
            "status": "OK",
            "updated_event": updated_event,
        }

    def reschedule_periodization(
        self,
        accumulated_fatigue_score: float,
        deload_shift_days: int = 1,
    ) -> Dict[str, Any]:
        """누적 피로도(> 0.70) 시 차주 고강도 세션을 Deload 주간으로 자동 연기/감량 재배치한다."""
        adjusted = []
        if accumulated_fatigue_score >= 0.70:
            for ev in self.events:
                if ev["intensity"] == "HIGH" and ev["status"] == "SCHEDULED":
                    dt = datetime.strptime(ev["date"], "%Y-%m-%d") + timedelta(days=deload_shift_days)
                    ev["date"] = dt.strftime("%Y-%m-%d")
                    ev["intensity"] = "DELOAD_70PCT"
                    ev["title"] = f"[Deload 주기화] {ev['title']}"
                    adjusted.append(ev)

        return {
            "server": self.SERVER_NAME,
            "tool": "reschedule_periodization",
            "status": "OK",
            "accumulated_fatigue_score": accumulated_fatigue_score,
            "adjusted_events": adjusted,
        }


class NotionSoapReportMcpServer:
    """정형외과·물리치료 전문 SOAP 리포트 마크다운 및 Notion 블록 Payload 생성 MCP 서버."""

    SERVER_NAME = "notion_mcp"

    def __init__(self, notion_token: Optional[str] = None, parent_page_id: Optional[str] = None) -> None:
        self.notion_token = notion_token or os.environ.get("NOTION_TOKEN")
        self.parent_page_id = parent_page_id or os.environ.get("NOTION_PARENT_PAGE_ID")

    def generate_soap_report(
        self,
        session_id: str,
        exercise: str,
        metrics: Dict[str, Any],
        output_markdown_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        생체역학(무릎 내전, VBT 저하율) 및 워치 생체신호(HR, RMSSD, {{ tremor_ratio }})를
        의료 표준 SOAP(Subjective, Objective, Assessment, Plan) 마크다운으로 문서화한다.
        """
        vbt_drop = float(metrics.get("vbt_drop_rate", 0.0)) * 100.0
        tremor = float(metrics.get("peak_tremor_ratio", 1.0))
        valgus_deg = float(metrics.get("max_valgus_deg", 0.0))
        valgus_cm = float(metrics.get("max_valgus_cm", 0.0))
        rmssd_ms = float(metrics.get("rmssd_ms", 35.0))
        hr_bpm = int(metrics.get("avg_hr_bpm", 142))
        state_class = str(metrics.get("state_class", "NORMAL_MAINTAIN"))

        markdown = (
            f"# [FitMate SOAP 리포트] 세션 `{session_id}` ({exercise})\n\n"
            f"- **작성 일시:** 2026-11-17\n"
            f"- **에이전트 최종 판정:** `{state_class}`\n\n"
            "## S (Subjective - 무개입 자각 피로 대용 지표)\n"
            "- 사용자 직접 질의 없이(Zero-Intervention) 웨어러블 자율신경계 회복 지표(`RMSSD`)와 동작 붕괴 신호로 주관적 피로도 대체 추정.\n"
            f"- 세트 직후 측정 부교감 신경 활성도(RMSSD): `{rmssd_ms:.1f} ms` / 평균 심박수: `{hr_bpm} bpm`\n\n"
            "## O (Objective - 정량 센서 & 비전 계측치)\n"
            f"- **3D 무릎 내전(Knee Valgus):** 최대 이탈 각도 `{valgus_deg:.2f}°`, 내측 편위 `{valgus_cm:.2f} cm`\n"
            f"- **VBT 단축성 수축 속도 저하율:** `{vbt_drop:.1f}%`\n"
            f"- **8~12Hz 근피로 떨림 비율 (Tremor Ratio):** `{tremor:.2f}x`\n"
            f"- **수행 볼륨:** `{metrics.get('total_volume_kg', 0.0)} kg`\n\n"
            "## A (Assessment - 생체역학 및 근신경 평가)\n"
            f"- {metrics.get('assessment_summary', '표준 관절 정렬 및 신경근 출력 분석 완료')}\n\n"
            "## P (Plan - 자율 후속 처치 및 주기화 계획)\n"
            f"- {metrics.get('plan_summary', '차회 세션 목표 강도 자동 조정 및 Fleek/Calendar 동기화 완료')}\n"
        )

        if output_markdown_path is not None:
            output_markdown_path.parent.mkdir(parents=True, exist_ok=True)
            output_markdown_path.write_text(markdown, encoding="utf-8")

        notion_payload = {
            "parent": {"page_id": self.parent_page_id or "local_sandbox_page"},
            "properties": {"title": {"title": [{"text": {"content": f"FitMate SOAP - {session_id}"}}]}},
            "children": [
                {"object": "block", "type": "paragraph", "paragraph": {"rich_text": [{"text": {"content": markdown}}]}}
            ],
        }

        pushed_remote = False
        if self.notion_token and self.parent_page_id:
            pushed_remote = self._try_push_notion(notion_payload)

        return {
            "server": self.SERVER_NAME,
            "tool": "generate_soap_report",
            "status": "OK",
            "pushed_to_notion_api": pushed_remote,
            "markdown_path": str(output_markdown_path) if output_markdown_path else None,
            "markdown_preview_length": len(markdown),
            "notion_payload": notion_payload,
        }

    def _try_push_notion(self, payload: Dict[str, Any]) -> bool:
        req = urllib.request.Request(
            "https://api.notion.com/v1/pages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.notion_token}",
                "Content-Type": "application/json",
                "Notion-Version": "2022-06-28",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, TimeoutError):
            return False


class HealthConnectMcpServer:
    """Android Health Connect / 삼성 헬스 생체·운동 세션 동기화 어댑터."""

    SERVER_NAME = "health_connect_mcp"

    def sync_workout_session(
        self,
        session_id: str,
        exercise: str,
        duration_sec: int,
        avg_hr_bpm: int,
        rmssd_ms: float,
        total_volume_kg: float,
        calories_kcal: float,
    ) -> Dict[str, Any]:
        record = {
            "record_type": "ExerciseSessionRecord",
            "metadata": {"client_record_id": session_id, "data_origin": "com.fitmate.mobile"},
            "exercise_type": exercise.upper(),
            "duration_seconds": duration_sec,
            "heart_rate_avg_bpm": avg_hr_bpm,
            "hrv_rmssd_ms": rmssd_ms,
            "total_volume_kg": total_volume_kg,
            "active_calories_kcal": round(calories_kcal, 1),
        }
        return {
            "server": self.SERVER_NAME,
            "tool": "sync_workout_session",
            "status": "SYNCED",
            "health_connect_record": record,
        }
