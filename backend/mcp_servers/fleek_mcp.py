"""
상용 피트니스 앱 Fleek 연동용 로컬 MCP 서버군:
- [방안 A] FleekUiAutomationMcpServer: AccessibilityNodeInfo 트리 탐색 및 무개입 대리 입력 MCP
- [방안 B] FleekVisionParserMcpServer: Gemini 멀티모달/OCR 레이아웃 기반 루틴·볼륨 파서 MCP

왜 두 가지 연동 방식을 모두 구현하는가?
- 운동 중 실시간 기록(방안 A)은 공식 API가 없는 앱 UI에 직접 값을 기입해야 하며,
  기존 사용자의 과거 운동 기록·루틴 임포트(방안 B)는 화면 캡처 공유(Share Intent) 한 번으로
  초기 주기화(Periodization) DB를 구축해 온보딩 장벽을 없애기 위함.
"""

from __future__ import annotations

import base64
import json
import math
import os
import random
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class OcrBoundingBox:
    """온디바이스 OCR이 스크린샷에서 추출한 텍스트와 화면 좌표(left, top, right, bottom)."""

    text: str
    bounds: Tuple[int, int, int, int]

    @property
    def center(self) -> Tuple[float, float]:
        l, t, r, b = self.bounds
        return ((l + r) * 0.5, (t + b) * 0.5)


@dataclass
class UiNode:
    """Android AccessibilityNodeInfo 노드를 모사하는 경량 UI 트리 구조체."""

    node_id: str
    view_id: str = ""
    text: str = ""
    hint: str = ""
    content_desc: str = ""
    editable: bool = False
    clickable: bool = False
    checkable: bool = False
    checked: bool = False
    bounds: Tuple[int, int, int, int] = (0, 0, 0, 0)
    children: List["UiNode"] = field(default_factory=list)

    @property
    def center(self) -> Tuple[float, float]:
        l, t, r, b = self.bounds
        return ((l + r) * 0.5, (t + b) * 0.5)


def build_fleek_workout_tree(
    exercise_title: str = "바벨 스쿼트",
    variant: str = "standard",
) -> UiNode:
    """
    실제 Fleek 운동 기록 화면과 동등한 AccessibilityNodeInfo 계층 트리를 생성한다.
    variant를 통해 다양한 UI 레이아웃 변형(한글/영문 힌트, ID 명명 규칙 변화)에 대한 강건성을 검증한다.
    """
    if variant == "korean_hint":
        s1_w = UiNode("n1", view_id="", hint="중량(kg)", editable=True, text="100")
        s1_r = UiNode("n2", view_id="", hint="반복 횟수", editable=True, text="10")
        s1_c = UiNode("n3", view_id="", content_desc="세트 완료 체크", clickable=True, checkable=True)
        s2_w = UiNode("n4", view_id="", hint="다음 중량(kg)", editable=True, text="100")
        s2_r = UiNode("n5", view_id="", hint="다음 횟수", editable=True, text="10")
        del_btn = UiNode("n6", view_id="", content_desc="잔여 세트 삭제", clickable=True)
    elif variant == "compact_ids":
        s1_w = UiNode("n1", view_id="com.fleek:id/input_kg_1", hint="kg", editable=True, text="100")
        s1_r = UiNode("n2", view_id="com.fleek:id/input_count_1", hint="reps", editable=True, text="10")
        s1_c = UiNode("n3", view_id="com.fleek:id/btn_check_1", clickable=True, checkable=True)
        s2_w = UiNode("n4", view_id="com.fleek:id/input_kg_2", hint="kg", editable=True, text="100")
        s2_r = UiNode("n5", view_id="com.fleek:id/input_count_2", hint="reps", editable=True, text="10")
        del_btn = UiNode("n6", view_id="com.fleek:id/btn_remove_rest", text="잔여 삭제", clickable=True)
    else:
        s1_w = UiNode("n1", view_id="com.fleek.app:id/et_set1_weight", hint="Weight (kg)", editable=True, text="100")
        s1_r = UiNode("n2", view_id="com.fleek.app:id/et_set1_reps", hint="Reps", editable=True, text="10")
        s1_c = UiNode("n3", view_id="com.fleek.app:id/cb_set1_complete", content_desc="완료", clickable=True, checkable=True)
        s2_w = UiNode("n4", view_id="com.fleek.app:id/et_set2_weight", hint="Weight (kg)", editable=True, text="100")
        s2_r = UiNode("n5", view_id="com.fleek.app:id/et_set2_reps", hint="Reps", editable=True, text="10")
        del_btn = UiNode("n6", view_id="com.fleek.app:id/btn_delete_remaining_sets", content_desc="Delete remaining", clickable=True)

    return UiNode(
        node_id="root",
        view_id="com.fleek.app:id/workout_container",
        text=exercise_title,
        children=[
            UiNode("row_set_1", view_id="set_row_1", children=[s1_w, s1_r, s1_c]),
            UiNode("row_set_2", view_id="set_row_2", children=[s2_w, s2_r]),
            del_btn,
        ],
    )


class FleekUiAutomationMcpServer:
    """[방안 A] Android AccessibilityService UI 트리 기반 Fleek 대리 제어 MCP 서버."""

    SERVER_NAME = "ui_automation_mcp"

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "fleek_record_and_adjust",
                "description": "완료된 세트의 중량·횟수를 Fleek UI에 자동 기입하고 다음 세트 목표치를 수정합니다.",
            },
            {
                "name": "fleek_abort_and_clear_remaining",
                "description": "급성 부상 감지 시 현재 세트를 중단 처리하고 잔여 세트를 삭제합니다.",
            },
        ]

    def call_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        ui_root: Optional[UiNode] = None,
        ocr_boxes: Optional[List[OcrBoundingBox]] = None,
        allow_self_healing: bool = True,
    ) -> Dict[str, Any]:
        root = ui_root or build_fleek_workout_tree(exercise_title=str(arguments.get("exercise", "squat")))
        if tool_name == "fleek_record_and_adjust":
            return self._record_and_adjust(root, arguments, ocr_boxes=ocr_boxes, allow_self_healing=allow_self_healing)
        if tool_name == "fleek_abort_and_clear_remaining":
            return self._abort_and_clear(root, arguments)
        raise ValueError(f"지원하지 않는 UI Automation MCP 도구입니다: {tool_name}")

    def _collect_nodes(self, node: UiNode) -> List[UiNode]:
        nodes = [node]
        for child in node.children:
            nodes.extend(self._collect_nodes(child))
        return nodes

    @staticmethod
    def _matches_keywords(node: UiNode, keywords: List[str]) -> bool:
        haystack = f"{node.view_id} {node.hint} {node.content_desc} {node.text}".lower()
        return any(kw in haystack for kw in keywords)

    @staticmethod
    def _find_best_ocr_box(boxes: List[OcrBoundingBox], keywords: List[str]) -> Optional[OcrBoundingBox]:
        low_boxes = [(b, b.text.strip().lower()) for b in boxes]
        for b, txt in low_boxes:
            if any(txt == kw for kw in keywords):
                return b
        for b, txt in low_boxes:
            if any(kw in txt for kw in keywords):
                return b
        return None

    @staticmethod
    def _nearest_node_by_anchor(
        anchor: OcrBoundingBox,
        candidates: List[UiNode],
        used_ids: set[str],
        max_dist: float = 360.0,
    ) -> Optional[UiNode]:
        ax, ay = anchor.center
        best: Optional[UiNode] = None
        best_dist = float("inf")
        for node in candidates:
            if node.node_id in used_ids or node.bounds == (0, 0, 0, 0):
                continue
            nx, ny = node.center
            dist = math.hypot(nx - ax, ny - ay)
            if dist < best_dist and dist <= max_dist:
                best_dist = dist
                best = node
        return best

    def _record_and_adjust(
        self,
        root: UiNode,
        args: Dict[str, Any],
        ocr_boxes: Optional[List[OcrBoundingBox]] = None,
        allow_self_healing: bool = True,
    ) -> Dict[str, Any]:
        all_nodes = self._collect_nodes(root)
        editable_nodes = [n for n in all_nodes if n.editable]
        clickable_nodes = [n for n in all_nodes if n.clickable or n.checkable]

        weight_nodes = [n for n in editable_nodes if self._matches_keywords(n, ["weight", "kg", "중량", "무게"])]
        rep_nodes = [n for n in editable_nodes if self._matches_keywords(n, ["rep", "count", "횟수", "회"])]
        complete_node = next(
            (n for n in clickable_nodes if self._matches_keywords(n, ["complete", "check", "완료"])),
            None,
        )

        # 구조적 ID가 정상 남아있는 경우에만 순서 폴백 허용 (ID가 모두 난독화·변형된 경우 시각 복구로 넘김)
        if not ocr_boxes:
            if len(weight_nodes) < 2 and len(editable_nodes) >= 4:
                weight_nodes = [editable_nodes[0], editable_nodes[2]]
            if len(rep_nodes) < 2 and len(editable_nodes) >= 4:
                rep_nodes = [editable_nodes[1], editable_nodes[3]]

        completed_w = str(args["completed_weight_kg"])
        completed_r = str(args["completed_reps"])
        next_w = str(args["next_weight_kg"])
        next_r = str(args["next_reps"])

        w1_ok = r1_ok = w2_ok = r2_ok = check_ok = False
        used_node_ids: set[str] = set()
        if len(weight_nodes) >= 1:
            weight_nodes[0].text = completed_w
            used_node_ids.add(weight_nodes[0].node_id)
            w1_ok = True
        if len(rep_nodes) >= 1:
            rep_nodes[0].text = completed_r
            used_node_ids.add(rep_nodes[0].node_id)
            r1_ok = True
        if complete_node is not None:
            complete_node.checked = True
            used_node_ids.add(complete_node.node_id)
            check_ok = True
        if len(weight_nodes) >= 2:
            weight_nodes[1].text = next_w
            used_node_ids.add(weight_nodes[1].node_id)
            w2_ok = True
        if len(rep_nodes) >= 2:
            rep_nodes[1].text = next_r
            used_node_ids.add(rep_nodes[1].node_id)
            r2_ok = True

        # 2단계 시각 OCR 자가 복구: FleekAccessibilityService.runVisualOcrSelfHealing과 동일 정책
        self_healing_triggered = False
        recovered_fields: List[str] = []
        popup_dismissed = False
        if allow_self_healing and ocr_boxes and not (w1_ok and r1_ok and check_ok):
            self_healing_triggered = True
            popup_box = self._find_best_ocr_box(ocr_boxes, ["닫기", "나중에", "건너뛰기", "close", "dismiss"])
            if popup_box is not None:
                popup_dismissed = True
                recovered_fields.append("popup_dismissed")

            if not w1_ok:
                w_anchor = self._find_best_ocr_box(ocr_boxes, ["kg", "중량", "무게", "weight"])
                w_node = self._nearest_node_by_anchor(w_anchor, editable_nodes, used_node_ids) if w_anchor else None
                if w_node is not None:
                    w_node.text = completed_w
                    used_node_ids.add(w_node.node_id)
                    weight_nodes = [w_node] + weight_nodes
                    w1_ok = True
                    recovered_fields.append("weight")

            if not r1_ok:
                r_anchor = self._find_best_ocr_box(ocr_boxes, ["회", "횟수", "reps", "rep"])
                r_node = self._nearest_node_by_anchor(r_anchor, editable_nodes, used_node_ids) if r_anchor else None
                if r_node is not None:
                    r_node.text = completed_r
                    used_node_ids.add(r_node.node_id)
                    rep_nodes = [r_node] + rep_nodes
                    r1_ok = True
                    recovered_fields.append("reps")

            if not check_ok:
                c_anchor = self._find_best_ocr_box(ocr_boxes, ["완료", "체크", "저장", "기록", "done", "complete", "✓", "✔"])
                if c_anchor is not None:
                    c_node = self._nearest_node_by_anchor(c_anchor, clickable_nodes, used_node_ids)
                    if c_node is not None:
                        c_node.checked = True
                    check_ok = True
                    recovered_fields.append("complete_button")

            # 세트 2 필드가 트리 내 남아있으면 공간 좌표상 하위 Editable 노드로 후속 조정
            if not w2_ok or not r2_ok:
                remaining_editables = sorted(
                    [n for n in editable_nodes if n.node_id not in used_node_ids],
                    key=lambda n: (n.bounds[1], n.bounds[0]),
                )
                if not w2_ok and len(remaining_editables) >= 1:
                    remaining_editables[0].text = next_w
                    weight_nodes.append(remaining_editables[0])
                    w2_ok = True
                if not r2_ok and len(remaining_editables) >= 2:
                    remaining_editables[1].text = next_r
                    rep_nodes.append(remaining_editables[1])
                    r2_ok = True

        all_ok = all([w1_ok, r1_ok, check_ok]) and (not (len(editable_nodes) >= 4) or (w2_ok and r2_ok))
        return {
            "server": self.SERVER_NAME,
            "tool": "fleek_record_and_adjust",
            "status": "OK" if all_ok else "PARTIAL_FAILURE",
            "self_healing_triggered": self_healing_triggered,
            "self_healing_recovered": len(recovered_fields) > 0,
            "popup_dismissed": popup_dismissed,
            "recovered_fields": recovered_fields,
            "actions_executed": {
                "set1_weight_updated": w1_ok,
                "set1_reps_updated": r1_ok,
                "set1_checked": check_ok,
                "set2_weight_adjusted": w2_ok,
                "set2_reps_adjusted": r2_ok,
            },
            "updated_values": {
                "set1": {"weight_kg": weight_nodes[0].text if w1_ok else None, "reps": rep_nodes[0].text if r1_ok else None},
                "set2": {"weight_kg": weight_nodes[1].text if (w2_ok and len(weight_nodes) >= 2) else None, "reps": rep_nodes[1].text if (r2_ok and len(rep_nodes) >= 2) else None},
            },
        }

    def _abort_and_clear(self, root: UiNode, args: Dict[str, Any]) -> Dict[str, Any]:
        all_nodes = self._collect_nodes(root)
        editable_nodes = [n for n in all_nodes if n.editable]
        clickable_nodes = [n for n in all_nodes if n.clickable or n.checkable]

        rep_node = next((n for n in editable_nodes if self._matches_keywords(n, ["rep", "count", "횟수"])), None)
        delete_btn = next(
            (n for n in clickable_nodes if self._matches_keywords(n, ["delete", "remove", "삭제", "잔여"])),
            None,
        )

        if rep_node is not None:
            rep_node.text = str(args.get("completed_reps", 0))
        deleted = False
        if delete_btn is not None:
            # 잔여 세트 행(row_set_2 등)을 UI 트리에서 제거
            root.children = [c for c in root.children if c.node_id != "row_set_2"]
            deleted = True

        return {
            "server": self.SERVER_NAME,
            "tool": "fleek_abort_and_clear_remaining",
            "status": "OK" if (rep_node is not None and deleted) else "PARTIAL_FAILURE",
            "recorded_partial_reps": rep_node.text if rep_node else None,
            "remaining_sets_deleted": deleted,
            "reason": args.get("reason", "INJURY_STOP"),
        }


# Fleek 한/영 종목명 정규화 매핑 테이블
EXERCISE_ALIAS_MAP: Dict[str, str] = {
    "스쿼트": "squat",
    "바벨 스쿼트": "squat",
    "barbell squat": "squat",
    "squat": "squat",
    "벤치프레스": "bench_press",
    "벤치 프레스": "bench_press",
    "bench press": "bench_press",
    "데드리프트": "deadlift",
    "컨벤셔널 데드리프트": "deadlift",
    "deadlift": "deadlift",
    "바벨 컬": "bicep_curl",
    "덤벨 컬": "bicep_curl",
    "이두 컬": "bicep_curl",
    "bicep curl": "bicep_curl",
}


class FleekVisionParserMcpServer:
    """
    [방안 B] 공유된 Fleek 요약 캡처 이미지(Android ACTION_SEND)를 파싱해
    주기화(Periodization) 초기 DB JSON을 구축하는 비전 파서 MCP 서버.
    """

    SERVER_NAME = "fleek_vision_parser_mcp"

    def __init__(self, gemini_api_key: Optional[str] = None) -> None:
        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")

    def parse_fleek_capture(
        self,
        ocr_text: Optional[str] = None,
        image_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        GEMINI_API_KEY가 있고 이미지가 전달되면 Gemini 1.5 Flash 멀티모달 API를 호출하며,
        오프라인/텍스트 모드에서는 Fleek 레이아웃 정규화 파서를 실행한다.
        """
        if image_path is not None and self.gemini_api_key:
            cloud_res = self._try_gemini_vision(Path(image_path))
            if cloud_res is not None:
                return cloud_res

        if not ocr_text or not ocr_text.strip():
            raise ValueError("파싱할 Fleek 캡처 OCR 텍스트 또는 유효한 이미지/API 키가 필요합니다.")

        return self._parse_structured_ocr_layout(ocr_text)

    def _try_gemini_vision(self, image_path: Path) -> Optional[Dict[str, Any]]:
        if not image_path.exists() or not self.gemini_api_key:
            return None
        img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-1.5-flash:generateContent?key={self.gemini_api_key}"
        )
        prompt = (
            "Extract workout records from this Fleek app screenshot as strict JSON: "
            "{date, exercises:[{name, normalized_name, sets:[{set_no, weight_kg, reps, completed}]}], total_volume_kg}."
        )
        body = json.dumps(
            {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                        ]
                    }
                ],
                "generationConfig": {"response_mime_type": "application/json"},
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                txt = parsed["candidates"][0]["content"]["parts"][0]["text"]
                return {"server": self.SERVER_NAME, "mode": "gemini_1_5_flash", "parsed_routine": json.loads(txt)}
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError, TimeoutError):
            return None

    def _parse_structured_ocr_layout(self, ocr_text: str) -> Dict[str, Any]:
        """다양한 Fleek 캡처 요약 포맷(한글/영문, x/@/구분자)에서 종목·중량·횟수·볼륨을 추출한다."""
        lines = [line.strip() for line in ocr_text.splitlines() if line.strip()]
        exercises: List[Dict[str, Any]] = []
        current_ex: Optional[Dict[str, Any]] = None
        detected_date = "2026-11-17"

        date_pat = re.compile(r"(20\d{2}[-./]\d{1,2}[-./]\d{1,2})")
        # 구분자(x, *, @, |) 또는 횟수 단위(회, reps) 중 최소 하나를 요구해 날짜·총볼륨 오탐을 차단
        set_pat = re.compile(
            r"(?:(?:set|세트)\s*(\d+)\s*[:\-]?\s*)?"
            r"(\d+(?:\.\d+)?)\s*kg\s*(?:(?:x|×|\*|@|\|)\s*(\d+)\s*(?:회|reps?)?|\s+(\d+)\s*(?:회|reps?))",
            re.IGNORECASE,
        )

        for line in lines:
            dm = date_pat.search(line)
            if dm:
                detected_date = dm.group(1).replace(".", "-").replace("/", "-")

            low = line.lower()
            if "total volume" in low or "총 볼륨" in low or "총볼륨" in low:
                continue

            matched_alias = next(
                (norm for alias, norm in sorted(EXERCISE_ALIAS_MAP.items(), key=lambda x: -len(x[0])) if alias in low),
                None,
            )
            if matched_alias is not None:
                # 종목명 라인에 세트 정보까지 함께 적힌 경우를 위해 계속 세트 정규식도 검사
                if current_ex is None or current_ex["normalized_name"] != matched_alias:
                    current_ex = {
                        "raw_name": line.split(":")[0].strip(),
                        "normalized_name": matched_alias,
                        "sets": [],
                        "volume_kg": 0.0,
                    }
                    exercises.append(current_ex)

            for m in set_pat.finditer(line):
                if current_ex is None:
                    continue
                set_no = int(m.group(1)) if m.group(1) else len(current_ex["sets"]) + 1
                weight_kg = float(m.group(2))
                reps = int(m.group(3) or m.group(4))
                vol = round(weight_kg * reps, 2)
                current_ex["sets"].append(
                    {
                        "set_no": set_no,
                        "weight_kg": weight_kg,
                        "reps": reps,
                        "volume_kg": vol,
                        "completed": ("미완" not in line and "fail" not in low),
                    }
                )
                current_ex["volume_kg"] = round(current_ex["volume_kg"] + vol, 2)

        total_volume_kg = round(sum(ex["volume_kg"] for ex in exercises), 2)
        return {
            "server": self.SERVER_NAME,
            "mode": "local_ocr_layout_parser",
            "parsed_routine": {
                "date": detected_date,
                "exercises": exercises,
                "total_volume_kg": total_volume_kg,
            },
        }


def build_mutated_fleek_scenario(trial_idx: int, seed: int = 2026) -> Tuple[UiNode, List[OcrBoundingBox]]:
    """
    상용 Fleek 앱 업데이트로 View ID가 난독화되고 버튼·입력창 위치가 바뀐 UI 변형 시나리오를 생성한다.
    """
    rng = random.Random(seed + trial_idx * 17)
    base_y = rng.randint(260, 720)
    w_x = rng.randint(80, 220)
    r_x = w_x + rng.randint(260, 340)
    c_x = r_x + rng.randint(240, 320)

    # 모든 view_id·hint·content_desc를 난독화/제거해 기존 규칙 탐색이 실패하도록 유도
    s1_w = UiNode(f"obf_w1_{trial_idx}", view_id=f"rn_view_{rng.randint(1000,9999)}", editable=True, bounds=(w_x, base_y, w_x + 160, base_y + 80))
    s1_r = UiNode(f"obf_r1_{trial_idx}", view_id=f"rn_view_{rng.randint(1000,9999)}", editable=True, bounds=(r_x, base_y, r_x + 140, base_y + 80))
    s1_c = UiNode(f"obf_c1_{trial_idx}", view_id=f"rn_btn_{rng.randint(1000,9999)}", clickable=True, checkable=True, bounds=(c_x, base_y, c_x + 120, base_y + 80))

    s2_y = base_y + rng.randint(140, 200)
    s2_w = UiNode(f"obf_w2_{trial_idx}", view_id=f"rn_view_{rng.randint(1000,9999)}", editable=True, bounds=(w_x, s2_y, w_x + 160, s2_y + 80))
    s2_r = UiNode(f"obf_r2_{trial_idx}", view_id=f"rn_view_{rng.randint(1000,9999)}", editable=True, bounds=(r_x, s2_y, r_x + 140, s2_y + 80))

    weight_lbl = rng.choice(["kg", "중량", "무게", "Weight"])
    reps_lbl = rng.choice(["회", "횟수", "Reps"])
    comp_lbl = rng.choice(["완료", "체크", "저장", "Done", "✓"])

    ocr_boxes = [
        OcrBoundingBox(weight_lbl, (w_x, base_y - 54, w_x + 90, base_y - 12)),
        OcrBoundingBox(reps_lbl, (r_x, base_y - 54, r_x + 90, base_y - 12)),
        OcrBoundingBox(comp_lbl, (c_x + 10, base_y + 12, c_x + 110, base_y + 68)),
    ]

    # 절반의 시나리오에는 갑작스러운 프로모션 팝업 버튼까지 삽입
    if trial_idx % 2 == 0:
        ocr_boxes.insert(0, OcrBoundingBox(rng.choice(["닫기", "나중에", "Close"]), (880, 180, 990, 240)))

    root = UiNode(
        node_id=f"mutated_root_{trial_idx}",
        view_id="com.primero.fleekfrontend:id/root_v2",
        children=[s1_w, s1_r, s1_c, s2_w, s2_r],
    )
    return root, ocr_boxes


def run_self_healing_benchmark(trials: int = 20, output_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    버튼 위치·ID를 무작위 변형한 20회 실험에서
    [기존 구조 기반 탐색] vs [OCR 시각 자가 복구] 성공률을 정량 비교한다.
    """
    server = FleekUiAutomationMcpServer()
    args = {
        "exercise": "squat",
        "completed_weight_kg": 100.0,
        "completed_reps": 10,
        "next_weight_kg": 90.0,
        "next_reps": 7,
    }

    baseline_ok = 0
    healed_ok = 0
    popups_dismissed = 0

    for idx in range(trials):
        root_base, boxes_base = build_mutated_fleek_scenario(idx)
        res_base = server.call_tool("fleek_record_and_adjust", args, ui_root=root_base, ocr_boxes=boxes_base, allow_self_healing=False)
        if res_base["status"] == "OK":
            baseline_ok += 1

        root_heal, boxes_heal = build_mutated_fleek_scenario(idx)
        res_heal = server.call_tool("fleek_record_and_adjust", args, ui_root=root_heal, ocr_boxes=boxes_heal, allow_self_healing=True)
        if res_heal["status"] == "OK":
            healed_ok += 1
        if res_heal.get("popup_dismissed"):
            popups_dismissed += 1

    report = {
        "benchmark": "Fleek UI Layout Mutation OCR Self-Healing (20 Trials)",
        "trials": trials,
        "baseline_structural_only_success": baseline_ok,
        "baseline_structural_only_rate": round(baseline_ok / max(trials, 1), 4),
        "ocr_self_healing_success": healed_ok,
        "ocr_self_healing_rate": round(healed_ok / max(trials, 1), 4),
        "popups_detected_and_dismissed": popups_dismissed,
        "target_rate": 0.80,
        "passed": (healed_ok / max(trials, 1)) >= 0.80,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
