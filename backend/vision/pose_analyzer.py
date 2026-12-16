"""
MediaPipe 33개 3D 관절 좌표 기반 생체역학(3D 관절각, 무릎 내전 변위) 및
VBT(Velocity-Based Training) 단축성 수축 속도 저하율 추적 모듈.

왜 3D 벡터 내적과 정면 투영 평면(X-Y) 편위를 함께 사용하는가?
- 스쿼트·데드리프트 깊이(굴곡각)는 3D 공간(depth Z 포함) 벡터 내적으로 정확히 측정해야 하지만,
  전방십자인대(ACL) 부상을 유발하는 무릎 내전(Knee Valgus)은 정면 투영 평면에서
  골반-발목 정렬선 대비 무릎 중심이 안쪽으로 꺾이는 횡방향(X) 이탈이므로
  투영 편위(>= 8cm)와 이탈 각도(>= 8°)를 동시에 감시해야 급성 부상을 놓치지 않기 때문.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# MediaPipe Pose 33 관절 표준 인덱스
LANDMARK_INDICES: Dict[str, int] = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


@dataclass
class ValgusAssessment:
    """단일 프레임의 무릎 내전(Knee Valgus) 및 3D 관절각 평가 결과."""

    left_knee_angle_deg: float
    right_knee_angle_deg: float
    left_valgus_cm: float
    right_valgus_cm: float
    left_valgus_deg: float
    right_valgus_deg: float
    max_valgus_cm: float
    max_valgus_deg: float
    is_valgus_hazard: bool


@dataclass
class VbtRepResult:
    """단축성 수축(Concentric Phase) 속도 저하율 평가 결과."""

    rep_velocities_mps: List[float]
    baseline_velocity_mps: float
    latest_velocity_mps: float
    vbt_drop_rate: float
    is_vbt_fatigued: bool


def compute_joint_angle_3d(p_proximal: np.ndarray, p_joint: np.ndarray, p_distal: np.ndarray) -> float:
    """
    3차원 관절 좌표 3점(예: 골반-무릎-발목)의 벡터 내적으로 관절 각도(°)를 산출한다.
    """
    v1 = p_proximal.astype(np.float64) - p_joint.astype(np.float64)
    v2 = p_distal.astype(np.float64) - p_joint.astype(np.float64)

    norm_prod = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if norm_prod < 1e-8:
        raise ValueError("관절 좌표 간 거리가 0에 가까워 3D 각도를 계산할 수 없습니다.")

    cos_theta = float(np.clip(np.dot(v1, v2) / norm_prod, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def evaluate_frontal_valgus(
    hip_xyz: np.ndarray,
    knee_xyz: np.ndarray,
    ankle_xyz: np.ndarray,
    side: str,
    coord_unit_to_cm: float = 100.0,
) -> Tuple[float, float]:
    """
    정면 투영 평면(X-Y)에서 골반-발목 직선 대비 무릎 중심의 내측(안쪽) 편위(cm)와 각도(°)를 계산한다.

    좌표계 규약:
    - 카메라 정면 응시 기준, 화면 왼쪽(+)이 피험자의 오른쪽, 화면 오른쪽(-)이 왼쪽이거나
      표준 인체 좌표(X: 좌->우 양수, Y: 위->아래 또는 아래->위) 기준에서
      부호화된 외적(cross_z)을 통해 바깥쪽(Varus)이 아닌 안쪽(Valgus) 무너짐만 가중 식별함.
    """
    hip_xy = hip_xyz[:2].astype(np.float64)
    knee_xy = knee_xyz[:2].astype(np.float64)
    ankle_xy = ankle_xyz[:2].astype(np.float64)

    v_ha = ankle_xy - hip_xy
    v_hk = knee_xy - hip_xy
    ha_len = float(np.linalg.norm(v_ha))
    hk_len = float(np.linalg.norm(v_hk))

    if ha_len < 1e-6 or hk_len < 1e-6:
        raise ValueError("골반-발목-무릎 정면 투영 길이가 유효하지 않습니다.")

    # 골반->발목 벡터 대비 골반->무릎 벡터의 2D 외적(부호 포함 수직 편위)
    # 왼쪽 다리(x < 0 측)는 +X(중앙선) 이동이 내전(Valgus), 오른쪽 다리(x > 0 측)는 -X 이동이 내전
    cross_z = float(v_ha[0] * v_hk[1] - v_ha[1] * v_hk[0])
    signed_lateral_m = cross_z / ha_len

    # 정면 투영 X좌표 기준 중앙선 방향 내측 변위 판별
    if side == "left":
        # Y축이 위쪽(+)일 때 v_ha.y < 0 이므로, knee가 안쪽(+X)으로 꺾이면 cross_z < 0 -> -signed_lateral_m > 0
        # Y축 방향 부호에 무관하게 x_mid 대비 무릎 x의 내측 편위 크기를 계산하기 위해 x 방향 체크 병행
        mid_x_on_line = hip_xy[0] + v_ha[0] * ((knee_xy[1] - hip_xy[1]) / (v_ha[1] if abs(v_ha[1]) > 1e-6 else 1.0))
        inward_dx = knee_xy[0] - mid_x_on_line
    else:
        mid_x_on_line = hip_xy[0] + v_ha[0] * ((knee_xy[1] - hip_xy[1]) / (v_ha[1] if abs(v_ha[1]) > 1e-6 else 1.0))
        inward_dx = mid_x_on_line - knee_xy[0]

    # 외적 기반 직교 편위 거리와 내측 방향성을 결합해 안쪽 꺾임(Valgus)만 양수로 추출
    if inward_dx <= 0.0:
        return 0.0, 0.0

    valgus_cm = abs(signed_lateral_m) * coord_unit_to_cm
    cos_alpha = float(np.clip(np.dot(v_ha, v_hk) / (ha_len * hk_len), -1.0, 1.0))
    valgus_deg = float(np.degrees(np.arccos(cos_alpha)))
    return float(valgus_cm), float(valgus_deg)


class PoseBiomechanicsAnalyzer:
    """MediaPipe Pose 33개 3D 관절 좌표 분석기 (실제 PoseLandmarker 옵션 연동 포함)."""

    def __init__(
        self,
        valgus_cm_threshold: float = 8.0,
        valgus_deg_threshold: float = 8.0,
        coord_unit_to_cm: float = 100.0,
        pose_task_model_path: Optional[Path] = None,
    ) -> None:
        self.valgus_cm_threshold = valgus_cm_threshold
        self.valgus_deg_threshold = valgus_deg_threshold
        self.coord_unit_to_cm = coord_unit_to_cm
        self._landmarker = None

        if pose_task_model_path is not None and Path(pose_task_model_path).exists():
            self._init_mediapipe_landmarker(Path(pose_task_model_path))

    def _init_mediapipe_landmarker(self, model_path: Path) -> None:
        """MediaPipe 0.10.x Tasks API PoseLandmarker 지연 초기화."""
        import mediapipe as mp

        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    def extract_landmarks_from_rgb(self, rgb_image: np.ndarray) -> np.ndarray:
        """실제 RGB 프레임에서 (33, 3) 3D 월드 관절 좌표를 추출한다."""
        world_pts, _ = self.extract_world_and_normalized_landmarks(rgb_image)
        return world_pts

    def extract_world_and_normalized_landmarks(self, rgb_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """실제 RGB 프레임에서 3D 월드 관절 좌표(m)와 2D 정규화 영상 좌표(0~1)를 동시에 추출한다."""
        if self._landmarker is None:
            raise RuntimeError("PoseLandmarker 모델 파일(.task)이 로드되지 않았습니다.")
        import mediapipe as mp

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        result = self._landmarker.detect(mp_image)
        if not result.pose_world_landmarks or not result.pose_landmarks:
            raise ValueError("영상 프레임에서 인체 포즈 관절을 검출하지 못했습니다.")
        world_pts = np.array([[lm.x, lm.y, lm.z] for lm in result.pose_world_landmarks[0]], dtype=np.float32)
        norm_pts = np.array([[lm.x, lm.y, lm.z] for lm in result.pose_landmarks[0]], dtype=np.float32)
        return world_pts, norm_pts

    def analyze_lower_body(self, landmarks_33x3: np.ndarray) -> ValgusAssessment:
        """(33, 3) 3D 관절 좌표에서 양측 무릎 굴곡각 및 무릎 내전 부상 위험을 판정한다."""
        if landmarks_33x3.shape != (33, 3):
            raise ValueError(f"landmarks_33x3 형상은 (33, 3)이어야 합니다: {landmarks_33x3.shape}")

        l_hip = landmarks_33x3[LANDMARK_INDICES["left_hip"]]
        l_knee = landmarks_33x3[LANDMARK_INDICES["left_knee"]]
        l_ankle = landmarks_33x3[LANDMARK_INDICES["left_ankle"]]

        r_hip = landmarks_33x3[LANDMARK_INDICES["right_hip"]]
        r_knee = landmarks_33x3[LANDMARK_INDICES["right_knee"]]
        r_ankle = landmarks_33x3[LANDMARK_INDICES["right_ankle"]]

        l_angle = compute_joint_angle_3d(l_hip, l_knee, l_ankle)
        r_angle = compute_joint_angle_3d(r_hip, r_knee, r_ankle)

        l_v_cm, l_v_deg = evaluate_frontal_valgus(l_hip, l_knee, l_ankle, "left", self.coord_unit_to_cm)
        r_v_cm, r_v_deg = evaluate_frontal_valgus(r_hip, r_knee, r_ankle, "right", self.coord_unit_to_cm)

        max_cm = max(l_v_cm, r_v_cm)
        max_deg = max(l_v_deg, r_v_deg)
        is_hazard = (max_cm >= self.valgus_cm_threshold) or (max_deg >= self.valgus_deg_threshold)

        return ValgusAssessment(
            left_knee_angle_deg=round(l_angle, 2),
            right_knee_angle_deg=round(r_angle, 2),
            left_valgus_cm=round(l_v_cm, 2),
            right_valgus_cm=round(r_v_cm, 2),
            left_valgus_deg=round(l_v_deg, 2),
            right_valgus_deg=round(r_v_deg, 2),
            max_valgus_cm=round(max_cm, 2),
            max_valgus_deg=round(max_deg, 2),
            is_valgus_hazard=bool(is_hazard),
        )


class VbtVelocityTracker:
    """
    30fps 골반 중심 수직 궤적에서 단축성 수축(Concentric Phase) 속도 저하율({{ vbt_drop_rate }})을 추적한다.

    왜 전체 주기가 아닌 단축성 수축(상승 구간)의 평균 속도를 추출하는가?
    - 중력을 이기며 바벨/신체를 밀어 올리는 단축성 수축 속도가 근신경계의 순수 출력과 피로 누적을
      가장 정직하게 반영하기 때문 (신장성 하강 속도는 중력 낙하로 인해 피로 시에도 변동이 적음).
    """

    def __init__(
        self,
        fps: float = 30.0,
        min_concentric_vel_mps: float = 0.12,
        min_concentric_frames: int = 5,
        fatigue_drop_threshold: float = 0.35,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps는 양수여야 합니다.")
        self.fps = fps
        self.dt = 1.0 / fps
        self.min_concentric_vel_mps = min_concentric_vel_mps
        self.min_concentric_frames = min_concentric_frames
        self.fatigue_drop_threshold = fatigue_drop_threshold

    def evaluate_set_trajectory(self, pelvis_y_meters: np.ndarray) -> VbtRepResult:
        """
        골반 중심 수직 높이(m, 위쪽이 양수) 시계열에서 각 반복(Rep)의 평균 상승 속도와
        첫 회 대비 속도 저하율({{ vbt_drop_rate }})을 산출한다.
        """
        if pelvis_y_meters.ndim != 1 or pelvis_y_meters.size < 10:
            raise ValueError("pelvis_y_meters는 최소 10프레임 이상의 1차원 배열이어야 합니다.")

        vy = np.gradient(pelvis_y_meters.astype(np.float64), self.dt)
        concentric_mask = vy >= self.min_concentric_vel_mps

        # 연속된 단축성 수축 구간 분할
        rep_velocities: List[float] = []
        in_seg = False
        start_idx = 0

        for idx, active in enumerate(concentric_mask):
            if active and not in_seg:
                in_seg = True
                start_idx = idx
            elif not active and in_seg:
                in_seg = False
                if idx - start_idx >= self.min_concentric_frames:
                    rep_velocities.append(float(np.mean(vy[start_idx:idx])))

        if in_seg and (len(concentric_mask) - start_idx >= self.min_concentric_frames):
            rep_velocities.append(float(np.mean(vy[start_idx:])))

        if not rep_velocities:
            raise ValueError("시계열 궤적에서 유효한 단축성 수축(Concentric) 구간을 찾지 못했습니다.")

        baseline_vel = rep_velocities[0]
        latest_vel = rep_velocities[-1]
        drop_rate = max(0.0, (baseline_vel - latest_vel) / max(baseline_vel, 1e-6))

        return VbtRepResult(
            rep_velocities_mps=[round(v, 4) for v in rep_velocities],
            baseline_velocity_mps=round(baseline_vel, 4),
            latest_velocity_mps=round(latest_vel, 4),
            vbt_drop_rate=round(drop_rate, 4),
            is_vbt_fatigued=bool(drop_rate >= self.fatigue_drop_threshold),
        )
