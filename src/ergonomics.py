"""Биомеханические признаки, сегментация фаз подъёма груза и оценка риска по стандарту REBA."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Официальная таблица A (REBA): [trunk_score 1..5][neck_score 1..3][legs_score 1..4] -> Score A
# Индексы 0-based: trunk(0..4), neck(0..2), legs(0..3)
REBA_TABLE_A = np.array(
    [
        [[1, 2, 3, 4], [1, 2, 3, 4], [3, 3, 5, 6]],  # trunk 1
        [[2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]],  # trunk 2
        [[2, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]],  # trunk 3
        [[3, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],  # trunk 4
        [[4, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 9]],  # trunk 5
    ],
    dtype=int,
)

# Официальная таблица B (REBA): [upper_arm 1..6][lower_arm 1..2][wrist 1..3] -> Score B
REBA_TABLE_B = np.array(
    [
        [[1, 2, 2], [1, 2, 3]],  # upper_arm 1
        [[1, 2, 3], [2, 3, 4]],  # upper_arm 2
        [[3, 4, 5], [4, 5, 5]],  # upper_arm 3
        [[4, 5, 5], [5, 6, 7]],  # upper_arm 4
        [[6, 7, 8], [7, 8, 8]],  # upper_arm 5
        [[7, 8, 8], [8, 9, 9]],  # upper_arm 6
    ],
    dtype=int,
)

# Официальная таблица C (REBA): [Score A 1..12][Score B 1..12] -> Score C
REBA_TABLE_C = np.array(
    [
        [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7],
        [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
        [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8],
        [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
        [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9],
        [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
        [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11],
        [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11],
        [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12],
        [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
        [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12],
        [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
    ],
    dtype=int,
)

RISK_NAMES = {
    0: "Норма (Low)",
    1: "Умеренный (Medium)",
    2: "Высокий (High)",
    3: "Критический (Very High)",
}

PHASE_NAMES = ("idle", "preparation", "lifting", "carrying", "lowering")


@dataclass
class ErgonomicFrameMetrics:
    """Набор вычисленных биомеханических признаков и оценок REBA для одного кадра."""

    trunk_angle: float
    neck_angle: float
    knee_angle: float
    upper_arm_angle: float
    lower_arm_angle: float
    twist_ratio: float
    trunk_vel: float
    knee_vel: float
    phase: str
    reba_score: int
    risk_class: int  # 0..3


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return _angle_between(a - b, c - b)


def compute_biomechanical_angles(kpts: np.ndarray) -> dict[str, float]:
    """Вычисляет ключевые эргономические углы (в градусах) по COCO-17."""
    kpts = np.asarray(kpts, dtype=np.float64).reshape(17, 2)
    mid_shoulder = 0.5 * (kpts[5] + kpts[6])
    mid_hip = 0.5 * (kpts[11] + kpts[12])
    head_pt = kpts[0] if np.linalg.norm(kpts[0]) > 0 else 0.5 * (kpts[3] + kpts[4])

    # В экранной СК (Y вниз): вектор вверх (0, -1), вектор вниз (0, 1)
    up_vec = np.array([0.0, -1.0])
    down_vec = np.array([0.0, 1.0])
    trunk_vec = mid_shoulder - mid_hip
    neck_vec = head_pt - mid_shoulder

    trunk_angle = _angle_between(trunk_vec, up_vec)
    neck_angle = _angle_between(neck_vec, trunk_vec)

    # Сгиб коленей: 0° = прямые ноги, >30° = глубокий присед
    l_knee_inner = _joint_angle(kpts[11], kpts[13], kpts[15])
    r_knee_inner = _joint_angle(kpts[12], kpts[14], kpts[16])
    knee_flexion = max(180.0 - l_knee_inner, 180.0 - r_knee_inner, 0.0)

    # Отведение плеча и сгиб локтя (берём худшую/более нагруженную руку)
    l_uarm = _angle_between(kpts[7] - kpts[5], down_vec)
    r_uarm = _angle_between(kpts[8] - kpts[6], down_vec)
    upper_arm_angle = max(l_uarm, r_uarm)

    l_elbow = 180.0 - _joint_angle(kpts[5], kpts[7], kpts[9])
    r_elbow = 180.0 - _joint_angle(kpts[6], kpts[8], kpts[10])
    lower_arm_angle = max(l_elbow, r_elbow, 0.0)

    # Индикатор скручивания / бокового наклона корпуса
    hip_width = max(float(np.linalg.norm(kpts[11] - kpts[12])), 1.0)
    shoulder_dy = abs(float(kpts[5, 1] - kpts[6, 1]))
    twist_ratio = shoulder_dy / hip_width

    return {
        "trunk_angle": float(trunk_angle),
        "neck_angle": float(neck_angle),
        "knee_angle": float(knee_flexion),
        "upper_arm_angle": float(upper_arm_angle),
        "lower_arm_angle": float(lower_arm_angle),
        "twist_ratio": float(twist_ratio),
    }


def compute_reba_score(
    angles: dict[str, float],
    has_load: bool = True,
    heavy_load: bool = False,
    rapid_jerk: bool = False,
) -> tuple[int, int]:
    """Рассчитывает балл REBA (1..15) и класс риска (0..3) по Hignett & McAtamney (2000)."""
    trunk = angles["trunk_angle"]
    neck = angles["neck_angle"]
    knee = angles["knee_angle"]
    uarm = angles["upper_arm_angle"]
    larm = angles["lower_arm_angle"]
    twist = angles["twist_ratio"]

    # Trunk score (1..4 + 1 за скручивание)
    if trunk <= 5.0:
        t_score = 1
    elif trunk <= 20.0:
        t_score = 2
    elif trunk <= 60.0:
        t_score = 3
    else:
        t_score = 4
    if twist > 0.25:
        t_score = min(5, t_score + 1)

    # Neck score (1..3)
    n_score = 1 if neck <= 20.0 else 2
    if twist > 0.35:
        n_score = min(3, n_score + 1)

    # Legs score (1..4)
    if knee <= 30.0:
        leg_score = 1
    elif knee <= 60.0:
        leg_score = 2
    else:
        leg_score = 3
    if twist > 0.30 and leg_score < 4:
        leg_score += 1

    score_a = int(REBA_TABLE_A[t_score - 1, n_score - 1, leg_score - 1])
    if heavy_load:
        score_a = min(12, score_a + 2)  # Груз > 10 кг (+2)
    elif has_load:
        score_a = min(12, score_a + 1)  # Умеренный груз 5-10 кг (+1)
    if rapid_jerk:
        score_a = min(12, score_a + 1)  # Shock / rapid force build-up (+1)

    # Upper arm (1..6)
    if uarm <= 20.0:
        ua_score = 1
    elif uarm <= 45.0:
        ua_score = 2
    elif uarm <= 90.0:
        ua_score = 3
    else:
        ua_score = 4

    # Lower arm (1..2): оптимально 60..100°
    la_score = 1 if (60.0 <= larm <= 100.0) else 2
    wrist_score = 1  # По 2D-скелету запястье нейтрально (1)

    score_b = int(REBA_TABLE_B[ua_score - 1, la_score - 1, wrist_score - 1])
    if has_load or heavy_load:
        score_b = min(12, score_b + 1)  # Fair coupling (+1)

    score_c = int(REBA_TABLE_C[min(score_a, 12) - 1, min(score_b, 12) - 1])
    reba = score_c + (1 if rapid_jerk else 0)
    reba = int(np.clip(reba, 1, 15))

    if reba <= 3:
        risk_class = 0
    elif reba <= 7:
        risk_class = 1
    elif reba <= 10:
        risk_class = 2
    else:
        risk_class = 3
    return reba, risk_class


class ErgonomicSequenceAnalyzer:
    """Анализатор последовательности кадров: углы, угловые скорости, фазы движения и REBA."""

    def __init__(self, fps: float = 15.0) -> None:
        self.fps = fps
        self.prev_angles: Optional[dict[str, float]] = None
        self.prev_hip_y: Optional[float] = None
        self.prev_wrist_y: Optional[float] = None

    def reset(self) -> None:
        self.prev_angles = None
        self.prev_hip_y = None
        self.prev_wrist_y = None

    def step(self, kpts: np.ndarray, has_load: bool = True) -> ErgonomicFrameMetrics:
        angles = compute_biomechanical_angles(kpts)
        hip_y = float(0.5 * (kpts[11, 1] + kpts[12, 1]))
        wrist_y = float(0.5 * (kpts[9, 1] + kpts[10, 1]))

        if self.prev_angles is None:
            trunk_vel = 0.0
            knee_vel = 0.0
            vy_wrist = 0.0
        else:
            trunk_vel = (angles["trunk_angle"] - self.prev_angles["trunk_angle"]) * self.fps
            knee_vel = (angles["knee_angle"] - self.prev_angles["knee_angle"]) * self.fps
            vy_wrist = (wrist_y - (self.prev_wrist_y or wrist_y)) * self.fps

        # Определение фазы подъёма груза (экранная ось Y направлена вниз)
        if angles["trunk_angle"] < 15.0 and angles["knee_angle"] < 20.0 and abs(vy_wrist) < 25.0:
            phase = "carrying" if (has_load and angles["upper_arm_angle"] > 22.0) else "idle"
        elif vy_wrist < -30.0 or trunk_vel < -25.0:
            phase = "lifting"
        elif vy_wrist > 30.0 or trunk_vel > 25.0:
            phase = "lowering"
        elif angles["trunk_angle"] > 20.0 or angles["knee_angle"] > 25.0:
            phase = "preparation"
        else:
            phase = "carrying" if has_load else "idle"

        rapid_jerk = abs(trunk_vel) > 90.0 or abs(knee_vel) > 110.0
        reba, risk_class = compute_reba_score(angles, has_load=has_load, rapid_jerk=rapid_jerk)

        self.prev_angles = angles
        self.prev_hip_y = hip_y
        self.prev_wrist_y = wrist_y

        return ErgonomicFrameMetrics(
            trunk_angle=angles["trunk_angle"],
            neck_angle=angles["neck_angle"],
            knee_angle=angles["knee_angle"],
            upper_arm_angle=angles["upper_arm_angle"],
            lower_arm_angle=angles["lower_arm_angle"],
            twist_ratio=angles["twist_ratio"],
            trunk_vel=float(trunk_vel),
            knee_vel=float(knee_vel),
            phase=phase,
            reba_score=reba,
            risk_class=risk_class,
        )
