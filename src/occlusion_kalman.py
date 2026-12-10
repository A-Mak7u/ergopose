"""Кинематическая фильтрация скелетных точек (COCO-17) с компенсацией окклюзий грузом."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# Пары (parent_idx, child_idx) в дереве скелета COCO-17 для контроля длин костей
BONE_TREE: tuple[tuple[int, int], ...] = (
    (11, 5),   # left_hip -> left_shoulder
    (12, 6),   # right_hip -> right_shoulder
    (5, 7),    # left_shoulder -> left_elbow
    (7, 9),    # left_elbow -> left_wrist
    (6, 8),    # right_shoulder -> right_elbow
    (8, 10),   # right_elbow -> right_wrist
    (11, 13),  # left_hip -> left_knee
    (13, 15),  # left_knee -> left_ankle
    (12, 14),  # right_hip -> right_knee
    (14, 16),  # right_knee -> right_ankle
)


@dataclass
class FilterConfig:
    """Параметры фильтра Калмана и детектора окклюзий."""

    dt: float = 1.0 / 15.0
    conf_thresh: float = 0.45
    process_noise: float = 120.0
    base_meas_noise: float = 16.0
    box_margin_px: float = 12.0
    bone_tol: float = 0.15
    min_samples_for_bone: int = 5


def point_in_boxes(
    pt: np.ndarray,
    boxes: Optional[Sequence[Sequence[float]]],
    margin: float = 12.0,
) -> bool:
    """Проверяет попадание 2D-точки внутрь хотя бы одного расширенного bbox груза."""
    if not boxes:
        return False
    x, y = float(pt[0]), float(pt[1])
    for b in boxes:
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if (x1 - margin) <= x <= (x2 + margin) and (y1 - margin) <= y <= (y2 + margin):
            return True
    return False


class JointKalman2D:
    """Линейный фильтр Калмана (Constant Velocity) для одного 2D-сустава."""

    def __init__(self, dt: float, process_noise: float, base_meas_noise: float) -> None:
        self.dt = dt
        self.F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        dt2 = dt * dt
        dt3 = dt2 * dt / 2.0
        dt4 = dt2 * dt2 / 4.0
        self.Q = process_noise * np.array(
            [
                [dt4, 0.0, dt3, 0.0],
                [0.0, dt4, 0.0, dt3],
                [dt3, 0.0, dt2, 0.0],
                [0.0, dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        self.base_meas_noise = base_meas_noise
        self.x: Optional[np.ndarray] = None
        self.P = np.eye(4, dtype=np.float64) * 500.0
        self.occluded_streak = 0

    def step(self, z: Optional[np.ndarray], conf: float, occluded: bool) -> np.ndarray:
        """Выполняет шаг предсказания и (при отсутствии окклюзии) коррекции."""
        if self.x is None:
            if z is not None and conf > 0.05:
                self.x = np.array([float(z[0]), float(z[1]), 0.0, 0.0], dtype=np.float64)
                return self.x[:2].copy()
            return np.zeros(2, dtype=np.float64)

        # Predict
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        if occluded or z is None or conf <= 0.05:
            self.occluded_streak += 1
            # Демпфируем скорость при длительной окклюзии, чтобы точка не улетала
            if self.occluded_streak > 3:
                self.x[2:] *= 0.75
            return self.x[:2].copy()

        self.occluded_streak = 0
        # Адаптивный шум измерения: ниже уверенность -> выше R
        r_val = self.base_meas_noise / max(conf * conf, 0.04)
        R = np.eye(2, dtype=np.float64) * r_val
        y_res = z.astype(np.float64) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        return self.x[:2].copy()


class SkeletonOcclusionFilter:
    """Фильтр Калмана + анатомические ограничения длин костей для COCO-17."""

    def __init__(self, config: Optional[FilterConfig] = None) -> None:
        self.cfg = config or FilterConfig()
        self.joints = [
            JointKalman2D(self.cfg.dt, self.cfg.process_noise, self.cfg.base_meas_noise)
            for _ in range(17)
        ]
        self.bone_samples: dict[tuple[int, int], list[float]] = {b: [] for b in BONE_TREE}
        self.bone_lengths: dict[tuple[int, int], float] = {}

    def reset(self) -> None:
        """Сбрасывает состояние фильтра перед новым видео/треком."""
        self.__init__(self.cfg)

    def update(
        self,
        keypoints: np.ndarray,
        confidences: np.ndarray,
        object_boxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Обрабатывает один кадр.

        Args:
            keypoints: массив (17, 2) сырых координат.
            confidences: массив (17,) уверенностей [0..1].
            object_boxes: список bbox грузов [[x1, y1, x2, y2], ...].

        Returns:
            (filtered_kpts (17, 2), occlusion_mask (17,) bool)
        """
        kpts = np.asarray(keypoints, dtype=np.float64).reshape(17, 2)
        confs = np.asarray(confidences, dtype=np.float64).reshape(17)

        occlusion_mask = np.zeros(17, dtype=bool)
        filtered = np.zeros((17, 2), dtype=np.float64)

        for idx in range(17):
            conf = float(confs[idx])
            pt = kpts[idx]
            in_box = point_in_boxes(pt, object_boxes, self.cfg.box_margin_px)
            # Точка считается окклюзированной при низкой уверенности либо внутри груза при сниженной уверенности
            is_occluded = (conf < self.cfg.conf_thresh) or (in_box and conf < 0.72) or (np.all(pt == 0))
            occlusion_mask[idx] = is_occluded
            filtered[idx] = self.joints[idx].step(pt, conf, is_occluded)

        # Обновляем оценки анатомических длин костей по уверенным парам
        for parent, child in BONE_TREE:
            if not occlusion_mask[parent] and not occlusion_mask[child]:
                dist = float(np.linalg.norm(filtered[child] - filtered[parent]))
                if 5.0 < dist < 1000.0:
                    samples = self.bone_samples[(parent, child)]
                    samples.append(dist)
                    if len(samples) > 120:
                        samples.pop(0)
                    if len(samples) >= self.cfg.min_samples_for_bone:
                        self.bone_lengths[(parent, child)] = float(np.median(samples))

        # Проекция окклюзированных суставов в допустимый коридор анатомической длины кости
        for parent, child in BONE_TREE:
            if (parent, child) not in self.bone_lengths:
                continue
            if not occlusion_mask[child]:
                continue
            ref_len = self.bone_lengths[(parent, child)]
            vec = filtered[child] - filtered[parent]
            cur_len = float(np.linalg.norm(vec))
            if cur_len < 1e-3:
                continue
            min_len = ref_len * (1.0 - self.cfg.bone_tol)
            max_len = ref_len * (1.0 + self.cfg.bone_tol)
            if cur_len < min_len or cur_len > max_len:
                clamped_len = float(np.clip(cur_len, min_len, max_len))
                corrected = filtered[parent] + (vec / cur_len) * clamped_len
                filtered[child] = corrected
                if self.joints[child].x is not None:
                    self.joints[child].x[:2] = corrected

        return filtered, occlusion_mask


def blur_face_from_keypoints(
    frame: np.ndarray,
    keypoints: np.ndarray,
    confidences: np.ndarray,
    pad_scale: float = 1.6,
) -> np.ndarray:
    """Обезличивает кадр (Gaussian Blur) по лицевым точкам COCO (0..4)."""
    import cv2

    out = frame.copy()
    h, w = out.shape[:2]
    face_pts = []
    for idx in range(5):  # nose, l_eye, r_eye, l_ear, r_ear
        if confidences[idx] > 0.25 and not np.all(keypoints[idx] == 0):
            face_pts.append(keypoints[idx])

    if not face_pts:
        return out

    pts = np.asarray(face_pts, dtype=np.float64)
    cx, cy = pts.mean(axis=0)
    span_x = max(float(pts[:, 0].max() - pts[:, 0].min()), 24.0)
    span_y = max(float(pts[:, 1].max() - pts[:, 1].min()), 24.0)
    radius = max(span_x, span_y) * pad_scale

    # Если видна только 1-2 точки лица (профиль), оценим размер головы через ширину плеч
    if confidences[5] > 0.3 and confidences[6] > 0.3:
        shoulder_w = float(np.linalg.norm(keypoints[5] - keypoints[6]))
        radius = max(radius, shoulder_w * 0.38)

    x1 = max(0, int(cx - radius))
    y1 = max(0, int(cy - radius * 1.15))
    x2 = min(w, int(cx + radius))
    y2 = min(h, int(cy + radius * 1.05))
    if x2 - x1 > 8 and y2 - y1 > 8:
        roi = out[y1:y2, x1:x2]
        ksize = max(15, ((min(roi.shape[:2]) // 3) | 1))
        out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (ksize, ksize), 0)
    return out


def redact_frame_faces(
    frame: np.ndarray,
    detected_people: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    observed_primary_keypoints: np.ndarray,
    observed_primary_confidences: np.ndarray,
) -> np.ndarray:
    """Размывает лица по детекциям текущего кадра."""
    redacted = frame
    for _, keypoints, confidences in detected_people:
        redacted = blur_face_from_keypoints(redacted, keypoints, confidences)
    return blur_face_from_keypoints(redacted, observed_primary_keypoints, observed_primary_confidences)
