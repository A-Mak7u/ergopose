"""Юнит-тесты для фильтра Калмана окклюзий (occlusion_kalman.py) и расчёта REBA (ergonomics.py)."""

from __future__ import annotations

import numpy as np

from ergonomics import ErgonomicSequenceAnalyzer, compute_biomechanical_angles, compute_reba_score
from occlusion_kalman import FilterConfig, SkeletonOcclusionFilter, redact_frame_faces


def _make_upright_pose(trunk_dx: float = 0.0, knee_bend: float = 0.0) -> np.ndarray:
    """Генерирует синтетический 2D-скелет COCO-17 (Y вниз, X вправо)."""
    kpts = np.zeros((17, 2), dtype=np.float64)
    # Таз на y=300
    kpts[11] = [190.0, 300.0]
    kpts[12] = [210.0, 300.0]
    # Колени и лодыжки
    kpts[13] = [190.0 + knee_bend, 380.0 - 0.3 * knee_bend]
    kpts[14] = [210.0 + knee_bend, 380.0 - 0.3 * knee_bend]
    kpts[15] = [190.0, 460.0]
    kpts[16] = [210.0, 460.0]
    # Плечи (сдвиг вперёд trunk_dx и вниз по Пифагору при наклоне)
    torso_len = 120.0
    dy = np.sqrt(max(torso_len**2 - trunk_dx**2, 100.0))
    sy = 300.0 - dy
    kpts[5] = [185.0 + trunk_dx, sy]
    kpts[6] = [215.0 + trunk_dx, sy]
    # Голова
    kpts[0] = [200.0 + trunk_dx * 1.15, sy - 35.0]
    kpts[1], kpts[2] = [195.0 + trunk_dx * 1.15, sy - 40.0], [205.0 + trunk_dx * 1.15, sy - 40.0]
    kpts[3], kpts[4] = [188.0 + trunk_dx * 1.15, sy - 35.0], [212.0 + trunk_dx * 1.15, sy - 35.0]
    # Руки вытянуты вперёд-вниз к грузу
    reach = 0.9 * trunk_dx
    kpts[7] = [185.0 + trunk_dx + reach * 0.7, sy + 45.0]
    kpts[8] = [215.0 + trunk_dx + reach * 0.7, sy + 45.0]
    kpts[9] = [190.0 + trunk_dx + reach, sy + 95.0]
    kpts[10] = [210.0 + trunk_dx + reach, sy + 95.0]
    return kpts


def test_kalman_occlusion_preserves_bone_length() -> None:
    """При окклюзии запястья и бедра коробкой фильтр удерживает длину кости в допуске ±15%."""
    flt = SkeletonOcclusionFilter(FilterConfig(min_samples_for_bone=5, bone_tol=0.15))
    confs_ok = np.full(17, 0.95)
    base_pose = _make_upright_pose(trunk_dx=20.0)
    ref_forearm = float(np.linalg.norm(base_pose[9] - base_pose[7]))

    # Калибровка длин костей на 8 уверенных кадрах с плавным движением
    for i in range(8):
        pose = _make_upright_pose(trunk_dx=20.0 + i * 2.0)
        flt.update(pose, confs_ok, object_boxes=None)

    assert (7, 9) in flt.bone_lengths
    assert abs(flt.bone_lengths[(7, 9)] - ref_forearm) < 2.0

    # Имитация окклюзии левого запястья (idx=9): низкая уверенность + попадание в bbox коробки + выброс
    corrupted = _make_upright_pose(trunk_dx=36.0)
    corrupted[9] = [50.0, 50.0]  # сильный выброс далеко от локтя
    confs_occ = confs_ok.copy()
    confs_occ[9] = 0.15
    box = [[170.0, 200.0, 270.0, 320.0]]

    filtered, occ_mask = flt.update(corrupted, confs_occ, object_boxes=box)
    assert occ_mask[9]
    pred_forearm = float(np.linalg.norm(filtered[9] - filtered[7]))
    assert abs(pred_forearm - ref_forearm) / ref_forearm <= 0.16


def test_reba_distinguishes_safe_vs_unsafe_posture() -> None:
    """Наклон прямой спиной >60° даёт более высокий REBA и риск, чем ровная стойка."""
    safe_pose = _make_upright_pose(trunk_dx=0.0, knee_bend=0.0)
    unsafe_pose = _make_upright_pose(trunk_dx=105.0, knee_bend=0.0)  # наклон >60°

    ang_safe = compute_biomechanical_angles(safe_pose)
    ang_unsafe = compute_biomechanical_angles(unsafe_pose)
    assert ang_safe["trunk_angle"] < 10.0
    assert ang_unsafe["trunk_angle"] > 55.0

    reba_safe, risk_safe = compute_reba_score(ang_safe, has_load=False)
    reba_unsafe, risk_unsafe = compute_reba_score(ang_unsafe, has_load=True, heavy_load=True, rapid_jerk=True)
    assert reba_unsafe > reba_safe
    assert risk_unsafe >= 2
    assert risk_safe <= 1


def test_sequence_analyzer_tracks_phases() -> None:
    """Последовательность наклона и подъёма корректно классифицирует фазы движения."""
    analyzer = ErgonomicSequenceAnalyzer(fps=15.0)
    phases = []
    for dx in [0.0, 40.0, 80.0, 40.0, 0.0]:
        pose = _make_upright_pose(trunk_dx=dx)
        m = analyzer.step(pose, has_load=True)
        phases.append(m.phase)
    assert "lifting" in phases or "lowering" in phases


def test_redaction_covers_detected_faces_and_leaves_lower_body_sharp() -> None:
    frame = np.random.default_rng(0).integers(0, 256, (320, 400, 3), dtype=np.uint8)
    secondary_face = np.zeros((17, 2))
    secondary_face[:5] = [[70, 64], [66, 60], [73, 60], [62, 63], [77, 63]]
    primary_face = secondary_face.copy()
    primary_face[:5, 0] += 155
    confs = np.zeros(17)
    confs[:5] = 0.9
    detected_people = [(np.array([45, 39, 105, 210]), secondary_face, confs)]

    redacted = redact_frame_faces(
        frame, detected_people, observed_primary_keypoints=primary_face, observed_primary_confidences=confs
    )

    assert not np.array_equal(redacted[53:73, 60:83], frame[53:73, 60:83])
    assert not np.array_equal(redacted[53:73, 215:238], frame[53:73, 215:238])
    np.testing.assert_array_equal(redacted[130:], frame[130:])
