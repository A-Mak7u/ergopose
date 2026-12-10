import numpy as np
import pandas as pd

from experiments.comfi_occlusion import common_angle_errors, restore, synthetic_occlusion, verified_grid
from experiments.comfi_geometry import Camera


def test_hold_last_keeps_pre_occlusion_pose_and_raw_keeps_observation():
    points = np.repeat(np.arange(34, dtype=float).reshape(1, 17, 2), 4, axis=0) + 100
    confidences = np.full((4, 17), .9)
    points[1:3, 9] += 150
    confidences[1:3, 9] = .1
    outcomes = restore(points, confidences, [[], [], [], []])
    assert np.array_equal(outcomes["raw"], points)
    assert np.array_equal(outcomes["hold_last"][1:3, 9], points[[0, 0], 9])
    assert np.array_equal(outcomes["hold_last"][3, 9], points[3, 9])


def test_selective_correction_preserves_visible_points_and_repairs_box_contact():
    points = np.repeat(np.arange(34, dtype=float).reshape(1, 17, 2), 4, axis=0) + 100
    confidence = np.full((4, 17), .9)
    points[2, 9] = [160, 160]
    points[2, 10] = [165, 160]
    confidence[2, 9] = .56
    boxes = [[], [], [[150, 150, 170, 170]], []]
    outcomes = restore(points, confidence, boxes)
    assert np.array_equal(outcomes["selective"][2, 10], points[2, 10])
    assert np.array_equal(outcomes["selective"][2, 9], outcomes["full"][2, 9])
    assert not np.array_equal(outcomes["selective"][2, 9], points[2, 9])
    assert np.array_equal(outcomes["hold_last_box"][2, 9], points[1, 9])
    assert np.array_equal(outcomes["hold_last"][2, 9], points[2, 9])


def test_wrist_gate_preserves_plausible_observation_only_with_a_reliable_elbow():
    points = np.broadcast_to([100., 100.], (4, 17, 2)).copy()
    points[:, [11, 12], 1] = 200
    points[:, 7] = [110, 130]
    points[:, 9] = [[110, 160], [120, 162], [113, 165], [110, 300]]
    confidence = np.full((4, 17), .9)
    confidence[1:, 9] = .35
    confidence[2, 7] = .10
    outcome = restore(points, confidence, [[] for _ in points], wrist_gate=True)
    assert np.array_equal(outcome["wrist_gated_hold"][1, 9], points[1, 9])
    assert np.array_equal(outcome["wrist_gated_hold"][[0, 2, 3], 9], outcome["hold_last_box"][[0, 2, 3], 9])


def test_synthetic_exposure_changes_only_designated_joints_and_ticks():
    points = np.full((32, 17, 2), 120.)
    confidence = np.full((32, 17), .9)
    injected = synthetic_occlusion(points, confidence, [[] for _ in points], 12, 5, 1)
    changed_points, changed_scores, changed_boxes, exposure = injected
    assert set(np.flatnonzero(exposure.any(axis=1))) == set(range(12, 17))
    assert np.array_equal(changed_points[~exposure], points[~exposure])
    assert np.array_equal(changed_scores[~exposure], confidence[~exposure])
    assert all(bool(boxes) == (12 <= tick < 17) for tick, boxes in enumerate(changed_boxes))


def test_angle_errors_use_same_valid_ticks_for_every_method():
    reference = np.arange(48., dtype=float).reshape(2, 12, 2)
    first = reference.copy()
    first[1, 4] = np.nan
    report = common_angle_errors({"first": first, "second": reference}, reference)
    assert report["left_elbow_flexion"]["eligible"].tolist() == [True, True]
    assert report["left_elbow_flexion"]["common"].tolist() == [True, False]
    assert report["right_elbow_flexion"]["common"].tolist() == [True, True]


def test_optical_projection_matches_the_coordinate_system_of_resized_cached_poses():
    intrinsics = np.array([[800., 0., 640.], [0., 800., 360.], [0., 0., 1.]])
    camera = Camera(intrinsics, np.zeros(5), np.eye(3), np.zeros(3))
    xyz = np.broadcast_to([0., 0., 1.], (1, 12, 3))
    rows = pd.DataFrame({
        "native_frame_idx": [0], "kpts_rtmpose": [str([[480, 270]] * 17)],
        "confs_rtmpose": [str([.9] * 17)], "cargo_boxes": ["[]"],
    })
    points, _, _, optical = verified_grid(rows, xyz, [0], (960, 540), camera)
    assert np.array_equal(optical, points[:, 5:])
