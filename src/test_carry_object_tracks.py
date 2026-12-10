import unittest

import numpy as np

from experiments.carry_object_tracks import crop_appearance, track_detections


def box(x, y=0):
    return [x, y, x + 16, y + 12]


class CarryObjectTracksTest(unittest.TestCase):
    def test_hand_coupled_box_keeps_id_when_detector_order_changes(self):
        hand_x = [10, 14, 18, 22, 26]
        moving = [box(x + 2) for x in hand_x]
        static = box(70)
        detections = [[cargo, static] if tick % 2 == 0 else [static, cargo]
                      for tick, cargo in enumerate(moving)]
        features = [[[1, 0], [0, 1]] if tick % 2 == 0 else [[0, 1], [1, 0]]
                    for tick in range(len(moving))]

        frames, metrics = track_detections(detections, features)

        self.assertEqual([frame[tick % 2][0] for tick, frame in enumerate(frames)], [1] * 5)
        self.assertEqual([[coords for _, coords in frame] for frame in frames], detections)
        self.assertEqual(metrics["tracks_started"], 2)

    def test_supported_return_preserves_id_without_inventing_gap_boxes(self):
        detections = [[box(0)], [box(4)], [], [], [], [], [], [box(28)]]
        features = [[[1, 0]], [[1, 0]], [], [], [], [], [], [[1, 0]]]

        frames, metrics = track_detections(detections, features, max_gap=6)

        self.assertEqual(frames[2:7], [[], [], [], [], []])
        self.assertEqual(frames[-1], [(1, box(28))])
        self.assertEqual(metrics["gap_returns"], 1)
        self.assertEqual(metrics["tracks_with_returns"], 1)
        self.assertEqual(metrics["missing_ticks_recovered"], 5)

    def test_sparse_ticks_enforce_gap_limit(self):
        detections = [[box(0)], [box(4)], [box(32)]]
        features = [[[1, 0]]] * 3

        frames, metrics = track_detections(
            detections, features, frame_indices=[0, 1, 8], max_gap=6,
        )

        self.assertEqual(len(frames), 3)
        self.assertNotEqual(frames[0][0][0], frames[-1][0][0])
        self.assertEqual(metrics["gap_returns"], 0)

    def test_mismatched_or_unavailable_appearance_does_not_recover_old_id(self):
        for feature in ([0, 1], None):
            with self.subTest(feature=feature):
                frames, metrics = track_detections(
                    [[box(0)], [box(4)], [], [box(12)]],
                    [[[1, 0]], [[1, 0]], [], [feature]],
                )

                self.assertEqual(frames[2], [])
                self.assertNotEqual(frames[0][0][0], frames[-1][0][0])
                self.assertEqual(metrics["gap_returns"], 0)
                self.assertEqual(metrics["rejected_gap_appearances"], 1)

    def test_equal_reappearance_candidates_are_rejected_as_ambiguous(self):
        frames, metrics = track_detections(
            [[box(0)], [box(4)], [], [box(11), box(13)]],
            [[[1, 0]], [[1, 0]], [], [[1, 0], [1, 0]]],
        )

        self.assertNotIn(frames[0][0][0], [track_id for track_id, _ in frames[-1]])
        self.assertEqual(metrics["gap_returns"], 0)
        self.assertGreater(metrics["ambiguous_associations"], 0)

    def test_one_returning_detection_cannot_claim_either_of_two_competing_ids(self):
        static = box(24)
        detections = [[box(0), static], [box(4), static], [], [], [], [], [static]]
        features = [[[1, 0]] * len(frame) for frame in detections]

        frames, metrics = track_detections(detections, features, max_gap=6)

        self.assertEqual(frames[-1], [(3, static)])
        self.assertEqual(metrics["gap_returns"], 0)
        self.assertGreater(metrics["ambiguous_associations"], 0)

    def test_same_appearance_distractor_keeps_its_existing_visible_id(self):
        static = box(24)
        detections = [[box(0), static], [box(4), static],
                      [static], [static], [static], [static], [static], [static, box(28)]]
        features = [[[1, 0]] * len(frame) for frame in detections]

        frames, metrics = track_detections(detections, features, max_gap=6)

        self.assertEqual([frame[-1][0] for frame in frames[:-1]], [2] * 7)
        self.assertEqual(frames[-1], [(2, static), (1, box(28))])
        self.assertEqual(metrics["gap_returns"], 1)

    def test_detector_switch_between_neighboring_static_boxes_does_not_create_motion(self):
        left, right = box(0), box(10)
        frames, _ = track_detections(
            [[left], [left], [right], [right], [left]],
            [[[1, 0]]] * 5,
        )

        self.assertEqual([frame[0][0] for frame in frames], [1, 1, 2, 2, 1])

    def test_appearance_uses_both_color_and_texture(self):
        patch = np.zeros((16, 16, 3), dtype=np.uint8)
        patch[:, :4, 0] = 255
        patch[:, 8:12, 0] = 255
        # Every quadrant keeps the same color histogram despite the texture change.
        stripe = np.zeros_like(patch)
        stripe[:, ::2, 0] = 255
        recolored = patch[:, :, ::-1]
        crop = [0, 0, 16, 16]

        first = crop_appearance(patch, crop)
        self.assertAlmostEqual(float(np.linalg.norm(first)), 1)
        np.testing.assert_allclose(first, crop_appearance(patch, crop))
        self.assertLess(float(first @ crop_appearance(recolored, crop)), 0.95)
        self.assertLess(float(first @ crop_appearance(stripe, crop)), 0.95)
        self.assertIsNone(crop_appearance(patch, [30, 30, 46, 46]))


if __name__ == "__main__":
    unittest.main()
