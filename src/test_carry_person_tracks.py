import unittest

import numpy as np

from experiments.carry_person_tracks import person_appearance, track_people


BODY = {
    5: (-0.14, 0.28), 6: (0.14, 0.28),
    7: (-0.21, 0.42), 8: (0.21, 0.42),
    9: (-0.18, 0.58), 10: (0.18, 0.58),
    11: (-0.08, 0.57), 12: (0.08, 0.57),
    13: (-0.08, 0.75), 14: (0.08, 0.75),
    15: (-0.10, 0.96), 16: (0.10, 0.96),
}


def person(x, height=100, *, visible=True):
    box = [x - 0.25 * height, 0, x + 0.25 * height, height]
    points = np.full((17, 2), np.nan)
    confidence = np.zeros(17)
    if visible:
        for joint, (dx, y) in BODY.items():
            points[joint] = [x + height * dx, y * height]
            confidence[joint] = 0.95
    return box, points, confidence


def track(frames, features=None, **kwargs):
    boxes = [[obs[0] for obs in frame] for frame in frames]
    points = [[obs[1] for obs in frame] for frame in frames]
    confidence = [[obs[2] for obs in frame] for frame in frames]
    return track_people(boxes, points, confidence, features, **kwargs)


class CarryPersonTracksTest(unittest.TestCase):
    def test_all_people_keep_ids_when_detection_order_and_apparent_height_change(self):
        sequence = [
            [person(20, 58), person(142, 130), person(245, 86)],
            [person(243, 91), person(25, 66), person(140, 117)],
            [person(139, 108), person(33, 79), person(238, 89)],
        ]

        identities, stats = track(sequence)

        self.assertEqual(identities, [[1, 2, 3], [3, 1, 2], [2, 1, 3]])
        self.assertEqual(stats["tracks_started"], 3)

    def test_people_can_cross_and_reverse_input_order_with_distinct_clothing(self):
        sequence = [[person(20), person(80)], [person(35), person(65)],
                    [person(49), person(51)], [person(34), person(66)]]
        features = [[[1, 0], [0, 1]]] * 3 + [[[0, 1], [1, 0]]]

        identities, _ = track(sequence, features)

        self.assertEqual(identities, [[1, 2], [1, 2], [1, 2], [2, 1]])

    def test_clear_constant_velocity_crossing_does_not_need_appearance(self):
        sequence = [[person(10, 75), person(100, 75)], [person(30, 75), person(80, 75)],
                    [person(48, 75), person(62, 75)], [person(42, 75), person(68, 75)]]

        identities, _ = track(sequence)

        self.assertEqual(identities, [[1, 2], [1, 2], [1, 2], [2, 1]])

    def test_indistinguishable_overlap_uses_fresh_id_without_stealing_prior_ids(self):
        sequence = [[person(37), person(63)], [person(37), person(63)],
                    [person(50)], [person(64), person(36)]]

        identities, stats = track(sequence)

        self.assertEqual(identities, [[1, 2], [1, 2], [3], [2, 1]])
        self.assertGreater(stats["ambiguous_associations"], 0)
        self.assertEqual(stats["gap_returns"], 2)

    def test_short_sparse_gap_keeps_person_with_observed_pose_and_motion(self):
        sequence = [[person(0)], [person(4)], [person(28)]]
        identities, stats = track(sequence, frame_indices=[0, 1, 7])

        self.assertEqual(identities, [[1], [1], [1]])
        self.assertEqual(stats["missing_ticks_recovered"], 5)
        self.assertEqual(stats["gap_returns"], 1)

    def test_gap_without_pose_or_appearance_starts_a_new_identity(self):
        sequence = [[person(0, visible=False)], [person(4, visible=False)], [],
                    [person(12, visible=False)]]

        identities, stats = track(sequence)

        self.assertEqual(identities, [[1], [1], [], [2]])
        self.assertEqual(stats["gap_returns"], 0)

    def test_unique_clothing_can_bridge_gap_when_body_points_are_unavailable(self):
        sequence = [[person(0, visible=False)], [person(4, visible=False)], [],
                    [person(12, visible=False), person(13, visible=False)]]
        features = [[[1, 0]], [[1, 0]], [], [[1, 0], [0, 1]]]

        identities, stats = track(sequence, features)

        self.assertEqual(identities, [[1], [1], [], [1, 2]])
        self.assertEqual(stats["gap_returns"], 1)
        self.assertEqual(stats["rejected_gap_evidence"], 1)

    def test_reappearance_beyond_gap_limit_and_next_video_use_separate_state(self):
        sequence = [[person(0)], [person(4)], [person(32)]]

        identities, stats = track(sequence, frame_indices=[0, 1, 8])
        new_video, _ = track([[person(32)]])

        self.assertEqual(identities, [[1], [1], [2]])
        self.assertEqual(new_video, [[1]])
        self.assertEqual(stats["gap_returns"], 0)

    def test_missing_wrists_are_preserved_and_empty_frames_stay_empty(self):
        left = person(20)
        left[1][[9, 10]] = np.nan
        left[2][[9, 10]] = 0

        identities, _ = track([[left], [], [left]])

        self.assertEqual([len(frame) for frame in identities], [1, 0, 1])
        self.assertTrue(np.isnan(left[1][[9, 10]]).all())
        np.testing.assert_equal(left[2][[9, 10]], [0, 0])
        self.assertTrue(all(isinstance(i, int) and i > 0 for frame in identities for i in frame))

    def test_optional_appearance_descriptor_uses_clothing_region(self):
        image = np.zeros((100, 100, 3), np.uint8)
        image[24:62, 35:65, 0] = 255
        changed_face = image.copy()
        changed_face[:20, :, 2] = 255
        changed_clothing = image[:, :, ::-1]
        bounds = [20, 0, 80, 100]

        original = person_appearance(image, bounds)

        np.testing.assert_allclose(original, person_appearance(changed_face, bounds))
        self.assertLess(float(original @ person_appearance(changed_clothing, bounds)), 0.85)


if __name__ == "__main__":
    unittest.main()
