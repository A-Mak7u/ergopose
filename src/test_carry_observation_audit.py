import unittest

import numpy as np

from experiments.carry_observation_audit import audit_observations


VIDEO = "video"
PERSON = [0, 0, 100, 100]


def pose(*, identity=7, box=PERSON, left=(30, 45), right=(67, 45), track_id="p1"):
    points = np.zeros((17, 2))
    confidence = np.zeros(17)
    for joint, xy in {
        5: (45, 20), 6: (55, 20), 9: left, 10: right,
        11: (45, 60), 12: (55, 60),
    }.items():
        if xy is not None:
            points[joint] = xy
            confidence[joint] = 0.9
    return {"person_id": identity, "track_id": track_id, "box": box,
            "keypoints": points, "confidences": confidence}


def annotation(tick, **fields):
    row = {"video_id": VIDEO, "event_id": "case", "person_id": 7, "tick": tick,
           "person_box": PERSON, "object_box": [26, 40, 34, 49],
           "left_wrist": [30, 45], "right_wrist": None}
    row.update(fields)
    return row


class CarryObservationAuditTest(unittest.TestCase):
    def test_paired_contact_replaces_only_one_cue_at_a_time(self):
        observed = {(VIDEO, 0): {
            "people": [pose(left=(70, 45))], "cargo_boxes": [[66, 40, 74, 49]],
        }}

        report = audit_observations([annotation(0)], observed)

        self.assertEqual(report["rows"][0]["contact"], {
            "observed": True, "true_object": False, "true_wrist": False, "both": True,
        })
        self.assertEqual(report["totals"]["contact"]["paired_rows"], 1)
        self.assertEqual(report["totals"]["contact"]["observed_contact_without_iou_0.30"], 1)
        self.assertEqual(report["totals"]["cargo"]["iou_hits"]["0.30"], 0)

    def test_missing_observed_wrist_and_object_are_operational_misses(self):
        observed = {(VIDEO, 2): {"people": [pose(left=None)], "cargo_boxes": []}}
        report = audit_observations([annotation(2)], observed)

        self.assertEqual(report["rows"][0]["contact"], {
            "observed": False, "true_object": False, "true_wrist": False, "both": True,
        })
        self.assertEqual(report["totals"]["cargo"]["evaluated_visible"], 1)
        self.assertEqual(report["totals"]["wrists"]["left"]["pck_denominator"], 1)
        self.assertEqual(report["totals"]["wrists"]["left"]["prediction_measured"], 0)

    def test_iou_only_diagnostic_is_separate_and_requires_half_overlap(self):
        truth = [annotation(0), annotation(1)]
        observed = {(VIDEO, 0): {"people": [pose(identity=9)], "cargo_boxes": []},
                    (VIDEO, 1): {"people": [pose(identity=9, box=[35, 0, 135, 100])],
                                  "cargo_boxes": []}}

        linked = audit_observations(truth, observed)
        fallback = audit_observations(truth, observed, actor_selection="iou_diagnostic")

        self.assertEqual(linked["totals"]["actor_selected_rows"], 0)
        self.assertEqual(fallback["totals"]["actor_selected_rows"], 1)
        self.assertEqual(fallback["totals"]["wrists"]["left"]["pck"]["0.05"], 0.5)
        self.assertIsNone(fallback["rows"][1]["actor_iou"])

    def test_frozen_track_link_does_not_use_a_better_overlapping_person(self):
        row = annotation(3, reference_event_id="author-event")
        observed = {(VIDEO, 3): {
            "people": [pose(box=[5, 0, 105, 100], left=(35, 45), track_id="frozen"),
                       pose(track_id="wrong", left=(30, 45))],
            "cargo_boxes": [],
        }}

        linked = audit_observations([row], observed, actor_links={(VIDEO, "author-event"): "frozen"})
        unlinked = audit_observations([row], observed, actor_links={})

        self.assertEqual(linked["rows"][0]["actor_track_id"], "frozen")
        self.assertEqual(linked["rows"][0]["wrists"]["left"]["pixel_error"], 5)
        self.assertIsNone(unlinked["rows"][0]["actor_track_id"])

    def test_left_and_right_wrist_error_uses_author_height_and_keeps_anatomy(self):
        row = annotation(3, right_wrist=[67, 45])
        observed = {(VIDEO, 3): {
            "people": [pose(left=(35, 45), right=(75, 45), box=[0, 0, 100, 120])],
            "cargo_boxes": [[26, 40, 34, 49]],
        }}

        report = audit_observations([row], observed)

        left, right = (report["totals"]["wrists"][side] for side in ("left", "right"))
        self.assertEqual(left["pixel_error"]["mean"], 5)
        self.assertEqual(right["pixel_error"]["mean"], 8)
        self.assertEqual(left["pck"], {"0.05": 1, "0.10": 1})
        self.assertEqual(right["pck"], {"0.05": 0, "0.10": 1})
        self.assertEqual(report["totals"]["cargo"]["iou_hits"], {"0.30": 1, "0.50": 1})

    def test_null_off_camera_and_missing_source_frame_have_distinct_denominators(self):
        rows = [
            annotation(0, object_box=None, left_wrist=None,
                       flags={"object_off_camera": True, "left_wrist_occluded": True}),
            annotation(1),
        ]
        observed = {(VIDEO, 0): {"people": [pose()], "cargo_boxes": [[26, 40, 34, 49]]}}

        report = audit_observations(rows, observed)

        total = report["totals"]
        self.assertEqual(total["observation_frames_missing"], 1)
        self.assertEqual(total["cargo"]["annotation_states"], {"off_camera": 1, "visible": 1})
        self.assertEqual(total["cargo"]["evaluated_visible"], 0)
        self.assertEqual(total["wrists"]["left"]["annotation_states"], {"occluded": 1, "visible": 1})
        self.assertEqual(total["contact"]["paired_rows"], 0)
        self.assertIsNone(total["cargo"]["iou_recall"]["0.30"])

    def test_partial_box_and_unapproved_oracle_stay_out_of_primary_denominators(self):
        row = annotation(0, object_visibility="partial_visible_bounds", oracle_eligible=False)
        observed = {(VIDEO, 0): {"people": [pose()], "cargo_boxes": [[26, 40, 34, 49]]}}

        report = audit_observations([row], observed)

        cargo = report["totals"]["cargo"]
        self.assertEqual(cargo["evaluated_visible"], 0)
        self.assertEqual(cargo["partial_visible_fragment_overlap_diagnostic"]["iou_hits"]["0.50"], 1)
        self.assertEqual(report["rows"][0]["contact_excluded_by"], "annotator_marked_oracle_ineligible")
        self.assertEqual(report["totals"]["contact"]["paired_rows"], 0)

    def test_event_replay_splits_on_unannotated_ticks(self):
        ticks = [0, 1, 2, 3, 5, 6, 7, 8, 9]
        rows = [annotation(i) for i in ticks]
        observed = {(VIDEO, i): {"people": [pose()], "cargo_boxes": [[26, 40, 34, 49]]}
                    for i in ticks}

        report = audit_observations(rows, observed)

        runs = report["cases"][0]["contiguous_replay"]["runs"]
        self.assertEqual([run["ticks"] for run in runs], [[5, 6, 7, 8, 9]])
        self.assertEqual(report["cases"][0]["contiguous_replay"]["insufficient_runs"], 1)
        self.assertEqual(runs[0]["variants"]["both"]["contact_ticks"], 5)


if __name__ == "__main__":
    unittest.main()
