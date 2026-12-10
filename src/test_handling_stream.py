import pandas as pd

from experiments.handling_stream import match_reference_boxes, proposals, reference_targets, stage_for_event


def test_reference_box_matching_uses_each_detection_once():
    detections = [[2, 0, 12, 10], [0, 0, 8, 10]]
    reference = {"a": [0, 0, 10, 10], "b": [4, 0, 14, 10]}
    assert match_reference_boxes(detections, reference) == {"a": 1, "b": 0}
    assert match_reference_boxes([[2, 0, 12, 10]], reference) in ({"a": 0}, {"b": 0})


def test_loss_stage_does_not_treat_a_wrong_action_as_a_boundary_error():
    condition = dict(matched=False, author_ticks=10, localized=8, stable=8, viable=7,
                     positive=0, actor_aligned_proposals=0)
    assert stage_for_event(**condition) == "action_class"
    condition.update(positive=5, actor_aligned_proposals=1)
    assert stage_for_event(**condition) == "timing_or_assignment"


def test_reference_crop_targets_use_only_published_person_boxes_and_past_context():
    box = [0, 0, 12, 20]
    timeline = {tick: {"ref": box, "bystander": box} for tick in range(24)}
    timeline[18].pop("ref")
    event = {"person_id": "ref", "start": 17, "end": 20}
    targets = reference_targets(timeline, [event, event])
    assert set(targets) == set(range(2, 21)) - {18}
    assert all(objects == {"ref": box} for objects in targets.values())


def test_exported_proposal_keeps_exact_boxes_and_owned_cargo_support():
    boxes = [[i, 1, i + 10, 12] for i in range(8)]
    track = pd.DataFrame({"video_id": "actor", "frame_idx": range(8), "box": boxes,
                          "phase": ["idle", *(["lifting"] * 6), "idle"],
                          "owned_cargo": [True, True, False, True, False, False, True, True]})
    event, = proposals(track, "camera", "phase", "lifting")
    assert event["boxes"] == {tick: boxes[tick] for tick in range(1, 7)}
    assert event["owned_cargo_ticks"] == 3
