import pytest

from experiments.carry_actor_metrics import (
    compare_actor_results,
    score_actor_events,
    score_scene_events,
)


LEFT = (0, 0, 10, 20)
RIGHT = (20, 0, 30, 20)


def event(event_id, start, end, box=LEFT, *, video_id="clip", person_id="track"):
    return {
        "event_id": event_id,
        "video_id": video_id,
        "person_id": person_id,
        "start": start,
        "end": end,
        "boxes": {i: box for i in range(start, end + 1)},
    }


def test_actor_match_requires_half_of_author_boxes_even_with_missing_predictions():
    gold = event("author-carry", 2, 9, person_id="author-a")
    wrong = event("wrong-actor", 2, 9, RIGHT, person_id="author-a")
    wrong["boxes"].update({2: LEFT, 3: LEFT, 4: LEFT})
    wrong["boxes"].pop(9)
    result = score_actor_events([wrong], [gold], time_iou=.50)
    assert (result["tp"], result["fp"], result["fn"]) == (0, 1, 1)
    wrong["boxes"][5] = LEFT
    change_id = {**wrong, "person_id": "model-19"}
    result = score_actor_events([change_id], [gold], time_iou=.50)
    assert result["matched_reference_ids"] == ["author-carry"]
    assert result["matches"][0]["actor_iou_hits"] == 4
    assert result["matches"][0]["author_box_ticks"] == 8
    assert result["matches"][0]["predicted_box_ticks"] == 7


def test_actor_matching_can_require_shared_author_identity():
    gold = event("g", 0, 8, person_id="subject-a")
    other = event("wrong-id", 0, 8, person_id="subject-b")
    same = event("correct-id", 0, 8, person_id="subject-a")
    assert score_actor_events([other], [gold], time_iou=.50)["tp"] == 1
    assert score_actor_events([other], [gold], time_iou=.50, require_same_person=True)["tp"] == 0
    result = score_actor_events([other, same], [gold], time_iou=.50, require_same_person=True)
    assert result["matches"][0]["prediction_event_id"] == "correct-id"


def test_actor_boxes_outside_event_intersection_cannot_supply_identity():
    gold = event("g", 0, 9)
    gold["boxes"] = {str(i): LEFT for i in (0, 1, 8, 9)}
    proposal = event("p", 3, 7)
    actor = score_actor_events([proposal], [gold], time_iou=.50)
    scene = score_scene_events([proposal], [gold], time_iou=.50)
    assert (actor["tp"], actor["fp"], actor["fn"]) == (0, 1, 1)
    assert (scene["tp"], scene["fp"], scene["fn"]) == (1, 0, 0)


def test_single_box_hit_cannot_match_even_if_every_author_tick_with_a_box_agrees():
    gold = event("g", 0, 9)
    gold["boxes"] = {0: LEFT, 6: LEFT}
    prediction = event("p", 5, 9)
    result = score_actor_events([prediction], [gold], time_iou=.50)
    assert (result["tp"], result["fp"], result["fn"]) == (0, 1, 1)


def test_actor_scoring_rejects_reference_with_no_identity_evidence():
    gold = event("g", 0, 9)
    gold["boxes"] = {}
    with pytest.raises(ValueError, match="reference event.*at least two"):
        score_actor_events([event("p", 0, 9)], [gold], time_iou=.50)
    assert score_scene_events([event("p", 0, 9)], [gold], time_iou=.50)["tp"] == 1


def test_actor_scoring_maximizes_match_count_before_total_temporal_iou():
    references = [event("g1", 0, 12), event("g2", 13, 31)]
    predictions = [event("p1", 0, 3), event("p2", 5, 21)]
    result = score_actor_events(predictions, references, time_iou=.30)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 0)
    assert [(pair["prediction_event_id"], pair["reference_event_id"]) for pair in result["matches"]] == [
        ("p1", "g1"), ("p2", "g2"),
    ]


def test_known_tick_gaps_split_alarms_and_negative_clips_count_in_fp_per_minute():
    known = {"clip": [(0, 11), (15, 24)], "empty": [(0, 7)]}
    gold = event("gold", 5, 9)
    prediction = event("long-alarm", 2, 17)
    result = score_actor_events([prediction], [gold], time_iou=.50, known_intervals=known)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert result["labeled_ticks"] == 30
    assert result["per_video"]["empty"]["labeled_ticks"] == 8
    assert result["fp_per_labeled_minute"] == pytest.approx(20)
    assert result["unmatched_prediction_events"] == [
        {"event_id": "long-alarm", "video_id": "clip", "person_id": "track", "start": 15, "end": 17},
    ]


def test_actor_and_scene_comparison_distinguishes_simultaneous_bystander_alarm():
    gold = [event("g", 2, 9, person_id="author")]
    predictions = [
        event("target", 2, 9, person_id="model-1"),
        event("bystander", 2, 9, RIGHT, person_id="model-2"),
    ]
    scene = score_scene_events(predictions, gold, time_iou=.50)
    actor = score_actor_events(predictions, gold, time_iou=.50)
    assert (scene["tp"], scene["fp"], scene["fn"]) == (1, 0, 0)
    assert (actor["tp"], actor["fp"], actor["fn"]) == (1, 1, 0)
    assert actor["unmatched_prediction_events"][0]["event_id"] == "bystander"


def test_comparison_returns_exact_reference_events_recovered_and_lost():
    gold = [event("g-carry-1", 2, 9), event("g-carry-2", 12, 19), event("g-carry-3", 22, 29)]
    common = event("p3", 22, 29)
    before = score_actor_events([event("p1", 2, 9), common], gold, time_iou=.50)
    after = score_actor_events([event("p2", 12, 19), common], gold, time_iou=.50)
    assert compare_actor_results(before, after) == {
        "recovered_reference_ids": ["g-carry-2"],
        "lost_reference_ids": ["g-carry-1"],
        "retained_reference_ids": ["g-carry-3"],
    }
    assert before["fp_per_labeled_minute"] is None


def test_matching_never_crosses_video_boundaries():
    gold = event("g", 0, 6)
    prediction = event("p", 0, 6, video_id="other-clip")
    result = score_actor_events([prediction], [gold], time_iou=.50)
    assert (result["tp"], result["fp"], result["fn"]) == (0, 1, 1)
