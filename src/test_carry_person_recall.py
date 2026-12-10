def test_person_supplement_keeps_unique_full_body_boxes_in_native_coordinates():
    from experiments.carry_person_recall import added_person_boxes

    prior = [[20, 20, 50, 100]]
    tile = ((10, 10, 140, 180), [[10, 10, 40, 90], [80, 40, 105, 100],
                                 [0, 20, 30, 65], [70, 100, 80, 110]])
    assert added_person_boxes(prior, [tile], (200, 250)) == [[90, 50, 115, 110]]


def test_recall_budget_replaces_a_short_alarm_without_duplicating_an_actor():
    from experiments.carry_person_recall import budgeted_predictions

    def proposal(name, start, end, x=0):
        return {"video_id": "v", "person_id": name, "event_id": name, "start": start, "end": end,
                "boxes": {str(t): [x, 0, x + 10, 40] for t in range(start, end + 1)}}

    long = proposal("old-long", 1, 9)
    brief = proposal("old-short", 30, 32)
    duplicate = proposal("duplicate", 1, 9)
    rescued = proposal("extra", 15, 27, 30)
    old = {"native_wrist_cautious": [long, brief], "native_wrist_persistence": [long]}
    new = {"native_wrist_cautious": [duplicate, rescued],
           "native_wrist_persistence": [duplicate, rescued], "native_wrist_motion": []}
    assert [row["event_id"] for row in budgeted_predictions(old, new)] == ["old-long", "tile:extra"]


def test_gap_merge_requires_the_same_track_and_observed_gap():
    from experiments.carry_person_recall import bridge_fragments

    def event(name, person, start, end):
        return {"video_id": "v", "person_id": person, "event_id": name, "start": start, "end": end,
                "boxes": {str(t): [1, 2, 5, 8] for t in range(start, end + 1)}}

    old = event("a", "4", 8, 12)
    later = event("b", "4", 15, 21)
    different_detector = event("c", "tile:4", 22, 25)
    tracks = {"4": {str(t): [1, 2, 5, 8] for t in range(8, 22)}, "tile:4": {}}
    merged = bridge_fragments([old, later, different_detector], tracks)
    assert [(r["person_id"], r["start"], r["end"]) for r in merged] == [("4", 8, 21), ("tile:4", 22, 25)]
    del tracks["4"]["13"]
    assert len(bridge_fragments([old, later], tracks)) == 2


def test_longer_tiled_candidate_can_replace_spatially_matching_short_alarm():
    from experiments.carry_person_recall import budgeted_predictions

    def row(name, start, end):
        return {"video_id": "v", "person_id": "3", "event_id": name, "start": start, "end": end,
                "boxes": {str(t): [2, 4, 22, 40] for t in range(start, end + 1)}}

    short, extended = row("short", 10, 12), row("extended", 8, 20)
    before = {"native_wrist_cautious": [short], "native_wrist_persistence": []}
    after = {"native_wrist_cautious": [extended], "native_wrist_persistence": [extended],
             "native_wrist_motion": [extended]}
    assert [entry["event_id"] for entry in budgeted_predictions(before, after)] == ["tile:extended"]
