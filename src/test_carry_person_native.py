import numpy as np
import pytest


def pose(wrist_x):
    points = np.zeros((17, 2), dtype=float)
    points[[5, 6]] = [wrist_x, 20]
    points[[11, 12]] = [wrist_x, 70]
    points[[9, 10]] = [wrist_x, 55]
    return points, np.ones(17)


def test_cargo_is_linked_to_the_visible_person_and_ambiguity_is_rejected():
    from experiments.carry_person_native import wrist_owners

    cargo = [(7, np.array([30, 45, 50, 65])), (9, np.array([140, 45, 154, 65]))]
    linked = wrist_owners({2: pose(43), 4: pose(145), 6: pose(75)}, cargo)
    assert {owner: [identity for identity, _ in objects] for owner, objects in linked.items()} == {2: [7], 4: [9]}
    assert wrist_owners({2: pose(43), 6: pose(45)}, cargo[:1]) == {}


def test_hidden_wrists_do_not_claim_the_object_and_fps_preserves_nominal_ticks():
    from fractions import Fraction
    from experiments.carry_person_native import source_tick, wrist_owners

    points, conf = pose(45)
    conf[[9, 10]] = 0.05
    assert wrist_owners({2: (points, conf)}, [(7, np.array([30, 45, 50, 65]))]) == {}
    assert [source_tick(k, Fraction(30)) for k in range(5)] == [0, 3, 6, 9, 12]
    assert [source_tick(k, Fraction(25)) for k in range(6)] == [0, 2, 5, 7, 10, 12]


def test_a_transfer_splits_pair_history_but_an_unassigned_tick_does_not():
    from experiments.carry_person_native import ownership_epochs

    state = {}
    box = np.array([30, 45, 50, 65])
    first = ownership_epochs({2: [(7, box)]}, state)[2][0][0]
    assert ownership_epochs({}, state) == {}
    assert ownership_epochs({2: [(7, box)]}, state)[2][0][0] == first
    transferred = ownership_epochs({4: [(7, box)]}, state)[4][0][0]
    returned = ownership_epochs({2: [(7, box)]}, state)[2][0][0]
    assert len({first, transferred, returned}) == 3


def test_actor_reference_must_cover_the_same_scene_events():
    from experiments.carry_person_native import verify_actor_reference

    scenes = [{"video_id": "v1", "carry_events": [[2, 4]]}]
    full = [{"video_id": "v1", "start": 2, "end": 4}]
    assert verify_actor_reference(scenes, {"scene_reference_sha256": "a", "events": full}, "a") == full
    with pytest.raises(ValueError, match="checksum"):
        verify_actor_reference(scenes, {"scene_reference_sha256": "b", "events": full}, "a")
    with pytest.raises(ValueError, match="positive ticks"):
        verify_actor_reference(scenes, {"scene_reference_sha256": "a", "events": []}, "a")


def test_short_proposal_requires_confirmation_and_long_unknown_is_retained():
    from experiments.carry_person_native import persistent_actor_events

    carry = [
        {"event_id": "short_unknown", "start": 10, "end": 12},
        {"event_id": "short_confirmed", "start": 15, "end": 17},
        {"event_id": "long_unknown", "start": 20, "end": 26},
    ]
    confirmed = [carry[1], {"event_id": "not_proposed", "start": 28, "end": 30}]
    assert persistent_actor_events(carry, confirmed, 7) == carry[1:]


def test_batch_prefetch_preserves_order_and_prepares_the_next_batch():
    from threading import Event

    from experiments.carry_person_native import prefetch_batches

    ready = Event()

    def source():
        yield [1]
        ready.set()
        yield [2]
        yield [3]

    with prefetch_batches(iter(source())) as batches:
        assert next(batches) == [1]
        assert ready.wait(timeout=2), "next batch was not started while consuming the first"
        assert list(batches) == [[2], [3]]
