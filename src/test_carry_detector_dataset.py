import pytest


def test_detector_bbox_normalizes_clipped_native_coordinates():
    from experiments.carry_detector_dataset import yolo_label

    assert yolo_label(0, [-2, 10, 40, 38], 100, 40) == (0, .2, .6, .4, .7)
    with pytest.raises(ValueError, match="empty"):
        yolo_label(1, [102, 3, 110, 20], 100, 100)


def test_split_rejects_leakage_and_keeps_all_views_of_a_take_together():
    from experiments.carry_detector_dataset import assign_splits

    rows = [
        {"source": "a", "group": "take-1", "split": "train"},
        {"source": "a", "group": "take-1"},
        {"source": "a", "group": "take-2", "split": "val"},
    ]
    assert assign_splits(rows) == {"take-1": "train", "take-2": "val"}
    rows[1]["split"] = "val"
    with pytest.raises(ValueError, match="both"):
        assign_splits(rows)


def test_fusion_preserves_cached_object_coordinates_and_feature_alignment():
    from experiments.carry_cargo_refine import fuse_cached_candidates

    prior = [[0, 0, 12, 10]]
    learned = [[1, 0, 13, 10], [20, 10, 38, 30]]
    boxes, features = fuse_cached_candidates(prior, ["a"], learned, ["b", "c"])
    assert boxes == [prior[0], learned[1]]
    assert features == ["a", "c"]
    with pytest.raises(ValueError, match="alignment"):
        fuse_cached_candidates(prior, [], learned, ["b", "c"])


def test_holdout_video_aliases_are_detected_in_lineage_and_paths(tmp_path):
    from experiments.carry_detector_dataset import holdout_overlap

    blocked = {"2018-03-11_14-15-00_14-20-00_school_G299"}
    row = {"group": "MEVA:2018-03-11.14-15-00.14-20-00.school.G299",
           "file": tmp_path / "image.jpg"}
    assert holdout_overlap(row, blocked)
    row["group"] = "unknown"
    row["file"] = tmp_path / "2018-03-11.14-15-00.14-20-00.school.G299-10.jpg"
    assert holdout_overlap(row, blocked)
    row["video_id"] = "external-11"
    row["file"] = tmp_path / "independent.jpg"
    assert not holdout_overlap(row, blocked)


def test_fusion_rejects_reversed_or_repeated_detector_roles():
    from experiments.carry_cargo_refine import verify_fusion_roles

    legacy = {"cargo_refinement": {"tile_size": 640}}
    learned = {"cargo_refinement": {"detector": "supervised", "weights_sha256": "a" * 64}}
    verify_fusion_roles(legacy, learned)
    with pytest.raises(ValueError, match="roles"):
        verify_fusion_roles(learned, legacy)
    with pytest.raises(ValueError, match="roles"):
        verify_fusion_roles(learned, learned)
