import numpy as np
import pytest


def test_overlapping_tiles_cover_native_picture_edges():
    from experiments.carry_cargo_refine import native_tiles

    tiles = native_tiles(1920, 1080)
    assert len(tiles) == 4
    assert tiles[0] == (0, 0, 1191, 670)
    assert tiles[-1] == (729, 410, 1920, 1080)
    assert tiles[0][2] > tiles[1][0] and tiles[0][3] > tiles[2][1]


def test_merge_remaps_tiles_drops_truncated_and_suppresses_duplicate():
    from experiments.carry_cargo_refine import merge_detections

    full = [[15, 20, 35, 55]]
    windows = [
        ((10, 10, 110, 80), [[5, 10, 25, 45], [0, 20, 30, 60], [70, 10, 85, 45]]),
    ]
    boxes = merge_detections(full, windows, (150, 110))
    assert np.array_equal(boxes, [[15, 20, 35, 55], [80, 20, 95, 55]])


def test_rescan_rejects_wrong_hash_even_for_legacy_mode():
    from experiments.carry_cargo_refine import verify_cache_source

    assert verify_cache_source({"parquet_sha256": "p", "rgb_sha256": "r"}, "p", "r", False)
    assert not verify_cache_source({}, "p", "r", True)
    with pytest.raises(ValueError, match="provenance"):
        verify_cache_source({}, "p", "r", False)
    with pytest.raises(ValueError, match="checksum"):
        verify_cache_source({"parquet_sha256": "stale"}, "p", "r", True)
