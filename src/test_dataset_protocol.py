from email.utils import formatdate
from pathlib import Path
from threading import Event
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest

from ablation_and_crossval import interval_scores, select_benchmark_frames, trunk_angles_from_markers
from build_dataset import (
    active_interval_label,
    assign_group_splits,
    decode_video_nvdec,
    frame_rejection_reason,
    infer_video_meta,
)
from experiments import zenodo_members
from pose_extractors import RTMPoseONNXExtractor
from train_temporal import window_flip_rates


def test_wrist_search_bounds_and_merges_nearby_hands() -> None:
    from experiments.carry_wrist_roi import wrist_rois

    assert wrist_rois(np.array([[np.nan, np.nan], [np.nan, np.nan]]), 65., 960, 540) == []
    close = wrist_rois(np.array([[8., 12.], [18., 16.]]), 65., 960, 540)
    assert len(close) == 1
    assert close[0][0] == close[0][1] == 0
    far = wrist_rois(np.array([[150., 130.], [300., 130.]]), 65., 960, 540)
    assert len(far) == 2
    assert all(0 <= a < c <= 960 and 0 <= b < d <= 540 for a, b, c, d in far)


def test_carry_motion_uses_supplied_identity_across_a_short_gap() -> None:
    from experiments.carry_motion import motion_evidence

    shift = np.arange(11) * 3.
    wrists = np.stack([np.column_stack([shift + 10, np.full(11, 35)]),
                       np.column_stack([shift + 400, np.full(11, 35)])], axis=1)
    hips = np.column_stack([shift + 8, np.full(11, 90)])
    boxes = [np.array([[x, 20, x + 30, 50]]) if tick not in {4, 5} else np.empty((0, 4))
             for tick, x in enumerate(shift)]
    stable = [[1] if len(box) else [] for box in boxes]
    switched = [[1 if i < 4 else i + 2] if len(box) else [] for i, box in enumerate(boxes)]
    assert motion_evidence(boxes, wrists, np.full(11, 65.), hips, track_ids=stable)["motion"][6]
    assert not motion_evidence(boxes, wrists, np.full(11, 65.), hips, track_ids=switched)["motion"].any()


def test_carry_motion_requires_same_box_to_move_with_nearby_wrist() -> None:
    from experiments.carry_motion import motion_evidence

    shift = np.arange(10, dtype=float) * 4
    boxes = [np.array([[x, 100, x + 40, 140]]) for x in shift]
    wrists = np.stack([np.column_stack([shift + 3, np.full(10, 120)]),
                       np.column_stack([shift + 400, np.full(10, 120)])], axis=1)
    hip = np.column_stack([shift + 10, np.full(10, 170)])
    result = motion_evidence(boxes, wrists, np.full(10, 80.), hip)
    assert result["motion"][-1] and result["motion_with_hips"][-1]
    static = motion_evidence([boxes[0]] * 10, wrists, np.full(10, 80.), hip)
    assert static["contact"].any() and not static["motion"].any()
    broken = motion_evidence([box if tick % 4 == 0 else np.empty((0, 4))
                              for tick, box in enumerate(boxes)], wrists, np.full(10, 80.), hip)
    assert not broken["opportunity"].any()


def test_carry_motion_veto_preserves_moving_and_unobserved_proposals() -> None:
    from experiments.carry_motion import gate_proposals

    positive = np.ones(10, dtype=bool)
    evidence = {name: np.zeros(10, dtype=bool) for name in
                ("presence", "contact", "opportunity", "motion", "motion_with_hips")}
    hips = np.zeros((10, 2))
    torso = np.full(10, 80.)
    policy = "wrist_motion_or_uncontradicted"
    assert gate_proposals(positive, evidence, hips, torso)[policy].all()
    evidence["opportunity"].fill(True)
    assert not gate_proposals(positive, evidence, hips, torso)[policy].any()
    assert gate_proposals(positive, evidence, hips + np.arange(10)[:, None] * 5, torso)[policy].all()


def test_carry_event_matching_maximizes_matches_at_each_iou() -> None:
    from experiments.carry_motion import score

    positive = np.zeros(32, dtype=bool)
    positive[:4] = True
    positive[5:22] = True
    data = {"id": "clip", "known": np.ones(32, dtype=bool), "gold": [(0, 12), (13, 31)],
            "predictions": {"pose_baseline": positive}}
    metrics, _ = score([data], "pose_baseline")
    assert metrics["0.30"]["tp"] == 2


def test_video_decode_disables_terminal_input_in_both_paths(monkeypatch, tmp_path) -> None:
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return type("Process", (), {"returncode": int(len(calls) == 1)})()

    monkeypatch.setattr("build_dataset.subprocess.run", run)
    assert decode_video_nvdec(tmp_path / "source.mp4", tmp_path / "frames") == []
    assert len(calls) == 2
    assert all("-nostdin" in command for command in calls)
    assert "-hwaccel" in calls[0]
    assert "-hwaccel" not in calls[1]


def test_video_prefetch_starts_next_decode_and_preserves_order(monkeypatch, tmp_path) -> None:
    from build_dataset import decode_video_schedule

    videos = [Path("first.mp4"), Path("second.mp4"), Path("third.mp4")]
    started = Event()

    def decode(video, directory, target_fps):
        if video == videos[1]:
            started.set()
        return [directory / f"{video.stem}.jpg"]

    monkeypatch.setattr("build_dataset.decode_video_nvdec", decode)
    scheduler = decode_video_schedule(videos, tmp_path, 10, prefetch=True)
    first = next(scheduler)
    assert started.wait(2)
    results = [first, *scheduler]
    assert [row[0] for row in results] == videos
    assert [row[2][0].stem for row in results] == [p.stem for p in videos]
    assert len({row[1] for row in results}) == 3


def test_native_sampling_keeps_frame_numbers_for_optical_join(monkeypatch, tmp_path) -> None:
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return type("Process", (), {"returncode": 0})()

    monkeypatch.setattr("build_dataset.subprocess.run", run)
    decode_video_nvdec(tmp_path / "source.mp4", tmp_path / "frames", 10, native_stride=4)
    command = calls[0]
    assert command[command.index("-vf") + 1] == r"select=not(mod(n\,4)),scale=960:-2"
    assert command[command.index("-fps_mode") + 1] == "vfr"


def test_comfi_native_clock_rejects_same_stride_count_with_missing_frame(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    from build_dataset import comfi_native_frame_count

    video = tmp_path / "camera_0.mp4"
    video.with_name("camera_0_timestamps.csv").write_text(
        "frame_index,timestamp\n" + "".join(f"{i},2025-07-01 00:00:00.{25*i:03d}\n" for i in range(5))
    )
    def run(command, **kwargs):
        assert "-count_frames" in command
        return SimpleNamespace(stdout='{"streams": [{"avg_frame_rate": "40/1", "nb_read_frames": "6"}]}')

    monkeypatch.setattr("build_dataset.subprocess.run", run)
    with pytest.raises(ValueError, match="5.*6"):
        comfi_native_frame_count(video)


@pytest.mark.parametrize(("retry_after", "seconds"), [
    ("60", 60), (formatdate(1770000120, usegmt=True), 120),
])
def test_zenodo_respects_server_retry_after(monkeypatch, retry_after, seconds) -> None:
    waits = []

    def open_url(request, timeout):
        if not waits:
            raise HTTPError(request.full_url, 429, "Rate limited", {"Retry-After": retry_after}, None)
        raise HTTPError(request.full_url, 404, "Stop test", {}, None)

    monkeypatch.setattr(zenodo_members, "urlopen", open_url)
    monkeypatch.setattr(zenodo_members.time, "sleep", waits.append)
    monkeypatch.setattr(zenodo_members.time, "time", lambda: 1770000000)
    with pytest.raises(HTTPError, match="404"):
        zenodo_members.ZenodoFile(123, "test.zip")
    assert len(waits) == 1
    assert seconds <= waits[0] <= seconds + 1


def test_lara_uses_participant_groups_across_scenarios() -> None:
    names = ["L01_S07_R01", "L03_S07_R29", "L01_S10_R02", "L02_S11_R15", "L02_S14_R03"]
    metadata = pd.DataFrame([infer_video_meta(Path(f"{name}.mp4"), {}, "lara-v3") for name in names])
    splits = assign_group_splits(metadata)

    assert metadata["domain"].eq("lara_v3").all()
    assert metadata.loc[0, "group_id"] == metadata.loc[1, "group_id"]
    assert splits.iloc[0] == splits.iloc[1]
    assert set(splits) == {"train", "validation", "test"}


def test_comfi_preserves_trial_camera_identity_and_participant_groups() -> None:
    names = ["1012/Lifting/camera_0.mp4", "1012/Lower/camera_0.mp4", "1012/Picking/camera_6.mp4",
             "1012/Lifting/camera_2.mp4", "1118/Lifting/camera_0.mp4"]
    metadata = pd.DataFrame([infer_video_meta(Path(name), {}, "comfi-v4") for name in names])
    assert metadata["domain"].eq("comfi_v4").all()
    assert metadata["video_id"].nunique() == 5
    assert metadata["video_id"].iloc[2] == "comfi_1012_picking_camera_6"
    assert metadata["group_id"].tolist() == ["comfi_1012"] * 4 + ["comfi_1118"]
    assert metadata["view"].tolist() == ["camera_0", "camera_0", "camera_6", "camera_2", "camera_0"]


def test_safelift_camera_views_share_participant_group() -> None:
    side = infer_video_meta(Path("video_env_2_anonymized/jv-scrivania-terra-001.mp4"), {})
    oblique = infer_video_meta(Path("video_env_2_oblique_anonymized/jv-scrivania-terra-003.mp4"), {})
    assert side["group_id"] == oblique["group_id"]
    assert side["video_id"] != oblique["video_id"]


def test_person_height_threshold_leaves_joint_quality_checks_enabled() -> None:
    frame = np.random.default_rng(0).integers(0, 256, (100, 100, 3), dtype=np.uint8)
    box = np.array([10, 10, 45, 35])
    confidence = np.ones(17)
    assert frame_rejection_reason(frame, box, confidence) == "small_person"
    assert frame_rejection_reason(frame, box, confidence, min_person_height=0.20) is None
    confidence[13:15] = 0
    assert frame_rejection_reason(frame, box, confidence, min_person_height=0.20) == "low_pose_confidence"


def test_missing_active_interval_has_no_label() -> None:
    assert active_interval_label(0.5, float("nan"), float("nan")) is None
    assert active_interval_label(0.5, 1.0, 0.1) is None
    assert active_interval_label(0.5, 0.5, 1.0) is True
    assert active_interval_label(0.4, 0.5, 1.0) is False


def test_flip_rates_compare_only_matched_adjacent_frames_of_same_video() -> None:
    frames = pd.DataFrame({
        "video_id": ["a", "a", "a", "b", "b"],
        "frame_idx": [2, 3, 6, 1, 2],
        "risk_raw": [0, 1, 2, 3, 3],
        "risk_kalman": [0, 0, 1, 2, 2],
    })
    rates, transition_count = window_flip_rates(frames, [0, 0, 3, 0, 1])
    assert transition_count == 2
    assert rates == (0.5, 0.0, 0.5)


def test_interval_iou_weights_each_recording_equally() -> None:
    frames = pd.DataFrame({
        "video_id": ["short", "long", "long", "long", "long"],
        "gt_active_phase": [True, True, True, False, False],
    })
    scores = interval_scores(frames, np.array([False, True, True, False, False]))
    assert scores["frame_f1"] == 0.8
    assert scores["mean_video_iou"] == 0.5


def test_benchmark_samples_multiple_videos_before_resampling() -> None:
    frames = pd.DataFrame({"video_id": ["a"] * 20 + ["b", "c"]})
    sample = select_benchmark_frames(frames, limit=3)
    assert len(sample) == 3
    assert set(sample["video_id"]) == {"a", "b", "c"}


def test_frontal_projection_hides_a_sagittal_trunk_lean() -> None:
    vectors = np.array([[1.0, 0.0, 1.0]])
    reference, side = trunk_angles_from_markers(vectors, np.array([1.0, 0.0]))
    _, front = trunk_angles_from_markers(vectors, np.array([0.0, 1.0]))
    np.testing.assert_allclose(reference, [45.0])
    np.testing.assert_allclose(side, reference)
    np.testing.assert_allclose(front, [0.0])


def test_rtmpose_batch_fallback_keeps_frame_and_box_order(monkeypatch) -> None:
    extractor = RTMPoseONNXExtractor.__new__(RTMPoseONNXExtractor)
    frames = [np.full((2, 3, 3), n, dtype=np.uint8) for n in range(3)]
    boxes = [np.array([n, 0, n + 1, 1]) for n in (2, 4, 6)]
    events = []

    def predict(frame, box):
        events.append((int(frame[0, 0, 0]), int(box[0])))
        return (frame, box)

    monkeypatch.setattr(extractor, "predict_on_box", predict)
    result = extractor.predict_on_boxes(frames, boxes)

    assert events == [(0, 2), (1, 4), (2, 6)]
    assert all(frame is frames[i] and box is boxes[i] for i, (frame, box) in enumerate(result))
    assert extractor.predict_on_boxes([], []) == []
    with pytest.raises(ValueError):
        extractor.predict_on_boxes(frames, boxes[:-1])
    assert len(events) == 3
