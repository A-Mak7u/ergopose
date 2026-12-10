"""Paired 2D occlusion recovery experiment against COMFI optical joint centers."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re
from zlib import crc32

import numpy as np
import pandas as pd
from PIL import Image

from .comfi_geometry import Camera, JOINTS, joint_angles, read_timestamps
from occlusion_kalman import FilterConfig, SkeletonOcclusionFilter


# COMFI joint order is also the order of the corresponding COCO IDs.
OPTICAL_IDS = np.arange(5, 17)
CORRUPTED_IDS = np.array([7, 8, 9, 10, 11, 12])
ANGLE_JOINTS = {
    "trunk_tilt": (5, 6, 11, 12),
    "left_elbow_flexion": (5, 7, 9),
    "right_elbow_flexion": (6, 8, 10),
    "left_knee_flexion": (11, 13, 15),
    "right_knee_flexion": (12, 14, 16),
}
METHODS = ("raw", "hold_last", "hold_last_box", "simple_kalman", "kalman_box", "full", "selective")
STRIDE = 4
FPS = 10
NATIVE_SIZE = (1280, 720)
MIN_CONFIDENCE = .45
WRISTS = np.array([9, 10])
ELBOWS = np.array([7, 8])
TASK_NAMES = {"lifting": "Lifting", "quicklifting": "QuickLifting", "lower": "Lower", "picking": "Picking"}
VIDEO_ID = re.compile(rf"comfi_(\d+)_({'|'.join(TASK_NAMES)})_camera_([0246])")
METADATA = ["video_id", "group_id", "split", "native_frame_idx", "image_path",
            "kpts_rtmpose", "confs_rtmpose", "cargo_boxes"]


def retain_observed_wrists(raw, scores, occluded):
    torso = np.linalg.norm(raw[[5, 6]].mean(axis=0) - raw[[11, 12]].mean(axis=0))
    forearm = np.linalg.norm(raw[WRISTS] - raw[ELBOWS], axis=1)
    plausible_length = (forearm >= .12 * torso) & (forearm <= .95 * torso) & (torso > 1)
    usable = occluded[WRISTS] & ~occluded[ELBOWS] & (scores[WRISTS] >= .30) & (scores[ELBOWS] >= .50)
    return WRISTS[usable & plausible_length]


def restore(points, confidence, boxes, *, wrist_gate=False):
    configs = {
        "simple_kalman": (False, float("inf")),
        "kalman_box": (True, float("inf")),
        "full": (True, .15),
    }
    raw = points.copy()
    raw[(raw == 0).all(axis=-1)] = np.nan
    result = {method: np.full_like(raw, np.nan) for method in METHODS}
    if wrist_gate:
        result["wrist_gated_hold"] = np.full_like(raw, np.nan)
    result["raw"] = raw
    previous = np.full(raw.shape[1:], np.nan)
    previous_with_box = np.full(raw.shape[1:], np.nan)
    filters = {
        method: SkeletonOcclusionFilter(FilterConfig(dt=1 / FPS, bone_tol=tolerance))
        for method, (_, tolerance) in configs.items()
    }
    for tick, (measurement, scores, objects) in enumerate(zip(points, confidence, boxes, strict=True)):
        visible = (scores >= MIN_CONFIDENCE) & np.isfinite(raw[tick]).all(axis=-1)
        previous[visible] = measurement[visible]
        result["hold_last"][tick] = previous
        for method, estimator in filters.items():
            positions, occluded = estimator.update(measurement, scores, objects if configs[method][0] else None)
            positions[(positions == 0).all(axis=-1)] = np.nan
            result[method][tick] = positions
            if method == "full":
                result["selective"][tick] = np.where(occluded[:, None], positions, raw[tick])
                previous_with_box[~occluded] = measurement[~occluded]
                result["hold_last_box"][tick] = previous_with_box
                if wrist_gate:
                    wrists = retain_observed_wrists(raw[tick], scores, occluded)
                    result["wrist_gated_hold"][tick] = previous_with_box
                    result["wrist_gated_hold"][tick, wrists] = raw[tick, wrists]
    return result


def synthetic_occlusion(points, confidence, boxes, start, duration, seed):
    if start < 0 or start + duration > len(points) or duration < 1:
        raise ValueError("Synthetic occlusion outside the sampled video")
    points, confidence, boxes = points.copy(), confidence.copy(), boxes.copy()
    exposure = np.zeros(confidence.shape, dtype=bool)
    rng = np.random.default_rng(seed)
    for tick in range(start, start + duration):
        covered = points[tick, CORRUPTED_IDS]
        lower, upper = covered.min(axis=0) - 16, covered.max(axis=0) + 16
        # High-confidence mistakes on a visible cargo edge and low-confidence misses.
        edge = np.array([upper[0] - 8, (upper[1] + lower[1]) / 2])
        edge_error = rng.random(len(CORRUPTED_IDS)) < .55
        high = CORRUPTED_IDS[edge_error]
        low = CORRUPTED_IDS[~edge_error]
        points[tick, high] = edge + rng.normal(0, 8, (len(high), 2))
        points[tick, low] += rng.normal(0, 40, (len(low), 2))
        confidence[tick, high], confidence[tick, low] = .56, .10
        boxes[tick] = [*boxes[tick], [*lower, *upper]]
        exposure[tick, CORRUPTED_IDS] = True
    return points, confidence, boxes, exposure


def common_angle_errors(poses, optical):
    reference = joint_angles(optical)
    angles = {method: joint_angles(points) for method, points in poses.items()}
    result = {}
    for name, expected in reference.items():
        errors = {method: computed[name] - expected for method, computed in angles.items()}
        finite = np.isfinite(expected)
        result[name] = {
            "eligible": finite, "common": finite & np.logical_and.reduce(
                [np.isfinite(values) for values in errors.values()]
            ), "errors": errors,
        }
    return result


def verified_grid(rows, optics, stamps, image_size, camera):
    ticks = rows.native_frame_idx.to_numpy(dtype=int)
    if len(stamps) != len(optics) or len(ticks) == 0 or (ticks < 0).any() or (ticks >= len(stamps)).any():
        raise ValueError("COMFI timestamps, pose rows and optical points disagree")
    if len(set(ticks)) != len(ticks) or (ticks % STRIDE).any():
        raise ValueError("Expected unique native frame indices on the sampled grid")
    reference = camera.project(optics[::STRIDE])
    reference *= np.divide(image_size, NATIVE_SIZE)
    reference[~((reference >= 0) & (reference < image_size)).all(axis=-1)] = np.nan
    count = len(reference)
    points, confidence = np.zeros((count, 17, 2)), np.zeros((count, 17))
    tick_ids = ticks // STRIDE
    points[tick_ids] = np.array([json.loads(value) for value in rows.kpts_rtmpose])
    confidence[tick_ids] = np.array([json.loads(value) for value in rows.confs_rtmpose])
    valid = np.isfinite(points).all(axis=-1) & np.isfinite(confidence)
    points[~valid], confidence[~valid] = 0., 0.
    boxes = [[] for _ in range(count)]
    for tick, payload in zip(tick_ids, rows.cargo_boxes, strict=True):
        boxes[tick] = json.loads(payload)
    return points, confidence, boxes, reference


def score_run(output, poses, optical, exposure, identity):
    errors = common_angle_errors({method: pose[:, OPTICAL_IDS] for method, pose in poses.items()}, optical)
    for angle, state in errors.items():
        selected = exposure[:, ANGLE_JOINTS[angle]].any(axis=1)
        eligible = selected & state["eligible"]
        common = selected & state["common"]
        for method, values in state["errors"].items():
            paired_errors = values[common]
            output.append({
                **identity, "angle": angle, "method": method, "eligible": int(eligible.sum()),
                "available": int((eligible & np.isfinite(values)).sum()), "paired": len(paired_errors),
                "abs_error_sum": float(np.abs(paired_errors).sum()),
                "squared_error_sum": float(np.square(paired_errors).sum()),
            })


def reviewed_exposure(grid_size, intervals):
    exposure = np.zeros((grid_size, 17), dtype=bool)
    for entry in intervals:
        start, end = (int(entry[field]) for field in ("start_tick", "end_tick"))
        joints = np.asarray(entry["coco_joint_ids"], dtype=int)
        if not 0 <= start <= end < grid_size or len(joints) < 1 or not np.isin(joints, OPTICAL_IDS).all():
            raise ValueError(f"Invalid real occlusion annotation: {entry}")
        exposure[start:end + 1, joints] = True
    return exposure


def exposure_by_length(exposure):
    masks = {name: np.zeros_like(exposure) for name in ("1–4", "5–9", "10–14", "15+")}
    for joint in OPTICAL_IDS:
        boundary = np.flatnonzero(np.diff(np.r_[False, exposure[:, joint], False]))
        for start, end in boundary.reshape(-1, 2):
            duration = end - start
            name = "1–4" if duration < 5 else "5–9" if duration < 10 else "10–14" if duration < 15 else "15+"
            masks[name][start:end, joint] = True
    return {name: mask for name, mask in masks.items() if mask.any()}


def summarize(rows):
    groups = defaultdict(list)
    selectors = ("angle", "condition", "duration", "method")
    for row in rows:
        key = tuple(row[field] for field in selectors)
        groups[("all", *key)].append(row)
        groups[(row["camera"], *key)].append(row)
    output = []
    for (camera, *key), group in sorted(groups.items(), key=lambda item: str(item[0])):
        eligible, available, paired = (sum(row[field] for row in group)
                                       for field in ("eligible", "available", "paired"))
        absolute, squared = (sum(row[field] for row in group)
                             for field in ("abs_error_sum", "squared_error_sum"))
        output.append({
            "camera": camera, **dict(zip(selectors, key, strict=True)),
            "participants": len({row["participant"] for row in group if row["eligible"]}),
            "trials": len({(row["participant"], row["task"]) for row in group if row["eligible"]}),
            "recordings": sum(row["eligible"] > 0 for row in group),
            "eligible": eligible, "available": available, "paired": paired,
            "coverage": available / eligible if eligible else None,
            "mae_deg": absolute / paired if paired else None,
            "rmse_deg": (squared / paired) ** .5 if paired else None,
        })
    return output


def run(args):
    alignment = pd.read_csv(args.alignment, dtype={"participant": str}).set_index(["participant", "task", "camera"])
    data = pd.read_parquet(args.metadata, columns=METADATA)
    if data.groupby("group_id").split.nunique().gt(1).any():
        raise ValueError("A COMFI participant appears in multiple splits")
    reviews = json.loads(args.real_occlusions.read_text()) if args.real_occlusions else {}
    control_path = getattr(args, "real_controls", None)
    controls = json.loads(control_path.read_text()) if control_path is not None else {}
    wrist_gate = getattr(args, "wrist_gate", False)
    output, skipped = [], {}
    views, video_roles, trial_data = set(), {}, {}
    columns = [f"{joint}_{axis}[mm]" for joint in JOINTS for axis in "XYZ"]
    for video, rows in data.loc[data.split.eq(args.split)].groupby("video_id", sort=True):
        participant, task_key, camera_key = VIDEO_ID.fullmatch(video).groups()
        task, camera_id = TASK_NAMES[task_key], int(camera_key)
        if rows.group_id.nunique() != 1 or rows.group_id.iloc[0] != f"comfi_{participant}":
            raise ValueError(f"Unexpected participant grouping: {video}")
        video_roles[video] = participant
        check = alignment.loc[participant, task, camera_id]
        if not check.index_join_available:
            skipped[video] = "optical alignment audit found a frame-count mismatch"
            continue
        trial = args.source / participant / task
        calibration = trial.parent / "calibration"
        if any(not (calibration / f"camera_{camera_id}_{kind}.yaml").is_file()
               for kind in ("intrinsics", "extrinsics")):
            skipped[video] = "publisher camera calibration is incomplete"
            continue
        if trial not in trial_data:
            table = pd.read_csv(trial / "joint_center_positions.csv")
            trial_data[trial] = table[columns].to_numpy(dtype=float).reshape(-1, len(JOINTS), 3) / 1000
        optics = trial_data[trial]
        stamps = read_timestamps(trial / f"camera_{camera_id}_timestamps.csv")
        if len(stamps) != check.native_timestamp_rows or len(optics) != check.optical_center_rows:
            raise ValueError(f"COMFI source differs from alignment audit: {video}")
        camera = Camera.load(calibration, camera_id)
        with Image.open(args.metadata.parent / rows.image_path.iloc[0]) as sample:
            points, confidence, boxes, reference = verified_grid(rows, optics, stamps, sample.size, camera)
        tag = {"participant": participant, "task": task, "camera": camera_id, "video": video}
        natural = restore(points, confidence, boxes, wrist_gate=wrist_gate)
        exposure = reviewed_exposure(len(points), reviews.get(video, []))
        score_run(output, natural, reference, np.ones(confidence.shape, dtype=bool),
                  {**tag, "condition": "unmodified", "duration": 0})
        if video in reviews:
            score_run(output, natural, reference, exposure, {**tag, "condition": "reviewed_real", "duration": 0})
            for duration, mask in exposure_by_length(exposure).items():
                score_run(output, natural, reference, mask, {**tag, "condition": "reviewed_real", "duration": duration})
        if video in controls:
            visible = reviewed_exposure(len(points), controls[video])
            if (visible & exposure).any():
                raise ValueError(f"Joint assigned to both reviewed conditions in {video}")
            score_run(output, natural, reference, visible, {**tag, "condition": "reviewed_visible", "duration": 0})
        # Prefer a window without existing low-confidence corruptions in the target joints.
        eligible = (confidence[:, CORRUPTED_IDS] >= MIN_CONFIDENCE).all(axis=1)
        candidates = [start for start in range(12, len(eligible) - 15)
                      if eligible[start - 5:start + 15].all()]
        if candidates:
            start = min(candidates, key=lambda tick: abs(tick - len(points) // 2))
            warmup = start - 12
            for duration in (5, 10, 15):
                changed, scores, objects, exposure = synthetic_occlusion(
                    points[warmup:start + duration], confidence[warmup:start + duration],
                    boxes[warmup:start + duration], 12, duration, crc32(video.encode(), args.seed),
                )
                score_run(output, restore(changed, scores, objects, wrist_gate=wrist_gate), reference[warmup:start + duration],
                          exposure, {**tag, "condition": "synthetic", "duration": duration})
        else:
            skipped[video] = "no eligible synthetic window; unmodified observations retained"
        views.add(video)
    if not output:
        raise ValueError(f"No verified observations in split {args.split}")
    input_hashes = {}
    for name in ("metadata", "alignment", "real_occlusions"):
        if (path := getattr(args, name)) is not None:
            with path.open("rb") as handle:
                input_hashes[name] = file_digest(handle, "sha256").hexdigest()
    if control_path is not None:
        with control_path.open("rb") as handle:
            input_hashes["real_controls"] = file_digest(handle, "sha256").hexdigest()
    return {
        "source": "COMFI v4 optical centers projected into each original camera with its distortion",
        "split": args.split, "fps": FPS, "methods": (*METHODS, "wrist_gated_hold") if wrist_gate else METHODS,
        "participants": sorted(set(video_roles.values())), "verified_recordings": len(views),
        "skipped": skipped, "seed": args.seed, "input_sha256": input_hashes,
        "summary": summarize(output), "per_recording": output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--real-occlusions", type=Path)
    parser.add_argument("--real-controls", type=Path, help="Visually confirmed visible-joint intervals on the same 10 Hz grid")
    parser.add_argument("--wrist-gate", action="store_true", help="Evaluate geometry-gated wrist recovery alongside the baselines")
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--seed", type=int, default=290)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".partial.json")
    pending.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    pending.replace(args.output)
    print(f"{args.split}: {report['verified_recordings']} verified camera recordings", flush=True)


if __name__ == "__main__":
    main()
