"""Run paired full-frame and wrist-region object detection and identity tracking."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose_extractors import CargoBoxDetector

if __package__:
    from .carry_motion import box_iou, clearance
else:
    from carry_motion import box_iou, clearance


OBJECT_CLASSES = (*CargoBoxDetector.DEFAULT_CLASSES, "handbag", "shopping bag", "backpack",
                  "duffel bag", "suitcase", "plastic bin", "bucket", "tray")
POSE_COLUMNS = ("video_id", "frame_idx", "image_path", "kpts_rtmpose", "confs_rtmpose", "cargo_boxes")
CHUNK = 48
GAP = 6


def wrist_rois(wrists, torso, width, height):
    visible = wrists[np.isfinite(wrists).all(axis=1)]
    if not np.isfinite(torso) or torso < 1 or not len(visible):
        return []
    close = len(visible) == 2 and np.linalg.norm(visible[1] - visible[0]) <= .70 * torso
    centers = [visible.mean(axis=0)] if close else visible
    radius = np.clip(torso * (.95 if close else .80), 48, 220)
    bounds = np.array([width, height])
    result = []
    for center in centers:
        x1, y1 = np.maximum(0, np.floor(center - radius)).astype(int)
        x2, y2 = np.minimum(bounds, np.ceil(center + radius)).astype(int)
        if x2 - x1 >= 24 and y2 - y1 >= 24:
            result.append((int(x1), int(y1), int(x2), int(y2)))
    return result


def observed_pose(row):
    points = np.array(json.loads(row.kpts_rtmpose), dtype=float)
    points[np.array(json.loads(row.confs_rtmpose)) < .25] = np.nan
    torso = np.linalg.norm(points[[5, 6]].mean(axis=0) - points[[11, 12]].mean(axis=0))
    return points[[9, 10]], torso


def load_image(root, relpath):
    path = root / relpath
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Could not read cached RGB frame {path}")
    return image


def merge_roi_boxes(candidates):
    kept = []
    for _, box in sorted(candidates, key=lambda item: item[0]):
        if all(box_iou(box, previous) < .60 for previous in kept):
            kept.append(box)
    return [np.round(box, 2).tolist() for box in kept]


def wrist_distance(wrists, box, torso):
    visible = wrists[np.isfinite(wrists).all(axis=1)]
    if not len(visible) or not np.isfinite(torso) or torso < 1:
        return float("inf")
    return float(clearance(visible, box, torso).min())


def detect_batch(detector, records, images):
    crops, owners = [], []
    for i, (row, image) in enumerate(zip(records, images, strict=True)):
        wrists, torso = observed_pose(row)
        h, w = image.shape[:2]
        for roi in wrist_rois(wrists, torso, w, h):
            x1, y1, x2, y2 = roi
            crops.append(image[y1:y2, x1:x2])
            owners.append((i, roi, wrists, torso))
    roi_results = [[] for _ in records]
    for detected, (i, roi, wrists, torso) in zip(detector.detect_batch(crops), owners, strict=True):
        x1, y1, x2, y2 = roi
        for xyxy in detected:
            box = np.array(xyxy) + [x1, y1, x1, y1]
            distance = wrist_distance(wrists, box, torso)
            if distance <= .30 and box[2] > box[0] and box[3] > box[1]:
                # Prefer crops where the detector saw the object's boundaries.
                local_margin = np.minimum(box[:2] - [x1, y1], [x2, y2] - box[2:])
                edge_count = int((local_margin < 3).sum())
                roi_results[i].append((edge_count + distance, box))
    return (detector.detect_batch(images), [merge_roi_boxes(boxes) for boxes in roi_results],
            len(crops), len({owner[0] for owner in owners}))


def save_boxes(path, rows):
    if not rows:
        raise ValueError("No input frames to save")
    temporary = path.with_suffix(".partial.parquet")
    pd.DataFrame(rows).to_parquet(temporary, index=False)
    temporary.replace(path)


def quality_inputs(poses_path):
    poses = pd.read_parquet(poses_path, columns=list(POSE_COLUMNS))
    if poses.duplicated(["video_id", "frame_idx"]).any():
        raise ValueError("Pose input has repeated video/frame IDs")
    quality = pd.read_csv(poses_path.with_name("frame_quality.csv")).set_index("video_id")
    if not quality.index.is_unique:
        raise ValueError("Frame quality table has repeated video IDs")
    grouped = {video: group.sort_values("frame_idx") for video, group in poses.groupby("video_id")}
    if set(grouped) - set(quality.index):
        raise ValueError("Pose input contains a video absent from the quality report")
    return grouped, quality


def rows_for(video, sequence):
    return [{"video_id": video, "frame_idx": i, "cargo_boxes": json.dumps(boxes, separators=(",", ":"))}
            for i, boxes in enumerate(sequence)]


def detect(poses_path, output):
    poses, quality = quality_inputs(poses_path)
    detector = CargoBoxDetector(classes=OBJECT_CLASSES, conf=.22)
    totals = {"global-expanded": [], "wrist-roi": []}
    start = perf_counter()
    crop_count, roi_eligible = 0, 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for video, row in quality.iterrows():
            count = int(row["decoded"])
            original = poses.get(video)
            scene, wrist = [[] for _ in range(count)], [[] for _ in range(count)]
            if original is not None:
                records = list(original.itertuples(index=False))
                for offset in range(0, len(records), CHUNK):
                    chunk = records[offset:offset + CHUNK]
                    images = list(pool.map(lambda item: load_image(poses_path.parent, item.image_path), chunk))
                    full, cropped, crops, eligible = detect_batch(detector, chunk, images)
                    crop_count += crops
                    roi_eligible += eligible
                    for entry, boxes_full, boxes_cropped in zip(chunk, full, cropped, strict=True):
                        scene[int(entry.frame_idx)] = boxes_full
                        wrist[int(entry.frame_idx)] = boxes_cropped
            totals["global-expanded"].extend(rows_for(video, scene))
            totals["wrist-roi"].extend(rows_for(video, wrist))
            print(f"{video}: {count} ticks, {sum(map(bool, scene))} global, {sum(map(bool, wrist))} ROI", flush=True)
    for name, data in totals.items():
        save_boxes(output / f"{name}.parquet", data)
    report = {"classes": OBJECT_CLASSES, "confidence": .22, "crops": crop_count,
              "decoded_ticks": int(quality["decoded"].sum()),
              "processed_cached_rgb_ticks": sum(len(group) for group in poses.values()),
              "roi_eligible_ticks": roi_eligible, "seconds": perf_counter()-start}
    (output / "detection_profile.json").write_text(json.dumps(report, indent=2) + "\n")


def candidate_sequences(candidates_path, quality):
    candidates = pd.read_parquet(candidates_path)
    if candidates.duplicated(["video_id", "frame_idx"]).any():
        raise ValueError("Candidate input has repeated video/frame IDs")
    if set(candidates.video_id) != set(quality.index):
        raise ValueError("Candidate videos must match the videos in the quality report")
    for video, table in candidates.groupby("video_id"):
        table = table.sort_values("frame_idx")
        if table.frame_idx.tolist() != list(range(int(quality.loc[video, "decoded"]))):
            raise ValueError(f"Candidate grid incomplete for {video}")
        yield video, [json.loads(value) for value in table.cargo_boxes]


def filter_global(poses_path, candidates_path, destination):
    """Apply the ROI's wrist-distance and deduplication filters to full-frame boxes."""
    poses, quality = quality_inputs(poses_path)
    rows = []
    for video, sequence in candidate_sequences(candidates_path, quality):
        filtered = [[] for _ in sequence]
        if video in poses:
            for row in poses[video].itertuples(index=False):
                wrists, torso = observed_pose(row)
                close = []
                for detected in sequence[row.frame_idx]:
                    box = np.asarray(detected)
                    distance = wrist_distance(wrists, box, torso)
                    if distance <= .30 and box[2] > box[0] and box[3] > box[1]:
                        close.append((distance, box))
                filtered[row.frame_idx] = merge_roi_boxes(close)
        rows.extend(rows_for(video, filtered))
    save_boxes(destination, rows)


def track(poses_path, candidates_path, destination):
    if __package__:
        from .carry_object_tracks import crop_appearance, track_detections
    else:
        from carry_object_tracks import crop_appearance, track_detections

    poses, quality = quality_inputs(poses_path)
    rows, diagnostics = [], {}
    for video, sequence in candidate_sequences(candidates_path, quality):
        features = [[None] * len(boxes) for boxes in sequence]
        seen = poses.get(video)
        for i, relpath in ([] if seen is None else zip(seen.frame_idx, seen.image_path, strict=True)):
            if sequence[i]:
                frame = load_image(poses_path.parent, relpath)
                features[i] = [crop_appearance(frame, box) for box in sequence[i]]
        tracked, stats = track_detections(sequence, features, max_gap=GAP)
        diagnostics[video] = stats
        for i, detections in enumerate(tracked):
            rows.append({"video_id": video, "frame_idx": i,
                         "cargo_boxes": json.dumps([list(map(float, box)) for _, box in detections]),
                         "cargo_track_ids": json.dumps([int(identity) for identity, _ in detections])})
        print(f"{video}: {stats}", flush=True)
    save_boxes(destination, rows)
    destination.with_suffix(".json").write_text(
        json.dumps({"gap_ticks": GAP, "per_video": diagnostics}, indent=2) + "\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("detect", "filter", "track"))
    parser.add_argument("--poses", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--candidates", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.stage == "detect":
        args.output.mkdir(parents=True, exist_ok=True)
        detect(args.poses, args.output)
    else:
        if args.candidates is None:
            parser.error(f"{args.stage} needs --candidates")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        stage = filter_global if args.stage == "filter" else track
        stage(args.poses, args.candidates, args.output)


if __name__ == "__main__":
    main()
