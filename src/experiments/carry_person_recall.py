"""Recover additional person observations and evaluate carry under an alarm budget."""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

if __package__:
    from .carry_actor_metrics import score_actor_events, score_scene_events
    from .carry_cargo_refine import merge_detections, native_tiles, verify_cache_source, write_cache
    from .carry_motion import box_iou
    from .carry_person_native import RGB_SUFFIXES, identity_coverage, pack, person_descriptor, sampled_batches, verify_actor_reference, video_key
    from .syncmmh_baseline import sha256
else:
    from carry_actor_metrics import score_actor_events, score_scene_events
    from carry_cargo_refine import merge_detections, native_tiles, verify_cache_source, write_cache
    from carry_motion import box_iou
    from carry_person_native import RGB_SUFFIXES, identity_coverage, pack, person_descriptor, sampled_batches, verify_actor_reference, video_key
    from syncmmh_baseline import sha256


TILE_IMAGE_SIZE = 960
TILE_PERSON_CONFIDENCE = .20
MIN_ADDED_PERSON_HEIGHT = 20
PERSON_DUPLICATE_IOU = .45


def added_person_boxes(prior, windows, size):
    prior = [np.asarray(box) for box in prior]
    additions = []
    for candidate in merge_detections([], windows, size):
        box = np.asarray(candidate)
        if box[3] - box[1] >= MIN_ADDED_PERSON_HEIGHT and all(
                box_iou(box, other) < PERSON_DUPLICATE_IOU for other in (*prior, *additions)):
            additions.append(box)
    return [item.tolist() for item in additions]


def infer_person_tiles(model, images, size, batch_size):
    tiles = native_tiles(*size)
    crops = [image[y1:y2, x1:x2] for image in images for x1, y1, x2, y2 in tiles]
    boxes = []
    for first in range(0, len(crops), batch_size):
        results = model.predict(
            crops[first:first + batch_size], imgsz=TILE_IMAGE_SIZE, classes=[0], conf=TILE_PERSON_CONFIDENCE,
            device="cuda:0", half=True, verbose=False,
        )
        boxes.extend(result.boxes.xyxy.cpu().tolist() if result.boxes is not None else [] for result in results)
    count = len(tiles)
    return [list(zip(tiles, boxes[i * count:(i + 1) * count], strict=True)) for i in range(len(images))]


def enhance_video(source, cache, output, people_model, pose_model, model_sha, pose_sha, batch_size):
    started = perf_counter()
    info = json.loads(cache.with_suffix(".json").read_text())
    data = pd.read_parquet(cache)
    source_sha, cache_sha = sha256(source), sha256(cache)
    verify_cache_source(info, cache_sha, source_sha, False)
    if not info["complete_source"] or info["sampled_ticks"] != len(data) or data.tick.tolist() != list(range(len(data))):
        raise ValueError(f"Expected complete input grid for {source}")
    columns = ("person_boxes", "keypoints", "confidences", "person_features")
    saved = {column: [json.loads(value) for value in data[column]] for column in columns}
    capture = cv2.VideoCapture(str(source))
    additions = 0
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot decode {source}")
        fps = Fraction(float(capture.get(cv2.CAP_PROP_FPS))).limit_denominator(1001)
        native = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if str(fps) != info["source_fps"] or native != info["source_frames"] or list(size) != info["native_size"]:
            raise ValueError(f"Unexpected source grid for {source}")
        final = -1
        for batch in sampled_batches(capture, fps, native, batch_size, len(data)):
            images = [image for _, _, image in batch]
            tiled = infer_person_tiles(people_model, images, size, batch_size)
            new = []
            for (tick, source_index, image), windows in zip(batch, tiled, strict=True):
                if data.source_frame.iloc[tick] != source_index or image.shape[:2] != size[::-1]:
                    raise ValueError(f"Frame coordinate mismatch in {source} at {tick}")
                final = tick
                fresh = added_person_boxes(saved["person_boxes"][tick], windows, size)
                new.extend((tick, image, box) for box in fresh)
            pose = pose_model.predict_on_boxes([image for _, image, _ in new], [box for _, _, box in new])
            for (tick, image, box), (points, confidence) in zip(new, pose, strict=True):
                feature = person_descriptor(image, np.asarray(box))
                saved["person_boxes"][tick].append(box)
                saved["keypoints"][tick].append(points.tolist())
                saved["confidences"][tick].append(confidence.tolist())
                saved["person_features"][tick].append(feature.round(4).tolist() if feature is not None else None)
            additions += len(new)
            if final % (50 * batch_size) == 50 * batch_size - 1:
                print(f"{source.stem}: {final + 1}/{len(data)} ticks and {additions} additional observations", flush=True)
    finally:
        capture.release()
    if final != len(data) - 1:
        raise ValueError(f"Decoder did not reach the final frame of {source}")
    for column in columns:
        data[column] = [pack(row) for row in saved[column]]
    complete = {**info, "people_ticks": sum(bool(value) for value in saved["person_boxes"]),
                "person_recall": {"weights_sha256": model_sha, "pose_engine_sha256": pose_sha,
                                  "tile_imgsz": TILE_IMAGE_SIZE,
                                  "confidence": TILE_PERSON_CONFIDENCE, "minimum_height_px": MIN_ADDED_PERSON_HEIGHT,
                                  "duplicate_iou": PERSON_DUPLICATE_IOU},
                "person_recall_input_sha256": cache_sha, "added_person_observations": additions,
                "person_recall_seconds": perf_counter() - started}
    write_cache(data, output, complete)
    print(f"{source.stem}: {additions} person additions in {complete['person_recall_seconds']:.1f}s", flush=True)


def enhance(args):
    from ultralytics import YOLO
    from pose_extractors import RTMPoseTRT11Extractor

    if args.batch <= 0:
        raise ValueError("Batch must be positive")
    sources = sorted(path for path in args.raw_dir.iterdir() if path.suffix in RGB_SUFFIXES)
    if not sources or len({video_key(path) for path in sources}) != len(sources):
        raise ValueError("Expected distinct native RGB videos")
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights), task="detect")
    if model.names.get(0) != "person":
        raise ValueError("Class zero in the tile checkpoint must identify people")
    pose = RTMPoseTRT11Extractor(engine_path=args.pose_weights)
    model_sha, pose_sha = sha256(args.weights), sha256(args.pose_weights)
    for source in sources:
        name = video_key(source)
        matches = [directory / f"{name}.parquet" for directory in args.detections
                   if (directory / f"{name}.parquet").is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected one prior native detection table for {name}")
        enhance_video(source, matches[0], args.output / f"{name}.parquet", model, pose, model_sha, pose_sha, args.batch)


def is_duplicate_event(new, other):
    start, end = max(new["start"], other["start"]), min(new["end"], other["end"])
    if end < start or (end - start + 1) < .30 * min(new["end"] - new["start"] + 1, other["end"] - other["start"] + 1):
        return False
    left, right = new["boxes"], other["boxes"]
    common = sorted(left.keys() & right.keys(), key=int)
    if len(common) < 2:
        return False
    samples = [common[i] for i in np.linspace(0, len(common) - 1, min(len(common), 8), dtype=int)]
    return sum(box_iou(np.asarray(left[tick]), np.asarray(right[tick])) >= .45
               for tick in samples) >= len(samples) * .50


def scene_alarm_count(proposals):
    count, previous_end = 0, -2
    for start, end in sorted((row["start"], row["end"]) for row in proposals):
        count += start > previous_end + 1
        previous_end = max(previous_end, end)
    return count


def budgeted_predictions(old, updated):
    baseline, candidate = old["native_wrist_cautious"], updated["native_wrist_cautious"]
    persistent = {row["event_id"] for row in old["native_wrist_persistence"]}
    accepted = [row for row in baseline if row["event_id"] in persistent]
    brief = [row for row in baseline if row["event_id"] not in persistent]
    updated_persistent = {row["event_id"] for row in updated["native_wrist_persistence"]}
    confirmed = {row["event_id"] for row in updated["native_wrist_motion"]}
    limit, scene_limit = len(baseline), scene_alarm_count(baseline)
    superseded = set()
    candidates = sorted((row for row in candidate if row["event_id"] in updated_persistent), key=lambda row: (
        row["event_id"] not in confirmed, -(row["end"] - row["start"]), row["start"], row["event_id"],
    ))
    for row in candidates:
        if len(accepted) == limit or scene_alarm_count([*accepted, row]) > scene_limit:
            continue
        if any(is_duplicate_event(row, previous) for previous in accepted):
            continue
        overlaps = [previous for previous in brief if is_duplicate_event(row, previous)]
        if any(row["start"] > previous["start"] or row["end"] < previous["end"] for previous in overlaps):
            continue
        superseded.update(previous["event_id"] for previous in overlaps)
        accepted.append({**row, "person_id": f"tile:{row['person_id']}", "event_id": f"tile:{row['event_id']}"})
    for row in brief:
        if row["event_id"] in superseded or len(accepted) == limit or scene_alarm_count([*accepted, row]) > scene_limit:
            continue
        accepted.append(row)
    return accepted if scene_alarm_count(accepted) <= scene_limit else list(baseline)


def bridge_fragments(proposals, tracks):
    """Join short interruptions only on the same observed, namespaced track."""
    grouped = defaultdict(list)
    for event in proposals:
        grouped[event["video_id"], event["person_id"]].append(event)
    output = []
    for (_, person), rows in grouped.items():
        sequence = sorted(rows, key=lambda row: (row["start"], row["end"]))
        current = sequence[0]
        observed = tracks.get(person, {})
        for following in sequence[1:]:
            gap = range(current["end"] + 1, following["start"])
            reliable = sum(str(tick) in observed for tick in gap) >= .80 * len(gap)
            if following["start"] <= current["end"] + 6 and reliable:
                end = max(current["end"], following["end"])
                boxes = {**current["boxes"], **following["boxes"],
                         **{str(tick): observed[str(tick)] for tick in gap if str(tick) in observed}}
                current = {**current, "end": end, "boxes": boxes, "event_id": f"{current['event_id']}+{end}"}
            else:
                output.append(current)
                current = following
        output.append(current)
    return sorted(output, key=lambda row: (row["video_id"], row["start"], row["end"], row["event_id"]))


def linked_files(directory):
    return {path.stem: json.loads(path.read_text()) for path in directory.glob("*.json")
            if not path.name.endswith(".partial.json")}


def score(args):
    original, changed = map(linked_files, (args.baseline, args.enhanced))
    specs = json.loads(args.reference.read_text())["clips"]
    scene_sha = sha256(args.reference)
    actors = verify_actor_reference(specs, json.loads(args.actor_reference.read_text()), scene_sha)
    known = {clip["video_id"]: clip["known_intervals"] for clip in specs}
    if set(original) != set(known) or set(changed) != set(known):
        raise ValueError("Predictions do not cover exactly the reference video list")
    predictions = {name: [] for name in ("baseline", "duration_control", "tiles", "budgeted", "budgeted_bridged")}
    coverage = {}
    configs, pose_engine_hashes = set(), set()
    for clip in specs:
        name = clip["video_id"]
        before, after = original[name], changed[name]
        p, q = before["profile"], after["profile"]
        if not (p["complete_source"] and q["complete_source"] and p["sampled_ticks"] == q["sampled_ticks"] == clip["frames"]
                and p["rgb_sha256"] == q["rgb_sha256"] == clip["rgb_sha256"]
                and before["checkpoint_sha256"] == after["checkpoint_sha256"]
                and before["association_version"] == after["association_version"]
                and p["cargo_refinement"] == q["cargo_refinement"]
                and before["detections_sha256"] == q["person_recall_input_sha256"]
                and before["minimum_pose_ticks_without_wrist_confirmation"] == after["minimum_pose_ticks_without_wrist_confirmation"] == 8):
            raise ValueError(f"Unpaired inference data for {name}")
        profile = dict(q["person_recall"])
        pose_sha = profile.pop("pose_engine_sha256", None)
        if pose_sha is not None:
            pose_engine_hashes.add(pose_sha)
        configs.add(pack([before["checkpoint_sha256"], before["association_version"], p["cargo_refinement"], profile]))
        old, revised = before["predictions"], after["predictions"]
        predictions["baseline"].extend(old["native_wrist_cautious"])
        kept = {row["event_id"] for row in old["native_wrist_persistence"]}
        predictions["duration_control"].extend(row for row in old["native_wrist_cautious"] if row["event_id"] in kept)
        predictions["tiles"].extend(revised["native_wrist_cautious"])
        budgeted = budgeted_predictions(old, revised)
        predictions["budgeted"].extend(budgeted)
        joint_tracks = {**before["tracks"], **{f"tile:{person}": frames for person, frames in after["tracks"].items()}}
        predictions["budgeted_bridged"].extend(bridge_fragments(budgeted, joint_tracks))
        coverage[name] = {
            "added_person_observations": q["added_person_observations"],
            "valid_pose_windows_before": before["valid_actor_pose_windows"], "valid_pose_windows_after": after["valid_actor_pose_windows"],
            "carry_checkpoint_sha256": before["checkpoint_sha256"], "recovery_config": q["person_recall"],
        }
    if len(configs) != 1 or len(pose_engine_hashes) > 1:
        raise ValueError("Mixed person, pose or cargo inference configurations")
    scenes = [{"video_id": clip["video_id"], "start": start, "end": end}
              for clip in specs for start, end in clip["carry_events"]]
    out = {"reference_sha256": scene_sha, "actor_reference_sha256": sha256(args.actor_reference),
           "coverage_before": identity_coverage(actors, original, {}),
           "coverage_after": identity_coverage(actors, changed, {}), "videos": coverage, "metrics": {}}
    for name, evaluate, reference in (("actor", score_actor_events, actors), ("scene", score_scene_events, scenes)):
        out["metrics"][name] = {}
        for threshold in (.30, .50):
            reports = {method: evaluate(rows, reference, time_iou=threshold, known_intervals=known)
                       for method, rows in predictions.items()}
            baseline = set(reports["baseline"]["matched_reference_ids"])
            for method, report in reports.items():
                found = set(report["matched_reference_ids"])
                report["missed_baseline_ids"] = sorted(baseline - found)
                report["new_matched_ids"] = sorted(found - baseline)
                print(name, threshold, method, report["tp"], report["fp"], report["fn"],
                      len(report["missed_baseline_ids"]), len(report["new_matched_ids"]), flush=True)
            out["metrics"][name][f"{threshold:.2f}"] = reports
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    scan = stages.add_parser("enhance")
    scan.add_argument("--raw-dir", required=True, type=Path)
    scan.add_argument("--detections", required=True, nargs="+", type=Path)
    scan.add_argument("--output", required=True, type=Path)
    scan.add_argument("--weights", default=Path("yolo11s.pt"), type=Path)
    scan.add_argument("--pose-weights", default=Path("models/trt_engines/rtmpose_m_fp16_b16.engine"), type=Path)
    scan.add_argument("--batch", default=8, type=int)
    scan.set_defaults(run=enhance)
    evaluation = stages.add_parser("score")
    evaluation.add_argument("--baseline", required=True, type=Path)
    evaluation.add_argument("--enhanced", required=True, type=Path)
    evaluation.add_argument("--reference", required=True, type=Path)
    evaluation.add_argument("--actor-reference", required=True, type=Path)
    evaluation.add_argument("--output", required=True, type=Path)
    evaluation.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
