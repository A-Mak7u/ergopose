"""Rescan the full RGB image and overlapping native tiles for carried objects."""
from __future__ import annotations

import argparse
from fractions import Fraction
from math import ceil
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

if __package__:
    from .carry_motion import box_iou
    from .carry_object_tracks import crop_appearance
    from .carry_person_native import NATIVE_CLASSES, RGB_SUFFIXES, pack, sampled_batches, video_key
    from .syncmmh_baseline import sha256
else:
    from carry_motion import box_iou
    from carry_object_tracks import crop_appearance
    from carry_person_native import NATIVE_CLASSES, RGB_SUFFIXES, pack, sampled_batches, video_key
    from syncmmh_baseline import sha256


TOOL_CLASSES = ("broom", "push broom", "floor squeegee", "long-handled broom", "mop", "floor cleaning tool")
TILE_FRACTION = .62
MERGE_IOU = .60
INTERNAL_EDGE_PX = 3


def native_tiles(width, height):
    w, h = ceil(width * TILE_FRACTION), ceil(height * TILE_FRACTION)
    return [(x, y, x + w, y + h) for y in (0, height - h) for x in (0, width - w)]


def merge_detections(full, window_results, size):
    width, height = size
    candidates = [np.asarray(box, dtype=float) for box in full]
    for (x1, y1, x2, y2), boxes in window_results:
        for left, top, right, bottom in boxes:
            clipped = (
                (x1 > 0 and left < INTERNAL_EDGE_PX) or
                (y1 > 0 and top < INTERNAL_EDGE_PX) or
                (x2 < width and right > x2 - x1 - INTERNAL_EDGE_PX) or
                (y2 < height and bottom > y2 - y1 - INTERNAL_EDGE_PX)
            )
            if not clipped:
                candidates.append(np.array([left + x1, top + y1, right + x1, bottom + y1]))
    kept = []
    for box in candidates:
        if np.isfinite(box).all() and (box[2:] > box[:2]).all() and all(
                box_iou(box, previous) < MERGE_IOU for previous in kept):
            kept.append(box)
    return [box.round(3).tolist() for box in kept]


def refined_batch(detector, images, originals, size, batch_size):
    tiles = native_tiles(*size)
    detector.imgsz = 960
    wide = detector.detect_batch(images, batch_size=batch_size)
    detector.imgsz = 640
    crops = [image[y1:y2, x1:x2] for image in images for x1, y1, x2, y2 in tiles]
    tiled = detector.detect_batch(crops, batch_size=batch_size)
    n = len(tiles)
    return [merge_detections(full + original, zip(tiles, tiled[i * n:(i + 1) * n], strict=True), size)
            for i, (full, original) in enumerate(zip(wide, originals, strict=True))]


def fuse_cached_candidates(prior_boxes, prior_features, learned_boxes, learned_features):
    if len(prior_boxes) != len(prior_features) or len(learned_boxes) != len(learned_features):
        raise ValueError("Cached boxes and appearance features lost alignment")
    boxes, features = list(prior_boxes), list(prior_features)
    for box, feature in zip(learned_boxes, learned_features, strict=True):
        if all(box_iou(np.asarray(box), np.asarray(other)) < MERGE_IOU for other in boxes):
            boxes.append(box)
            features.append(feature)
    return boxes, features


def verify_cache_source(profile, table_sha, source_sha, allow_legacy):
    expected = profile.get("parquet_sha256"), profile.get("rgb_sha256")
    actual = table_sha, source_sha
    if any(old is not None and old != new for old, new in zip(expected, actual, strict=True)):
        raise ValueError("RGB or cached detection checksum mismatch")
    if None in expected and not allow_legacy:
        raise ValueError("Cached detections lack RGB or table provenance")
    return None not in expected


def write_cache(table, output, profile):
    temporary = output.with_suffix(".partial.parquet")
    table.to_parquet(temporary, index=False)
    profile["parquet_sha256"] = sha256(temporary)
    sidecar = output.with_suffix(".json")
    partial = sidecar.with_suffix(".partial.json")
    partial.write_text(json.dumps(profile, indent=2) + "\n")
    sidecar.unlink(missing_ok=True)
    temporary.replace(output)
    partial.replace(sidecar)


def rescan(source, detections, output, detector, batch_size, maximum=None, allow_legacy=False,
           supervised_sha=None):
    profile = json.loads(detections.with_suffix(".json").read_text())
    source_sha, table_sha = sha256(source), sha256(detections)
    verified = verify_cache_source(profile, table_sha, source_sha, allow_legacy)
    cached = pd.read_parquet(detections)
    ticks = list(range(len(cached)))
    if cached.tick.tolist() != ticks or profile["sampled_ticks"] != len(cached):
        raise ValueError(f"Detection grid does not match the paired RGB input: {detections}")
    originals = ([json.loads(boxes) for boxes in cached.cargo_boxes] if supervised_sha is None
                 else [[] for _ in range(len(cached))])
    cargo, features = [], []
    started = perf_counter()
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open {source}")
        native_fps = Fraction(float(capture.get(cv2.CAP_PROP_FPS))).limit_denominator(1001)
        source_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if list(size) != profile["native_size"] or source_count != profile["source_frames"] or (
                str(native_fps) != profile["source_fps"]):
            raise ValueError(f"Video properties do not match prior detections for {source}")
        limit = len(cached) if maximum is None else min(maximum, len(cached))
        for batch in sampled_batches(capture, native_fps, source_count, batch_size, limit):
            images = [frame for _, _, frame in batch]
            if any(frame.shape[:2] != size[::-1] for frame in images):
                raise ValueError(f"Source dimensions changed within {source}")
            for tick, frame_index, _ in batch:
                if cached.source_frame.iloc[tick] != frame_index:
                    raise ValueError(f"Frame grid differs at tick {tick} in {source}")
            boxes = refined_batch(detector, images, [originals[tick] for tick, _, _ in batch], size, batch_size)
            for image, frame_boxes in zip(images, boxes, strict=True):
                descriptors = [crop_appearance(image, box) for box in frame_boxes]
                cargo.append(pack(frame_boxes))
                features.append(pack([item.round(4).tolist() if item is not None else None for item in descriptors]))
            if len(cargo) % (25 * batch_size) == 0:
                print(f"{source.name}: rescanned {len(cargo)}/{limit} ticks", flush=True)
    finally:
        capture.release()
    if len(cargo) != limit:
        raise ValueError(f"Decoded {len(cargo)} ticks, expected {limit} in {source}")
    changed = cached.iloc[:len(cargo)].copy()
    changed["cargo_boxes"] = cargo
    changed["cargo_features"] = features
    revised = {
        **profile, "sampled_ticks": len(cargo),
        "complete_source": profile["complete_source"] and maximum is None,
        "cargo_ticks": sum(boxes != "[]" for boxes in cargo),
        "cargo_refinement": {
            "whole_frame_size": 960, "tile_size": 640, "tile_fraction": TILE_FRACTION,
            "merge_iou": MERGE_IOU, "added_classes": TOOL_CLASSES, "confidence": .22,
        },
        "rgb_sha256": source_sha,
        "source_detection_sha256": table_sha, "bound_input_profile": verified,
        "rescan_seconds": perf_counter() - started,
    }
    if supervised_sha is not None:
        revised["cargo_refinement"].update(
            detector="supervised", weights_sha256=supervised_sha, added_classes=detector.classes,
            confidence=detector.conf,
        )
    write_cache(changed, output, revised)
    print(json.dumps({"video_id": output.stem, "ticks": len(cargo), "seconds": revised["rescan_seconds"]}), flush=True)


class TrainedCargoDetector:
    def __init__(self, weights, confidence):
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        self.classes = tuple(self.model.names[i] for i in sorted(self.model.names))
        if self.classes != ("long_tool", "other_carried_cargo"):
            raise ValueError("Trained weights must implement the two cargo dataset classes")
        self.conf = confidence
        self.imgsz = 640

    def detect_batch(self, images, batch_size):
        boxes = []
        for start in range(0, len(images), batch_size):
            result = self.model.predict(images[start:start + batch_size], imgsz=self.imgsz, conf=self.conf,
                                        device="cuda:0", half=True, verbose=False)
            boxes.extend(item.boxes.xyxy.cpu().tolist() if item.boxes is not None else [] for item in result)
        return boxes


def verify_fusion_roles(prior, learned):
    original = prior.get("cargo_refinement")
    trained = learned.get("cargo_refinement", {})
    if not original or original.get("detector") not in (None, "open_vocab") or trained.get("detector") != "supervised":
        raise ValueError("Fusion requires legacy and supervised detector roles in that order")
    checkpoint = trained.get("weights_sha256", "")
    if len(checkpoint) != 64 or any(c not in "0123456789abcdef" for c in checkpoint):
        raise ValueError("Supervised detector cache lacks its checkpoint checksum")


def fuse_tables(prior, learned, output, source_sha):
    tables, profiles = [], []
    for path in (prior, learned):
        profile = json.loads(path.with_suffix(".json").read_text())
        verify_cache_source(profile, sha256(path), source_sha, False)
        profiles.append(profile)
        tables.append(pd.read_parquet(path))
    verify_fusion_roles(*profiles)
    before, after = tables
    pose_columns = [name for name in before.columns if name not in ("cargo_boxes", "cargo_features")]
    if set(before.columns) != set(after.columns) or not before[pose_columns].equals(after[pose_columns]):
        raise ValueError(f"Fused caches do not use the same frame and person observations: {prior}")
    boxes, features = [], []
    for pair in zip(before.cargo_boxes, before.cargo_features, after.cargo_boxes, after.cargo_features, strict=True):
        merged, descriptors = fuse_cached_candidates(*map(json.loads, pair))
        boxes.append(pack(merged))
        features.append(pack(descriptors))
    before["cargo_boxes"], before["cargo_features"] = boxes, features
    base, added = profiles
    revised = {
        **base, "complete_source": base["complete_source"] and added["complete_source"],
        "cargo_ticks": sum(value != "[]" for value in boxes),
        "cargo_refinement": {"detector": "legacy_and_supervised", "merge_iou": MERGE_IOU,
                             "legacy": base["cargo_refinement"], "supervised": added["cargo_refinement"]},
        "fused_source_detection_sha256": [profile["parquet_sha256"] for profile in profiles],
    }
    write_cache(before, output, revised)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--detections", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--video", nargs="+", help="Run only these normalized video IDs")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-frames", type=int, help="Development smoke tests only")
    parser.add_argument("--allow-legacy-cache", action="store_true",
                        help="Allow an older cache without both input hashes, for development only")
    alternative = parser.add_mutually_exclusive_group()
    alternative.add_argument("--trained-weights", type=Path, help="Rescan with the fine-tuned detector")
    alternative.add_argument("--fuse-with", nargs="+", type=Path, help="Pair legacy caches with fine-tuned caches")
    parser.add_argument("--confidence", type=float, default=.25, help="Fine-tuned detector confidence")
    args = parser.parse_args()
    if args.batch < 1 or (args.max_frames is not None and args.max_frames < 1) or not 0 < args.confidence < 1:
        parser.error("Batch and frame counts must be positive and confidence between zero and one")
    files = [path for path in args.raw_dir.iterdir() if path.suffix.lower() in RGB_SUFFIXES]
    sources = {video_key(path): path for path in files}
    targets = sorted(args.video or sources)
    if not targets or len(sources) != len(files) or not set(targets) <= set(sources):
        parser.error("Expected unique, existing source video IDs")
    def find_tables(folders):
        matches = {name: [d / f"{name}.parquet" for d in folders if (d / f"{name}.parquet").is_file()]
                   for name in targets}
        if any(len(values) != 1 for values in matches.values()):
            parser.error("Expected exactly one cached detection table per video")
        return {name: paths[0] for name, paths in matches.items()}

    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    matches = find_tables(args.detections)
    if args.fuse_with:
        learned = find_tables(args.fuse_with)
        for name in targets:
            fuse_tables(matches[name], learned[name], args.output / f"{name}.parquet", sha256(sources[name]))
        return
    if args.trained_weights:
        weights_sha = sha256(args.trained_weights)
        detector = TrainedCargoDetector(args.trained_weights, args.confidence)
    else:
        from pose_extractors import CargoBoxDetector

        weights_sha = None
        detector = CargoBoxDetector(classes=(*NATIVE_CLASSES, *TOOL_CLASSES), conf=.22)
    for name in targets:
        rescan(sources[name], matches[name], args.output / f"{name}.parquet",
               detector, args.batch, args.max_frames, args.allow_legacy_cache, weights_sha)


if __name__ == "__main__":
    main()
