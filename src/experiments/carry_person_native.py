"""Extract whole-frame native RGB detections and link cargo to tracked people."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path
import sys
from time import perf_counter

import cv2
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __package__:
    from . import action_event_eval as events
    from .carry_motion import box_iou, clearance, external_clips, gate_proposals, motion_evidence
    from .carry_object_tracks import crop_appearance, track_detections
    from .syncmmh_baseline import sha256, utkinect_carry_probability
else:
    import action_event_eval as events
    from carry_motion import box_iou, clearance, external_clips, gate_proposals, motion_evidence
    from carry_object_tracks import crop_appearance, track_detections
    from syncmmh_baseline import sha256, utkinect_carry_probability


FPS = 10
GAP = 6
ASSOCIATION_VERSION = 2
WRIST_DISTANCE = .30
OWNER_MARGIN = .08
POSE_CONFIDENCE = .25
RGB_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
NATIVE_CLASSES = ("cardboard box", "box", "crate", "package", "parcel", "handbag", "shopping bag",
                  "backpack", "duffel bag", "suitcase", "plastic bin", "bucket", "tray")
ACTOR_POLICIES = {
    "native_pose": "pose_baseline",
    "native_wrist_contact": "wrist_near_box",
    "native_wrist_motion": "wrist_motion",
    "native_wrist_and_body_motion": "wrist_and_hip_motion",
    "native_wrist_cautious": "wrist_motion_or_uncontradicted",
}
PERSISTENCE_POLICY = "native_wrist_persistence"


def source_tick(tick, native_fps):
    return int(tick * native_fps / FPS)


def observed_joints(keypoints, conf):
    observed = np.where(np.asarray(conf)[:, None] >= POSE_CONFIDENCE, keypoints, np.nan)
    hips = observed[[11, 12]].mean(axis=0)
    shoulders = observed[[5, 6]].mean(axis=0)
    return observed[[9, 10]], np.linalg.norm(shoulders - hips), hips


def wrist_owners(people, cargo):
    """Select a visible wrist owner when two tracked people do not explain the same box."""
    visible = {}
    for person, (points, conf) in people.items():
        wrists, scale, _ = observed_joints(points, conf)
        wrists = wrists[np.isfinite(wrists).all(axis=1)]
        if len(wrists) and np.isfinite(scale) and scale >= 1:
            visible[person] = wrists, scale
    links = defaultdict(list)
    for object_id, xyxy in cargo:
        box = np.asarray(xyxy, dtype=float)
        ranked = sorted((float(clearance(wrists, box, scale).min()), person)
                        for person, (wrists, scale) in visible.items())
        if not ranked or ranked[0][0] > WRIST_DISTANCE:
            continue
        if len(ranked) > 1 and ranked[1][0] <= WRIST_DISTANCE and ranked[1][0] - ranked[0][0] < OWNER_MARGIN:
            continue
        links[ranked[0][1]].append((object_id, box))
    return dict(links)


def ownership_epochs(links, owners):
    """Keep a pair across missing observations, but end it after a visible transfer."""
    result = {}
    for person, objects in links.items():
        result[person] = []
        for object_id, box in objects:
            previous, epoch = owners.get(object_id, (person, 0))
            epoch += int(previous != person)
            owners[object_id] = person, epoch
            result[person].append(((object_id, epoch), box))
    return result


def video_key(path):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in path.stem).strip("_")


def sampled_batches(capture, native_fps, source_count, batch_size, maximum):
    source_index, tick = -1, 0
    frames = []
    while (maximum is None or tick < maximum) and (next_index := source_tick(tick, native_fps)) < source_count:
        while source_index < next_index:
            if not capture.grab():
                raise OSError(f"Decoder stopped at source frame {source_index + 1}, expected {source_count} frames")
            source_index += 1
        success, frame = capture.retrieve()
        if not success:
            raise OSError(f"Could not decode source frame {source_index}")
        frames.append((tick, source_index, frame))
        tick += 1
        if len(frames) == batch_size:
            yield frames
            frames = []
    if frames:
        yield frames


@contextmanager
def prefetch_batches(batches):
    """Decode up to one batch ahead while preserving order and decoder errors."""
    end = object()
    with ThreadPoolExecutor(max_workers=1) as executor:
        def queued_batches():
            pending = executor.submit(next, batches, end)
            while (batch := pending.result()) is not end:
                pending = executor.submit(next, batches, end)
                yield batch

        yield queued_batches()


def person_descriptor(frame, box):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    return crop_appearance(frame, [x1 + .20 * width, y1 + .22 * height,
                                   x2 - .20 * width, y1 + .72 * height])


def pack(values):
    return json.dumps(values, separators=(",", ":"), allow_nan=False)


def feature_row(tick, source_index, frame, people, poses, cargo):
    boxes = [np.asarray(detection[0], dtype=float) for detection in people]
    feats = [person_descriptor(frame, box) for box in boxes]
    cargo_feats = [crop_appearance(frame, box) for box in cargo]
    return {
        "tick": tick, "source_frame": source_index,
        "person_boxes": pack([box.tolist() for box in boxes]),
        "keypoints": pack([np.asarray(kpts).tolist() for kpts, _ in poses]),
        "confidences": pack([np.asarray(conf).tolist() for _, conf in poses]),
        "person_features": pack([f.round(4).tolist() if f is not None else None for f in feats]),
        "cargo_boxes": pack(cargo),
        "cargo_features": pack([f.round(4).tolist() if f is not None else None for f in cargo_feats]),
    }


def extract_one(source, target, yolo, pose, detector, batch_size, maximum, *, prefetch=False):
    capture = cv2.VideoCapture(str(source))
    started = perf_counter()
    rows = []
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open {source}")
        native_fps = Fraction(float(capture.get(cv2.CAP_PROP_FPS))).limit_denominator(1001)
        source_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if native_fps < FPS or min(source_count, width, height) < 1:
            raise ValueError(f"Expected a nonempty video at least {FPS} Hz: {source}")
        samples = sampled_batches(capture, native_fps, source_count, batch_size, maximum)
        with (prefetch_batches(samples) if prefetch else nullcontext(samples)) as batches:
            for batch in batches:
                images = [frame for _, _, frame in batch]
                if any(image.shape[:2] != (height, width) for image in images):
                    raise ValueError(f"Source resolution changed within {source}")
                detections = [list(filter(lambda d: float(d[0][3] - d[0][1]) >= 24 and d[0][2] > d[0][0], people))
                              for people in yolo.predict_all_batch(images, batch_size=batch_size)]
                cargo = detector.detect_batch(images, batch_size=batch_size)
                pose_inputs = [(image, d[0]) for image, people in zip(images, detections, strict=True) for d in people]
                decoded = iter(pose.predict_on_boxes([f for f, _ in pose_inputs], [b for _, b in pose_inputs]))
                for (tick, native, frame), people, objects in zip(batch, detections, cargo, strict=True):
                    positions = [next(decoded) for _ in people]
                    rows.append(feature_row(tick, native, frame, people, positions, objects))
                if len(rows) % (50 * batch_size) == 0:
                    print(f"{source.name}: {len(rows)} ticks processed", flush=True)
    finally:
        capture.release()
    if not rows:
        raise ValueError(f"No sampled frames in {source}")
    temporary = target.with_suffix(".partial.parquet")
    pd.DataFrame(rows).to_parquet(temporary, index=False)
    profile = {"video_id": target.stem, "source_fps": str(native_fps), "native_size": [width, height],
               "source_frames": source_count, "sampled_ticks": len(rows), "complete_source": maximum is None,
               "people_ticks": sum(row["person_boxes"] != "[]" for row in rows),
               "cargo_ticks": sum(row["cargo_boxes"] != "[]" for row in rows),
               "person_imgsz": yolo.imgsz, "cargo_imgsz": detector.imgsz,
               "person_weights": yolo.weights, "cargo_classes": NATIVE_CLASSES,
               "rgb_sha256": sha256(source), "parquet_sha256": sha256(temporary), "prefetch_batches": prefetch,
               "seconds": perf_counter() - started}
    sidecar = target.with_suffix(".json")
    incomplete = sidecar.with_suffix(".partial.json")
    incomplete.write_text(json.dumps(profile, indent=2) + "\n")
    sidecar.unlink(missing_ok=True)
    temporary.replace(target)
    incomplete.replace(sidecar)
    print(json.dumps(profile), flush=True)


def extract(args):
    from pose_extractors import CargoBoxDetector, RTMPoseTRT11Extractor, YOLOPoseExtractor

    sources = sorted(path for path in args.raw_dir.iterdir() if path.suffix.lower() in RGB_SUFFIXES)
    if not sources or len({video_key(p) for p in sources}) != len(sources):
        raise ValueError("Expected distinct input video identifiers")
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    yolo = YOLOPoseExtractor(imgsz=args.person_imgsz)
    pose = RTMPoseTRT11Extractor(engine_path=args.pose_engine)
    detector = CargoBoxDetector(classes=NATIVE_CLASSES, conf=.22)
    detector.imgsz = args.cargo_imgsz
    for source in sources:
        extract_one(source, args.output / f"{video_key(source)}.parquet", yolo, pose, detector,
                    args.batch, args.max_frames, prefetch=args.prefetch_batches)


def predict_actor(video, person, observations, belongings, bundle):
    """Apply the frozen carry head and object gates only inside one person's track."""
    first, last = min(observations), max(observations)
    ticks = np.arange(first, last + 1)
    timeline = pd.DataFrame(index=ticks, columns=["kpts_rtmpose", "confs_rtmpose"])
    wrists = np.full((len(ticks), 2, 2), np.nan)
    hips = np.full((len(ticks), 2), np.nan)
    torso = np.full(len(ticks), np.nan)
    boxes = {tick: state[0] for tick, state in observations.items()}
    for tick, (_, keypoints, confidence) in observations.items():
        timeline.loc[tick] = [pack(keypoints), pack(confidence)]
        wrists[tick - first], torso[tick - first], hips[tick - first] = observed_joints(keypoints, confidence)
    probability = utkinect_carry_probability(timeline, bundle["model"], bundle["feature_names"])
    frame_objects = [belongings.get(tick, []) for tick in ticks]
    evidence = motion_evidence(
        [[box for _, box in objects] for objects in frame_objects], wrists, torso, hips,
        track_ids=[[obj for obj, _ in objects] for objects in frame_objects],
    )
    positive = np.isfinite(probability) & (probability >= .50)
    gated = gate_proposals(positive, evidence, hips, torso)
    predicted = {}
    for name, old_name in ACTOR_POLICIES.items():
        predicted[name] = [
            {"video_id": video, "person_id": str(person), "start": start, "end": end,
             "event_id": f"{video}:{person}:{start}:{end}",
             "boxes": {tick: boxes[tick] for tick in range(start, end + 1) if tick in boxes}}
            for start, end in events.event_runs(ticks, gated[old_name])
        ]
    return predicted, int(np.isfinite(probability).sum())


def persistent_actor_events(pose_events, confirmed, minimum_ticks):
    confirmed_ids = {row["event_id"] for row in confirmed}
    return [row for row in pose_events
            if row["end"] - row["start"] + 1 >= minimum_ticks or row["event_id"] in confirmed_ids]


def link_one(source, target, bundle, checkpoint_sha, minimum_pose_ticks=None):
    if __package__:
        from .carry_person_tracks import track_people
    else:
        from carry_person_tracks import track_people

    profile = json.loads(source.with_suffix(".json").read_text())
    data = pd.read_parquet(source)
    detections_sha = sha256(source)
    if profile.get("parquet_sha256", detections_sha) != detections_sha:
        raise ValueError(f"Native detection/profile checksum mismatch: {source}")
    ticks = list(range(profile["sampled_ticks"]))
    numeric_fps = Fraction(profile["source_fps"])
    if (data.tick.tolist() != ticks or
            data.source_frame.tolist() != [source_tick(tick, numeric_fps) for tick in ticks]):
        raise ValueError(f"Incomplete native frame grid in {source}")
    column = lambda name: [json.loads(value) for value in data[name]]
    person_boxes, points, confidences = (column(name) for name in ("person_boxes", "keypoints", "confidences"))
    person_ids, stats = track_people(person_boxes, points, confidences, column("person_features"), max_gap=GAP)
    cargo, cargo_stats = track_detections(column("cargo_boxes"), column("cargo_features"), max_gap=GAP)
    people_history, belongings = defaultdict(dict), defaultdict(dict)
    owners = {}
    assign_count = 0
    for tick, (ids, boxes, kpts, confs, objects) in enumerate(zip(
            person_ids, person_boxes, points, confidences, cargo, strict=True)):
        people = {person: (xy, scores) for person, xy, scores in zip(ids, kpts, confs, strict=True)}
        for person, box in zip(ids, boxes, strict=True):
            xy, scores = people[person]
            people_history[person][tick] = box, xy, scores
        for person, candidates in ownership_epochs(wrist_owners(people, objects), owners).items():
            belongings[person][tick] = candidates
            assign_count += len(candidates)
    proposals = {name: [] for name in ACTOR_POLICIES}
    valid = 0
    for person, observations in people_history.items():
        rows, usable = predict_actor(source.stem, person, observations, belongings[person], bundle)
        for group, group_rows in rows.items():
            proposals[group].extend(group_rows)
        valid += usable
    if minimum_pose_ticks is not None:
        proposals[PERSISTENCE_POLICY] = persistent_actor_events(
            proposals["native_pose"], proposals["native_wrist_motion"], minimum_pose_ticks,
        )
    output = {
        "profile": profile, "detections_sha256": detections_sha, "checkpoint_sha256": checkpoint_sha,
        "association_version": ASSOCIATION_VERSION,
        "minimum_pose_ticks_without_wrist_confirmation": minimum_pose_ticks,
        "person_tracking": stats, "cargo_tracking": cargo_stats, "wrist_links": assign_count,
        "valid_actor_pose_windows": valid, "predictions": proposals,
        "tracks": {str(person): {tick: state[0] for tick, state in observations.items()}
                   for person, observations in people_history.items()},
    }
    temporary = target.with_suffix(".partial.json")
    temporary.write_text(pack(output) + "\n")
    temporary.replace(target)
    print(f"{source.stem}: {len(people_history)} person tracks, {assign_count} wrist links, "
          f"{valid} valid pose windows, { {k: len(v) for k, v in proposals.items()} }", flush=True)


def link(args):
    sources = sorted(path for path in args.detections.glob("*.parquet") if not path.name.endswith(".partial.parquet"))
    if not sources:
        raise ValueError(f"No detection tables in {args.detections}")
    bundle = joblib.load(args.checkpoint)
    checkpoint_sha = sha256(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    for source in sources:
        link_one(source, args.output / f"{source.stem}.json", bundle, checkpoint_sha, args.persist_ticks)


def baseline_predictions(baseline_path, reference_path, linked, bundle):
    poses = pd.read_parquet(baseline_path, columns=["video_id", "frame_idx", "image_path", "person_box"])
    per_video = {}
    for video, group in poses.groupby("video_id"):
        example = cv2.imread(str(baseline_path.parent / group.iloc[0].image_path))
        if example is None:
            raise OSError(f"Could not verify baseline frame shape for {video}")
        width, height = linked[video]["profile"]["native_size"]
        scale = np.array([width / example.shape[1], height / example.shape[0]] * 2)
        per_video[video] = {int(row.frame_idx): (json.loads(row.person_box) * scale).tolist()
                            for row in group.itertuples(index=False)}
    rows = []
    for clip in external_clips(baseline_path, reference_path, bundle):
        video = clip["id"]
        selected = per_video.get(video, {})
        mask = clip["predictions"]["pose_baseline"]
        for start, end in events.event_runs(np.arange(len(mask)), mask):
            rows.append({"video_id": video, "person_id": "largest", "start": start, "end": end,
                         "event_id": f"{video}:baseline:{start}:{end}",
                         "boxes": {tick: selected[tick] for tick in range(start, end + 1) if tick in selected}})
    return rows, per_video


def identity_coverage(references, linked, baseline_boxes):
    by_video = defaultdict(lambda: defaultdict(dict))
    for video, state in linked.items():
        for person, positions in state["tracks"].items():
            for tick, box in positions.items():
                by_video[video][tick][person] = np.asarray(box)
    result = defaultdict(lambda: {"author_actor_box_ticks": 0, "baseline_matches": 0,
                                  "any_track_matches": 0, "events": []})
    seen = set()
    for event in references:
        video = event["video_id"]
        counts = defaultdict(int)
        matched_ticks, evaluated_ticks = 0, 0
        for raw_tick, raw_box in event["boxes"].items():
            tick = str(raw_tick)
            if not event["start"] <= int(tick) <= event["end"]:
                raise ValueError(f"Actor reference box is outside its event: {event['event_id']}")
            gold = np.asarray(raw_box)
            matches = [person for person, box in by_video[video][tick].items() if box_iou(box, gold) >= .50]
            for person in matches:
                counts[person] += 1
            matched_ticks += bool(matches)
            evaluated_ticks += 1
            identifier = (video, event["person_id"], tick)
            if identifier in seen:
                continue
            seen.add(identifier)
            baseline = baseline_boxes.get(video, {}).get(int(tick))
            result[video]["author_actor_box_ticks"] += 1
            result[video]["any_track_matches"] += bool(matches)
            result[video]["baseline_matches"] += bool(baseline is not None and box_iou(np.asarray(baseline), gold) >= .50)
        best = max(sorted(counts), key=counts.get, default=None)
        result[video]["events"].append(
            {"event_id": event["event_id"], "evaluated_ticks": evaluated_ticks, "any_track_ticks": matched_ticks,
             "best_track_id": best, "best_track_ticks": counts[best] if best is not None else 0},
        )
    aggregate = {name: sum(row[name] for row in result.values())
                 for name in ("author_actor_box_ticks", "baseline_matches", "any_track_matches")}
    return {"total": aggregate, "per_video": result}


def verify_actor_reference(specs, annotation, scene_sha):
    if annotation.get("scene_reference_sha256") != scene_sha:
        raise ValueError("Actor and scene reference checksum mismatch")
    scene_ticks = {(clip["video_id"], tick) for clip in specs for start, end in clip["carry_events"]
                   for tick in range(start, end + 1)}
    actor_ticks = {(event["video_id"], tick) for event in annotation["events"]
                   for tick in range(event["start"], event["end"] + 1)}
    if actor_ticks != scene_ticks:
        raise ValueError("Actor and scene reference have different positive ticks")
    return annotation["events"]


def evaluate(args):
    if __package__:
        from .carry_actor_metrics import compare_actor_results, score_actor_events, score_scene_events
    else:
        from carry_actor_metrics import compare_actor_results, score_actor_events, score_scene_events

    scene_sha = sha256(args.reference)
    specs = json.loads(args.reference.read_text())["clips"]
    known = {row["video_id"]: row["known_intervals"] for row in specs}
    linked = {}
    checkpoint_sha = sha256(args.checkpoint)
    for folder in args.linked:
        for path in sorted(folder.glob("*.json")):
            if path.name.endswith(".partial.json"):
                continue
            if path.stem in linked:
                raise ValueError(f"Multiple predictions for video {path.stem}")
            linked[path.stem] = json.loads(path.read_text())
    if set(linked) != set(known) or len(known) != len(specs):
        raise ValueError("Reference clips and inference clips differ")
    detector_configs = set()
    for spec in specs:
        state = linked[spec["video_id"]]
        profile = state["profile"]
        if (not profile["complete_source"] or profile["sampled_ticks"] != spec["frames"]
                or profile["video_id"] != spec["video_id"] or state["checkpoint_sha256"] != checkpoint_sha
                or state.get("association_version") != ASSOCIATION_VERSION):
            raise ValueError(f"Video grid, completion, or model mismatch in {spec['video_id']}")
        stream = spec.get("stream_export_10hz") or spec.get("rgb_stream")
        if stream is not None and profile["native_size"] != [stream["width"], stream["height"]]:
            raise ValueError(f"Unexpected native image dimensions for {spec['video_id']}")
        if "rgb_sha256" in spec and "rgb_sha256" in profile and spec["rgb_sha256"] != profile["rgb_sha256"]:
            raise ValueError(f"Unexpected source video checksum for {spec['video_id']}")
        detector_configs.add(pack([profile.get(key) for key in ("person_weights", "person_imgsz",
                                                                "cargo_imgsz", "cargo_classes", "cargo_refinement")]))
    if len(detector_configs) != 1:
        raise ValueError("Mixed detector configurations across linked videos")
    persistence = {state.get("minimum_pose_ticks_without_wrist_confirmation") for state in linked.values()}
    if len(persistence) != 1:
        raise ValueError("Mixed persistence thresholds across linked videos")
    (persistent_minimum,) = persistence
    methods = tuple(ACTOR_POLICIES)
    if persistent_minimum is not None:
        methods += (PERSISTENCE_POLICY,)
    predictions = {name: [entry for state in linked.values() for entry in state["predictions"][name]]
                   for name in methods}
    original, baseline_boxes = baseline_predictions(
        args.baseline, args.reference, linked, joblib.load(args.checkpoint),
    )
    predictions = {"original_largest": original, **predictions}
    scene_reference = [
        {"video_id": spec["video_id"], "start": start, "end": end}
        for spec in specs for start, end in spec["carry_events"]
    ]
    actor_reference = (verify_actor_reference(specs, json.loads(args.actor_reference.read_text()), scene_sha)
                       if args.actor_reference is not None else None)
    metrics = {"scene": {}, "actor": {}}
    for threshold in (.30, .50):
        label = f"{threshold:.2f}"
        scene = {name: score_scene_events(rows, scene_reference, time_iou=threshold, known_intervals=known)
                 for name, rows in predictions.items()}
        scene_ids = set(scene["original_largest"]["matched_reference_ids"])
        for report in scene.values():
            current = set(report["matched_reference_ids"])
            report["comparison_to_original"] = {"recovered_reference_ids": sorted(current - scene_ids),
                                                "lost_reference_ids": sorted(scene_ids - current),
                                                "retained_reference_ids": sorted(scene_ids & current)}
        metrics["scene"][label] = scene
        if actor_reference is not None:
            person = {name: score_actor_events(rows, actor_reference, time_iou=threshold, known_intervals=known)
                      for name, rows in predictions.items()}
            for report in person.values():
                report["comparison_to_original"] = compare_actor_results(person["original_largest"], report)
            metrics["actor"][label] = person
    coverage = (identity_coverage(actor_reference, linked, baseline_boxes) if actor_reference is not None else None)
    output = {
        "reference_sha256": scene_sha,
        "actor_reference_sha256": sha256(args.actor_reference) if args.actor_reference is not None else None,
        "baseline_sha256": sha256(args.baseline), "checkpoint_sha256": checkpoint_sha,
        "association_version": ASSOCIATION_VERSION,
        "minimum_pose_ticks_without_wrist_confirmation": persistent_minimum,
        "videos": {video: {key: state[key] for key in ("profile", "detections_sha256", "person_tracking",
                                                       "cargo_tracking", "wrist_links", "valid_actor_pose_windows")}
                   for video, state in linked.items()},
        "identity_coverage": coverage, "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for mode, cutoffs in metrics.items():
        for threshold, results in cutoffs.items():
            print(mode, threshold, {method: [row["tp"], row["fp"], row["fn"]] for method, row in results.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    detect = stages.add_parser("extract")
    detect.add_argument("--raw-dir", required=True, type=Path)
    detect.add_argument("--output", required=True, type=Path)
    detect.add_argument("--person-imgsz", type=int, default=1280)
    detect.add_argument("--cargo-imgsz", type=int, default=640)
    detect.add_argument("--batch", type=int, default=8)
    detect.add_argument("--pose-engine", type=Path, default=Path("models/trt_engines/rtmpose_m_fp16_b16.engine"))
    detect.add_argument("--max-frames", type=int, help="Development smoke test only")
    detect.add_argument("--prefetch-batches", action="store_true", help="Decode one batch during GPU inference")
    detect.set_defaults(run=extract)
    associate = stages.add_parser("link")
    associate.add_argument("--detections", required=True, type=Path)
    associate.add_argument("--checkpoint", required=True, type=Path)
    associate.add_argument("--output", required=True, type=Path)
    associate.add_argument("--persist-ticks", type=int,
                           help="Keep shorter pose proposals only when wrist and cargo movement confirm them")
    associate.set_defaults(run=link)
    score = stages.add_parser("evaluate")
    score.add_argument("--linked", required=True, nargs="+", type=Path)
    score.add_argument("--baseline", required=True, type=Path)
    score.add_argument("--checkpoint", required=True, type=Path)
    score.add_argument("--reference", required=True, type=Path)
    score.add_argument("--actor-reference", type=Path)
    score.add_argument("--output", required=True, type=Path)
    score.set_defaults(run=evaluate)
    args = parser.parse_args()
    if args.stage == "link" and args.persist_ticks is not None and args.persist_ticks < 3:
        parser.error("The pose persistence threshold must be at least three ticks")
    args.run(args)


if __name__ == "__main__":
    main()
