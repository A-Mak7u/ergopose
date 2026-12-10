"""Evaluate lifting and lowering on whole videos with and without reference person IDs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch

from . import action_event_eval as events
from .carry_actor_metrics import score_actor_events, score_scene_events
from .carry_motion import box_iou
from .carry_person_native import GAP, pack, prefetch_batches, sampled_batches, source_tick, wrist_owners
from .carry_person_tracks import track_people
from .syncmmh_baseline import sha256
from ergonomics import ErgonomicSequenceAnalyzer, PHASE_NAMES
from occlusion_kalman import FilterConfig, SkeletonOcclusionFilter
from train_temporal import ErgonomicWindowDataset, TemporalErgoNet


LABELS = {"pickup": "lifting", "setdown": "lowering"}
POSE_JOINTS = np.arange(5, 17)
FPS = 10


def match_reference_boxes(detections, reference):
    """Match per-frame observations one-to-one at .50 IoU before track assignment."""
    if not detections or not reference:
        return {}
    ids, boxes = zip(*reference.items())
    detected = np.asarray(detections)
    iou = np.array([[box_iou(candidate, expected) for candidate in detected] for expected in np.asarray(boxes)])
    valid = iou >= .50
    reward = np.where(valid, len(boxes) + len(detections) + 1 + iou, 0.)
    left, right = linear_sum_assignment(reward, maximize=True)
    return {str(ids[i]): int(j) for i, j in zip(left, right) if valid[i, j]}


def stage_for_event(*, matched, author_ticks, localized, stable, viable, positive, actor_aligned_proposals):
    if matched:
        return "matched"
    if localized == 0 or localized * 2 < author_ticks:
        return "person_detection"
    if stable < 2 or stable * 2 < author_ticks:
        return "person_id"
    if viable == 0:
        return "pose_or_window"
    if positive == 0:
        return "action_class"
    if actor_aligned_proposals == 0:
        return "no_sustained_run"
    return "timing_or_assignment"


def load_reference_grid(path):
    columns = ["video_id", "frame_idx", "person_boxes", "person_track_ids"]
    frames = pd.read_parquet(path, columns=columns)
    if frames.duplicated(["video_id", "frame_idx"]).any():
        raise ValueError("Duplicated author person grid ticks")
    return {
        video: {row.frame_idx: dict(zip(map(str, json.loads(row.person_track_ids)),
                                        json.loads(row.person_boxes), strict=True))
                for row in group.itertuples(index=False)}
        for video, group in frames.groupby("video_id")
    }


def reference_targets(grid, gold_events):
    """Take published boxes at each event and up to 15 preceding 10 Hz ticks."""
    targets = defaultdict(dict)
    for event in gold_events:
        person = str(event["person_id"])
        for tick in range(max(0, event["start"] - 15), event["end"] + 1):
            if (box := grid[tick].get(person)) is not None:
                targets[tick][person] = box
    return dict(targets)


def extract_reference_poses(args):
    from pose_extractors import RTMPoseTRT11Extractor

    reference = json.loads(args.reference.read_text())
    actor = json.loads(args.actor_reference.read_text())
    reference_hash = sha256(args.reference)
    if actor["scene_reference_sha256"] != reference_hash or reference["author_person_boxes_sha256"] != sha256(args.author_boxes):
        raise ValueError("Mismatched reference pose extraction inputs")
    gold = load_reference_grid(args.author_boxes)
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    pose = RTMPoseTRT11Extractor(engine_path=args.pose_engine)
    input_hashes = {"rgb": None, "actor": sha256(args.actor_reference), "engine": sha256(args.pose_engine)}
    for clip in reference["clips"]:
        video = clip["video_id"]
        source = args.rgb / f"{video}.mp4"
        input_hashes["rgb"] = sha256(source)
        if input_hashes["rgb"] != clip["rgb_sha256"]:
            raise ValueError(f"Wrong RGB for reference crops: {video}")
        targets = reference_targets(gold[video], [e for e in actor["events"] if e["video_id"] == video and e["label"] in LABELS])
        rows = []
        if targets:
            capture = cv2.VideoCapture(str(source))
            try:
                native_fps = Fraction(float(capture.get(cv2.CAP_PROP_FPS))).limit_denominator(1001)
                native_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if not capture.isOpened() or source_tick(clip["frames"] - 1, native_fps) >= native_count or (
                    source_tick(clip["frames"], native_fps) < native_count
                ):
                    raise ValueError(f"Wrong native frame grid for reference crops: {video}")
                with prefetch_batches(sampled_batches(capture, native_fps, native_count, 16, None)) as batches:
                    for batch in batches:
                        jobs = [(tick, person, frame, box) for tick, _, frame in batch
                                for person, box in targets.get(tick, {}).items()]
                        if jobs:
                            frames = [frame for _, _, frame, _ in jobs]
                            boxes = [np.asarray(box, dtype=float) for _, _, _, box in jobs]
                            predictions = pose.predict_on_boxes(frames, boxes)
                            rows.extend({"tick": tick, "person": person, "points": pack(points.tolist()),
                                         "confidence": pack(scores.tolist())}
                                        for (tick, person, _, _), (points, scores) in zip(jobs, predictions, strict=True))
            finally:
                capture.release()
        if len(rows) != sum(len(people) for people in targets.values()):
            raise ValueError(f"Reference pose extraction is incomplete for {video}")
        output = args.output / f"{video}.parquet"
        temp = output.with_suffix(".partial.parquet")
        pd.DataFrame(rows, columns=["tick", "person", "points", "confidence"]).to_parquet(temp, index=False)
        output_profile = {"input_sha256": input_hashes, "output_sha256": sha256(temp), "crops": len(rows)}
        temp.replace(output)
        output.with_suffix(".json").write_text(json.dumps(output_profile, indent=2) + "\n")
        print(f"{video}: {len(rows)} RTMPose estimates from published boxes", flush=True)


def load_reference_histories(path, gold_grid, gold_events, cargo, expected_rgb, actor_hash):
    profile = json.loads(path.with_suffix(".json").read_text())
    if (sha256(path) != profile["output_sha256"] or profile["input_sha256"]["rgb"] != expected_rgb or
            profile["input_sha256"]["actor"] != actor_hash):
        raise ValueError(f"Mismatched reference crops artifact: {path}")
    targets = reference_targets(gold_grid, gold_events)
    histories = defaultdict(dict)
    rows = pd.read_parquet(path)
    if rows.duplicated(["tick", "person"]).any() or len(rows) != sum(len(people) for people in targets.values()):
        raise ValueError(f"Incomplete or duplicate reference poses: {path}")
    for row in rows.itertuples(index=False):
        points, confidence = json.loads(row.points), json.loads(row.confidence)
        boxes = cargo[row.tick]
        owned = wrist_owners({row.person: (points, confidence)}, list(enumerate(boxes))).get(row.person, [])
        histories[row.person][row.tick] = (targets[row.tick][row.person], points, confidence, boxes,
                                          [box for _, box in owned])
    return histories, profile


def load_detections(path, clip, gold_grid):
    profile = json.loads(path.with_suffix(".json").read_text())
    digest = sha256(path)
    if profile.get("parquet_sha256") != digest or not profile.get("complete_source"):
        raise ValueError(f"Detection cache incomplete or changed: {path}")
    expected_hash = clip.get("rgb_sha256") or clip.get("video_sha256")
    if expected_hash is not None and profile["rgb_sha256"] != expected_hash:
        raise ValueError(f"Detection video differs from reference: {path}")
    data = pd.read_parquet(path)
    count = profile["sampled_ticks"]
    native_fps = Fraction(profile["source_fps"])
    if count != clip["frames"] or data.tick.tolist() != list(range(count)) or (
        data.source_frame.tolist() != [source_tick(tick, native_fps) for tick in range(count)]
    ) or set(gold_grid) != set(range(count)):
        raise ValueError(f"Reference and detection timelines differ: {path}")
    columns = ("person_boxes", "keypoints", "confidences", "person_features", "cargo_boxes")
    boxes, points, scores, descriptors, cargo = ([json.loads(value) for value in data[key]] for key in columns)
    return (boxes, points, scores, descriptors, cargo), profile, digest


def build_histories(observations, reference_boxes):
    boxes, points, scores, descriptors, cargo = observations
    track_ids, tracking = track_people(boxes, points, scores, descriptors, max_gap=GAP)
    automatic, oracle, matched_ticks = defaultdict(dict), defaultdict(dict), {}
    for tick, (ids, detected, keypoints, confidence, objects) in enumerate(
        zip(track_ids, boxes, points, scores, cargo, strict=True)
    ):
        owners = wrist_owners({i: (p, c) for i, (p, c) in enumerate(zip(keypoints, confidence, strict=True))},
                              list(enumerate(objects)))
        locations = match_reference_boxes(detected, reference_boxes[tick])
        matched_ticks[tick] = {author: str(ids[index]) for author, index in locations.items()}
        detections = [(b, p, c, objects, [obj for _, obj in owners.get(i, [])])
                      for i, (b, p, c) in enumerate(zip(detected, keypoints, confidence, strict=True))]
        for person, measurement in zip(ids, detections, strict=True):
            automatic[str(person)][tick] = measurement
        for person, index in locations.items():
            oracle[person][tick] = detections[index]
    return automatic, oracle, matched_ticks, tracking


def ergonomic_rows(histories):
    rows = []
    for person, observations in histories.items():
        if len(observations) < events.MIN_EVENT_FRAMES:
            continue
        filter_ = SkeletonOcclusionFilter(FilterConfig(dt=1 / FPS))
        analyzer = ErgonomicSequenceAnalyzer(fps=FPS)
        previous = min(observations) - 1
        for tick, (box, points, confidence, cargo, owned) in observations.items():
            gap = tick - previous - 1
            if gap:
                analyzer.reset()
            if gap > GAP:
                filter_.reset()
            else:
                for _ in range(gap):
                    filter_.update(np.zeros((17, 2)), np.zeros(17))
            previous = tick
            repaired, occluded = filter_.update(points, confidence, cargo)
            if (repaired[POSE_JOINTS] == 0).all(axis=1).any():
                continue
            geometry = analyzer.step(repaired, has_load=bool(cargo))
            features = asdict(geometry)
            features.update(
                video_id=person, frame_idx=tick, risk_kalman=geometry.risk_class,
                reba_proxy=geometry.reba_score, kpts_rtmpose_kalman=pack(repaired.tolist()),
                occlusion_mask=pack(occluded.tolist()), has_cargo=bool(cargo), owned_cargo=bool(owned), box=box,
            )
            rows.append(features)
    data = pd.DataFrame(rows)
    if not data.empty and data.duplicated(["video_id", "frame_idx"]).any():
        raise ValueError("Multiple entries for the same person and time")
    return data


def temporal_predictions(data, model, device):
    if data.empty:
        return data
    data = data.copy()
    data["temporal_phase"] = None
    data["temporal_risk"] = np.nan
    windows = ErgonomicWindowDataset(data)
    phases, risks = [], []
    with torch.inference_mode():
        for offset in range(0, len(windows), 256):
            batch = np.stack([w[0] for w in windows.samples[offset:offset + 256]])
            risk, phase = model(torch.from_numpy(batch).to(device))
            phases.extend(np.asarray(PHASE_NAMES)[phase.argmax(1).cpu().numpy()].tolist())
            risks.extend(risk.argmax(1).cpu().tolist())
    data.loc[windows.window_end_rows, "temporal_phase"] = phases
    data.loc[windows.window_end_rows, "temporal_risk"] = risks
    return data


def proposals(data, video, source_column, target_phase):
    if data.empty:
        return []
    output = []
    for person, track in data.groupby("video_id", sort=False):
        by_tick = track.set_index("frame_idx").sort_index()
        ticks = by_tick.index.to_numpy(dtype=int)
        for start, end in events.event_runs(ticks, by_tick[source_column].eq(target_phase).to_numpy()):
            observed = by_tick.loc[start:end]
            output.append({
                "video_id": video, "person_id": person, "start": start, "end": end,
                "event_id": f"{video}:{person}:{target_phase}:{start}:{end}",
                "boxes": dict(observed.box.items()),
                "owned_cargo_ticks": int(observed.owned_cargo.sum()),
            })
    return output


def audit_video(gold_events, classified, predictions, matched, matched_ticks, observed_cargo, threshold):
    results = []
    for event in gold_events:
        author = str(event["person_id"])
        first, last = event["start"], event["end"]
        label = LABELS[event["label"]]
        ticks = sorted(int(tick) for tick, box in event["boxes"].items() if box is not None)
        tracks = Counter(matched_ticks[tick][author] for tick in ticks if author in matched_ticks[tick])
        stable = max(tracks.values(), default=0)
        good = {track for track, count in tracks.items() if count >= 2 and count * 2 >= len(ticks)}
        correct_ticks = {(matched_ticks[tick][author], tick) for tick in ticks
                         if matched_ticks[tick].get(author) in good}
        samples = [classified[key] for key in correct_ticks if key in classified]
        proposals_at_overlap = [
            p for p in predictions[event["label"]] if p["person_id"] in good
            and max(first, p["start"]) <= min(last, p["end"])
        ]
        author_object_boxes = event.get("object_boxes", {})
        cargo_hits = 0
        for tick_text, boxes in author_object_boxes.items():
            if boxes and np.asarray(boxes).ndim == 1:
                boxes = [boxes]
            candidates = observed_cargo[int(tick_text)]
            cargo_hits += int(any(box_iou(c, b) >= .30 for c in np.asarray(candidates) for b in np.asarray(boxes)))
        actor_found = event["event_id"] in matched[event["label"]]
        viable = sum(row.temporal_phase is not None for row in samples)
        positive = sum(row.temporal_phase == label for row in samples)
        results.append({
            "event_id": event["event_id"], "label": event["label"], "video_id": event["video_id"],
            "author_box_ticks": len(ticks), "localized_ticks": sum(tracks.values()), "stable_id_ticks": stable,
            "temporal_windows_on_stable_actor": viable, "positive_windows_on_stable_actor": positive,
            "cargo_near_stable_actor_ticks": sum(row.owned_cargo for row in samples),
            "author_object_box_ticks": len(author_object_boxes), "detected_object_ticks_at_iou_30": cargo_hits,
            "best_timing_iou_for_stable_actor": max((events.iou((first, last), (p["start"], p["end"]))
                                                      for p in proposals_at_overlap), default=0.),
            "scoring_threshold": threshold,
            "stage": stage_for_event(matched=actor_found, author_ticks=len(ticks), localized=sum(tracks.values()),
                                     stable=stable, viable=viable, positive=positive,
                                     actor_aligned_proposals=len(proposals_at_overlap)),
        })
    return results


def oracle_risk_coverage(events_, data):
    index = {person: group.set_index("frame_idx") for person, group in data.groupby("video_id")} if not data.empty else {}
    rows = {}
    for event in events_:
        start, end = event["start"], event["end"]
        track = index.get(str(event["person_id"]))
        usable = track.loc[track.index.to_series().between(start, end)] if track is not None else None
        rows[event["event_id"]] = {
            "total_ticks": end - start + 1, "calculated_score_ticks": len(usable) if usable is not None else 0,
            "temporal_risk_ticks": int(usable.temporal_risk.notna().sum()) if usable is not None else 0,
        }
    return rows


def run(args):
    began = perf_counter()
    reference = json.loads(args.reference.read_text())
    actor_reference = json.loads(args.actor_reference.read_text())
    actor_hash = sha256(args.actor_reference)
    scene_sha = sha256(args.reference)
    if actor_reference["scene_reference_sha256"] != scene_sha:
        raise ValueError("Actor/scene references were not frozen together")
    author_sha = sha256(args.author_boxes)
    if reference["author_person_boxes_sha256"] != author_sha:
        raise ValueError("Author person boxes differ from the frozen reference")
    gold_grid = load_reference_grid(args.author_boxes)
    author_events = [event for event in actor_reference["events"] if event["label"] in LABELS]
    known = {clip["video_id"]: clip["known_intervals"] for clip in reference["clips"]}
    if known.keys() != gold_grid.keys():
        raise ValueError("Mismatched video IDs in author references")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    model = TemporalErgoNet().eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.to(device)
    by_method = defaultdict(lambda: defaultdict(list))
    reports, evidence, risk_coverage = {}, {}, defaultdict(dict)
    for clip in reference["clips"]:
        video = clip["video_id"]
        selected = [event for event in author_events if event["video_id"] == video]
        observations, profile, detect_hash = load_detections(args.detections / f"{video}.parquet", clip, gold_grid[video])
        auto, oracle, matched_ticks, tracking = build_histories(observations, gold_grid[video])
        roles = {"automatic": auto, "reference_person": oracle}
        crop_profile = None
        if args.reference_poses:
            roles["reference_crop"], crop_profile = load_reference_histories(
                args.reference_poses / f"{video}.parquet", gold_grid[video], selected, observations[-1],
                profile["rgb_sha256"], actor_hash,
            )
        for role, tracks in roles.items():
            data = temporal_predictions(ergonomic_rows(tracks), model, device)
            for method, source_column in (("rules", "phase"), ("temporal", "temporal_phase")):
                alarms = {label: proposals(data, video, source_column, phase) for label, phase in LABELS.items()}
                for label, rows in alarms.items():
                    by_method[f"{role}_{method}"][label].extend(rows)
                if role == "automatic" and method == "temporal":
                    columns = ["video_id", "frame_idx", "temporal_phase", "owned_cargo"]
                    classified = {}
                    if not data.empty:
                        classified = {(row.video_id, row.frame_idx): row
                                      for row in data[columns].itertuples(index=False)}
                    evidence[video] = (classified, alarms, matched_ticks, observations[-1])
            if role != "automatic":
                risk_coverage[role].update(oracle_risk_coverage(selected, data))
        reports[video] = {"cache_sha256": detect_hash, "native_extraction_seconds": profile.get("seconds"),
                          "tracking": tracking, "author_ids": len(oracle), "predicted_ids": len(auto)}
        if crop_profile is not None:
            reports[video]["author_crop_profile"] = crop_profile
        print(f"{video}: {len(auto)} predicted and {len(oracle)} author-associated tracks", flush=True)
    if (destination := getattr(args, "predictions_out", None)) is not None:
        write_json(destination, {"source_reference_sha256": scene_sha, "actor_reference_sha256": actor_hash,
                                 "checkpoint_sha256": sha256(args.checkpoint), "methods": by_method})
    metrics, losses = {}, {}
    for threshold in (.30, .50):
        totals, auto_matched = {}, {}
        for label in LABELS:
            actor_target = [event for event in author_events if event["label"] == label]
            scene_target = [{"video_id": clip["video_id"], "start": a, "end": b}
                            for clip in reference["clips"] for a, b in clip[f"{label}_events"]]
            comparison = {}
            for method, output in by_method.items():
                is_reference = method.startswith("reference_")
                actor = score_actor_events(output[label], actor_target, time_iou=threshold, known_intervals=known,
                                           require_same_person=is_reference)
                scene = score_scene_events(output[label], scene_target, time_iou=threshold, known_intervals=known)
                if not is_reference:
                    for score in actor, scene:
                        score["false_alarms_per_hour"] = 60 * score["fp_per_labeled_minute"]
                else:
                    for score in actor, scene:
                        score.pop("fp_per_labeled_minute")
                comparison[method] = {"actor": actor, "scene": scene}
                if method == "automatic_temporal":
                    auto_matched[label] = set(actor["matched_reference_ids"])
            totals[label] = comparison
        metrics[str(threshold)] = totals
        stage_rows = []
        for video, (classified, predicted, matched_ticks, cargo) in evidence.items():
            selected = [event for event in author_events if event["video_id"] == video]
            stage_rows.extend(audit_video(selected, classified, predicted, auto_matched, matched_ticks, cargo, threshold))
        losses[str(threshold)] = {"by_action": {label: Counter(r["stage"] for r in stage_rows if r["label"] == label)
                                               for label in LABELS}, "events": stage_rows}
    return {
        "source_scope": reference.get("source"), "source_reference_sha256": scene_sha, "author_boxes_sha256": author_sha,
        "actor_reference_sha256": actor_hash, "checkpoint_sha256": sha256(args.checkpoint),
        "run_seconds": perf_counter() - began, "videos": reports, "metrics": metrics, "losses": losses,
        "reference_person_and_interval_risk_coverage": risk_coverage,
        "risk_truth": "Unavailable for MEVA author activity events. Coverage is of the model's calculated risk only.",
        "reference_identity": {
            "person": "Associate detections one-to-one to observed author boxes; absent author geometry is unknown.",
            "crop": "Run RTMPose directly on author boxes within an event and at most 15 ticks before its start.",
            "limit": "The conditioned modes do not see the whole timeline. Their event counts are diagnostic, and "
                     "their false-positive rates are not comparable to the automatic whole-video modes.",
        },
    }


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".partial.json")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="command", required=True)
    score = stages.add_parser("score")
    crops = stages.add_parser("extract-reference")
    for command in (score, crops):
        command.add_argument("--reference", type=Path, required=True)
        command.add_argument("--actor-reference", type=Path, required=True)
        command.add_argument("--author-boxes", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    score.add_argument("--detections", type=Path, required=True)
    score.add_argument("--reference-poses", type=Path)
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--device", default="cpu")
    score.add_argument("--predictions-out", type=Path)
    crops.add_argument("--rgb", type=Path, required=True)
    crops.add_argument("--pose-engine", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "extract-reference":
        extract_reference_poses(args)
        return
    write_json(args.output, run(args))


if __name__ == "__main__":
    main()
