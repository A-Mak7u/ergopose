"""Evaluate whether a tracked cargo box moves with a wrist in a carry proposal."""
from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

if __package__:
    from . import action_event_eval as events
    from .syncmmh_baseline import load_utkinect, sha256, utkinect_carry_probability
else:
    import action_event_eval as events
    from syncmmh_baseline import load_utkinect, sha256, utkinect_carry_probability


POLICIES = (
    "box_present", "wrist_near_box", "wrist_motion", "wrist_and_hip_motion",
    "wrist_motion_or_unobserved", "wrist_motion_or_sparse_contact",
    "stationary_hip_veto", "wrist_motion_or_uncontradicted",
)
WINDOW = 8
CONTEXT_TICKS = 2
PARAMETERS = {
    "sampling_hz": 10, "minimum_wrist_and_torso_confidence": .25,
    "past_window_ticks": WINDOW, "track_max_tick_gap": 2,
    "track_min_box_area_ratio": .40, "track_max_box_area_ratio": 2.50,
    "track_max_center_shift_in_box_diagonals": .65, "deduplication_iou": .80,
    "minimum_paired_ticks": 4, "minimum_paired_span_ticks": 4,
    "wrist_max_clearance_in_torso_lengths": .30, "minimum_contact_fraction": .60,
    "minimum_box_motion_in_torso_lengths": .10, "minimum_wrist_motion_in_torso_lengths": .08,
    "maximum_relative_motion_residual": .75, "minimum_hip_motion_in_torso_lengths": .10,
    "stationarity_required_torso_coverage": .75, "stationarity_minimum_pose_ticks": 6,
    "stationarity_maximum_hip_spread_in_torso_lengths": .10,
    "stationarity_minimum_object_track_opportunities": 2,
    "event_context_ticks_per_side": CONTEXT_TICKS, "carry_probability_threshold": .50,
    "minimum_event_ticks": 3, "event_iou_thresholds": [.30, .50],
}


def box_iou(first, second):
    intersection = np.maximum(0, np.minimum(first[2:], second[2:]) - np.maximum(first[:2], second[:2]))
    overlap = intersection.prod()
    return overlap / ((first[2:] - first[:2]).prod() + (second[2:] - second[:2]).prod() - overlap)


def distinct_boxes(boxes):
    kept = []
    for box in boxes:
        if np.isfinite(box).all() and (box[2:] > box[:2]).all() and all(box_iou(box, b) < .80 for b in kept):
            kept.append(box)
    return kept


def clearance(points, boxes, torso):
    gap = np.maximum(np.maximum(boxes[..., :2] - points, points - boxes[..., 2:]), 0)
    return np.linalg.norm(gap, axis=-1) / torso


def displacement(points):
    return np.median(points[-2:], axis=0) - np.median(points[:2], axis=0)


def coupled_motion(boxes, wrists, hips, scale):
    center = .5 * (boxes[:, :2] + boxes[:, 2:])
    cargo_delta, wrist_delta = displacement(center), displacement(wrists)
    cargo_length, wrist_length = np.linalg.norm(cargo_delta), np.linalg.norm(wrist_delta)
    wrist_match = (
        cargo_length >= .10 * scale and wrist_length >= .08 * scale
        and np.linalg.norm(cargo_delta - wrist_delta) <= .75 * max(cargo_length, wrist_length)
    )
    hip_delta = displacement(hips)
    hip_length = np.linalg.norm(hip_delta)
    hip_match = hip_length >= .10 * scale and np.dot(cargo_delta, hip_delta) >= .50 * cargo_length * hip_length
    return wrist_match, wrist_match and hip_match


def track_update(tracks, boxes, tick):
    """Associate visible boxes one-to-one; history never crosses a long gap."""
    active = [track for track in tracks if tick - track[-1][0] <= 2]
    if not boxes:
        return active, []
    costs = np.full((len(active), len(boxes)), 1e6)
    for i, history in enumerate(active):
        _, previous = history[-1]
        for j, current in enumerate(boxes):
            size = previous[2:] - previous[:2]
            new_size = current[2:] - current[:2]
            ratio = new_size.prod() / size.prod()
            shift = np.linalg.norm((previous[:2] + previous[2:] - current[:2] - current[2:]) / 2)
            shift /= max(np.linalg.norm(size), np.linalg.norm(new_size))
            if .40 <= ratio <= 2.50 and shift <= .65:
                costs[i, j] = shift + .4 * (1 - box_iou(previous, current))
    matched = {}
    for i, j in zip(*linear_sum_assignment(costs)):
        if costs[i, j] < 1e6:
            matched[j] = active[i]
    observed = []
    for j, box in enumerate(boxes):
        history = matched.get(j)
        if history is None:
            history = []
            active.append(history)
        history.append((tick, box))
        while history[0][0] <= tick - WINDOW:
            history.pop(0)
        observed.append(history)
    return active, observed


def motion_evidence(frame_boxes, wrists, torso, hips, track_ids=None):
    result = {name: np.zeros(len(frame_boxes), dtype=bool) for name in
              ("presence", "contact", "opportunity", "motion", "motion_with_hips")}
    tracks = []
    observed_history = {}
    for tick, detected in enumerate(frame_boxes):
        if track_ids is None:
            boxes = distinct_boxes(detected)
            tracks, observed = track_update(tracks, boxes, tick)
        else:
            boxes = detected
            identities = track_ids[tick]
            if len(identities) != len(boxes) or len(set(identities)) != len(identities):
                raise ValueError(f"Invalid assigned object IDs at tick {tick}")
            observed_history = {identity: history for identity, history in observed_history.items()
                                if history[-1][0] > tick - WINDOW}
            observed = []
            for identity, box in zip(identities, boxes, strict=True):
                history = observed_history.setdefault(identity, [])
                history.append((tick, box))
                while history[0][0] <= tick - WINDOW:
                    history.pop(0)
                observed.append(history)
        result["presence"][tick] = len(boxes) > 0
        if not len(boxes):
            continue
        result["contact"][tick] = any(np.any(clearance(wrists[tick], box, torso[tick]) <= .30) for box in boxes)
        for history in observed:
            index = np.array([i for i, _ in history])
            if len(index) < 4:
                continue
            history_boxes = np.stack([box for _, box in history])
            for wrist in wrists[index].transpose(1, 0, 2):
                good = np.isfinite(wrist).all(axis=1) & np.isfinite(torso[index])
                indices = index[good]
                if len(indices) < 4 or indices[-1] != tick or indices[-1] - indices[0] < 4:
                    continue
                result["opportunity"][tick] = True
                positions, tracked_boxes, scale = wrist[good], history_boxes[good], torso[indices]
                if np.mean(clearance(positions, tracked_boxes, scale) <= .30) < .60:
                    continue
                motion, moving_body = coupled_motion(tracked_boxes, positions, hips[indices], np.median(scale))
                result["motion"][tick] |= motion
                result["motion_with_hips"][tick] |= moving_body
    return result


def read_evidence(clip):
    keypoints = np.full((len(clip), 17, 2), np.nan)
    for i, (xy, confidence) in enumerate(zip(clip.kpts_rtmpose, clip.confs_rtmpose, strict=True)):
        if not pd.isna(xy) and not pd.isna(confidence):
            points = np.array(json.loads(xy), dtype=float)
            points[np.array(json.loads(confidence)) < .25] = np.nan
            keypoints[i] = points
    wrists = keypoints[:, [9, 10]]
    hips = keypoints[:, [11, 12]].mean(axis=1)
    torso = np.linalg.norm(keypoints[:, [5, 6]].mean(axis=1) - hips, axis=1)
    torso[torso < 1] = np.nan
    boxes = [np.array(json.loads(json_boxes), dtype=float).reshape(-1, 4)
             if not pd.isna(json_boxes) else np.empty((0, 4)) for json_boxes in clip.cargo_boxes]
    identities = ([json.loads(value) if not pd.isna(value) else [] for value in clip.cargo_track_ids]
                  if "cargo_track_ids" in clip else None)
    return motion_evidence(boxes, wrists, torso, hips, identities), hips, torso


def stationary_hips(hips, torso):
    valid = np.isfinite(hips).all(axis=1) & np.isfinite(torso)
    if valid.sum() < max(6, .75 * len(torso)):
        return False
    bounds = np.percentile(hips[valid], [10, 90], axis=0)
    return np.linalg.norm(bounds[1] - bounds[0]) <= .10 * np.median(torso[valid])


def gate_proposals(positive, evidence, hips, torso):
    outputs = {"pose_baseline": positive.copy(), **{name: np.zeros_like(positive) for name in POLICIES}}
    for start, end in events.event_runs(np.arange(len(positive)), positive):
        index = slice(max(0, start - CONTEXT_TICKS), end + CONTEXT_TICKS + 1)
        scene = evidence["presence"][index].any()
        contact = evidence["contact"][index].sum() >= 2
        motion = evidence["motion"][index].any()
        hip_motion = evidence["motion_with_hips"][index].any()
        opportunity = evidence["opportunity"][index].sum()
        stationary = stationary_hips(hips[index], torso[index])
        conditions = (scene, contact, motion, hip_motion,
                      motion or opportunity < 2, motion or (contact and opportunity < 4),
                      not stationary, motion or not stationary or opportunity < 2)
        for name, keep in zip(POLICIES, conditions, strict=True):
            if keep:
                outputs[name][start:end + 1] = True
    return outputs


def score(clips, policy):
    result, details = {}, {}
    for threshold in PARAMETERS["event_iou_thresholds"]:
        records, counts = [], np.zeros(3, dtype=int)
        for clip in clips:
            # Score clipped runs on known author ticks. Unknown time always breaks a run.
            predicted = clip["predictions"][policy] & clip["known"]
            proposed = events.event_runs(np.arange(len(predicted)), predicted)
            gold = clip["gold"]
            overlap = np.array([events.iou(p, g) for p in proposed for g in gold]).reshape(len(proposed), len(gold))
            eligible = overlap >= threshold
            # Prefer one additional eligible match to any improvement in total IoU.
            weights = np.where(eligible, min(len(proposed), len(gold)) + 1 + overlap, 0.)
            matched_p, matched_g = linear_sum_assignment(weights, maximize=True)
            used_gold = sorted(int(j) for i, j in zip(matched_p, matched_g) if eligible[i, j])
            counts += (len(used_gold), len(proposed) - len(used_gold), len(gold) - len(used_gold))
            records.append({"clip": clip["id"], "matched_gold_indices": used_gold,
                            "predictions": proposed, "gold": gold})
        key = f"{threshold:.2f}"
        result[key] = events.f1_counts(*counts)
        seconds = sum(int(clip["known"].sum()) for clip in clips) / PARAMETERS["sampling_hz"]
        result[key]["fp_per_labeled_minute"] = result[key]["fp"] / (seconds / 60) if seconds else None
        details[key] = records
    return result, details


def evaluate(clips):
    methods = ("pose_baseline", *POLICIES)
    return {name: score(clips, name) for name in methods}


def supported_baseline_events(results):
    return {(threshold, row["clip"], i) for threshold, rows in results.items()
            for row in rows for i in row["matched_gold_indices"]}


def select_policy(results):
    baseline = supported_baseline_events(results["pose_baseline"][1])
    baseline_fp = sum(row["fp"] for row in results["pose_baseline"][0].values())
    choices = [name for name in POLICIES if name.startswith("wrist_") and "motion" in name
               and baseline <= supported_baseline_events(results[name][1])
               and sum(row["fp"] for row in results[name][0].values()) < baseline_fp]
    return min(choices, key=lambda name: sum(x["fp"] for x in results[name][0].values()),
               default="pose_baseline")


def make_clip(name, group, clip, known, gold, bundle):
    values = utkinect_carry_probability(clip, bundle["model"], bundle["feature_names"])
    valid = np.isfinite(values)
    evidence, hips, torso = read_evidence(clip)
    return {"id": name, "group": group, "known": known, "gold": gold,
            "valid_pose_windows": int(valid.sum()),
            "valid_labeled_pose_windows": int((valid & known).sum()),
            "carry_ticks": sum(end - start + 1 for start, end in gold),
            "valid_carry_pose_windows": sum(int(valid[start:end + 1].sum()) for start, end in gold),
            "gold_with_pose_window": sum(bool(valid[start:end + 1].any()) for start, end in gold),
            "evidence_ticks": {name: int(flags.sum()) for name, flags in evidence.items()},
            "gold_with_evidence": {kind: sum(bool(flags[start:end + 1].any()) for start, end in gold)
                                   for kind, flags in evidence.items()},
            "predictions": gate_proposals(valid & (values >= .50), evidence, hips, torso)}


def historical_clips(path, bundle):
    authored, _ = load_utkinect(path)
    boxes = pd.read_parquet(path / "pose_features_external.parquet", columns=["video_id", "frame_idx", "cargo_boxes"])
    rows = []
    for entry, clip in authored:
        clip_boxes = boxes.loc[boxes.video_id.eq(entry["video_id"]), ["frame_idx", "cargo_boxes"]]
        clip = clip.merge(clip_boxes, how="left", on="frame_idx", validate="one_to_one")
        labels = clip.author_activity.fillna("unknown")
        positive = np.flatnonzero(labels.eq("carry").to_numpy())
        gold = [(int(positive[0]), int(positive[-1]))] if len(positive) else []
        rows.append(make_clip(entry["video_id"], entry["participant_id"], clip,
                              labels.ne("unknown").to_numpy(), gold, bundle))
    return rows


def external_clips(poses_path, reference_path, bundle, boxes_path=None):
    reference = json.loads(reference_path.read_text())
    poses = pd.read_parquet(poses_path, columns=["video_id", "frame_idx", "kpts_rtmpose", "confs_rtmpose", "cargo_boxes"])
    if poses.duplicated(["video_id", "frame_idx"]).any():
        raise ValueError("Duplicate external frame keys")
    by_video = {name: grp.set_index("frame_idx") for name, grp in poses.groupby("video_id")}
    empty = poses.drop(columns=["video_id"]).iloc[:0].set_index("frame_idx")
    quality_path = poses_path.with_name("frame_quality.csv")
    quality = {}
    if quality_path.is_file():
        table = pd.read_csv(quality_path).set_index("video_id")
        if not table.index.is_unique:
            raise ValueError("Duplicate recording keys in frame quality report")
        quality = table[["decoded", "accepted"]].to_dict("index")
    replacement = {}
    if boxes_path is not None:
        boxes = pd.read_parquet(boxes_path)
        cargo_columns = ["cargo_boxes"]
        if "cargo_track_ids" in boxes:
            cargo_columns.append("cargo_track_ids")
        if boxes.duplicated(["video_id", "frame_idx"]).any():
            raise ValueError("Duplicate replacement-object frame keys")
        replacement = {name: grp.set_index("frame_idx")[cargo_columns] for name, grp in boxes.groupby("video_id")}
    names = set()
    for spec in reference["clips"]:
        name, length = spec["video_id"], spec["frames"]
        if name in names or length <= 0:
            raise ValueError(f"Duplicate recording or nonpositive length in {name}")
        names.add(name)
        known = np.zeros(length, dtype=bool)
        gold = []
        for start, end in spec["known_intervals"]:
            if not 0 <= start <= end < length:
                raise ValueError(f"Invalid known interval in {name}")
            known[start:end + 1] = True
        for start, end in spec["carry_events"]:
            if not 0 <= start <= end < length or not known[start:end + 1].all():
                raise ValueError(f"Invalid carry interval in {name}")
            gold.append((start, end))
        if any(left[1] >= right[0] for left, right in zip(gold, gold[1:])):
            raise ValueError(f"Carry intervals must be chronological and nonoverlapping in {name}")
        if name in quality and quality[name]["decoded"] != length:
            raise ValueError(f"Decoded frame count differs from reference for {name}")
        if name not in by_video and quality.get(name, {}).get("accepted") != 0:
            raise ValueError(f"Missing pose recording without evidence of zero retained frames: {name}")
        base = by_video.get(name, empty)
        if not base.index.to_series().between(0, length - 1).all():
            raise ValueError(f"Poses outside annotated timeline in {name}")
        timeline = base.reindex(np.arange(length))
        if boxes_path is not None:
            exact_boxes = replacement[name]
            if sorted(exact_boxes.index) != list(range(length)):
                raise ValueError(f"Incomplete replacement object data in {name}")
            timeline = timeline.drop(columns=["cargo_boxes"]).join(exact_boxes)
        yield make_clip(name, spec.get("take_id", name), timeline, known, gold, bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-utkinect", type=Path)
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--reference", type=Path)
    boxes = parser.add_mutually_exclusive_group()
    boxes.add_argument("--object-reference", type=Path, help="Diagnostic only: replace detected boxes by publisher boxes")
    boxes.add_argument("--cargo-input", type=Path, help="Replace default boxes by detections from another method")
    parser.add_argument("--frozen-policy", type=Path)
    args = parser.parse_args()
    bundle = joblib.load(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.historical_utkinect:
        clips = sorted(historical_clips(args.historical_utkinect, bundle), key=lambda clip: clip["group"])
        participants = [name for name, _ in groupby(clips, key=lambda clip: clip["group"])]
        dev = participants[:len(participants) // 2]
        development = evaluate([clip for clip in clips if clip["group"] in dev])
        frozen = {"selected": select_policy(development), "parameters": PARAMETERS,
                  "checkpoint_sha256": sha256(args.checkpoint),
                  "development_people": dev, "retrospective_people": participants[len(dev) :]}
        (args.output / "frozen_policy.json").write_text(json.dumps(frozen, indent=2) + "\n")
        results = {"development": development,
                   "retrospective": evaluate([clip for clip in clips if clip["group"] not in dev]),
                   "historical_all": evaluate(clips)}
    else:
        if not (args.poses and args.reference and args.frozen_policy):
            parser.error("External evaluation needs --poses, --reference and --frozen-policy")
        frozen = json.loads(args.frozen_policy.read_text())
        if frozen["parameters"] != PARAMETERS or frozen["checkpoint_sha256"] != sha256(args.checkpoint):
            raise ValueError("Frozen motion protocol or pose checkpoint differs")
        clips = list(external_clips(args.poses, args.reference, bundle, args.object_reference or args.cargo_input))
        results = {"external": evaluate(clips)}
    report = {
        "frozen": frozen,
        "event_matching": "Maximum one-to-one matches above the IoU threshold, then highest summed IoU.",
        "reference_sha256": sha256(args.reference) if args.reference else None,
        "pose_input_sha256": sha256(args.poses) if args.poses else
                             sha256(args.historical_utkinect / "pose_features_external.parquet"),
        "oracle_object_boxes_sha256": sha256(args.object_reference) if args.object_reference else None,
        "detected_cargo_input_sha256": sha256(args.cargo_input) if args.cargo_input else None,
        "coverage": [{key: clip[key] for key in ("id", "group", "valid_pose_windows", "valid_labeled_pose_windows",
                                                 "carry_ticks", "valid_carry_pose_windows", "gold_with_pose_window",
                                                 "evidence_ticks", "gold_with_evidence")} |
                     {"ticks": len(clip["known"]), "labeled_ticks": int(clip["known"].sum())} for clip in clips],
        "metrics": {split: {name: evaluation[0] for name, evaluation in methods.items()}
                    for split, methods in results.items()},
    }
    report["baseline_matches_lost"] = {
        split: {name: sorted(supported_baseline_events(methods["pose_baseline"][1]) -
                             supported_baseline_events(evaluation[1])) for name, evaluation in methods.items()}
        for split, methods in results.items()
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "events.json").write_text(json.dumps({
        split: {name: evaluation[1] for name, evaluation in methods.items()} for split, methods in results.items()
    }, indent=2) + "\n")
    print(json.dumps({"selected": frozen["selected"], "metrics": report["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
