"""Trace false negatives in an already-scored actor carry development set."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .action_event_eval import MIN_EVENT_FRAMES, event_runs, iou as time_iou
from .carry_actor_metrics import MIN_ACTOR_HITS, score_actor_events
from .carry_motion import box_iou
from .syncmmh_baseline import UTKINECT_CONFIDENCE, UTKINECT_WINDOW, sha256, utkinect_carry_probability


PERSON_IOU = .50
POSE_PROBABILITY = .50
POSE_METHOD = "native_pose"


def read_json(path):
    return json.loads(path.read_text())


def longest_run(ticks):
    ticks = np.asarray(sorted(ticks), dtype=int)
    if not len(ticks):
        return 0
    return max(len(run) for run in np.split(ticks, np.flatnonzero(np.diff(ticks) > 1) + 1))


def bounds(event):
    return event["start"], event["end"]


def has_majority(hits, denominator):
    return hits >= MIN_ACTOR_HITS and hits * 2 >= denominator


def get_track_poses(table, tracks, bundle):
    # Match the real detector observation by its exact stored box on the same
    # tick. The linked export stores detected boxes, with no extrapolated ticks.
    by_tick = defaultdict(dict)
    for track, history in tracks.items():
        for tick, box in history.items():
            key = tuple(box)
            if key in by_tick[tick]:
                raise ValueError(f"Ambiguous duplicate tracked box at tick {tick}: {key}")
            by_tick[tick][key] = track
    observations = defaultdict(dict)
    for row in table.itertuples(index=False):
        boxes = json.loads(row.person_boxes)
        points = json.loads(row.keypoints)
        conf = json.loads(row.confidences)
        if len(boxes) != len(by_tick[row.tick]):
            raise ValueError(f"Detection count and linked boxes differ at tick {row.tick}")
        for box, pose, scores in zip(boxes, points, conf, strict=True):
            track = by_tick[row.tick].pop(tuple(box))
            observations[track][row.tick] = (json.dumps(pose), json.dumps(scores))
    if any(by_tick.values()):
        raise ValueError("Unmatched linked observations")
    result = {}
    for track, observed in observations.items():
        ticks = np.arange(min(observed), max(observed) + 1)
        timeline = pd.DataFrame.from_dict(observed, orient="index", columns=["kpts_rtmpose", "confs_rtmpose"])
        probability = utkinect_carry_probability(timeline.reindex(ticks), bundle["model"], bundle["feature_names"])
        result[track] = (ticks, probability)
    return result


def load_video(linked, detection, bundle):
    receipt = sha256(detection)
    if receipt != linked["detections_sha256"] or linked["profile"]["parquet_sha256"] != receipt:
        raise ValueError(f"Detection source does not match linked observations: {detection}")
    table = pd.read_parquet(detection, columns=["tick", "person_boxes", "keypoints", "confidences"])
    if table.tick.tolist() != list(range(linked["profile"]["sampled_ticks"])):
        raise ValueError(f"Invalid detection tick grid: {detection}")
    tracks = {track: {int(tick): np.asarray(box) for tick, box in history.items()}
              for track, history in linked["tracks"].items()}
    probabilities = get_track_poses(table, tracks, bundle)
    finite = sum(int(np.isfinite(probability).sum()) for _, probability in probabilities.values())
    if finite != linked["valid_actor_pose_windows"]:
        raise ValueError(f"Replayed valid-window count differs: {detection}")
    stored = {(row["person_id"], row["start"], row["end"]) for row in linked["predictions"][POSE_METHOD]}
    replay = {(track, start, end) for track, (ticks, prob) in probabilities.items()
              for start, end in event_runs(ticks, np.isfinite(prob) & (prob >= POSE_PROBABILITY))}
    if stored != replay:
        raise ValueError(f"Replayed threshold and contiguous native proposals differ: {detection}")
    track_boxes_at = defaultdict(dict)
    for track, boxes in tracks.items():
        for tick, box in boxes.items():
            track_boxes_at[tick][track] = box
    return track_boxes_at, probabilities


def known_predictions(proposals, known):
    for row in proposals:
        for first, last in known:
            start, end = max(first, row["start"]), min(last, row["end"])
            if end - start + 1 >= MIN_EVENT_FRAMES:
                yield {**row, "start": start, "end": end}


def all_author_boxes(path, expected_sha):
    if sha256(path) != expected_sha:
        raise ValueError("Full-grid author geometry checksum differs from the actor reference")
    table = pd.read_parquet(path, columns=["video_id", "frame_idx", "all_author_person_boxes",
                                         "all_author_person_track_ids"])
    result = defaultdict(dict)
    for row in table.itertuples(index=False):
        boxes = json.loads(row.all_author_person_boxes)
        ids = json.loads(row.all_author_person_track_ids)
        result[row.video_id][row.frame_idx] = [(str(person), np.asarray(box))
                                                for person, box in zip(ids, boxes, strict=True)]
    return result


def track_evidence(gold, track_boxes_at, probabilities):
    hits = defaultdict(set)
    any_local = set()
    max_iou = 0.0
    for tick, box in gold.items():
        for track, found in track_boxes_at.get(tick, {}).items():
            overlap = float(box_iou(found, box))
            max_iou = max(max_iou, overlap)
            if overlap >= PERSON_IOU:
                any_local.add(tick)
                hits[track].add(tick)
    evidence = []
    for track, track_hits in sorted(hits.items(), key=lambda item: (-len(item[1]), item[0])):
        ticks, scores = probabilities[track]
        indices = np.array(sorted(track_hits), dtype=int) - ticks[0]
        center_scores = scores[indices]
        centers = ticks[indices[np.isfinite(center_scores)]].tolist()
        positives = ticks[indices[center_scores >= POSE_PROBABILITY]].tolist()
        evidence.append({"track_id": track, "actor_box_hits": len(track_hits),
                         "stable_over_full_gt": has_majority(len(track_hits), len(gold)),
                         "max_contiguous_actor_box_hits": longest_run(track_hits),
                         "eligible_centers_localized": len(centers),
                         "positive_centers_localized": len(positives),
                         "longest_positive_localized_run": longest_run(positives),
                         "best_localized_probability": max((float(score) for score in center_scores
                                                            if np.isfinite(score)), default=None)})
    return len(any_local), max_iou, evidence, hits


def prediction_evidence(event, gold, hits_by_track, proposals):
    results = []
    for proposal in proposals:
        start, end = max(event["start"], proposal["start"]), min(event["end"], proposal["end"])
        if start > end:
            continue
        sampled = {tick for tick in gold if start <= tick <= end}
        actor_hits = hits_by_track.get(proposal["person_id"], set()) & sampled
        results.append({"id": proposal["event_id"], "track_id": proposal["person_id"],
                        "span": list(bounds(proposal)), "overlap": [start, end],
                        "temporal_iou": time_iou(bounds(event), bounds(proposal)),
                        "author_overlap_ticks": len(sampled), "actor_hits": len(actor_hits),
                        "passes_actor": has_majority(len(actor_hits), len(sampled))})
    return results


def alternate_author_hits(row, actor, track_boxes_at, author_grid):
    hits = Counter()
    availability = Counter()
    start, end = row["overlap"]
    for tick in range(start, end + 1):
        predicted = track_boxes_at.get(tick, {}).get(row["track_id"])
        if predicted is None:
            continue
        alternatives = defaultdict(list)
        for person, box in author_grid.get(tick, []):
            if person != actor:
                alternatives[person].append(box)
        availability.update(alternatives.keys())
        hits.update(person for person, boxes in alternatives.items()
                    if any(box_iou(predicted, box) >= PERSON_IOU for box in boxes))
    return [{"other_author_id": person, "hits": count, "sampled_prediction_ticks": availability[person]}
            for person, count in sorted(hits.items()) if has_majority(count, availability[person])]


def temporal_mode(event, candidates, threshold):
    best = max(candidates, key=lambda row: row["temporal_iou"], default=None)
    if best is None:
        return None
    event_size = event["end"] - event["start"] + 1
    proposal_size = best["span"][1] - best["span"][0] + 1
    if min(event_size, proposal_size) / max(event_size, proposal_size) >= threshold:
        return "boundary_misalignment"
    return "proposal_too_short" if proposal_size < event_size else "proposal_too_long"


def merge_diagnostic(event, candidates, threshold):
    # Optimistic gap filling on same-ID proposals aligned to this actor. It
    # is a timing diagnostic and the filled ticks are never actor evidence.
    per_track = defaultdict(list)
    for proposal in candidates:
        per_track[proposal["track_id"]].append(proposal["span"])
    return any(len(spans) > 1 and time_iou(bounds(event),
               (min(start for start, _ in spans), max(end for _, end in spans))) >= threshold
               for spans in per_track.values())


def audit_event(event, track_boxes_at, probabilities, policy_events, author_grid, threshold, reports):
    gold = {int(tick): np.asarray(box) for tick, box in event["boxes"].items() if box is not None}
    if len(gold) < MIN_ACTOR_HITS or not all(event["start"] <= tick <= event["end"] for tick in gold):
        raise ValueError(f"Invalid author box ticks for {event['event_id']}")
    any_local, max_iou, tracks, hits = track_evidence(gold, track_boxes_at, probabilities)
    stable = [track for track in tracks if track["stable_over_full_gt"]]
    policies = {}
    primary = None
    for method, proposals in policy_events.items():
        evidence = prediction_evidence(event, gold, hits, proposals)
        candidates = [row for row in evidence if row["passes_actor"] and row["temporal_iou"] >= threshold]
        matched = event["event_id"] in reports[method]
        if matched and not candidates:
            raise ValueError(f"Exact candidate is missing for official {method} match: {event['event_id']}")
        policies[method] = {"officially_matched": matched, "eligible_candidates_before_assignment": len(candidates),
                            "any_actor_compatible_overlap": any(row["passes_actor"] for row in evidence),
                            "any_temporal_compatible_overlap": any(row["temporal_iou"] >= threshold for row in evidence)}
        if method == POSE_METHOD:
            primary = evidence
    correct = [row for row in primary if row["passes_actor"]]
    wrong = [row for row in primary if row["temporal_iou"] >= threshold and not row["passes_actor"]]
    alternate = [details for row in wrong for details in alternate_author_hits(
        row, str(event["person_id"]), track_boxes_at, author_grid)]
    actual = policies[POSE_METHOD]
    if actual["officially_matched"]:
        stage = "matched"
    elif actual["eligible_candidates_before_assignment"]:
        stage = "one_to_one_assignment_conflict"
    elif not any_local:
        stage = "no_localized_actor_box"
    elif any_local * 2 < len(gold):
        stage = "localized_under_half_author_box_ticks"
    elif not stable:
        stage = "no_same_id_over_half_author_box_ticks"
    elif not any(track["eligible_centers_localized"] for track in stable):
        stage = "no_eligible_pose_window_on_stable_actor"
    elif not any(track["positive_centers_localized"] for track in stable):
        stage = "no_positive_pose_center_on_stable_actor"
    elif not correct and max(track["longest_positive_localized_run"] for track in stable) < MIN_EVENT_FRAMES:
        stage = "positive_centers_below_minimum_or_not_actor_aligned"
    elif not correct:
        stage = "no_actor_compatible_pose_proposal"
    else:
        stage = "actor_compatible_pose_proposal_below_temporal_iou"
    return {"event_id": event["event_id"], "video_id": event["video_id"], "author_person_id": event["person_id"],
            "span": list(bounds(event)), "author_box_ticks": len(gold), "localized_ticks": any_local,
            "author_box_height_p50": float(np.median([box[3] - box[1] for box in gold.values()])),
            "maximum_actor_box_iou": max_iou,
            "tracks": tracks, "policies": policies, "stage": stage,
            "temporal_failure_mode": temporal_mode(event, correct, threshold) if correct and not actual["eligible_candidates_before_assignment"] else None,
            "optimistic_same_id_gap_fill_reaches_temporal_threshold": merge_diagnostic(event, correct, threshold),
            "temporally_eligible_actor_failing_proposals": len(wrong),
            "alternate_author_ids_in_actor_failing_proposals": alternate,
            "best_actor_compatible_pose_proposal": max(correct, key=lambda row: row["temporal_iou"], default=None)}


def summarize(rows):
    misses = [row for row in rows if row["stage"] != "matched"]
    stage_counts = Counter(row["stage"] for row in rows)
    geometry = Counter()
    for row in misses:
        no_local = not row["localized_ticks"]
        under_half = row["localized_ticks"] * 2 < row["author_box_ticks"]
        if no_local:
            geometry["no_localized_actor_box"] += 1
        elif under_half:
            geometry["localized_under_half_author_box_ticks"] += 1
        elif not any(track["stable_over_full_gt"] for track in row["tracks"]):
            geometry["no_same_id_over_half_author_box_ticks"] += 1
        else:
            geometry["same_id_at_least_half_with_two_hits"] += 1
    methods = rows[0]["policies"]
    gated = {}
    for method in methods:
        matched = {r["event_id"] for r in rows if r["policies"][method]["officially_matched"]}
        pose_matched = {r["event_id"] for r in rows if r["policies"][POSE_METHOD]["officially_matched"]}
        gated[method] = {"matches": len(matched), "pose_matches_lost": len(pose_matched - matched),
                         "pose_misses_matched": len(matched - pose_matched),
                         "misses_with_preassignment_candidate": sum(bool(r["policies"][method][
                             "eligible_candidates_before_assignment"]) for r in misses)}
    return {"author_events": len(rows), "pose_matches": len(rows) - len(misses), "pose_misses": len(misses),
            "stage_counts_including_matches": dict(stage_counts), "miss_geometry_partition": dict(geometry),
            "misses_with_any_eligible_center_on_localized_actor": sum(any(t["eligible_centers_localized"]
                for t in r["tracks"]) for r in misses),
            "misses_with_any_positive_center_on_localized_actor": sum(any(t["positive_centers_localized"]
                for t in r["tracks"]) for r in misses),
            "misses_with_actor_compatible_pose_proposal_at_any_overlap": sum(r["policies"][POSE_METHOD][
                "any_actor_compatible_overlap"] for r in misses),
            "misses_with_time_eligible_actor_failing_proposal": sum(bool(r["temporally_eligible_actor_failing_proposals"])
                for r in misses),
            "misses_with_alternate_author_id_in_time_eligible_actor_failing_proposal": sum(bool(
                r["alternate_author_ids_in_actor_failing_proposals"]) for r in misses),
            "misses_with_optimistic_merge_time_eligible": sum(r["optimistic_same_id_gap_fill_reaches_temporal_threshold"]
                for r in misses),
            "temporal_failure_modes_overlapping_misses": dict(Counter(r["temporal_failure_mode"] for r in misses
                                                                        if r["temporal_failure_mode"])),
            "gated_policy_results": gated}


def audit(args):
    annotation = read_json(args.actor_reference)
    metrics = read_json(args.metrics)
    scene_reference = read_json(args.scene_reference)
    scene_sha = sha256(args.scene_reference)
    checkpoint_sha = sha256(args.checkpoint)
    if (sha256(args.actor_reference) != metrics["actor_reference_sha256"] or
            scene_sha != metrics["reference_sha256"] or scene_sha != annotation["scene_reference_sha256"] or
            checkpoint_sha != metrics["checkpoint_sha256"]):
        raise ValueError("Frozen scoring inputs have different checksums")
    known = {clip["video_id"]: clip["known_intervals"] for clip in scene_reference["clips"]}
    actor_rows = annotation["events"]
    author_grid = all_author_boxes(args.author_boxes, annotation["full_grid_author_box_sha256"])
    bundle = joblib.load(args.checkpoint)
    video_states = {}
    for video in known:
        state = read_json(args.linked_dir / f"{video}.json")
        if (state["checkpoint_sha256"] != checkpoint_sha or state["association_version"] != metrics["association_version"] or
                state["detections_sha256"] != metrics["videos"][video]["detections_sha256"]):
            raise ValueError(f"Mismatched linked artifact: {video}")
        [detection] = [candidate for directory in args.detections_dirs
                       if (candidate := directory / f"{video}.parquet").is_file()]
        video_states[video] = (state, *load_video(state, detection, bundle))
    result = {"scope": "Retrospective audit of the already-scored development recordings; frozen model, no tuning.",
              "inputs": {"actor_reference_sha256": metrics["actor_reference_sha256"], "scene_reference_sha256": scene_sha,
                         "metrics_sha256": sha256(args.metrics), "checkpoint_sha256": checkpoint_sha,
                         "author_full_grid_sha256": annotation["full_grid_author_box_sha256"]},
              "criteria": {"timeline": "Inclusive native sampled 10 Hz ticks", "person_iou_min": PERSON_IOU,
                           "min_actor_ticks": MIN_ACTOR_HITS, "pose_window_ticks": UTKINECT_WINDOW,
                           "pose_required_joint_confidence_min": UTKINECT_CONFIDENCE,
                           "pose_probability_min": POSE_PROBABILITY, "minimum_contiguous_positive_ticks": MIN_EVENT_FRAMES,
                           "full_gt_geometry": "Half of valid author-box ticks across the entire event, minimum two for same-ID eligibility. Diagnostic only.",
                           "official_actor_eligibility": "At least half the known author-box ticks in prediction/reference temporal overlap, minimum two hits at person IoU .50.",
                           "pose_centers": "Frozen pose classifier replay whose finite centers and run boundaries exactly reproduce the linked artifacts. A localized center lies on an authored box tick matched by its track.",
                           "stage_order": "After actual matches and exact assignment conflicts, partition by whole-event geometry, pose eligibility, positives and actor-aligned temporal proposals. Early groups also can have overlapping downstream failures.",
                           "alternate_author_ids": "Another published person ID overlaps a time-eligible wrong/poor-localization prediction over at least half its visible predicted ticks, with at least two hits. Alternate IDs need not denote distinct physical people.",
                           "optimistic_merge": "Fills between same-ID, actor-compatible proposals that each overlap the event, for temporal IoU only; simulated gaps supply no localization."},
              "thresholds": {}}
    for label, reports in metrics["metrics"]["actor"].items():
        threshold = float(label)
        method_rows = {m: [p for state, *_ in video_states.values() for p in state["predictions"][m]]
                       for m in reports if m != "original_largest"}
        for method, proposals in method_rows.items():
            replay = score_actor_events(proposals, actor_rows, time_iou=threshold, known_intervals=known)
            if any(replay[field] != reports[method][field] for field in ("tp", "fp", "fn", "matched_reference_ids")):
                raise ValueError(f"Official precision/recall cannot be reproduced: {method} at {label}")
        report_sets = {method: set(reports[method]["matched_reference_ids"]) for method in method_rows}
        rows = []
        for video, (state, by_tick, probabilities) in video_states.items():
            policy_events = {m: list(known_predictions(state["predictions"][m], known[video])) for m in method_rows}
            rows.extend(audit_event(event, by_tick, probabilities, policy_events, author_grid[video], threshold,
                                    report_sets) for event in actor_rows if event["video_id"] == video)
        result["thresholds"][label] = {"summary": summarize(rows), "events": rows}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-reference", type=Path, required=True)
    parser.add_argument("--scene-reference", type=Path, required=True)
    parser.add_argument("--author-boxes", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--linked-dir", type=Path, required=True)
    parser.add_argument("--detections-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_suffix(".partial.json")
    staging.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    staging.replace(args.output)
    print(json.dumps({k: v["summary"] for k, v in result["thresholds"].items()}, indent=2))


if __name__ == "__main__":
    main()
