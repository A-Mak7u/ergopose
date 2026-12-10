"""Paired local cargo/wrist localization and contact diagnostic on annotated ticks."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import file_digest, sha256
import json
from operator import index
from pathlib import Path

import numpy as np

if __package__:
    from .carry_motion import PARAMETERS, box_iou, clearance, motion_evidence
else:
    from carry_motion import PARAMETERS, box_iou, clearance, motion_evidence

ACTOR_IOU = 0.50
OBJECT_IOU = (0.30, 0.50)
PCK_THRESHOLDS = (0.05, 0.10)
CONTACT = PARAMETERS["wrist_max_clearance_in_torso_lengths"]
POSE_CONFIDENCE = PARAMETERS["minimum_wrist_and_torso_confidence"]
MIN_REPLAY_TICKS = PARAMETERS["minimum_paired_span_ticks"] + 1
SIDES = ("left", "right")
VARIANTS = ("observed", "true_object", "true_wrist", "both")


def _coordinates(value, size, name):
    if value is None:
        return None
    point = np.asarray(value, dtype=float)
    if point.shape != (size,) or not np.isfinite(point).all():
        raise ValueError(f"Invalid {name} coordinates")
    if size == 4 and not np.all(point[2:] > point[:2]):
        raise ValueError(f"Invalid {name} xyxy extent")
    return point


def _annotation_rows(annotations):
    if isinstance(annotations, dict):
        clips = annotations.get("clips", [annotations])
        for clip in clips:
            inherited = {key: clip[key] for key in ("video_id", "native_size") if key in clip}
            source = clip.get("source") or {}
            if "width" in source and "height" in source:
                inherited.setdefault("native_size", [source["width"], source["height"]])
            if "source_mp4_sha256" in source:
                inherited["source_mp4_sha256"] = source["source_mp4_sha256"]
            for row in clip["rows"]:
                yield {**inherited, **row}
    else:
        yield from annotations


def _wrist_label(row, side):
    for key in (f"{side}_wrist", f"{side}_wrist_xy"):
        if key in row:
            return _coordinates(row[key], 2, key)
    return _coordinates(row.get("wrists", {}).get(side), 2, f"{side} wrist")


def _label_state(row, part, value):
    if value is not None:
        if part == "object" and row.get("object_visibility") in {
            "complete_visible_bounds", "partial_visible_bounds",
        }:
            return row["object_visibility"]
        return "visible"
    flags = row.get("flags") or {}
    if isinstance(flags, list):
        flags = dict.fromkeys(flags, True)
    status = row.get(f"{part}_visibility", row.get(f"{part}_status", flags.get(part)))
    if isinstance(status, str):
        normalized = status.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in {"offscreen", "off_frame", "out_of_frame"}:
            return "off_camera"
        if normalized not in {"", "visible", "null", "none"}:
            return normalized
    for suffix in ("off_camera", "offscreen", "occluded", "uncertain", "unrateable"):
        key = f"{part}_{suffix}"
        if row.get(key) or flags.get(key):
            return "off_camera" if suffix == "offscreen" else suffix
    return "null_unspecified"


def _choose_actor(frame, row, person_box, selection, actor_links):
    if frame is None or person_box is None:
        return None, None
    people = frame.get("people", ())
    linked_id = None
    if actor_links is not None:
        reference = str(row.get("reference_event_id", row["event_id"]))
        linked_id = actor_links.get((row["video_id"], reference))
    candidates = []
    for person in people:
        if selection == "linked":
            if actor_links is not None:
                if linked_id is None or str(person.get("track_id")) != str(linked_id):
                    continue
            elif person.get("person_id") is None or str(person["person_id"]) != str(row["person_id"]):
                continue
        box = _coordinates(person["box"], 4, "detected person")
        overlap = float(box_iou(box, person_box))
        if overlap >= ACTOR_IOU:
            candidates.append((overlap, person))
    if not candidates or (selection == "linked" and len(candidates) > 1):
        return None, None
    overlap, person = max(candidates, key=lambda item: item[0])
    return person, overlap


def _pose(person):
    if person is None:
        return np.full((2, 2), np.nan), None, None
    if person.get("keypoints") is None or person.get("confidences") is None:
        return np.full((2, 2), np.nan), None, None
    points = np.asarray(person["keypoints"], dtype=float)
    confidences = np.asarray(person["confidences"], dtype=float).reshape(-1)
    if points.shape != (17, 2) or confidences.shape != (17,):
        raise ValueError("Expected COCO-17 xy keypoints and confidences")
    valid = np.isfinite(points).all(axis=1) & np.isfinite(confidences) & (confidences >= POSE_CONFIDENCE)
    observed = np.where(valid[:, None], points, np.nan)
    hips = observed[[11, 12]].mean(axis=0)
    torso = np.linalg.norm(observed[[5, 6]].mean(axis=0) - hips)
    return observed[[9, 10]], float(torso) if np.isfinite(torso) and torso >= 1 else None, hips


def _contact(wrists, boxes, torso):
    visible = wrists[np.isfinite(wrists).all(axis=1)]
    if not len(visible) or not len(boxes):
        return False
    return bool(np.any(clearance(visible[:, None, :], np.asarray(boxes)[None, :, :], torso) <= CONTACT))


def _variants(observed_wrists, true_wrists, cargo, target):
    return {
        "observed": (observed_wrists, cargo),
        "true_object": (observed_wrists, [target]),
        "true_wrist": (true_wrists, cargo),
        "both": (true_wrists, [target]),
    }


def _audit_row(row, frame, selection, actor_links):
    event_id = str(row["event_id"])
    person_box = _coordinates(row.get("person_box"), 4, "author person")
    object_box = _coordinates(row.get("object_box"), 4, "author object")
    author_wrists = [_wrist_label(row, side) for side in SIDES]
    annotations = np.stack([w if w is not None else np.full(2, np.nan) for w in author_wrists])
    person, actor_iou = _choose_actor(frame, row, person_box, selection, actor_links)
    observed, torso, hips = _pose(person)
    cargo = [] if frame is None else [
        _coordinates(box, 4, "detected cargo") for box in frame.get("cargo_boxes", ())
    ]
    overlaps = ([] if object_box is None or frame is None
                else [float(box_iou(box, object_box)) for box in cargo])
    best_iou = None if object_box is None or frame is None else max(overlaps, default=0.)
    height = None if person_box is None else float(person_box[3] - person_box[1])
    wrist_results = {}
    for side, truth, predicted in zip(SIDES, author_wrists, observed, strict=True):
        error = (float(np.linalg.norm(truth - predicted))
                 if truth is not None and np.isfinite(predicted).all() else None)
        wrist_results[side] = {
            "annotation_state": _label_state(row, f"{side}_wrist", truth),
            "annotation_role": row.get(f"{side}_wrist_role"),
            "pixel_error": error,
            "person_height_fraction_error": None if error is None or height is None else error / height,
        }

    # Evaluate exactly the annotated anatomical side(s) in every variant.
    # Missing detector cues remain missing while the paired denominator stays fixed.
    observed[np.isnan(annotations).any(axis=1)] = np.nan
    actor_track = None if person is None else person.get("track_id")
    contact, evidence, observed_target_contact = None, None, None
    if frame is None:
        exclusion = "observation_frame_missing"
    elif object_box is None:
        exclusion = "object_annotation_unavailable"
    elif all(wrist is None for wrist in author_wrists):
        exclusion = "both_wrist_annotations_unavailable"
    elif row.get("oracle_eligible") is False:
        exclusion = "annotator_marked_oracle_ineligible"
    elif torso is None:
        exclusion = "observed_torso_unavailable"
    else:
        exclusion = None
        variants = _variants(observed, annotations, cargo, object_box)
        contact = {name: _contact(wrists, boxes, torso) for name, (wrists, boxes) in variants.items()}
        localized = [box for box, iou in zip(cargo, overlaps, strict=True) if iou >= OBJECT_IOU[0]]
        observed_target_contact = _contact(observed, localized, torso)
        if actor_track is not None or selection == "linked":
            evidence = {
                "variants": variants, "torso": torso, "hips": hips,
                "actor_track_id": actor_track, "object_id": row.get("object_id"),
            }
    return {
        "video_id": row["video_id"], "event_id": event_id, "person_id": str(row["person_id"]),
        "tick": index(row["tick"]), "observation_frame_available": frame is not None,
        "actor_selected": person is not None, "actor_track_id": actor_track, "actor_iou": actor_iou,
        "author_person_height_px": height, "observed_torso_px": torso,
        "object_annotation_state": _label_state(row, "object", object_box),
        "observed_cargo_count": None if frame is None else len(cargo),
        "best_cargo_iou": best_iou, "wrists": wrist_results,
        "observed_contact_for_iou_0.30_cargo": observed_target_contact,
        "contact": contact, "contact_excluded_by": exclusion,
    }, evidence


def _distribution(values):
    return {
        "n": len(values),
        "mean": float(np.mean(values)) if values else None,
        "median": float(np.median(values)) if values else None,
        "p90": float(np.percentile(values, 90)) if values else None,
    }


def _rates(hits, denominator):
    return {key: n / denominator if denominator else None for key, n in hits.items()}


def _summarize(rows):
    visible_cargo = [row for row in rows if row["object_annotation_state"] in {
        "visible", "complete_visible_bounds",
    }]
    partial_cargo = [row for row in rows if row["object_annotation_state"] == "partial_visible_bounds"]
    best = [row["best_cargo_iou"] for row in visible_cargo if row["best_cargo_iou"] is not None]
    fragment_best = [row["best_cargo_iou"] for row in partial_cargo if row["best_cargo_iou"] is not None]
    cargo_hits = {f"{threshold:.2f}": sum(iou >= threshold for iou in best) for threshold in OBJECT_IOU}
    fragment_hits = {f"{threshold:.2f}": sum(iou >= threshold for iou in fragment_best)
                     for threshold in OBJECT_IOU}
    wrists = {}
    for side in SIDES:
        labels = [row["wrists"][side] for row in rows]
        visible = [row for row in rows if row["wrists"][side]["annotation_state"] == "visible"]
        evaluated = [row for row in visible if row["observation_frame_available"]]
        height_rows = [row for row in evaluated if row["author_person_height_px"] is not None]
        fractions = [w["person_height_fraction_error"] for w in labels
                     if w["person_height_fraction_error"] is not None]
        errors = [w["pixel_error"] for w in labels if w["pixel_error"] is not None]
        hits = {f"{threshold:.2f}": sum(value <= threshold for value in fractions)
                for threshold in PCK_THRESHOLDS}
        wrists[side] = {
            "annotation_states": dict(Counter(w["annotation_state"] for w in labels)),
            "annotation_visible": len(visible), "evaluated_visible": len(evaluated),
            "unavailable_observation_frames": len(visible) - len(evaluated),
            "evaluated_visible_without_actor": sum(not row["actor_selected"] for row in evaluated),
            "prediction_measured": len(errors), "pck_denominator": len(height_rows),
            "pck_measured_denominator": len(fractions), "pck_hits": hits,
            "pck": _rates(hits, len(height_rows)), "pck_on_measured": _rates(hits, len(fractions)),
            "pixel_error": _distribution(errors),
        }
    paired = [row for row in rows if row["contact"] is not None]
    positives = {name: sum(row["contact"][name] for row in paired) for name in VARIANTS}
    changes = {}
    for name in VARIANTS[1:]:
        changes[name] = {
            "gained": sum(not row["contact"]["observed"] and row["contact"][name] for row in paired),
            "lost": sum(row["contact"]["observed"] and not row["contact"][name] for row in paired),
        }
    return {
        "annotated_rows": len(rows),
        "observation_frames_missing": sum(not row["observation_frame_available"] for row in rows),
        "actor_selected_rows": sum(row["actor_selected"] for row in rows),
        "cargo": {
            "annotation_states": dict(Counter(row["object_annotation_state"] for row in rows)),
            "annotation_visible": len(visible_cargo), "evaluated_visible": len(best),
            "unavailable_observation_frames": len(visible_cargo) - len(best),
            "missing_detections_on_evaluated_visible": sum(row["observed_cargo_count"] == 0
                                                           for row in visible_cargo),
            "iou_hits": cargo_hits, "iou_recall": _rates(cargo_hits, len(best)),
            "best_iou": _distribution(best),
            "partial_visible_fragment_overlap_diagnostic": {
                "annotation_visible": len(partial_cargo), "evaluated_visible": len(fragment_best),
                "iou_hits": fragment_hits, "iou_fraction": _rates(fragment_hits, len(fragment_best)),
                "best_iou": _distribution(fragment_best),
            },
        },
        "wrists": wrists,
        "contact": {
            "paired_rows": len(paired), "positive": positives, "positive_fraction": _rates(positives, len(paired)),
            "observed_to_oracle_changes": changes,
            "pair_patterns_observed_object_wrist_both": dict(Counter(
                "".join(str(int(row["contact"][name])) for name in VARIANTS) for row in paired)),
            "observed_contact_without_iou_0.30": sum(
                row["contact"]["observed"] and row["best_cargo_iou"] < OBJECT_IOU[0] for row in paired),
            "observed_contact_for_iou_0.30_cargo": sum(row["observed_contact_for_iou_0.30_cargo"]
                                                      for row in paired),
            "excluded_by": dict(Counter(row["contact_excluded_by"] for row in rows if row["contact"] is None)),
        },
    }


def _replay(case):
    segments = []
    for row, evidence in sorted(case, key=lambda pair: pair[0]["tick"]):
        if evidence is None:
            continue
        tick = row["tick"]
        if segments:
            previous_tick, previous = segments[-1][-1]
            continuous = (tick == previous_tick + 1
                          and previous["actor_track_id"] == evidence["actor_track_id"]
                          and previous["object_id"] == evidence["object_id"])
            if continuous:
                segments[-1].append((tick, evidence))
                continue
        segments.append([(tick, evidence)])
    runs = []
    for segment in segments:
        if len(segment) < MIN_REPLAY_TICKS:
            continue
        ticks, data = zip(*segment, strict=True)
        torsos = np.array([item["torso"] for item in data])
        hips = np.stack([item["hips"] for item in data])
        results = {}
        for name in VARIANTS:
            wrists, boxes = zip(*(item["variants"][name] for item in data), strict=True)
            signal = motion_evidence(boxes, np.stack(wrists), torsos, hips)
            results[name] = {f"{key}_ticks": int(value.sum()) for key, value in signal.items()}
        runs.append({"ticks": list(ticks), "variants": results})
    return {"minimum_contiguous_ticks": MIN_REPLAY_TICKS, "runs": runs,
            "insufficient_runs": sum(len(segment) < MIN_REPLAY_TICKS for segment in segments)}


def audit_observations(annotations, observations, *, actor_selection="linked", actor_links=None):
    """Audit native-pixel truth against frozen frame observations.

    Observations are keyed by (video_id, tick). Each row has native cargo_boxes
    plus people with box, COCO-17 keypoints/confidences, and a linked person_id
    or track_id. With actor_links, keys are (video_id, reference_event_id) and
    values are frozen tracker IDs. The IoU-only mode ignores these links.
    """
    if actor_selection not in {"linked", "iou_diagnostic"}:
        raise ValueError("Choose linked or iou_diagnostic actor selection")
    rows = []
    cases = defaultdict(list)
    visited = set()
    for row in _annotation_rows(annotations):
        tick = index(row["tick"])
        video = row["video_id"]
        person_id = row["person_id"]
        if tick < 0 or not video or row["event_id"] is None or person_id is None:
            raise ValueError("Annotation requires a video, nonnegative tick, case ID and actor ID")
        key = (video, str(row["event_id"]), str(person_id))
        if (*key, tick) in visited:
            raise ValueError(f"Duplicate annotation tick {tick} in {key}")
        visited.add((*key, tick))
        frame = observations.get((video, tick))
        if frame is not None:
            native = row.get("native_frame_idx", row.get("source_frame", row.get("frame_index")))
            if native is not None and "source_frame" in frame and int(native) != frame["source_frame"]:
                raise ValueError(f"Annotation and observed native frame differ at {video}:{tick}")
        scored, evidence = _audit_row(row, frame, actor_selection, actor_links)
        rows.append(scored)
        cases[key].append((scored, evidence))
    return {
        "actor_selection": actor_selection,
        "protocol": {
            "actor_box_iou": ACTOR_IOU, "cargo_box_iou": list(OBJECT_IOU),
            "wrist_pck_author_height_fractions": list(PCK_THRESHOLDS),
            "minimum_pose_confidence": POSE_CONFIDENCE, "paired_contact_torso_threshold": CONTACT,
            "minimum_contiguous_replay_ticks": MIN_REPLAY_TICKS,
            "paired_contact": "Same observed RTMPose torso and author-visible anatomical wrist sides in all four variants.",
            "cargo": ("Maximum IoU and observed contact use all frozen native proposals. "
                      "Partial visible object bounds are excluded from full-object IoU "
                      "and reported separately as visible-fragment overlap."),
            "oracle_eligible": "Explicit annotation ineligibility excludes the row from paired contact and replay.",
            "pck": "Denominator is evaluated visible wrist labels with author height. Missing actor/wrist predictions are misses.",
            "replay": "Local evidence replay on contiguous paired annotations using observed hips/torso and frozen motion_evidence. No event classification, interpolation, or motion across gaps.",
        },
        "totals": _summarize(rows),
        "cases": [
            {"video_id": video, "event_id": event, "person_id": person, **_summarize([row for row, _ in case]),
             "contiguous_replay": _replay(case)}
            for (video, event, person), case in sorted(cases.items())
        ],
        "rows": rows,
    }


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _frozen_links(path):
    artifact = json.loads(path.read_text())
    return {
        (video, str(event["event_id"])): str(event["best_track_id"])
        for video, item in artifact["identity_coverage"]["per_video"].items()
        for event in item["events"] if event["best_track_id"] is not None and event["best_track_ticks"] > 0
    }


def _verify_rgb(video_path, profile, expected_sha, expected_frames):
    import cv2

    cv2.setNumThreads(1)
    actual_sha = _sha(video_path)
    if {actual_sha} != expected_sha or profile.get("rgb_sha256", actual_sha) != actual_sha:
        raise ValueError(f"Annotation, native inference and RGB file disagree for {video_path}")
    if not expected_frames:
        return actual_sha, 0
    capture = cv2.VideoCapture(str(video_path))
    try:
        if (not capture.isOpened()
                or [int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
                != profile["native_size"]
                or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != profile["source_frames"]):
            raise ValueError(f"RGB clock/geometry metadata differ for {video_path}")
        for i in range(max(expected_frames) + 1):
            if not capture.grab():
                raise ValueError(f"Cannot reach RGB frame {i} of {video_path}")
            if i not in expected_frames:
                continue
            ok, frame = capture.retrieve()
            if not ok or sha256(np.ascontiguousarray(frame).tobytes()).hexdigest() != expected_frames[i]:
                raise ValueError(f"Annotated BGR frame hash differs at {video_path}:{i}")
    finally:
        capture.release()
    return actual_sha, len(expected_frames)


def _load_observations(annotations, native_dirs, linked_dir, rgb_dir=None):
    import pandas as pd

    by_video = defaultdict(set)
    native_sizes = defaultdict(set)
    video_hashes = defaultdict(set)
    frame_hashes = defaultdict(dict)
    for row in _annotation_rows(annotations):
        video, tick = row["video_id"], index(row["tick"])
        by_video[video].add(tick)
        if row.get("native_size") is not None:
            native_sizes[video].add(tuple(row["native_size"]))
        if row.get("source_mp4_sha256") is not None:
            video_hashes[video].add(row["source_mp4_sha256"])
        if row.get("source_frame_bgr_sha256") is not None:
            i = index(row.get("frame_index", tick))
            checksum = row["source_frame_bgr_sha256"]
            if i in frame_hashes[video] and frame_hashes[video][i] != checksum:
                raise ValueError(f"Conflicting annotated RGB hashes for {video}:{i}")
            frame_hashes[video][i] = checksum
    observed, sources = {}, {}
    for video, ticks in sorted(by_video.items()):
        if Path(video).name != video:
            raise ValueError(f"Unexpected video ID {video}")
        paths = [folder / f"{video}.parquet" for folder in native_dirs if (folder / f"{video}.parquet").is_file()]
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one native detection table for {video}, got {len(paths)}")
        path, = paths
        linked_path = linked_dir / f"{video}.json"
        linked = json.loads(linked_path.read_text())
        detections_hash = _sha(path)
        profile = linked["profile"]
        if linked["detections_sha256"] != detections_hash or profile["video_id"] != video:
            raise ValueError(f"Linked tracks and native table disagree for {video}")
        if native_sizes[video] and native_sizes[video] != {tuple(profile["native_size"])}:
            raise ValueError(f"Annotation and inference native geometry differ for {video}")
        fps = Fraction(profile["source_fps"])
        tracks = defaultdict(lambda: defaultdict(list))
        for identity, timeline in linked["tracks"].items():
            for raw_tick, xyxy in timeline.items():
                tick = int(raw_tick)
                if tick in ticks:
                    tracks[tick][tuple(xyxy)].append(identity)
        frame_columns = ["tick", "source_frame", "person_boxes", "keypoints", "confidences", "cargo_boxes"]
        table = pd.read_parquet(path, columns=frame_columns, filters=[("tick", "in", sorted(ticks))])
        for source in table.itertuples(index=False):
            key = (video, int(source.tick))
            if key in observed or int(source.source_frame) != int(Fraction(key[1], 10) * fps):
                raise ValueError(f"Duplicate or inconsistent source frame {key}")
            people = []
            detectors = zip(json.loads(source.person_boxes), json.loads(source.keypoints),
                            json.loads(source.confidences), strict=True)
            for xyxy, points, confidence in detectors:
                ids = tracks[source.tick].get(tuple(xyxy), ())
                people.append({"track_id": ids[0] if len(ids) == 1 else None,
                               "box": xyxy, "keypoints": points, "confidences": confidence})
            observed[key] = {"people": people, "cargo_boxes": json.loads(source.cargo_boxes),
                             "source_frame": int(source.source_frame)}
        sources[video] = {"native_parquet_sha256": detections_hash, "linked_sha256": _sha(linked_path),
                          "native_size": profile["native_size"], "native_fps": str(fps)}
        if rgb_dir is not None and video_hashes[video]:
            rgb_sha, witnesses = _verify_rgb(rgb_dir / f"{video}.mp4", profile, video_hashes[video],
                                             frame_hashes[video])
            sources[video].update(rgb_sha256=rgb_sha, exact_annotation_bgr_frame_hashes=witnesses)
    return observed, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, action="append", required=True)
    parser.add_argument("--linked-dir", type=Path, required=True)
    parser.add_argument("--rgb-dir", type=Path)
    parser.add_argument("--pairwise", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    links = _frozen_links(args.pairwise)
    annotations = json.loads(args.annotations.read_text())
    rgb_dir = args.rgb_dir if args.rgb_dir is not None else args.linked_dir.parent / "rgb"
    observed, sources = _load_observations(annotations, args.native_dir, args.linked_dir, rgb_dir)
    result = {
        "annotation_sha256": _sha(args.annotations), "frozen_pairwise_sha256": _sha(args.pairwise),
        "input_sources": sources,
        "linked": audit_observations(annotations, observed, actor_links=links),
        "iou_diagnostic": audit_observations(annotations, observed, actor_selection="iou_diagnostic"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial.json")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({name: result[name]["totals"] for name in ("linked", "iou_diagnostic")}, indent=2))


if __name__ == "__main__":
    main()
