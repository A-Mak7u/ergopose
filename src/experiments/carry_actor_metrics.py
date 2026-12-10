"""Score already-generated carry alarms on an inclusive sampled video timeline."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import chain
import json
from math import isfinite
from operator import index

import numpy as np
from scipy.optimize import linear_sum_assignment


MIN_PREDICTION_TICKS = 3
MIN_ACTOR_HITS = 2


@dataclass
class _Event:
    event_id: str
    video_id: str
    person_id: str | int | None
    start: int
    end: int
    boxes: dict

    def summary(self):
        return {
            "event_id": self.event_id, "video_id": self.video_id, "person_id": self.person_id,
            "start": self.start, "end": self.end,
        }


def _span(start, end):
    start, end = index(start), index(end)
    if not 0 <= start <= end:
        raise ValueError(f"Invalid inclusive interval: {(start, end)}")
    return start, end


def _identifier(video_id, person_id, start, end):
    return json.dumps([video_id, person_id, start, end], separators=(",", ":"), ensure_ascii=False)


def _read_events(rows, actor, references):
    events = defaultdict(list)
    event_ids = set()
    for row in rows:
        video_id = row["video_id"]
        person_id = row.get("person_id")
        if not isinstance(video_id, str) or not video_id:
            raise ValueError("Expected a nonempty string video ID")
        if person_id is not None and not isinstance(person_id, str):
            person_id = index(person_id)
        if actor and (person_id is None or person_id == ""):
            raise ValueError("Actor events require a person ID")
        start, end = _span(row["start"], row["end"])
        event_id = str(row.get("event_id", _identifier(video_id, person_id, start, end)))
        if event_id in event_ids:
            raise ValueError(f"Duplicate event ID in one input: {event_id}")
        event_ids.add(event_id)
        boxes = {}
        if actor:
            for key, values in row.get("boxes", {}).items():
                tick = int(key) if isinstance(key, str) else index(key)
                if values is None or not start <= tick <= end:
                    continue
                box = np.asarray(values, dtype=float)
                if box.shape != (4,) or not np.isfinite(box).all() or not (box[2:] > box[:2]).all():
                    raise ValueError(f"Invalid xyxy box in {event_id} at tick {tick}")
                if tick in boxes:
                    raise ValueError(f"Duplicate box tick in {event_id}: {tick}")
                boxes[tick] = box
            if references and len(boxes) < MIN_ACTOR_HITS:
                raise ValueError(f"Actor reference event {event_id} needs at least two annotated box ticks")
        events[video_id].append(_Event(event_id, video_id, person_id, start, end, boxes))
    for sequence in events.values():
        sequence.sort(key=lambda event: (event.start, event.end, event.event_id))
    return events


def _union(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def _scene_events(video_id, sequence):
    spans = _union((event.start, event.end) for event in sequence)
    return [_Event(_identifier(video_id, None, start, end), video_id, None, start, end, {})
            for start, end in spans]


def _clip_predictions(sequence, known):
    clipped, ignored = [], []
    for event in sequence:
        spans = [(event.start, event.end)] if known is None else [
            (max(start, event.start), min(end, event.end)) for start, end in known
            if start <= event.end and end >= event.start
        ]
        visible = [replace(event, start=start, end=end) for start, end in spans
                   if end - start + 1 >= MIN_PREDICTION_TICKS]
        clipped.extend(visible)
        if not visible:
            ignored.append(event.summary())
    return clipped, ignored


def _box_iou(first, second):
    overlap = np.maximum(0, np.minimum(first[2:], second[2:]) - np.maximum(first[:2], second[:2])).prod()
    return overlap / ((first[2:] - first[:2]).prod() + (second[2:] - second[:2]).prod() - overlap)


def _candidate(prediction, reference, time_iou, person_iou, require_same_person):
    if require_same_person and prediction.person_id != reference.person_id:
        return None
    start, end = max(prediction.start, reference.start), min(prediction.end, reference.end)
    union = max(prediction.end, reference.end) - min(prediction.start, reference.start) + 1
    temporal = max(0, end - start + 1) / union
    if temporal < time_iou:
        return None
    spatial = {}
    if person_iou is not None:
        author_boxes = {tick: box for tick, box in reference.boxes.items() if start <= tick <= end}
        overlaps = [_box_iou(prediction.boxes[tick], box) for tick, box in author_boxes.items()
                    if tick in prediction.boxes]
        hits = sum(bool(overlap >= person_iou) for overlap in overlaps)
        if hits < MIN_ACTOR_HITS or hits * 2 < len(author_boxes):
            return None
        spatial = {"author_box_ticks": len(author_boxes), "predicted_box_ticks": len(overlaps), "actor_iou_hits": hits}
    return {
        "video_id": prediction.video_id,
        "prediction_event_id": prediction.event_id, "reference_event_id": reference.event_id,
        "prediction_person_id": prediction.person_id, "reference_person_id": reference.person_id,
        "prediction_span": [prediction.start, prediction.end], "reference_span": [reference.start, reference.end],
        "temporal_iou": temporal, **spatial,
    }


def _match(predictions, references, time_iou, person_iou, require_same_person):
    candidates = {}
    weights = np.zeros((len(predictions), len(references)))
    # Above-threshold cardinality takes priority over summed temporal IoU.
    priority = min(weights.shape) + 1
    for i, prediction in enumerate(predictions):
        for j, reference in enumerate(references):
            match = _candidate(prediction, reference, time_iou, person_iou, require_same_person)
            if match is not None:
                candidates[i, j] = match
                weights[i, j] = priority + match["temporal_iou"]
    rows, columns = linear_sum_assignment(weights, maximize=True)
    pairs = [(i, j) for i, j in zip(rows, columns, strict=True) if (i, j) in candidates]
    matches = [candidates[pair] for pair in pairs]
    used_predictions = {i for i, _ in pairs}
    used_references = {j for _, j in pairs}
    false_predictions = [p.summary() for i, p in enumerate(predictions) if i not in used_predictions]
    missed_references = [r.summary() for j, r in enumerate(references) if j not in used_references]
    return matches, false_predictions, missed_references


def _counts(tp, fp, fn, labeled_ticks, fps):
    return {
        "tp": tp, "fp": fp, "fn": fn, "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "labeled_ticks": labeled_ticks,
        "fp_per_labeled_minute": 60 * fps * fp / labeled_ticks if labeled_ticks else None,
    }


def _score(predictions, references, time_iou, person_iou, known_intervals, fps, require_same_person=False):
    if not 0 < time_iou <= 1 or (person_iou is not None and not 0 < person_iou <= 1):
        raise ValueError("IoU thresholds must be greater than zero and at most one")
    if not isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be positive and finite")
    actor = person_iou is not None
    predictions = _read_events(predictions, actor=actor, references=False)
    references = _read_events(references, actor=actor, references=True)
    videos = predictions.keys() | references.keys()
    if known_intervals is not None:
        absent = videos - known_intervals.keys()
        if absent:
            raise ValueError(f"Missing known timeline for videos: {sorted(absent)}")
        videos.update(known_intervals)
    matched, false_positives, false_negatives, ignored = [], [], [], []
    per_video = {}
    for video_id in sorted(videos):
        proposed = predictions.get(video_id, [])
        gold = references.get(video_id, [])
        known = None if known_intervals is None else _union(_span(*span) for span in known_intervals[video_id])
        if known is not None and any(not any(start <= event.start <= event.end <= end for start, end in known)
                                     for event in gold):
            raise ValueError(f"Reference event extends outside the known timeline in {video_id}")
        if not actor:
            proposed = _scene_events(video_id, proposed)
            gold = _scene_events(video_id, gold)
        proposed, excluded = _clip_predictions(proposed, known)
        pairs, fp, fn = _match(proposed, gold, time_iou, person_iou, require_same_person)
        labeled_ticks = None if known is None else sum(end - start + 1 for start, end in known)
        per_video[video_id] = _counts(len(pairs), len(fp), len(fn), labeled_ticks, fps)
        matched.extend(pairs)
        false_positives.extend(fp)
        false_negatives.extend(fn)
        ignored.extend(excluded)
    total_ticks = None if known_intervals is None else sum(row["labeled_ticks"] for row in per_video.values())
    return {
        **_counts(len(matched), len(false_positives), len(false_negatives), total_ticks, fps),
        "mode": "actor" if actor else "scene", "time_iou": time_iou, "person_iou": person_iou, "fps": fps,
        "matches": matched,
        "matched_reference_ids": sorted(row["reference_event_id"] for row in matched),
        "unmatched_prediction_events": false_positives, "unmatched_reference_events": false_negatives,
        "ignored_prediction_events": ignored, "per_video": per_video,
    }


def score_actor_events(predictions, references, *, time_iou, person_iou=.50, known_intervals=None, fps=10,
                       require_same_person=False):
    """Score proposals with independent video-local person tracks and pixel xyxy boxes.

    Each row has video_id, person_id, inclusive start and end, boxes keyed by
    nominal tick, and an optional event_id unique within its input. Predicted
    and author person ID namespaces may differ unless require_same_person is set.
    A candidate needs two spatial
    IoU hits and hits on at least half of author box ticks in the temporal
    intersection. Missing prediction boxes on those ticks count as misses.

    Use the optional mapping of video IDs to inclusive known intervals to
    score only those ticks and compute false positives per labeled camera
    minute. Split alarms at unknown gaps and retain runs of at least 3 ticks.
    Author events must lie inside the known spans and have at least two boxes
    in their respective events. With scene-only data use score_scene_events.
    """
    if person_iou is None:
        raise ValueError("Actor scoring requires a person IoU threshold")
    return _score(predictions, references, time_iou, person_iou, known_intervals, fps, require_same_person)


def score_scene_events(predictions, references, *, time_iou, known_intervals=None, fps=10):
    """Union actor events on each camera timeline and score only temporal IoU."""
    return _score(predictions, references, time_iou, None, known_intervals, fps)


def compare_actor_results(before, after):
    """Return exact recovered, lost, and retained IDs under the same protocol."""
    def reference_ids(result):
        return set(chain(result["matched_reference_ids"],
                         (row["event_id"] for row in result["unmatched_reference_events"])))

    if before["mode"] != "actor" or after["mode"] != "actor" or any(
        before[key] != after[key] for key in ("time_iou", "person_iou", "fps", "labeled_ticks")
    ) or reference_ids(before) != reference_ids(after):
        raise ValueError("Actor-result comparison requires the same protocol and reference IDs")
    old = set(before["matched_reference_ids"])
    new = set(after["matched_reference_ids"])
    return {
        "recovered_reference_ids": sorted(new - old),
        "lost_reference_ids": sorted(old - new),
        "retained_reference_ids": sorted(old & new),
    }
