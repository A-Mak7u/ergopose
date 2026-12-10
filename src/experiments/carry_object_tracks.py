"""Conservative identity association for observed cargo boxes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from operator import index

import numpy as np


def _box_array(xyxy):
    box = np.asarray(xyxy, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
        raise ValueError("Expected a finite xyxy box with positive width and height")
    return box


def crop_appearance(image, xyxy) -> np.ndarray | None:
    """Describe color and directional texture in a crop, or return None if too small.

    Use a consistent channel order across frames. Accept RGB/BGR, grayscale, or
    RGBA images in 0–255, as well as floating point images in 0–1.
    """
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.broadcast_to(image[..., None], (*image.shape, 3))
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("Expected a grayscale or color image")
    x1, y1, x2, y2 = _box_array(xyxy)
    height, width = image.shape[:2]
    left, right = np.clip([np.floor(x1), np.ceil(x2)], 0, width).astype(int)
    top, bottom = np.clip([np.floor(y1), np.ceil(y2)], 0, height).astype(int)
    if right - left < 4 or bottom - top < 4:
        return None

    # Sample a fixed grid inside the crop. Keep four color regions so a small
    # change in location does not make two differently marked boxes identical.
    x = left + ((np.arange(16) + 0.5) * (right - left) / 16).astype(int)
    y = top + ((np.arange(16) + 0.5) * (bottom - top) / 16).astype(int)
    pixels = np.asarray(image[y[:, None], x, :3], dtype=np.float32)
    if not np.isfinite(pixels).all():
        return None
    if image.dtype.kind == "f" and pixels.min() >= 0 and pixels.max() <= 1:
        pixels *= 255
    pixels = np.clip(pixels, 0, 255)
    colors = (pixels * (8 / 256)).astype(int)
    color_counts = []
    for row in (0, 8):
        for column in (0, 8):
            tile = colors[row:row + 8, column:column + 8]
            color_counts.extend(np.bincount(channel.ravel(), minlength=8)
                                for channel in tile.transpose(2, 0, 1))
    color_hist = np.concatenate(color_counts)
    gray = pixels.mean(axis=2)
    texture_hist = np.concatenate([
        np.bincount(np.digitize(np.abs(np.diff(gray, axis=axis)), [8, 24, 64]).ravel(),
                    minlength=4)
        for axis in (0, 1)
    ])
    # Square roots give a bounded histogram similarity via the dot product.
    return np.sqrt(np.concatenate([0.72 * color_hist / color_hist.sum(),
                                   0.28 * texture_hist / texture_hist.sum()]))


def _unit_feature(value):
    if value is None:
        return None
    vector = np.asarray(value, dtype=float)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("Expected a finite nonempty appearance vector or None")
    scale = float(np.max(np.abs(vector)))
    if scale == 0:
        return None
    vector = vector / scale
    return vector / np.linalg.norm(vector)


def _center(box):
    return (box[:2] + box[2:]) / 2


@dataclass
class _Track:
    identity: int
    box: np.ndarray
    feature: np.ndarray | None
    tick: int
    velocity: np.ndarray
    observations: int = 1

    def observe(self, box, feature, tick):
        speed = (_center(box) - _center(self.box)) / (tick - self.tick)
        self.velocity = speed if self.observations == 1 else 0.75 * speed + 0.25 * self.velocity
        if feature is not None:
            self.feature = (
                feature if self.feature is None else _unit_feature(0.8 * self.feature + 0.2 * feature)
            )
        self.box = box
        self.tick = tick
        self.observations += 1


def _geometry_cost(track, box, elapsed):
    last_size = track.box[2:] - track.box[:2]
    size_change = float(np.max(np.abs(np.log((box[2:] - box[:2]) / last_size))))
    if size_change > np.log(1.8):
        return None
    scale = np.linalg.norm(last_size)
    displacement = _center(box) - _center(track.box)
    expected = track.velocity * elapsed
    residual = np.linalg.norm(displacement - expected) / scale
    stationary = track.observations >= 2 and np.linalg.norm(track.velocity) / scale < 0.05
    if stationary:
        # A new, offset detection near a stable box is not proof it moved.
        tolerance = 0.34 if elapsed > 1 else 0.42
    else:
        tolerance = 0.75 if elapsed == 1 else min(0.85, 0.55 + 0.06 * (elapsed - 1))
        if elapsed > 1 and np.dot(displacement, expected) < 0.35 * np.dot(expected, expected):
            return None
    if residual > tolerance:
        return None
    return float(residual + 0.25 * size_change)


def _match(tracks, available, detections, features, tick, metrics):
    by_track = defaultdict(list)
    by_detection = defaultdict(list)
    for track in tracks:
        elapsed = tick - track.tick
        if elapsed > 1 and track.observations < 2:
            continue
        for i in available:
            geometry = _geometry_cost(track, detections[i], elapsed)
            if geometry is None:
                continue
            feature = features[i]
            distance = (None if track.feature is None or feature is None
                        else max(0.0, 1.0 - float(track.feature @ feature)))
            if elapsed > 1 and (distance is None or distance > 0.18):
                metrics["rejected_gap_appearances"] += 1
                continue
            if distance is not None and distance > 0.34:
                continue
            cost = geometry + (0.12 if distance is None else 1.25 * distance)
            by_track[track.identity].append((cost, i))
            by_detection[i].append((cost, track.identity))

    for choices in (*by_track.values(), *by_detection.values()):
        choices.sort()
    ambiguity_margin = 0.16
    ambiguous_detections = set()
    matched = {}
    for identity, choices in by_track.items():
        best_cost, detection = choices[0]
        close = [i for cost, i in choices if cost - best_cost < ambiguity_margin]
        competitors = by_detection[detection]
        if len(close) > 1 or (len(competitors) > 1
                              and competitors[1][0] - competitors[0][0] < ambiguity_margin):
            metrics["ambiguous_associations"] += 1
            ambiguous_detections.update(close)
        elif competitors[0][1] == identity:
            matched[detection] = identity
    # A different track may have accepted this proposal before another one
    # revealed a close alternative. Reserve it for a fresh ID in that case.
    accepted = {i: identity for i, identity in matched.items() if i not in ambiguous_detections}
    return accepted, ambiguous_detections


def track_detections(
    frame_boxes, frame_features=None, *, frame_indices=None, max_gap=3,
) -> tuple[list[list[tuple[int, list[float]]]], dict[str, int]]:
    """Return (tracked_frames, metrics) for boxes observed on supplied ticks.

    Each frame has (track_id, xyxy) pairs in the order of its input detections.
    Optional frame_features supplies one appearance vector or None per box.
    max_gap is the maximum elapsed tick distance between observations, so 6
    permits five intervening missing ticks. Omitted ticks are not synthesized.
    A recovered gap contributes its missing tick count to the metrics and
    never contributes any unobserved coordinates to tracked_frames.
    Metric counts include tracks started, same-ID returns, distinct IDs that
    returned, intervening missing ticks, ambiguous track decisions, and viable
    geometric return pairs rejected for missing or incompatible appearance.
    """
    max_gap = index(max_gap)
    if max_gap < 1:
        raise ValueError("max_gap must be at least one tick")
    frame_boxes = list(frame_boxes)
    ticks = (range(len(frame_boxes)) if frame_indices is None
             else [index(tick) for tick in frame_indices])
    if len(ticks) != len(frame_boxes) or any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise ValueError("Expected a strictly increasing tick for each frame")
    descriptors = [None] * len(frame_boxes) if frame_features is None else frame_features
    tracks = {}
    tracked_frames = []
    return_ids = set()
    feature_shape = None
    metrics = dict.fromkeys(("tracks_started", "gap_returns", "tracks_with_returns",
                             "missing_ticks_recovered", "ambiguous_associations",
                             "rejected_gap_appearances"), 0)
    for tick, boxes, frame_descriptors in zip(ticks, frame_boxes, descriptors, strict=True):
        detections = [_box_array(box) for box in boxes]
        features = ([None] * len(detections) if frame_descriptors is None
                    else [_unit_feature(feature) for feature in frame_descriptors])
        if len(features) != len(detections):
            raise ValueError("Expected one appearance entry per detection")
        for feature in features:
            if feature is not None:
                feature_shape = feature.shape if feature_shape is None else feature_shape
                if feature.shape != feature_shape:
                    raise ValueError("Appearance vectors must have a consistent shape")

        tracks = {identity: track for identity, track in tracks.items() if tick - track.tick <= max_gap}
        recent = [track for track in tracks.values() if tick - track.tick == 1]
        dormant = [track for track in tracks.values() if tick - track.tick > 1]
        matched, reserved = _match(recent, range(len(detections)), detections, features, tick, metrics)
        available = [i for i in range(len(detections)) if i not in matched and i not in reserved]
        recovered, _ = _match(dormant, available, detections, features, tick, metrics)
        matched.update(recovered)

        output = []
        for i, (box, feature) in enumerate(zip(detections, features, strict=True)):
            identity = matched.get(i)
            if identity is None:
                metrics["tracks_started"] += 1
                identity = metrics["tracks_started"]
                tracks[identity] = _Track(identity, box, feature, tick, np.zeros(2))
            else:
                track = tracks[identity]
                if i in recovered:
                    metrics["gap_returns"] += 1
                    metrics["missing_ticks_recovered"] += tick - track.tick - 1
                    return_ids.add(identity)
                track.observe(box, feature, tick)
            output.append((identity, box.tolist()))
        tracked_frames.append(output)
    metrics["tracks_with_returns"] = len(return_ids)
    return tracked_frames, metrics
