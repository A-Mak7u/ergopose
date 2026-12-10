"""Associate every observed person with a video-local track ID."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from operator import index

import numpy as np

if __package__:
    from .carry_object_tracks import _box_array, _unit_feature, crop_appearance
else:
    from carry_object_tracks import _box_array, _unit_feature, crop_appearance

TORSO = [5, 6, 11, 12]
BODY = [5, 6, 11, 12, 13, 14, 15, 16]
MIN_CONFIDENCE = 0.25


def person_appearance(bgr, xyxy) -> np.ndarray | None:
    """Describe the central clothing crop below the top of the person box."""
    x1, y1, x2, y2 = _box_array(xyxy)
    width, height = x2 - x1, y2 - y1
    return crop_appearance(bgr, [
        x1 + 0.23 * width, y1 + 0.24 * height,
        x2 - 0.23 * width, y1 + 0.62 * height,
    ])


@dataclass(frozen=True)
class _Observation:
    box: np.ndarray
    anchor: np.ndarray
    body: np.ndarray
    appearance: np.ndarray | None

    @property
    def height(self):
        return self.box[3] - self.box[1]

    @property
    def width(self):
        return self.box[2] - self.box[0]


def _observation(xyxy, keypoints, confidence, feature):
    box = _box_array(xyxy)
    height = box[3] - box[1]
    center = (box[:2] + box[2:]) / 2
    anchor = np.array([center[0], box[1] + 0.43 * height])
    body = np.full((len(BODY), 2), np.nan)
    if keypoints is not None or confidence is not None:
        points = np.asarray(keypoints, dtype=float)
        scores = np.asarray(confidence, dtype=float)
        if points.shape != (17, 2) or scores.shape not in ((17,), (17, 1)):
            raise ValueError("Expected COCO-17 xy keypoints and confidence per person")
        scores = scores.reshape(17)
        visible = np.isfinite(points).all(axis=1) & np.isfinite(scores) & (scores >= MIN_CONFIDENCE)
        # Off-box joints and clusters of identical coordinates provide no
        # reliable identity evidence. Wrists are never used to build this cue.
        inside = ((points >= box[:2] - 0.15 * height) &
                  (points <= box[2:] + 0.15 * height)).all(axis=1)
        visible &= inside
        valid = visible[BODY]
        measured = points[BODY][valid]
        if len(measured) >= 2 and np.ptp(measured[:, 1]) >= 0.08 * height:
            body[valid] = (measured - center) / height
        if visible[TORSO].all() and np.ptp(points[TORSO, 1]) >= 0.08 * height:
            anchor = points[TORSO].mean(axis=0)
    return _Observation(box, anchor, body, _unit_feature(feature))


def _pose_distance(old, new):
    common = np.isfinite(old).all(axis=1) & np.isfinite(new).all(axis=1)
    count = int(common.sum())
    if count < 3:
        return None, count
    return float(np.median(np.linalg.norm(old[common] - new[common], axis=1))), count


@dataclass
class _PersonTrack:
    identity: int
    last: _Observation
    appearance: np.ndarray | None
    tick: int
    velocity: np.ndarray
    provisional: bool
    observations: int = 1

    def observe(self, observed, tick):
        speed = (observed.anchor - self.last.anchor) / (tick - self.tick)
        self.velocity = speed if self.observations == 1 else 0.75 * speed + 0.25 * self.velocity
        if observed.appearance is not None:
            if self.appearance is None:
                self.appearance = observed.appearance
            elif self.appearance @ observed.appearance >= 0.75:
                self.appearance = _unit_feature(0.85 * self.appearance + 0.15 * observed.appearance)
        self.last = observed
        self.tick = tick
        self.observations += 1
        self.provisional = False


def _candidate_cost(track, candidate, tick, stats):
    elapsed = tick - track.tick
    last = track.last
    scale_change = abs(np.log(candidate.height / last.height))
    if scale_change > np.log(2.3):
        return None
    scale = np.sqrt(last.height * candidate.height)
    expected = last.anchor + track.velocity * elapsed
    motion_error = np.linalg.norm(candidate.anchor - expected) / scale
    if motion_error > (0.55 if elapsed == 1 else min(0.72, 0.48 + 0.05 * (elapsed - 1))):
        return None

    pose, shared = _pose_distance(last.body, candidate.body)
    appearance = (None if track.appearance is None or candidate.appearance is None
                  else max(0.0, 1 - float(track.appearance @ candidate.appearance)))
    if appearance is not None and appearance > 0.42:
        if elapsed > 1:
            stats["rejected_gap_evidence"] += 1
        return None
    if elapsed > 1:
        clothing_support = appearance is not None and appearance <= 0.24
        pose_support = shared >= 4 and pose <= 0.11 and motion_error <= 0.36
        stable_history = track.observations >= 2 or (clothing_support and pose_support)
        if not stable_history or not (clothing_support or pose_support):
            stats["rejected_gap_evidence"] += 1
            return None
    width_change = min(1, abs(np.log(candidate.width / last.width)))
    return (float(motion_error + 0.31 * scale_change + 0.08 * width_change)
            + (0.06 if pose is None else 0.75 * pose)
            + (0.08 if appearance is None else 1.20 * appearance))


def _associate(tracks, available, observations, tick, stats):
    candidates_by_person = defaultdict(list)
    candidates_by_box = defaultdict(list)
    for track in tracks:
        for j in available:
            cost = _candidate_cost(track, observations[j], tick, stats)
            if cost is not None:
                candidates_by_person[track.identity].append((cost, j))
                candidates_by_box[j].append((cost, track.identity))
    for choices in (*candidates_by_person.values(), *candidates_by_box.values()):
        choices.sort()

    # Require a clear winner in both directions. A box within a close contest
    # cannot receive a different old ID in a later matching pass.
    margin = 0.09
    matches = {}
    ambiguous = set()
    for identity, choices in candidates_by_person.items():
        score, j = choices[0]
        rivals = candidates_by_box[j]
        near = [box for value, box in choices if value - score < margin]
        if len(near) > 1 or (len(rivals) > 1 and rivals[1][0] - rivals[0][0] < margin):
            ambiguous.update(near)
            stats["ambiguous_associations"] += 1
        elif rivals[0][1] == identity:
            matches[j] = identity
    return {j: identity for j, identity in matches.items() if j not in ambiguous}, ambiguous


def track_people(
    frame_boxes, frame_keypoints, frame_confidences, frame_features=None,
    *, frame_indices=None, max_gap=6,
) -> tuple[list[list[int]], dict[str, int]]:
    """Return (frame_ids, stats) in exactly the input detection order.

    IDs are positive and local to a single video call. Observed boxes and
    keypoints are read-only input. Empty frames stay empty, and no coordinates
    are returned. max_gap limits elapsed ticks, so six permits five misses.
    Optional descriptors are finite one-dimensional appearance vectors or None.
    """
    max_gap = index(max_gap)
    if max_gap < 1:
        raise ValueError("max_gap must be at least one tick")
    frame_boxes = list(frame_boxes)
    ticks = (range(len(frame_boxes)) if frame_indices is None
             else [index(tick) for tick in frame_indices])
    if len(ticks) != len(frame_boxes) or any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise ValueError("Expected a strictly increasing source tick for each frame")
    features = [None] * len(frame_boxes) if frame_features is None else frame_features
    state = {}
    frames = []
    returned = set()
    feature_shape = None
    stats = dict.fromkeys(("tracks_started", "gap_returns", "tracks_with_returns",
                           "missing_ticks_recovered", "ambiguous_associations",
                           "rejected_gap_evidence"), 0)
    for tick, boxes, points, confidence, descriptors in zip(
        ticks, frame_boxes, frame_keypoints, frame_confidences, features, strict=True,
    ):
        boxes = list(boxes)
        if descriptors is None:
            descriptors = [None] * len(boxes)
        observed = [_observation(*values) for values in zip(
            boxes, points, confidence, descriptors, strict=True,
        )]
        for person in observed:
            if person.appearance is not None:
                feature_shape = person.appearance.shape if feature_shape is None else feature_shape
                if person.appearance.shape != feature_shape:
                    raise ValueError("Appearance vectors must have a consistent shape")
        state = {i: track for i, track in state.items() if tick - track.tick <= max_gap}
        active = [tr for tr in state.values() if tick - tr.tick == 1 and not tr.provisional]
        dormant = [tr for tr in state.values() if tick - tr.tick > 1 and not tr.provisional]
        provisional = [tr for tr in state.values() if tick - tr.tick == 1 and tr.provisional]
        remaining = list(range(len(observed)))
        matches = {}
        ambiguous = set()
        for priority in (active, dormant, provisional):
            found, unresolved = _associate(priority, remaining, observed, tick, stats)
            matches.update(found)
            ambiguous.update(unresolved)
            remaining = [j for j in remaining if j not in found and j not in unresolved]

        identities = []
        for j, person in enumerate(observed):
            identity = matches.get(j)
            if identity is None:
                stats["tracks_started"] += 1
                identity = stats["tracks_started"]
                state[identity] = _PersonTrack(identity, person, person.appearance, tick,
                                               np.zeros(2), j in ambiguous)
            else:
                track = state[identity]
                missing = tick - track.tick - 1
                if missing:
                    stats["gap_returns"] += 1
                    stats["missing_ticks_recovered"] += missing
                    returned.add(identity)
                track.observe(person, tick)
            identities.append(identity)
        frames.append(identities)
    stats["tracks_with_returns"] = len(returned)
    return frames, stats
