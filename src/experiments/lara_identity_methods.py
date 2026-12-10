"""Frozen box selector and seeded tracker from the LARa development pilot."""
import numpy as np

MAX_LOCAL_GAP = 10
MIN_AREA_SCALE, MAX_AREA_SCALE = 0.34, 2.95
MAX_LOCAL_DISTANCE = 0.70
MIN_REMOTE_SIMILARITY = 0.78
MIN_REMOTE_MARGIN = 0.10


def area(box):
    dims = np.maximum(0, box[2:] - box[:2])
    return float(np.prod(dims))


def iou(a, b):
    intersections = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    overlap = float(np.prod(intersections))
    return overlap / max(area(a) + area(b) - overlap, 1)


def center(box):
    return (box[:2] + box[2:]) / 2


def affinity(reference, hist):
    if hist is None or reference is None:
        return None
    return float(np.sqrt(reference * np.array(hist)).sum())


def largest(people):
    return max(range(len(people)), key=lambda k: area(np.asarray(people[k]["box"])), default=None)


def follow(sequence, seed_frame, seed_index):
    if seed_index is None:
        return [None] * len(sequence)
    start = sequence[seed_frame][seed_index]
    recent = np.array(start["box"])
    seed_hist = np.asarray(start["appearance"]) if start["appearance"] is not None else None
    clothing = None if seed_hist is None else seed_hist.copy()
    velocity = np.zeros(2)
    last_seen = seed_frame
    selected = [None] * len(sequence)
    selected[seed_frame] = seed_index
    for i in range(seed_frame + 1, len(sequence)):
        gap = i - last_seen
        local = gap <= MAX_LOCAL_GAP
        motion = velocity * min(gap, 4)
        predicted = recent + np.tile(motion, 2)
        expected_height = max(recent[3] - recent[1], 1.0)
        candidates = []
        for k, person in enumerate(sequence[i]):
            box = np.asarray(person["box"])
            scale = area(box) / max(area(recent), 1)
            if not MIN_AREA_SCALE <= scale <= MAX_AREA_SCALE:
                continue
            anchor_match = affinity(seed_hist, person["appearance"])
            clothing_match = affinity(clothing, person["appearance"])
            closeness = np.linalg.norm(center(box) - center(predicted)) / expected_height
            overlap = iou(box, predicted)
            if local:
                if (closeness > MAX_LOCAL_DISTANCE and overlap < 0.14) or (
                    overlap < 0.18 and anchor_match is not None and anchor_match < 0.50
                ):
                    continue
                value = 0.62 * overlap + 0.21 * max(0.0, 1 - closeness)
                value += 0.17 * (clothing_match if clothing_match is not None else 0.5)
            else:
                if anchor_match is None or anchor_match < MIN_REMOTE_SIMILARITY:
                    continue
                value = anchor_match
            candidates.append((value, k, box, anchor_match))
        candidates.sort(key=lambda row: row[0], reverse=True)
        if not candidates:
            continue
        if not local and len(candidates) > 1 and candidates[0][0] - candidates[1][0] < MIN_REMOTE_MARGIN:
            continue
        _, k, chosen, anchor_match = candidates[0]
        if local:
            velocity = .45 * velocity + .55 * (center(chosen) - center(recent)) / gap
        else:
            velocity = np.zeros(2)
        if local and clothing is not None and anchor_match is not None and anchor_match >= .78:
            clothing = .97 * clothing + .03 * np.asarray(sequence[i][k]["appearance"])
        recent = chosen
        last_seen = i
        selected[i] = k
    return selected


