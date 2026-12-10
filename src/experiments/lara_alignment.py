"""Audit LARa RGB/OMoCap synchronization using fixed-camera projection.

Estimate a constant frame offset and a camera projection in the first window.
Reuse that projection to assess offset ambiguity and transfer on later,
disjoint windows. The output is an alignment diagnostic, with no label join.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 10
VICON_HZ = 200
FIT_WINDOW = (15, 45)
CHECK_WINDOWS = ((47, 64), (66, 100))
SEARCH = np.arange(-150, 151)
COCO = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
VICON = ("L_Humerus", "R_Humerus", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
         "L_Femur", "R_Femur", "L_Tibia", "R_Tibia", "L_Foot", "R_Foot")


def read_mocap(path):
    with path.open(newline="") as source:
        rows = csv.reader(source)
        _, rate_row, segments, columns, units = (next(rows) for _ in range(5))
    rate = int(rate_row[0])
    if rate != VICON_HZ:
        raise ValueError(f"Unexpected sampling rate in {path}: {rate}")
    starts = {name.split(":")[-1]: i for i, name in enumerate(segments) if ":" in name}
    groups = [[starts[name] + k for k in (3, 4, 5)] for name in VICON]
    for group in groups:
        if [columns[k] for k in group] != ["TX", "TY", "TZ"] or any(units[k] != "mm" for k in group):
            raise ValueError(f"Unexpected position columns in {path}")
    offsets = [k for group in groups for k in group]
    data = pd.read_csv(path, header=None, skiprows=5, usecols=offsets, low_memory=False)
    data = data[offsets].apply(pd.to_numeric, errors="coerce").to_numpy().reshape(-1, len(COCO), 3)
    return data


def read_labels(path, count):
    labels = pd.read_csv(path)
    if len(labels) != count or "Synchronization" not in labels:
        raise ValueError(f"Missing sample correspondence in {path}")
    sync = labels["Synchronization"].to_numpy()
    if not np.isin(sync, [0, 1]).all():
        raise ValueError(f"Nonbinary synchronization column in {path}")
    edges = np.flatnonzero(np.diff(np.r_[0, sync, 0]))
    return [[float(start / VICON_HZ), float(stop / VICON_HZ)] for start, stop in edges.reshape(-1, 2)]


def observations(data, window):
    period = data[data["frame_idx"].between(window[0]*FPS, window[1]*FPS, inclusive="left")]
    if period.empty:
        return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty((0, 2)), np.empty(0)
    image = np.asarray([json.loads(value) for value in period["kpts_rtmpose"]])[:, COCO]
    conf = np.asarray([json.loads(value) for value in period["confs_rtmpose"]])[:, COCO]
    box = np.asarray([json.loads(value) for value in period["person_box"]])
    frame_index = period["frame_idx"].to_numpy()
    height = box[:, 3] - box[:, 1]
    frame, joint = np.where((conf >= .45) & np.isfinite(image).all(axis=2) & (height[:, None] > 0))
    return frame_index[frame], joint, image[frame, joint], height[frame]


def correspondences(mocap, obs, lag):
    times, joints, xy, height = obs
    source = times + lag
    valid = (source >= 0) & (source < len(mocap))
    xyz = mocap[source[valid], joints[valid]]
    finite = np.isfinite(xyz).all(axis=1)
    return xyz[finite], xy[valid][finite], height[valid][finite], times[valid][finite]


def design_matrix(xyz, xy):
    world = np.column_stack((xyz, np.ones(len(xyz))))
    u, v = xy.T
    zeros = np.zeros_like(world)
    return np.vstack((np.hstack((world, zeros, -u[:, None] * world)),
                      np.hstack((zeros, world, -v[:, None] * world))))


def fit_projection(xyz, xy, height, model):
    midpoint = np.median(xyz, axis=0)
    world = (xyz - midpoint) / 1000.0
    image_center = np.median(xy, axis=0)
    image = (xy - image_center) / 500.0
    keep = np.arange(len(world))
    for _ in range(3):
        if model == "affine":
            basis = np.column_stack((world[keep], np.ones(len(keep))))
            params = np.linalg.lstsq(basis, image[keep], rcond=None)[0].T
            camera = np.vstack((params, [0, 0, 0, 1]))
        else:
            A = design_matrix(world[keep], image[keep])
            _, vectors = np.linalg.eigh(A.T @ A)
            camera = vectors[:, 0].reshape(3, 4)
        transform = (camera, midpoint, image_center)
        distances = errors(transform, xyz, xy, height)
        active = np.isfinite(distances)
        if active.sum() < 250:
            return None
        threshold = max(.05, np.quantile(distances[active], .76))
        keep = np.flatnonzero(distances <= threshold)
    return transform


def errors(transform, xyz, image, height):
    camera, midpoint, center = transform
    world = (xyz - midpoint) / 1000.0
    projection = world @ camera[:, :3].T + camera[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        predicted = projection[:, :2] / projection[:, 2:3] * 500.0 + center
    return np.linalg.norm(predicted - image, axis=1) / height


def profile_value(error):
    if len(error) < 300 or not np.isfinite(error).all():
        return float("inf")
    median, upper = np.quantile(error, [.5, .8])
    return float(.7 * median + .3 * upper)


def fit_at_lag(mocap, obs, lag, method):
    xyz, xy, height, indices = correspondences(mocap, obs, lag)
    if len(xyz) < 400 or len(np.unique(indices)) < 40:
        return None, float("inf")
    fit = fit_projection(xyz, xy, height, method)
    return (fit, profile_value(errors(fit, xyz, xy, height))) if fit else (None, float("inf"))


def validate_window(camera, mocap, obs, lag):
    values = {}
    for candidate in SEARCH:
        xyz, xy, height, _ = correspondences(mocap, obs, candidate)
        values[int(candidate)] = profile_value(errors(camera, xyz, xy, height))
    if not np.isfinite(values[lag]):
        return {"passed": False, "reason": "insufficient usable validation observations"}
    best = min(values, key=values.get)
    far = min(v for k, v in values.items() if abs(k - lag) > 5)
    xyz, xy, height, indices = correspondences(mocap, obs, lag)
    e = errors(camera, xyz, xy, height)
    x_span = float(np.median(np.ptp(xyz, axis=0)))
    # Reprojection and the optimum at independent timestamps must both transfer.
    median, p90 = np.quantile(e, [.5, .9])
    margin = far - values[lag]
    passed = abs(best - lag) <= 3 and margin >= .004 and median <= .13 and p90 <= .33
    return {
        "passed": bool(passed), "paired_joints": len(xy), "paired_frames": len(np.unique(indices)),
        "best_offset_s": best/FPS, "offset_delta_s": abs(best-lag)/FPS,
        "median_error_body_heights": round(float(median), 5),
        "p90_error_body_heights": round(float(p90), 5),
        "score_gap_to_offsets_over_half_a_second": round(float(margin), 5) if np.isfinite(margin) else None,
        "world_motion_extent_median_mm": round(x_span, 1),
    }


def audit_video(data, path):
    columns = read_mocap(path)
    labels_path = path.with_name(path.stem + "_labels.csv")
    markers = read_labels(labels_path, len(columns))
    mocap = columns[::VICON_HZ//FPS]
    fit_samples = observations(data, FIT_WINDOW)
    ranked = []
    for lag in SEARCH[::2]:
        _, loss = fit_at_lag(mocap, fit_samples, lag, "affine")
        if np.isfinite(loss):
            ranked.append((loss, int(lag)))
    ranked.sort()
    if not ranked:
        return {"passed": False, "reason": "insufficient calibration matches", "mocap_sync_intervals_s": markers}
    distinct = []
    for _, lag in ranked:
        if all(abs(lag - other) >= 6 for other in distinct):
            distinct.append(lag)
        if len(distinct) == 6:
            break
    candidates = sorted({offset for near in distinct for offset in range(near-3, near+4) if offset in SEARCH})
    fit_methods = []
    for lag in candidates:
        for method in ("affine", "projective"):
            params, loss = fit_at_lag(mocap, fit_samples, lag, method)
            if params is not None and np.isfinite(loss):
                fit_methods.append((loss, lag, method, params))
    loss, lag, method, camera = min(fit_methods, key=lambda entry: entry[0])
    checks = [validate_window(camera, mocap, observations(data, w), lag) for w in CHECK_WINDOWS]
    return {
        "passed": all(ch["passed"] for ch in checks), "mocap_samples": len(columns),
        "fit_method": method, "fit_score": round(float(loss), 5), "fit_offset_s": lag/FPS,
        "mocap_sync_intervals_s": markers,
        "rgb_sync_intervals_implied_s": [[round(t-lag/FPS, 3) for t in interval] for interval in markers],
        "validation_windows": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mocap", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--video-list", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    selected = json.loads(args.video_list.read_text())
    data = pd.read_parquet(args.rgb, columns=["video_id","split","frame_idx","kpts_rtmpose","confs_rtmpose","person_box"])
    data = data[data["video_id"].isin(selected)]
    if set(selected) != set(data["video_id"]) or data["split"].eq("test").any():
        raise ValueError("The diagnostic only accepts explicitly selected development videos")
    result = {
        "protocol": {
            "fit_window_s": FIT_WINDOW, "independent_check_windows_s": CHECK_WINDOWS,
            "offset_convention": "OMoCap time = RGB time + offset; search -15 to +15 s",
            "thresholds": "Both check windows require best lag within 0.3 s of fit, gap >= .004 over alternatives > 0.5 s away, median <= .13 and p90 <= .33 2D box heights.",
            "fit": "Robust affine or normalized projective fit using 12 3D joints and confidence-filtered raw RTMPose keypoints. Camera and offset fitted only in the first window.",
            "scope": "Geometric diagnostic on development data. Source synchronization labels show candidate calibration intervals, with RGB visual confirmation separate.",
        },
        "videos": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for video, subset in data.groupby("video_id", sort=True):
        score = audit_video(subset.sort_values("frame_idx"), args.mocap / f"{video}.csv")
        result["videos"][video] = score
        result["summary"] = {"processed": len(result["videos"]), "passed": sum(r["passed"] for r in result["videos"].values())}
        temp = args.out.with_suffix(".json.tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temp.replace(args.out)
        print(video, score, flush=True)


if __name__ == "__main__":
    main()
