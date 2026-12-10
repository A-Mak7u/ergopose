"""Compare ErgoPose detections to COMFI optical joint centers in native frames."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from occlusion_kalman import redact_frame_faces
from pose_extractors import RTMPoseTRT11Extractor, YOLOPoseExtractor

JOINTS = ("Left_Shoulder", "Right_Shoulder", "Left_Elbow", "Right_Elbow",
          "Left_Wrist", "Right_Wrist", "Left_Hip", "Right_Hip",
          "Left_Knee", "Right_Knee", "Left_Ankle", "Right_Ankle")
CONFIDENCE = 0.25
SKELETON = ((0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (0, 6),
            (1, 7), (6, 7), (6, 8), (7, 9), (8, 10), (9, 11))


@dataclass
class Camera:
    intrinsics: np.ndarray
    distortion: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def load(cls, directory, camera_id):
        prefix = f"camera_{camera_id}"
        storage = cv2.FileStorage(str(directory / f"{prefix}_intrinsics.yaml"), cv2.FILE_STORAGE_READ)
        k, d = storage.getNode("K").mat(), storage.getNode("D").mat()
        storage.release()
        ext = yaml.safe_load((directory / f"{prefix}_extrinsics.yaml").read_text())["camera_extrinsics"]
        if (ext["frame_from"], ext["frame_to"], ext["scale_factor"]) != (prefix, "world", 1.0):
            raise ValueError(f"Unexpected extrinsic convention for {prefix}: {ext}")
        world_rotation = np.array(ext["rotation_matrix"], dtype=float)
        if not np.allclose(world_rotation @ world_rotation.T, np.eye(3), atol=1e-5):
            raise ValueError(f"Invalid rotation matrix for {prefix}")
        rotation = world_rotation.T
        translation = -rotation @ np.array(ext["translation_vector"], dtype=float)
        return cls(k, d, rotation, translation)

    @property
    def matrix(self):
        return np.column_stack((self.rotation, self.translation))

    def project(self, world):
        points = np.ascontiguousarray(world.reshape(-1, 3))
        rvec = cv2.Rodrigues(self.rotation)[0]
        pixels = cv2.projectPoints(points, rvec, self.translation, self.intrinsics, self.distortion)[0]
        pixels[(points @ self.rotation.T + self.translation)[:, 2] <= 0] = np.nan
        return pixels.reshape(*world.shape[:-1], 2)

    def rays(self, points):
        return cv2.undistortPoints(
            np.ascontiguousarray(points.reshape(-1, 1, 2)), self.intrinsics, self.distortion,
        ).reshape(-1, 2)


def triangulate(first, second, xy_first, xy_second):
    xyz = np.full((*xy_first.shape[:-1], 3), np.nan)
    valid = np.isfinite(xy_first).all(axis=-1) & np.isfinite(xy_second).all(axis=-1)
    if valid.any():
        homogeneous = cv2.triangulatePoints(
            first.matrix, second.matrix, first.rays(xy_first[valid]).T, second.rays(xy_second[valid]).T,
        ).T
        with np.errstate(divide="ignore", invalid="ignore"):
            points = homogeneous[:, :3] / homogeneous[:, 3:]
        for camera in (first, second):
            points[(points @ camera.rotation.T + camera.translation)[:, 2] <= 0] = np.nan
        xyz[valid] = points
    return xyz


def angle(first, second):
    dot = np.sum(first * second, axis=-1)
    norms = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    cosine = np.divide(dot, norms, out=np.full_like(dot, np.nan), where=norms > 1e-10)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def joint_angles(joints):
    vertical = np.array([0., -1.] if joints.shape[-1] == 2 else [0., 0., 1.])
    trunk = joints[:, :2].mean(axis=1) - joints[:, 6:8].mean(axis=1)
    angles = {"trunk_tilt": angle(trunk, vertical)}
    for side, offset in (("left", 0), ("right", 1)):
        for name, (proximal, center, distal) in (("elbow", (0, 2, 4)), ("knee", (6, 8, 10))):
            a, b, c = joints[:, np.array([proximal, center, distal]) + offset].transpose(1, 0, 2)
            angles[f"{side}_{name}_flexion"] = 180 - angle(a - b, c - b)
    return angles


def metrics(errors, eligible=None):
    valid = np.isfinite(errors)
    denominator = errors.size if eligible is None else int(eligible.sum())
    if eligible is not None:
        valid &= eligible
    values = errors[valid]
    return {
        "n": int(values.size), "eligible": denominator,
        "coverage": float(values.size / denominator) if denominator else None,
        "mae": float(np.abs(values).mean()) if values.size else None,
        "rmse": float(np.sqrt(np.square(values).mean())) if values.size else None,
    }


def errors(predicted, reference):
    angles_pred, angles_ref = joint_angles(predicted), joint_angles(reference)
    return {
        "joint_distance": metrics(np.linalg.norm(predicted - reference, axis=-1), np.isfinite(reference).all(axis=-1)),
        "angles_deg": {
            name: metrics(angles_pred[name] - expected, np.isfinite(expected))
            for name, expected in angles_ref.items()
        },
    }


def pool_metrics(entries):
    n = sum(row["n"] for row in entries)
    eligible = sum(row["eligible"] for row in entries)
    active = [row for row in entries if row["n"]]
    return {
        "n": n, "eligible": eligible, "coverage": n / eligible if eligible else None,
        "mae": sum(row["n"] * row["mae"] for row in active) / n if n else None,
        "rmse": (sum(row["n"] * row["rmse"] ** 2 for row in active) / n) ** .5 if n else None,
    }


def summarize(output):
    reports = [json.loads(path.read_text()) for path in sorted(output.rglob("geometry.json"))]
    if not reports:
        raise ValueError(f"No geometry reports in {output}")
    parameters = reports[0].get("parameters")
    if any(report.get("parameters") != parameters for report in reports):
        raise ValueError(f"COMFI reports with different settings in {output}")
    groups = {"all": reports}
    for report in reports:
        trial = Path(report["trial"])
        task = trial.name
        groups.setdefault(f"task/{task}", []).append(report)
        groups.setdefault(f"participant/{trial.parent.name}", []).append(report)
    summary = {}
    for group, trials in groups.items():
        content = {
            "trials": len(trials),
            "participant_ids": sorted({Path(entry["trial"]).parent.name for entry in trials}),
            "native_frames_once_per_trial": sum(row["source_frames"] for row in trials),
        }
        for scope in ("views", "stereo"):
            content[scope] = {}
            for key in sorted({key for trial in trials for key in trial[scope]}):
                rows = [trial[scope][key] for trial in trials if key in trial[scope]]
                content[scope][key] = {
                    "trials": len(rows),
                    "joint_distance": pool_metrics([row["joint_distance"] for row in rows]),
                    "angles_deg": {
                        name: pool_metrics([row["angles_deg"][name] for row in rows])
                        for name in rows[0]["angles_deg"]
                    },
                }
        summary[group] = content
    summary["failed_trials"] = [
        json.loads(path.read_text()) for path in sorted(output.rglob("failure.json"))
        if not path.with_name("geometry.json").exists()
    ]
    (output / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    return summary


def draw_summary(summary, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = summary["all"]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True, layout="constrained")
    series = (
        ("Trunk", ("trunk_tilt",), "#326587"),
        ("Knees", ("left_knee_flexion", "right_knee_flexion"), "#603B6B"),
        ("Elbows", ("left_elbow_flexion", "right_elbow_flexion"), "#B06835"),
    )
    for axis, key, title in zip(axes, ("views", "stereo"), ("2D camera view", "3D camera pair")):
        views = report[key]
        ticks = np.arange(len(views))
        for offset, (label, angles, color) in enumerate(series):
            values = [pool_metrics([row["angles_deg"][name] for name in angles])["mae"] for row in views.values()]
            axis.bar(ticks + (offset - 1) * .24, [np.nan if v is None else v for v in values],
                     width=.22, label=label, color=color)
        axis.set_xticks(ticks, views)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.22)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Mean absolute angle error (°)")
    axes[0].legend(frameon=False)
    figure.suptitle(f"COMFI optical reference · {report['trials']} trials · {len(report['participant_ids'])} people")
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def read_timestamps(path):
    with path.open(newline="") as handle:
        entries = list(csv.DictReader(handle))
    indices = np.array([int(row["frame_index"]) for row in entries])
    stamps = np.array([row["timestamp"] for row in entries], dtype="datetime64[us]")
    if not np.array_equal(indices, np.arange(len(indices))) or (np.diff(stamps) <= np.timedelta64(0, "us")).any():
        raise ValueError(f"Non-contiguous COMFI frame indices or non-increasing timestamps: {path}")
    return stamps


def draw_overlay(path, source, people, pose, optical, observed):
    joints, confidence = observed
    frame = redact_frame_faces(source, people, observed_primary_keypoints=joints,
                               observed_primary_confidences=confidence)
    for points, color in ((optical, (40, 220, 40)), (pose, (20, 145, 255))):
        # OpenCV can clip moderate out-of-frame coordinates, but not nonfinite projections.
        visible = np.isfinite(points).all(axis=1) & (np.abs(points) < 10000).all(axis=1)
        for i, j in SKELETON:
            if visible[i] and visible[j]:
                cv2.line(frame, tuple(points[i].astype(int)), tuple(points[j].astype(int)), color, 2)
        for point in points[visible]:
            cv2.circle(frame, tuple(point.astype(int)), 4, color, -1)
    cv2.putText(frame, "Optical (green) | RTMPose (orange)", (24, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (255, 255, 255), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Could not write {path}")


def detect(video, stride, optical, yolo, rtm, overlays, batch_size):
    capture = cv2.VideoCapture(str(video))
    size = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if size != (1280, 720) or not np.isclose(capture.get(cv2.CAP_PROP_FPS), 40.0, atol=.01):
        capture.release()
        raise ValueError(f"Expected a 40 Hz 1280×720 COMFI video: {video}")
    frames = []
    prediction = np.full((len(optical), len(JOINTS), 2), np.nan)
    snapshots = {len(optical) // 4, len(optical) // 2, 3 * len(optical) // 4} if overlays else set()
    offsets, seen, detection_count = [], 0, 0

    def process_batch():
        nonlocal detection_count
        people = yolo.predict_all_batch(frames, batch_size=batch_size)
        valid = [i for i, group in enumerate(people) if group]
        boxes = [max(people[i], key=lambda person: np.prod(person[0][2:] - person[0][:2]))[0] for i in valid]
        detections = rtm.predict_on_boxes([frames[i] for i in valid], boxes)
        detection_count += len(valid)
        for i, (joints, confidences) in zip(valid, detections):
            points = joints[5:17].copy()
            points[confidences[5:17] < CONFIDENCE] = np.nan
            prediction[offsets[i]] = points
        for i, observed in zip(valid, detections):
            sample = offsets[i]
            if sample in snapshots:
                draw_overlay(overlays / f"{video.stem}-{stride * sample:05d}.jpg",
                             frames[i], people[i], prediction[sample], optical[sample], observed)
        frames.clear()
        offsets.clear()

    try:
        while capture.grab():
            if seen % stride == 0:
                success, frame = capture.retrieve()
                if not success or seen // stride >= len(optical):
                    raise ValueError(f"RGB decode/alignment failed at native frame {seen}: {video}")
                offsets.append(seen // stride)
                frames.append(frame)
                if len(frames) == batch_size:
                    process_batch()
            seen += 1
        if frames:
            process_batch()
    finally:
        capture.release()
    return prediction, seen, detection_count


def run_trial(trial, calibration, output, cameras, yolo, rtm, args, parameters):
    started = perf_counter()
    report = {
        "trial": str(trial), "views": {}, "stereo": {},
        "parameters": parameters,
    }
    table = pd.read_csv(trial / "joint_center_positions.csv")
    columns = [f"{joint}_{axis}[mm]" for joint in JOINTS for axis in "XYZ"]
    world = table[columns].to_numpy(dtype=float).reshape(-1, len(JOINTS), 3)[::args.stride] / 1000
    calibrations, timestamps, observed, projected = {}, {}, {}, {}
    for camera_id in cameras:
        camera = Camera.load(calibration, camera_id)
        base = trial / f"camera_{camera_id}"
        t = read_timestamps(base.with_name(f"{base.name}_timestamps.csv"))
        if len(t) != len(table):
            raise ValueError(f"MoCap and timestamp row counts differ for {base}")
        projection = camera.project(world)
        pixels, decoded, detected = detect(
            base.with_suffix(".mp4"), args.stride, projection, yolo, rtm,
            output if args.overlays else None, args.batch_size,
        )
        if decoded != len(table):
            raise ValueError(f"MoCap and decoded video counts differ for {base}")
        calibrations[camera_id], timestamps[camera_id] = camera, t[::args.stride]
        observed[camera_id], projected[camera_id] = pixels, projection
        in_view = (projection >= 0).all(axis=-1) & (projection < [1280, 720]).all(axis=-1)
        projection[~in_view] = np.nan
        report["views"][camera_id] = {
            "native_frames": decoded, "sampled_frames": len(timestamps[camera_id]),
            "frames_with_person": detected, "joints_in_frame": int(in_view.sum()),
            **errors(pixels, projection),
        }
    for a, b in combinations(cameras, 2):
        delta_ms = np.abs((timestamps[a] - timestamps[b]) / np.timedelta64(1, "ms"))
        synchronous = delta_ms <= args.sync_ms
        reference = world.copy()
        reference[~synchronous] = np.nan
        first, second = calibrations[a], calibrations[b]
        predicted = triangulate(first, second, observed[a], observed[b])
        roundtrip = triangulate(first, second, projected[a], projected[b])
        reference[~np.isfinite(roundtrip).all(axis=-1)] = np.nan
        report["stereo"][f"{a}-{b}"] = {
            "timestamp_gap_median_ms": float(np.median(delta_ms)),
            "timestamp_gap_p95_ms": float(np.percentile(delta_ms, 95)),
            "frames_within_limit": int(synchronous.sum()),
            "optical_projection_roundtrip_m": metrics(np.linalg.norm(roundtrip - reference, axis=-1)),
            **errors(predicted, reference),
        }
    report["seconds"] = perf_counter() - started
    report["source_frames"] = len(table)
    destination = output / "geometry.json"
    temporary = destination.with_suffix(".json.partial")
    temporary.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    temporary.replace(destination)
    print(f"{trial}: {len(table)} native frame indices, {len(cameras)} cameras in {report['seconds']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A flat pilot trial or COMFI v4-lifting directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cameras", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--sync-ms", type=float, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--yolo", default="yolo11s-pose.pt")
    parser.add_argument("--rtm", type=Path, default=Path("models/trt_engines/rtmpose_m_fp16.engine"))
    parser.add_argument("--overlays", action="store_true")
    parser.add_argument("--summary-only", action="store_true", help="Summarize existing trial reports in output")
    parser.add_argument("--figure", action="store_true", help="Write a PNG from the summary")
    args = parser.parse_args()
    if args.summary_only:
        summary = summarize(args.output)
        if args.figure:
            draw_summary(summary, args.output / "summary.png")
        return
    if min(args.stride, args.batch_size) < 1 or len(set(args.cameras)) != len(args.cameras):
        parser.error("Provide positive stride/batch size and unique cameras")
    if (args.input / "joint_center_positions.csv").is_file():
        candidates = [(args.input, args.input, args.output)]
    else:
        candidates = [
            (table.parent, table.parent.parent / "calibration", args.output / table.parent.relative_to(args.input))
            for table in sorted(args.input.glob("*/*/joint_center_positions.csv"))
        ]
    yolo = YOLOPoseExtractor(weights=args.yolo)
    rtm = RTMPoseTRT11Extractor(engine_path=args.rtm)
    weights = {}
    for name, path in (("yolo", Path(args.yolo)), ("rtm", args.rtm)):
        with path.open("rb") as stream:
            weights[name] = {"path": str(path), "sha256": file_digest(stream, "sha256").hexdigest()}
    parameters = {
        "cameras": args.cameras, "native_stride": args.stride, "batch_size": args.batch_size,
        "stereo_max_gap_ms": args.sync_ms, "joint_confidence_min": CONFIDENCE, "weights": weights,
        "position_metric_units": {"views": "px", "stereo": "m"},
    }
    complete = 0
    for trial, calibration, output in candidates:
        if any(not (trial / f"camera_{c}.mp4").is_file() for c in args.cameras):
            continue
        if any(not (trial / f"camera_{c}_timestamps.csv").is_file() for c in args.cameras):
            continue
        if any(not (calibration / f"camera_{c}_{kind}.yaml").is_file()
               for c in args.cameras for kind in ("intrinsics", "extrinsics")):
            continue
        complete += 1
        report_path = output / "geometry.json"
        if report_path.exists():
            existing = json.loads(report_path.read_text())
            if existing.get("parameters") != parameters or existing["trial"] != str(trial):
                raise ValueError(f"Settings or source differ from {report_path}; use another output directory")
            continue
        output.mkdir(parents=True, exist_ok=True)
        try:
            run_trial(trial, calibration, output, args.cameras, yolo, rtm, args, parameters)
        except (OSError, ValueError) as error:
            failure = {"trial": str(trial), "reason": str(error), "parameters": parameters}
            (output / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
            print(f"Skipped trial with invalid source or output {trial}: {error}", flush=True)
    if not complete:
        raise SystemExit("No complete COMFI trials for these cameras")
    summary = summarize(args.output)
    if args.figure:
        draw_summary(summary, args.output / "summary.png")


if __name__ == "__main__":
    main()
