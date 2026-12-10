"""Score-blind controlled dropout audit on MINDSEYE2015 publisher object tracks."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import cv2
import numpy as np

from carry_object_tracks import crop_appearance, track_detections

GAPS = (1, 3, 5, 6)
SETUP_TICKS = 4
MAX_GAP_TICKS = 6
PER_STRATUM = 6
MOTION_CUTOFF = 0.20
SEED = "mind-publisher-controlled-dropout-v1"
OUTCOMES = ("correct_same_id", "new_id", "switch", "older_focal_fragment")


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def probe(video):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(video),
    ])
    stream, = json.loads(output)["streams"]
    return stream


def native_pixels(video, frame, fps):
    timestamp = Fraction(frame, fps)
    seek = max(0., float(timestamp) - 0.0002)
    run = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "info", "-threads", "1", "-filter_threads", "1",
        "-ss", f"{seek:.6f}", "-copyts", "-i", str(video), "-map", "0:v:0",
        "-vf", "showinfo", "-frames:v", "1", "-an", "-pix_fmt", "yuv420p",
        "-f", "rawvideo", "pipe:1",
    ], capture_output=True, check=True, timeout=20)
    log = run.stderr.decode()
    base = re.search(r"config in time_base:\s*(\d+/\d+)", log)
    value = re.search(r"\bn:\s*0\s+pts:\s*(-?\d+)", log)
    if base is None or value is None or int(value[1]) * Fraction(base[1]) != timestamp:
        raise ValueError(f"Could not verify exact source frame {frame} of {video}")
    if len(run.stdout) != 640 * 360 * 3 // 2:
        raise ValueError(f"Unexpected decoded geometry in {video}")
    return sha256(run.stdout).hexdigest()


def verify_media(avi, mp4):
    original, nominal = probe(avi), probe(mp4)
    for stream in (original, nominal):
        if (stream["width"], stream["height"]) != (640, 360):
            raise ValueError(f"Unexpected publisher geometry for {avi.stem}")
    native_count, count = int(original["nb_frames"]), int(nominal["nb_frames"])
    if (original["avg_frame_rate"], nominal["avg_frame_rate"]) != ("20/1", "10/1") or count != (native_count+1)//2:
        raise ValueError(f"Unexpected native-to-nominal cadence for {avi.stem}")
    witnesses = []
    for tick in (count//5, 2*count//5, 4*count//5):
        old = native_pixels(avi, 2*tick, 20)
        new = native_pixels(mp4, tick, 10)
        if old != new:
            raise ValueError(f"Raw decoded samples disagree for {avi.stem} at tick {tick}")
        witnesses.append({"nominal_tick": tick, "native_frame": 2*tick, "yuv420p_sha256": old})
    return native_count, count, witnesses


def load_objects(path, archive, native_count, count):
    contents = path.read_bytes()
    inside = archive.read(f"GroundTruth/Objects/{path.name}")
    if contents != inside:
        raise ValueError(f"Extracted annotations differ from publisher archive: {path}")
    frames = [{} for _ in range(count)]
    seen = set()
    for fields in csv.reader(contents.decode("utf-8-sig").splitlines()):
        if not fields:
            continue
        native, identity, x, y, width, height = map(int, fields)
        if (not 0 <= native < native_count or width <= 0 or height <= 0
                or x >= 640 or y >= 360 or x+width <= 0 or y+height <= 0):
            raise ValueError(f"Invalid author frame or object geometry in {path}: {fields}")
        if (native, identity) in seen:
            raise ValueError(f"Duplicate native author ID in {path}: {fields}")
        seen.add((native, identity))
        if native % 2 == 0:
            frames[native//2][identity] = (x, y, x+width, y+height)
    return frames, len(seen), sha256(contents).hexdigest()


def natural_annotation_gaps(video, frames):
    timeline = defaultdict(list)
    for tick, objects in enumerate(frames):
        for identity in objects:
            timeline[identity].append(tick)
    return [
        {"video_id": video, "author_id": identity, "before_tick": left, "return_tick": right,
         "annotation_missing_ticks": right-left-1}
        for identity, ticks in sorted(timeline.items())
        for left, right in zip(ticks, ticks[1:]) if right-left > 1
    ], len(timeline)


def stratum_key(trial):
    return (trial["missing_ticks"], trial["other_objects_at_return"] > 0,
            trial["displacement_scales"] >= MOTION_CUTOFF)


def select_trials(video, frames):
    candidates = defaultdict(list)
    for gap in GAPS:
        for before in range(SETUP_TICKS-1, len(frames)-gap-1):
            start, end = before-SETUP_TICKS+1, before+gap+1
            stable = set(frames[before])
            for tick in range(start, end+1):
                stable.intersection_update(frames[tick])
            for identity in sorted(stable):
                initial = np.array(frames[before][identity], dtype=float)
                last = np.array(frames[end][identity], dtype=float)
                scale = np.linalg.norm(initial[2:]-initial[:2])
                shift = np.linalg.norm((last[:2]+last[2:]-initial[:2]-initial[2:])/2)
                entry = {
                    "video_id": video, "author_id": identity, "setup_start_tick": start,
                    "before_tick": before, "return_tick": end, "missing_ticks": gap,
                    "other_objects_at_return": len(frames[end])-1,
                    "other_objects_during_mask": max(len(frames[t])-1 for t in range(before+1,end)),
                    "displacement_scales": round(float(shift/scale), 6),
                }
                key = sha256(f"{SEED}:{video}:{gap}:{identity}:{before}".encode()).hexdigest()
                candidates[stratum_key(entry)].append((key, entry))
    selected = []
    for _, rows in sorted(candidates.items()):
        spans = []
        for _, entry in sorted(rows, key=lambda pair: pair[0]):
            start, end = entry["setup_start_tick"], entry["return_tick"]
            if any(a <= end and start <= b for a, b in spans):
                continue
            selected.append(entry)
            spans.append((start, end))
            if len(spans) == PER_STRATUM:
                break
    totals = {f"{gap}:{int(distractors)}:{int(moving)}": len(rows)
              for (gap, distractors, moving), rows in sorted(candidates.items())}
    return selected, totals


def decode_appearances(video, frames, trials):
    required = {tick for trial in trials
                for tick in range(trial["setup_start_tick"], trial["return_tick"]+1)}
    if not required:
        return {}
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) != 10:
        raise ValueError(f"Could not open the nominal video: {video}")
    by_frame = {}
    try:
        for tick in range(max(required)+1):
            ok, image = capture.read()
            if not ok or image.shape != (360, 640, 3):
                raise ValueError(f"Bad RGB frame in {video} at tick {tick}")
            if tick in required:
                by_frame[tick] = {identity: crop_appearance(image, b)
                                  for identity, b in frames[tick].items()}
    finally:
        capture.release()
    return by_frame


def track_window(trial, ground_truth, appearances, drop):
    target = trial["author_id"]
    start, before, end = (trial[k] for k in ("setup_start_tick", "before_tick", "return_tick"))
    ticks = list(range(start, end+1))
    ids = []
    boxes = []
    features = []
    for tick in ticks:
        blocked = {target} if drop and before < tick < end else set()
        current = sorted(set(ground_truth[tick])-blocked)
        ids.append(current)
        boxes.append([ground_truth[tick][i] for i in current])
        features.append([appearances[tick][i] for i in current])
    tracked, metrics = track_detections(boxes, features, frame_indices=ticks, max_gap=MAX_GAP_TICKS)
    assigned = []
    for identity, result, reference in zip(ids, tracked, boxes, strict=True):
        if [tuple(bbox) for _, bbox in result] != reference:
            raise ValueError("Tracker emitted a box that was not an input observation")
        assigned.append({author: row[0] for author, row in zip(identity, result, strict=True)})
    return assigned, metrics


def audit_trial(trial, frames, appearances):
    assigned, metrics = track_window(trial, frames, appearances, drop=True)
    baseline, _ = track_window(trial, frames, appearances, drop=False)
    target = trial["author_id"]
    setup, returned = assigned[:SETUP_TICKS], assigned[-1][target]
    initial = setup[-1][target]
    owners = defaultdict(set)
    for frame in assigned[:-1]:
        for identity, tracker_id in frame.items():
            owners[tracker_id].add(identity)
    took_incumbent = returned != initial and any(identity != target for identity in owners[returned])
    incumbent_stolen = any(tracker_id == initial and identity != target
                           for frame in assigned[SETUP_TICKS:]
                           for identity, tracker_id in frame.items())
    if took_incumbent or incumbent_stolen:
        outcome = "switch"
    elif returned == initial:
        outcome = "correct_same_id"
    elif not owners[returned]:
        outcome = "new_id"
    else:
        outcome = "older_focal_fragment"
    preceding = {obs[target] for obs in setup}
    fragment = len(preceding) > 1 or any(
        tracker_id in preceding and identity != target
        for obs in setup for identity, tracker_id in obs.items()
    )
    return {
        **trial, "outcome": outcome, "tracker_id_before": initial, "tracker_id_on_return": returned,
        "return_used_other_author_id": took_incumbent,
        "old_tracker_id_used_for_other_author_id_during_gap_or_return": incumbent_stolen,
        "setup_identity_fragmented": fragment,
        "no_dropout_same_id": baseline[SETUP_TICKS-1][target] == baseline[-1][target],
        "before_appearance_available": appearances[trial["before_tick"]][target] is not None,
        "return_appearance_available": appearances[trial["return_tick"]][target] is not None,
        "tracker_metrics": metrics,
    }


def summarize(rows):
    counts = Counter(row["outcome"] for row in rows)
    return {
        "trials": len(rows), **{outcome: counts[outcome] for outcome in OUTCOMES},
        "return_used_other_author_id": sum(row["return_used_other_author_id"] for row in rows),
        "old_tracker_id_used_for_other_author_id_during_gap_or_return": sum(
            row["old_tracker_id_used_for_other_author_id_during_gap_or_return"] for row in rows),
        "setup_identity_fragmented": sum(row["setup_identity_fragmented"] for row in rows),
        "no_dropout_same_id": sum(row["no_dropout_same_id"] for row in rows),
        "missing_either_appearance": sum(not (row["before_appearance_available"]
                                              and row["return_appearance_available"]) for row in rows),
    }


def write_json(path, value):
    temp = path.with_suffix(".json.partial")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", required=True, type=Path, help="Nominal 10 Hz MP4 directory")
    parser.add_argument("--native-videos", required=True, type=Path, help="Publisher 20 Hz AVI directory")
    parser.add_argument("--reference", required=True, type=Path, help="Directory containing ground_truth.zip")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    freeze_path = args.out.with_name("object_gap_protocol_frozen.json")
    if args.out.exists() or freeze_path.exists():
        raise FileExistsError("Choose a fresh output directory to preserve the original frozen audit")

    clips, timeline, trials, natural = {}, {}, [], []
    gt_archive = args.reference/"ground_truth.zip"
    with ZipFile(gt_archive) as publisher:
        videos = sorted(args.videos.glob("*.mp4"))
        if not videos:
            raise ValueError("No nominal videos")
        for video in videos:
            identity = video.stem
            native = args.native_videos/f"{identity}.avi"
            n, ticks, witnesses = verify_media(native, video)
            path = args.reference/"GroundTruth"/"Objects"/f"{identity}.avi.txt"
            frames, native_rows, annotation_hash = load_objects(path, publisher, n, ticks)
            selected, capacities = select_trials(identity, frames)
            holes, tracks = natural_annotation_gaps(identity, frames)
            timeline[identity] = frames
            trials.extend(selected)
            natural.extend(holes)
            clips[identity] = {
                "native_20hz_frames": n, "nominal_10hz_frames": ticks, "native_object_rows": native_rows,
                "retained_nominal_object_rows": sum(map(len, frames)), "author_object_tracks": tracks,
                "pixel_mapping_witnesses": witnesses, "object_annotation_sha256": annotation_hash,
                "native_video_sha256": digest(native), "nominal_video_sha256": digest(video),
                "eligible_by_stratum": capacities, "frozen_trials": len(selected),
            }
            print(identity, f"{ticks} ticks, {len(selected)} frozen candidates", flush=True)

    frozen = {
        "source_doi": "10.5518/9", "selection_seed": SEED,
        "ground_truth_archive_sha256": digest(gt_archive),
        "frame_mapping": "640x360 unchanged; nominal tick k uses publisher video frame index 2*k.",
        "geometry": "Publisher x,y,w,h becomes x,y,x+w,y+h in native pixels. Crops clip to image boundaries.",
        "missing_tick_counts": GAPS, "maximum_elapsed_for_tracker_return": MAX_GAP_TICKS,
        "setup_ticks": SETUP_TICKS, "max_trials_per_clip_gap_clutter_motion_stratum": PER_STRATUM,
        "motion_displacement_in_pre_gap_box_diagonals": MOTION_CUTOFF,
        "eligibility": ("One publisher ID must be continuously annotated from first setup through return. "
                        "Hash-rank candidates within clip/gap/other-object-at-return/movement strata, "
                        "keep up to six nonoverlapping windows within each stratum. Strata or gap lengths "
                        "can revisit the same source object or camera time."),
        "scope": ("Author tracks label observations only. The controlled masks remove only the focal "
                  "author ID between setup and return. All other publisher boxes remain."),
        "clips": clips, "trials": trials,
    }
    write_json(freeze_path, frozen)
    protocol_sha = digest(freeze_path)
    print(f"Frozen protocol {protocol_sha} before {len(trials)} tracker trials", flush=True)

    by_video = defaultdict(list)
    for trial in trials:
        by_video[trial["video_id"]].append(trial)
    results = []
    for video, selected in sorted(by_video.items()):
        frames = timeline[video]
        features = decode_appearances(args.videos/f"{video}.mp4", frames, selected)
        results.extend(audit_trial(trial, frames, features) for trial in selected)
        print(video, f"{len(selected)} trials evaluated", flush=True)
    assert len(results) == len(trials)

    grouped = {}
    for gap in GAPS:
        rows = [row for row in results if row["missing_ticks"] == gap]
        grouped[str(gap)] = {
            **summarize(rows),
            "without_other_box_at_return": summarize([row for row in rows if row["other_objects_at_return"] == 0]),
            "with_other_box_at_return": summarize([row for row in rows if row["other_objects_at_return"] > 0]),
            "low_displacement": summarize([row for row in rows if row["displacement_scales"] < MOTION_CUTOFF]),
            "moving": summarize([row for row in rows if row["displacement_scales"] >= MOTION_CUTOFF]),
        }
    if grouped["6"]["correct_same_id"] != 0:
        raise ValueError("The over-limit negative control unexpectedly recovered an expired ID")
    report = {
        "protocol_sha256": protocol_sha, "source_doi": frozen["source_doi"],
        "tracker_sha256": digest(Path(__file__).with_name("carry_object_tracks.py")),
        "camera_recordings": len(clips),
        "physical_recordings": len({name.rsplit("_C", 1)[0] for name in clips}),
        "native_to_nominal_identical_decoded_pixel_witnesses": sum(
            len(clip["pixel_mapping_witnesses"]) for clip in clips.values()),
        "controlled_dropout": grouped,
        "outcome_rule": ("A correct return uses the immediately pre-gap focal tracker ID, without that "
                         "ID being assigned to any other author object during the gap or return. A "
                         "switch means either such theft or the return borrowing another object's ID. "
                         "New IDs and returns to a previous focal fragment are distinct outcomes."),
        "natural_annotation_gaps": {
            "scope": ("Within-track absences bracketed by the same publisher ID on the nominal grid. "
                      "Absent annotations alone do not establish visual occlusion or detector failure. "
                      "They were counted separately and did not enter the controlled result."),
            "counts_by_missing_nominal_ticks": dict(sorted(Counter(
                row["annotation_missing_ticks"] for row in natural).items())),
            "count": len(natural), "rows": natural,
        },
        "limitation": ("Oracle author boxes establish identity and geometry. The result measures "
                       "association under simulated detection omissions, not end-to-end cargo detection. "
                       "Trials and viewpoints share physical recordings."),
        "clips": clips, "trials": results,
    }
    write_json(args.out, report)
    print(json.dumps(grouped, indent=2), flush=True)


if __name__ == "__main__":
    main()
