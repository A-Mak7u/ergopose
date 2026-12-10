"""Check exact RGB copies and repeated Kinect trajectories in the local packages."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path

import pyarrow.parquet as pq


def safelift_duplicates(base):
    hashes = Counter()
    splits_by_hash = defaultdict(set)
    participants_by_split = defaultdict(set)
    frame_ids = Counter()
    for path in sorted((base / "safelift-rgb/data").glob("*.parquet")):
        split = path.name.split("-", 1)[0]
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=256, columns=["image", "frame_id", "participant_id"]
        ):
            for row in batch.to_pylist():
                digest = sha256(row["image"]["bytes"]).digest()
                hashes[digest] += 1
                frame_ids[row["frame_id"]] += 1
                splits_by_hash[digest].add(split)
                participants_by_split[row["participant_id"]].add(split)

    lara = base / "lara-v3-rgb-full"
    compared = 0
    matches = 0
    for batch in pq.ParquetFile(lara / "metadata.parquet").iter_batches(columns=["image_path"]):
        for relative in batch.column(0).to_pylist():
            with (lara / relative).open("rb") as jpeg:
                matches += file_digest(jpeg, "sha256").digest() in hashes
            compared += 1

    assert sum(hashes.values()) == 11232 and compared == 231013
    return {
        "safelift_rgb_rows": sum(hashes.values()),
        "repeat_frame_ids": sum(count - 1 for count in frame_ids.values()),
        "repeat_jpeg_rows": sum(count - 1 for count in hashes.values()),
        "exact_cross_split_jpeg_hashes": sum(len(splits) > 1 for splits in splits_by_hash.values()),
        "participants_in_multiple_splits": sum(len(splits) > 1 for splits in participants_by_split.values()),
        "lara_rgb_rows_compared": compared,
        "lara_rows_identical_to_safelift": matches,
    }


def kinect_duplicates(base):
    trial_digests = Counter()
    splits_by_actor = defaultdict(set)
    total_rows = 0
    key_repeats = 0
    key = ["participant_id", "source_trial", "segment_index", "sample_index_10hz"]
    paths = sorted((base / "virginia-tech-kinect").glob("*.parquet"))
    for path in paths:
        channels = [name for name in pq.read_schema(path).names if name.startswith("Kinect_")]
        assert len(channels) == 159
        data = pq.read_table(path, columns=key + channels).to_pandas()
        total_rows += len(data)
        key_repeats += int(data.duplicated(key).sum())
        for (actor, _), trial in data.groupby(key[:2], sort=False, dropna=False):
            splits_by_actor[actor].add(path.stem)
            ordered = trial.sort_values(key[2:])
            trajectory = ordered[channels].to_numpy(dtype="<f8").tobytes(order="C")
            trial_digests[sha256(trajectory).digest()] += 1

    assert sum(trial_digests.values()) == 479 and total_rows == 538160
    return {
        "kinematic_rows": total_rows,
        "duplicate_sample_keys": key_repeats,
        "trial_trajectories": sum(trial_digests.values()),
        "exact_repeat_trial_trajectories": sum(count - 1 for count in trial_digests.values()),
        "participants_in_multiple_splits": sum(len(splits) > 1 for splits in splits_by_actor.values()),
        "scope": "Whole ordered trials, exact SHA-256 over 159 little-endian float64 channels without identity metadata.",
    }


def comfi_audit(package):
    hashes = Counter()
    frame_ids = Counter()
    stage_count = Counter()
    images_by_split = defaultdict(set)
    participants_by_split = defaultdict(set)
    recordings = set()
    trials = set()
    metadata_images = set()
    columns = ["image_path", "frame_id", "video_id", "group_id", "split"]
    for batch in pq.ParquetFile(package / "metadata.parquet").iter_batches(columns=columns):
        for row in batch.to_pylist():
            frame_ids[row["frame_id"]] += 1
            recordings.add(row["video_id"])
            trials.add(row["video_id"].rsplit("_camera_", 1)[0])
            split = row["split"]
            stage_count[split] += 1
            participants_by_split[split].add(row["group_id"])
            metadata_images.add(row["image_path"])
            with (package / row["image_path"]).open("rb") as handle:
                digest = file_digest(handle, "sha256").digest()
            hashes[digest] += 1
            images_by_split[split].add(digest)
    splits = sorted(stage_count)
    pairwise = [(left, right) for i, left in enumerate(splits) for right in splits[i+1:]]
    with (package / "frame_quality.csv").open(newline="") as handle:
        quality = list(csv.DictReader(handle))
    picked = sum(int(row["accepted"]) for row in quality)
    decoded = sum(int(row["decoded"]) for row in quality)
    if picked != sum(stage_count.values()):
        raise ValueError("COMFI quality counts disagree with the metadata")
    disk_images = {str(path.relative_to(package)) for path in (package / "images").rglob("*.jpg")}
    return {
        "frames": picked,
        "decoded_10hz_frames": decoded,
        "retention": picked / decoded if decoded else None,
        "camera_hours_on_10hz_grid": decoded / 36000,
        "recordings_processed": len(quality),
        "recordings_with_frames": len(recordings),
        "trials_with_frames": len(trials),
        "participants": len(set().union(*participants_by_split.values())),
        "frames_by_split": dict(stage_count),
        "participants_by_split": {split: sorted(participants_by_split[split]) for split in splits},
        "cross_split_participant_intersections": sum(
            len(participants_by_split[left] & participants_by_split[right]) for left, right in pairwise
        ),
        "cross_split_sha256_intersections": sum(
            len(images_by_split[left] & images_by_split[right]) for left, right in pairwise
        ),
        "duplicate_frame_ids": sum(count - 1 for count in frame_ids.values()),
        "exact_duplicate_jpeg_rows": sum(count - 1 for count in hashes.values()),
        "extra_jpeg_files": len(disk_images - metadata_images),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--base", type=Path)
    sources.add_argument("--comfi-package", type=Path, help="Audit a COMFI RGB build")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.comfi_package:
        result = {"comfi_v4": comfi_audit(args.comfi_package)}
    else:
        result = {"safelift": safelift_duplicates(args.base), "virginia_tech_mmh": kinect_duplicates(args.base)}
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
