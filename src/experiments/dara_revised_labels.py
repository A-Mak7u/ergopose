"""Build a frame-aligned DaRA CC01 evaluation reference from revised author streams."""
import argparse
import csv
from collections import Counter
from fractions import Fraction
from hashlib import file_digest, md5, sha256
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
import json
import re
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd

FPS = Fraction(30000, 1001)
SUBJECTS = ("S04", "S05", "S06")
COUNTS = 9342
DOI = "10.5281/zenodo.15118022"
LICENSE = "CC BY-NC 4.0"
ANNOTATION_MD5 = "848d5dc4e211cc6d6863adfb393a4b5b"
VIDEO_MD5 = "43dc3c784713f30a1e5046ffb438c604"
# Process the latest revision for an ID, then exclude duplicate streams.
ANNOTATION_PATTERN = re.compile(r"CC01_revised_test_annotation_(\d+)/([A-Z]\d+)(?:_\d+)?/.*__(S\d+)\.csv$")


def select_members(archive):
    selected = {subject: {} for subject in SUBJECTS}
    for member in sorted(archive.namelist()):
        hit = ANNOTATION_PATTERN.search(member)
        if hit is None:
            continue
        revision, annotator, subject = hit.groups()
        stack = selected[subject]
        entry = (int(revision), member)
        if annotator not in stack or entry[0] > stack[annotator][0]:
            stack[annotator] = entry
        elif entry[0] == stack[annotator][0]:
            raise ValueError(f"Duplicate annotation for {subject}/{annotator}: {member}")
    return selected


def activity_stream(archive, member):
    with TextIOWrapper(archive.open(member), encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        columns = next(rows)
        values = np.asarray(list(rows), dtype=np.uint8)
    if values.shape != (COUNTS, len(columns)) or not (
        (values <= 1).all() and (values.sum(axis=1) == 1).all()
    ):
        raise ValueError(f"Malformed single-label stream: {member}")
    return columns, values.argmax(axis=1).astype(np.uint8)


def measure_consensus(archive, chosen):
    columns = None
    unique = {}
    streams = []
    metadata = []
    for annotator, (revision, member) in sorted(chosen.items()):
        header, values = activity_stream(archive, member)
        if columns is not None and header != columns:
            raise ValueError(f"Unexpected labels in {member}")
        columns = header
        checksum = sha256(values.tobytes()).hexdigest()
        repeat = unique.get(checksum)
        metadata.append({"annotator_id": annotator, "revision": revision,
                         "archive_member": member, "duplicate_of": repeat,
                         "label_stream_sha256": checksum})
        if repeat is None:
            unique[checksum] = annotator
            streams.append(values)
    if len(streams) < 3:
        raise ValueError("Expected at least three distinct revised label streams")
    votes = np.eye(len(columns), dtype=np.uint8)[np.stack(streams)].sum(axis=0)
    count = votes.max(axis=1)
    choice = votes.argmax(axis=1)
    fraction = count / len(streams)
    # A 75% vote is a clean-reference subset; disagreement is retained in the table.
    stable = fraction >= .75
    table = pd.DataFrame({
        "native_frame_idx": np.arange(COUNTS),
        "native_timestamp_s": np.arange(COUNTS) / float(FPS),
        "consensus_cc01": [columns[index] if ok else None for index, ok in zip(choice, stable, strict=True)],
        "majority_fraction": fraction,
        "unique_revision_streams": len(streams),
        "class_vote_counts": [json.dumps(row.tolist(), separators=(",", ":")) for row in votes],
    })
    summary = {"unique_revision_streams": len(streams), "frames_above_75pct": int(stable.sum()),
               "frames_below_75pct": int((~stable).sum()),
               "frames_by_consensus_class": dict(Counter(table["consensus_cc01"].dropna())),
               "stream_sources": metadata}
    return columns, table, summary


def probe_video(path):
    fields = "start_time,avg_frame_rate,nb_frames,duration,time_base,width,height"
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                  "-show_entries", f"stream={fields}", "-of", "json", str(path)])
    stream, = json.loads(out)["streams"]
    if Fraction(stream["avg_frame_rate"]) != FPS or int(stream["nb_frames"]) != COUNTS:
        raise ValueError(f"Unexpected capture clock or frame count: {path}")
    if Fraction(stream["start_time"]) != 0 or abs(float(stream["duration"]) - COUNTS/float(FPS)) > 1e-6:
        raise ValueError(f"Unexpected time boundaries: {path}")
    # Decode timestamps rather than trusting average metadata for frame alignment.
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                  "-show_entries", "frame=best_effort_timestamp", "-of", "json", str(path)])
    ticks = [int(frame["best_effort_timestamp"]) for frame in json.loads(out)["frames"]]
    time_base = Fraction(stream["time_base"])
    if len(ticks) != COUNTS or any(Fraction(tick) * time_base != i / FPS for i, tick in enumerate(ticks)):
        raise ValueError(f"Video timestamps do not match annotation row clock: {path}")
    return stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    annotations = args.source / "annotations.zip"
    video_archive = args.source / "core-videos.zip"
    digest = md5(annotations.read_bytes()).hexdigest()
    if digest != ANNOTATION_MD5:
        raise ValueError("Annotation archive checksum mismatch")
    with video_archive.open("rb") as media:
        if file_digest(media, "md5").hexdigest() != VIDEO_MD5:
            raise ValueError("Video archive checksum mismatch")
    with ZipFile(video_archive) as zip_videos:
        members = [m for m in zip_videos.infolist() if m.filename.endswith(".mp4")]
    if len(members) != 9:
        raise ValueError("Expected six fixed and three first-person videos")
    videos = []
    for member in sorted(members, key=lambda m: m.filename):
        path = args.source / "extracted" / member.filename
        clock = probe_video(path)
        with path.open("rb") as media:
            digest = file_digest(media, "sha256").hexdigest()
        filename = PurePosixPath(member.filename).name
        first_person = "Action_Camera" in filename
        videos.append({"video_id": filename.removesuffix(".mp4"), "media": "egocentric" if first_person else "fixed",
                       "split": "external_test", "group_id": "dara_session_02",
                       "participants_in_session": list(SUBJECTS), "archive_member": member.filename,
                       "sha256": digest, "crc32": f"{member.CRC:08x}", "clock": clock})
        print(filename, clock["nb_frames"], "frame timestamps verified", flush=True)
    if len({row["sha256"] for row in videos}) != len(videos):
        raise ValueError("Duplicate original video")
    args.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(annotations) as archive:
        sources = select_members(archive)
        subjects = {}
        parts = []
        for subject, revisions in sources.items():
            columns, table, summary = measure_consensus(archive, revisions)
            table.insert(0, "subject_id", subject)
            table.insert(0, "group_id", "dara_session_02")
            parts.append(table)
            subjects[subject] = summary
    package = pd.concat(parts, ignore_index=True)
    package.to_parquet(args.out / "cc01_native_reference.parquet", index=False)
    manifest = {
        "dataset": "DaRA revised test annotations, CC01 Main Activity", "doi": DOI, "license": LICENSE,
        "article_doi": "10.3390/s26020739", "source_archives": {"annotations_md5": ANNOTATION_MD5,
            "video_md5": VIDEO_MD5}, "videos": videos, "subjects": subjects, "cc01_column_order": columns,
        "reference_rows": len(package), "consistent_reference_rows": int(package["consensus_cc01"].notna().sum()),
        "clock_validation": "9 streams at 30000/1001 Hz; frame timestamps verified for every native frame. Annotation row 0 maps to video frame 0 as described in authors' synchronized test export.",
        "annotation_policy": "Highest revised version per annotator directory ID, then identical streams count once within each subject. Keep a CC01 label at 75% agreement or above. This aggregate is not an original organizer consensus.",
        "split_policy": "One shared synchronized session with overlapping people across all views. All clips and people are held out as one external evaluation group.",
        "label_scope": "Author activity categories are not independent REBA or directional lift/lower event labels.",
    }
    (args.out / "source_verification.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest["reference_rows"], manifest["consistent_reference_rows"], flush=True)


if __name__ == "__main__":
    main()
