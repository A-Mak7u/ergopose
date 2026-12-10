"""Prepare selected COMFI v4 lifting trials from the publisher's archives."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
from zlib import crc32

from zenodo_members import ZenodoFile

RECORD = 17223909
TASKS = ("Lifting", "QuickLifting", "Lower")
CAMERAS = (0, 2, 4, 6)
ARCHIVES = ("mocap.zip", "cam_params.zip", *(f"videos{i}.zip" for i in range(1, 7)))
CHUNK = 16 << 20


def local_path(member, subjects, cameras):
    parts = Path(member).parts
    name = parts[-1]
    if (
        len(parts) == 4 and parts[0].startswith("videos") and parts[1] in subjects
        and parts[2] in TASKS and name in {
            f"camera_{camera}{suffix}" for camera in cameras for suffix in (".mp4", "_timestamps.csv")
        }
    ):
        return Path(*parts[1:])
    if (
        len(parts) == 5 and parts[:2] == ("mocap", "aligned") and parts[2] in subjects
        and parts[3] in TASKS and name in {"joint_center_positions.csv", "joint_angles.csv"}
    ):
        return Path(*parts[2:])
    if len(parts) >= 4 and parts[0] == "cam_params" and parts[1] in subjects:
        for camera in cameras:
            stem = f"camera_{camera}"
            if parts[2:] in (
                ("intrinsics", f"{stem}_intrinsics.yaml"),
                ("extrinsics", "cam_to_world", stem, f"{stem}_extrinsics.yaml"),
            ):
                return Path(parts[1], "calibration", name)
    return None


def matches_member(path, info):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    checksum = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            checksum = crc32(block, checksum)
    return checksum == info.CRC


def fetch_archive(name, output, subjects, cameras):
    log = []
    with ZenodoFile(RECORD, name) as stream, ZipFile(stream) as archive:
        for info in archive.infolist():
            target = local_path(info.filename, subjects, cameras)
            if target is None:
                continue
            path = output / target
            if not matches_member(path, info):
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + ".partial")
                try:
                    with archive.open(info) as source, temporary.open("wb") as dest:
                        for block in iter(lambda: source.read(CHUNK), b""):
                            dest.write(block)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
            log.append({
                "archive": name, "member": info.filename, "path": str(target),
                "bytes": info.file_size, "crc32": f"{info.CRC:08x}",
            })
            print(f"{name}: {target} ({info.file_size:,} B)", flush=True)
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--subjects", nargs="+", required=True)
    parser.add_argument("--cameras", nargs="+", type=int, choices=CAMERAS, default=list(CAMERAS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--archives", nargs="+", choices=ARCHIVES, default=list(ARCHIVES))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    subjects = set(args.subjects)
    cameras = set(args.cameras)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(fetch_archive, archive, args.output, subjects, cameras)
            for archive in args.archives
        ]
        rows = [row for job in futures for row in job.result()]
    if not rows:
        raise ValueError("No files match the requested COMFI subjects and archives")
    key = "-".join(sorted(subjects))
    path = args.output / f"manifest-{key}.json"
    path.write_text(json.dumps({"zenodo_record": RECORD, "files": rows}, indent=2) + "\n")
    print(f"{len(rows)} verified members, {sum(row['bytes'] for row in rows):,} bytes: {path}")


if __name__ == "__main__":
    main()
