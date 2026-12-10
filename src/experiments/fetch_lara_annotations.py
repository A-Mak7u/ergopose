"""Verify RGB/OMoCap archive membership and fetch selected author annotations."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import shutil
import zlib

from zenodo_members import ZenodoFile

RECORD_ID = 8189341
ARCHIVE_NAME = "OMoCap data (annotated)_ csv.zip"


def indexed_members(archive):
    index = {}
    for member in archive.infolist():
        if member.is_dir():
            continue
        filename = Path(member.filename).name
        if filename in index:
            raise ValueError(f"Duplicate annotation filename: {filename}")
        index[filename] = member
    return index


@contextmanager
def open_archive(local_path):
    if local_path:
        with ZipFile(local_path) as archive:
            yield archive
    else:
        with ZenodoFile(RECORD_ID, ARCHIVE_NAME) as reader, ZipFile(reader) as archive:
            yield archive


def inspect_archive(data_manifest, local_path):
    with open_archive(local_path) as archive:
        members = indexed_members(archive)
        rows = []
        for video in data_manifest["videos"]:
            ident = video["video_id"]
            labels = members.get(f"{ident}_labels.csv")
            coordinates = members.get(f"{ident}.csv")
            rows.append({
                "video_id": ident, "split": video["split"], "scenario": video["scenario"],
                "participant_group": video["participant_group"], "rgb_member": video["source_archive_member"],
                "labels": member_record(labels), "coordinates": member_record(coordinates),
            })
        return rows


def member_record(member):
    return None if member is None else {
        "archive_member": member.filename, "bytes": member.file_size, "crc32": f"{member.CRC:08x}",
    }


def fetch_partition(items, out, local_path):
    if not items:
        return
    with open_archive(local_path) as archive:
        for info in items:
            member = info["archive_member"]
            dest = out / Path(member).name
            if dest.exists() and dest.stat().st_size == info["bytes"]:
                if f"{zlib.crc32(dest.read_bytes()):08x}" == info["crc32"]:
                    continue
            partial = dest.with_name(dest.name + ".partial")
            try:
                with archive.open(member) as source, partial.open("wb") as output:
                    shutil.copyfileobj(source, output, length=4 << 20)
                partial.replace(dest)
                print(dest.name, flush=True)
            finally:
                partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--coordinate-videos", type=Path, help="JSON list of explicitly selected development IDs.")
    parser.add_argument("--local-archive", type=Path, help="Use a copy already verified against the official MD5.")
    args = parser.parse_args()
    data_manifest = json.loads(args.rgb_manifest.read_text())
    requested = set(json.loads(args.coordinate_videos.read_text())) if args.coordinate_videos else set()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = inspect_archive(data_manifest, args.local_archive)
    available = {r["video_id"] for r in rows if r["split"] != "test" and r["coordinates"] and r["labels"]}
    if missing := requested - available:
        raise ValueError(f"Missing or held-out coordinate requests: {sorted(missing)}")
    metadata = {
        "source_doi": "10.5281/zenodo.8189341", "archive": ARCHIVE_NAME, "archive_md5_from_zenodo": "806558edd258d131351d68cb87f53ba5",
        "integrity": ("Local archive supplied; ZIP CRC32 verified per extracted member." if args.local_archive else
                      "ZIP CRC32 for each extracted member. Full archive not downloaded by this script."),
        "coordinates_requested": sorted(requested), "videos": rows,
    }
    (args.out_dir / "archive_matches.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    labels = [r["labels"] for r in rows if r["split"] != "test" and r["labels"]]
    coords = [r["coordinates"] for r in rows if r["video_id"] in requested]
    print(f"Indexed {len(rows)} RGB files. Fetching {len(labels)} development labels and {len(coords)} coordinates.", flush=True)
    members = labels + coords
    partitions = [members[i::4] for i in range(4)]
    with ThreadPoolExecutor(max_workers=len(partitions)) as pool:
        for future in [pool.submit(fetch_partition, part, args.out_dir, args.local_archive) for part in partitions]:
            future.result()


if __name__ == "__main__":
    main()
