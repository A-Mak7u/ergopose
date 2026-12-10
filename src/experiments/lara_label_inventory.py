"""Count verified LARa source activity streams and their synchronization marks."""
import argparse
from collections import Counter
from pathlib import Path
import json
import zlib

import numpy as np
import pandas as pd

from lara_alignment import read_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    original = json.loads((args.source/"archive_matches.json").read_text())
    videos = []
    for video in original["videos"]:
        if video["split"] == "test" or not video["labels"]:
            continue
        path = args.source/f"{video['video_id']}_labels.csv"
        digest = f"{zlib.crc32(path.read_bytes()):08x}"
        if digest != video["labels"]["crc32"]:
            raise ValueError(f"CRC mismatch: {path}")
        markers = read_labels(path, 24000)
        rows = pd.read_csv(path)
        y = rows.iloc[:, :8].to_numpy()
        valid = np.isin(y, [0, 1]).all(axis=1) & (y.sum(axis=1) == 1)
        counts = {label: int(size) for label, size in zip(rows.columns[:8], y[valid].sum(axis=0), strict=True)}
        videos.append({"video_id":video["video_id"],"scenario":video["scenario"],"split":video["split"],
                       "author_activity_rows":len(rows), "valid_single_class_rows":int(valid.sum()),
                       "author_activity_class_counts":counts, "synchronization_intervals_s":markers})
    groups = Counter((v["split"],v["labels"] is not None) for v in original["videos"])
    sources = {s: {"match":groups[s, True],"unmatched":groups[s, False]} for s in ("train","validation","test")}
    total = Counter()
    for v in videos:
        total.update(v["author_activity_class_counts"])
    result = {
        "source_doi":original["source_doi"],"rgb_mocap_matched_by_filename":sources,
        "groups_examined":"train and validation only. Test membership was checked by filenames without inspecting label contents.",
        "semantics":"The author handling classes describe hand/body height, not motion direction. This inventory does not align RGB to MoCap.",
        "verified_development_videos":len(videos),
        "development_videos_with_a_sync_segment":sum(bool(v["synchronization_intervals_s"]) for v in videos),
        "activity_class_counts":dict(total),
        "videos":videos,
    }
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="videos"},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
