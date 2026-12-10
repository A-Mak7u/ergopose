"""Attach author activity labels to geometrically verified development frames."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

from lara_alignment import FPS, VICON_HZ


BOUNDARY_MARGIN_S = .3
NON_ACTIVITY = {"Synchronization","None"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--mocap-source", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    alignment = json.loads(args.alignment.read_text())
    intervals = alignment["protocol"]["independent_check_windows_s"]
    data = pd.read_parquet(args.rgb, columns=["frame_id","video_id","split","group_id","frame_idx","timestamp_s"])
    summary = {"source_doi":"10.5281/zenodo.8189341","alignment_sha256":sha256(args.alignment.read_bytes()).hexdigest(),
               "split_scope":"Development only. Input RGB rows keep the original participant split.",
               "coverage":"Only the two independent validation windows of clips that pass both checks.",
               "source_semantics":"Original author activities. Handling class is hand/body height, not lift/lower direction. No expert REBA or lift event annotations added.",
               "minimum_distance_from_source_activity_boundaries_s":BOUNDARY_MARGIN_S,
               "videos":{}}
    tables = []
    for video_id, result in alignment["videos"].items():
        if not result["passed"]:
            continue
        video = data[data["video_id"].eq(video_id)]
        assert not video["split"].eq("test").any()
        selector = np.logical_or.reduce([video["frame_idx"].between(a*FPS,b*FPS,inclusive="left") for a,b in intervals])
        rgb = video[selector].copy()
        mocap_path = args.mocap_source/f"{video_id}_labels.csv"
        labels = pd.read_csv(mocap_path)
        raw = labels.iloc[:, :8].to_numpy()
        valid = np.isin(raw,[0,1]).all(axis=1) & (raw.sum(axis=1) == 1)
        if len(labels) != 120*VICON_HZ:
            raise ValueError(f"Unexpected duration from {mocap_path}")
        native_class = np.where(valid,raw.argmax(axis=1),-1)
        boundaries = np.r_[0,np.flatnonzero(np.diff(native_class))+1,len(labels)]
        offset_frames = round(result["fit_offset_s"]*FPS)
        if not np.isclose(offset_frames/FPS,result["fit_offset_s"]):
            raise ValueError(f"{video_id}: unrepresentable native offset")
        shifted = (rgb["frame_idx"].to_numpy()+offset_frames) * (VICON_HZ//FPS)
        inside = (shifted >= 0) & (shifted < len(labels))
        safe_sample = shifted.clip(0,len(labels)-1)
        segment_id = np.searchsorted(boundaries,safe_sample,side="right")-1
        starts, stops = boundaries[segment_id], boundaries[segment_id+1]
        distance = np.minimum(safe_sample-starts,stops-safe_sample) / VICON_HZ
        names = list(labels.columns[:8])+["Invalid"]
        activity = np.asarray(names)[native_class[safe_sample]]
        keep = inside & valid[safe_sample] & (distance >= BOUNDARY_MARGIN_S) & ~np.isin(activity,list(NON_ACTIVITY))
        joined = rgb[keep].copy()
        joined["source_mocap_sample_index"] = safe_sample[keep]
        joined["source_activity"] = activity[keep]
        joined["source_activity_segment_start_s"] = starts[keep]/VICON_HZ
        joined["source_activity_segment_end_s"] = stops[keep]/VICON_HZ
        joined["distance_to_source_class_change_s"] = distance[keep]
        joined["mocap_clock_offset_s"] = result["fit_offset_s"]
        joined["annotation_source"] = "lara_v3_author_mocap"
        summary["videos"][video_id] = {
            "rgb_rows_in_verification_windows":len(rgb),"joined_rows":len(joined),
            "offset_s":result["fit_offset_s"],"author_label_sha256":sha256(mocap_path.read_bytes()).hexdigest(),
            "counts":dict(Counter(joined["source_activity"])),
        }
        tables.append(joined)
    if not tables:
        raise ValueError("No source alignments passed the protocol")
    reference = pd.concat(tables,ignore_index=True).sort_values(["video_id","frame_idx"])
    assert reference["frame_id"].is_unique and reference["distance_to_source_class_change_s"].ge(BOUNDARY_MARGIN_S).all()
    args.out.mkdir(parents=True,exist_ok=True)
    reference.to_parquet(args.out/"author_activity_reference.parquet",index=False,compression="zstd")
    summary["joined_rows"] = len(reference)
    summary["joined_participants"] = int(reference["group_id"].nunique())
    summary["author_class_counts"] = dict(Counter(reference["source_activity"]))
    (args.out/"verification.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(f"Joined {len(reference)} RGB rows from {len(summary['videos'])} verified clips.",flush=True)
    print(summary["author_class_counts"],flush=True)


if __name__ == "__main__":
    main()
