"""Verify the local UTKinect derivatives and record coverage of small carried objects."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    root=parser.parse_args().work
    meta=pd.read_parquet(root/"pose_staging/metadata.parquet")
    ref=pd.read_parquet(root/"reference.parquet")
    manifest=json.loads((root/"source_manifest.json").read_text())
    common=pd.read_csv(root/"author_carry_report.csv")
    report=json.loads((root/"author_carry_report.json").read_text())
    pos=common["gold_phase"].eq("carrying")
    assert len(common)==report["evaluated_common_frames"]
    assert int(pos.sum())==report["gold_support_on_common_frames"]["carrying"]
    assert {record["video_id"] for record in manifest["recordings"]}==set(meta.video_id)==set(ref.video_id)
    normalized=meta.drop(columns=["group_id","split","domain"]).merge(
        ref[["video_id","frame_idx","group_id","split","native_frame_id"]],
        on=["video_id","frame_idx"],validate="one_to_one",
    )
    if len(normalized)!=len(meta) or not normalized.groupby("video_id").group_id.nunique().eq(1).all():
        raise ValueError("Failed to associate UTKinect pose features to the source participant and frame")
    normalized["domain"]="utkinect_action3d"
    normalized["image_path"]="pose_staging/"+normalized["image_path"]
    digests=defaultdict(set)
    for row in normalized[["group_id","image_path"]].itertuples(index=False):
        contents=(root/row.image_path).read_bytes()
        if not contents.startswith(b"\xff\xd8") or not contents.endswith(b"\xff\xd9"):
            raise ValueError(f"Invalid JPEG: {row.image_path}")
        digests[sha256(contents).hexdigest()].add(row.group_id)
    normalized.to_parquet(root/"pose_features_external.parquet",index=False,compression="zstd")
    carry=common[pos].merge(meta[["video_id","frame_idx","has_cargo"]],on=["video_id","frame_idx"],validate="one_to_one")
    assert len(carry)==pos.sum()
    stats={
        "decoded_source_jpegs":sum(item["original_jpeg_frames"] for item in manifest["recordings"]),
        "nominal_10hz_samples":len(ref),"retained_pose_frames":len(normalized),
        "groups":int(normalized.group_id.nunique()),"retained_video_count":int(normalized.video_id.nunique()),
        "split":"external_test","unique_jpeg_sha256":len(digests),"repeat_jpeg_rows":len(normalized)-len(digests),
        "exact_cross_participant_jpegs":sum(len(groups)>1 for groups in digests.values()),
        "common_carry_frames":len(carry),"detector_reports_cargo_on_carry_frames":int(carry.has_cargo.sum()),
        "detector_reports_cargo_rate_on_carry_frames":float(carry.has_cargo.mean()),
        "predicted_phases_during_carry":{method:carry[method].value_counts().to_dict()
                                          for method in ("rules","temporal_ergonet")},
        "ground_truth_join":"Native sparse RGB archive identifiers, then deterministic dense 15-to-10-Hz observation resampling.",
        "distribution":"local-only; explicit redistribution terms not verified",
    }
    (root/"package_verification.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
