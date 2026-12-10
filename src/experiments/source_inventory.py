"""Summarize local ErgoPose-MMH source packages without combining their licenses or units."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def duration(video):
    return float(subprocess.check_output(
        ["ffprobe","-v","error","-show_entries","format=duration",
         "-of","default=noprint_wrappers=1:nokey=1",str(video)],text=True
    ).strip())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--safelift-videos",type=Path,required=True)
    parser.add_argument("--comfi-audit", type=Path, help="Include a verified local COMFI RGB build")
    parser.add_argument("--dara-audit", type=Path, help="Include the two audited full-session DaRA candidates")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    base=args.base
    exp=base/"experiments"
    duplicates=read(exp/"package_duplicate_audit.json")
    rgb=base/"lara-v3-rgb-full"
    lara=read(rgb/"verification.json")
    lara_labels=read(base/"lara-v3-author-activity-dev/verification.json")
    lara_qc=read(rgb/"visual_qc.json")
    dara=base/"dara-revised-tests/fixed_rgb"
    d=read(dara/"verification.json")
    cross=read(dara/"cross_domain_exact_hashes.json")
    dara_qc=read(dara/"qa/visual_qc.json")
    sl=read(base/"safelift-rgb/stats.json")
    sl_videos=sorted(args.safelift_videos.rglob("*.mp4"))
    assert len(sl_videos)==sum(s["videos"] for s in sl.values())==182
    with ThreadPoolExecutor(max_workers=8) as pool:
        sl_hours=sum(pool.map(duration,sl_videos))/3600
    v=read(base/"virginia-tech-kinect/stats.json")
    vt=v["splits"]
    kinect_rows=sum(s["rows"] for s in vt.values())
    sources=[
        {"id":"lara_v3","source_doi":lara["source_doi"],"license":lara["source_license"],"rgb_frames":lara["retained_frames"],
         "videos":lara["videos_with_retained_frames"],"participant_groups":lara["participants"],
         "source_camera_hours_on_10hz_grid":lara["decoded_frames_at_10hz"]/10/3600,
         "split_participants":{k:s["participants"] for k,s in lara["splits"].items()},
         "exact_rgb_duplicates_across_splits":lara["exact_cross_split_duplicates_in_final"],
         "phase_risk_provenance":"Per-frame heuristic phases and risk; author source class in the verified development subset.",
         "author_activity_label_rows":lara_labels["joined_rows"],"privacy_review":lara_qc["scope"],
         "package":"lara-v3-rgb-full"},
        {"id":"safelift","source_doi":"10.5281/zenodo.18243098","license":"CC BY-NC-SA 4.0",
         "rgb_frames":sum(s["rows"] for s in sl.values()),"videos":len(sl_videos),
         "participant_groups":sum(s["participants"] for s in sl.values()),"source_camera_hours":sl_hours,
         "splits":sl,"provenance":"Source endpoint timestamps and physical measurements. Phase and risk in RGB rows are computed.",
         "privacy_review":read(exp/"safelift_visual_qc.json"),"duplicate_check":duplicates["safelift"],
         "package":"safelift-rgb"},
        {"id":"dara","source_doi":d["source_doi"],"license":d["license"],"rgb_frames":d["frames"],
         "videos":d["videos"],"participant_groups":d["participants_in_recording"],
         "source_camera_hours":d["fixed_camera_hours"],"unique_session_hours":d["source_session_hours"],
         "split_group":"external_test / one synchronized session",
         "consistent_subject_annotation_rows":d["sampled_subject_label_rows_with_consensus"],
         "total_subject_annotation_rows":d["sampled_subject_label_rows"],
         "exact_duplicate_jpeg_rows":d["duplicate_jpeg_rows"],
         "privacy_review":dara_qc,"cross_domain_duplicate_check":cross,"package":"dara-revised-tests/fixed_rgb"},
        {"id":"virginia_tech_mmh","source_doi":v["source_doi"],"license":"CC BY 4.0","kinematic_sample_rows":kinect_rows,
         "trials":sum(s["trials"] for s in vt.values()),"participant_groups":sum(s["participants"] for s in vt.values()),
         "retained_observation_hours_on_10hz_grid":kinect_rows/v["nominal_sampling_hz"]/3600,
         "splits":vt,"privacy_review":"Published kinematic channels without RGB; image redaction not applicable.",
         "duplicate_check":duplicates["virginia_tech_mmh"],
         "phase_risk_provenance":"Trial and coarse source activities.","package":"virginia-tech-kinect"},
    ]
    if args.comfi_audit:
        comfi = read(args.comfi_audit)["comfi_v4"]
        if any(comfi[field] for field in (
            "cross_split_participant_intersections", "cross_split_sha256_intersections",
            "duplicate_frame_ids", "extra_jpeg_files",
        )):
            raise ValueError("COMFI split, frame-ID or image-path audit failed")
        sources.append({
            "id": "comfi_v4", "source_doi": "10.5281/zenodo.17223909", "license": "CC BY 4.0",
            "rgb_frames": comfi["frames"], "videos": comfi["recordings_with_frames"],
            "trials": comfi["trials_with_frames"], "participant_groups": comfi["participants"],
            "source_camera_hours_on_10hz_grid": comfi["camera_hours_on_10hz_grid"],
            "provenance": "Lifting, QuickLifting and Lower. Native camera indices link to the optical source."
                          " Per-frame risk and phase are heuristic.",
            "duplicate_check": comfi, "package": "comfi-v4-rgb",
        })
    if args.dara_audit:
        full_da = read(args.dara_audit)
        if full_da["distinct_identical_jpeg_hashes_shared_between_sessions"]:
            raise ValueError("Full DaRA candidates share exact JPEGs between held-out sessions")
        sources.append({
            "id": "dara_full_s1s6", "source_doi": full_da["released_daRA_doi"], "license": full_da["license"],
            "rgb_frames": full_da["retained_rgb_frames"], "videos": full_da["new_recordings"],
            "participant_groups": full_da["new_pseudonymous_participants"],
            "source_camera_hours": full_da["all_source_seconds"] / 3600,
            "rgb_frames_with_pose_candidates": full_da["rgb_frames_with_pose_candidates"],
            "author_subject_time_rows": full_da["retained_rgb_author_subject_time_rows"],
            "provenance": full_da["scope"], "split_group": "external_test / distinct full sessions",
            "exact_cross_session_jpeg_hashes": full_da["distinct_identical_jpeg_hashes_shared_between_sessions"],
            "package": "dara-full-s1s6",
        })
    evaluation=[]
    ut=exp/"utkinect_author_carry"
    if (ut/"author_carry_report.json").exists():
        ref=read(ut/"source_manifest.json")
        scored=read(ut/"author_carry_report.json")
        package=read(ut/"package_verification.json")
        evaluation.append({"id":"utkinect_action3d","source":ref["source"],"license_status":ref["license"],
                           "purpose":"Local external carry benchmark, separate from RGB release sources.",
                           "source_recordings":len(ref["recordings"]),"participants":scored["participant_count"],
                           "nominal_sample_frames":ref["total_sampled_frames"],"scored_common_frames":scored["evaluated_common_frames"],
                           "external_split":package["split"],"retained_rgb_frames":package["retained_pose_frames"],
                           "exact_duplicate_jpeg_rows":package["repeat_jpeg_rows"],
                           "privacy_review_report":"utkinect_author_carry/visual_qc.json"})
    result={"status":"local_research","rgb_package_frames":sum(s.get("rgb_frames",0) for s in sources),
            "sources":sources,"external_evaluations":evaluation,
            "scope":"Camera-hours are summed over views per source. Counts exclude original internet videos without audited redistribution terms and do not mix RGB frames with kinematic samples."}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"rgb_package_frames":result["rgb_package_frames"],"source_counts":
                      {s["id"]:s.get("videos",s.get("trials")) for s in sources}},indent=2))


if __name__=="__main__":
    main()
