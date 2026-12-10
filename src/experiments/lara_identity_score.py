"""Score frozen LARa identity methods on blinded held-out reference frames."""
import argparse
import csv
import gzip
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lara_identity_methods import follow, iou, largest

METHODS = ("largest_box", "seeded_tracker", "automatic_tracker")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def slot(letter):
    if len(letter) == 1 and "A" <= letter <= "Z":
        return ord(letter)-ord("A")
    raise ValueError(f"Unexpected proposal label: {letter!r}")


def result(reference, prediction):
    if reference == "?":
        return "uncertain"
    if reference == "absent":
        return "correct_abstention" if prediction is None else "wrong_person"
    if prediction is None:
        return "no_box"
    return "correct" if reference != "missing" and prediction in [slot(x) for x in reference] else "wrong_person"


def summarize(rows):
    totals = {
        "frames": len(rows),
        "target_present_frames": sum(r["reference"] not in {"absent", "?"} for r in rows),
        "known_absent_frames": sum(r["reference"] == "absent" for r in rows),
        "ambiguous_frames": sum(r["reference"] == "?" for r in rows),
        "target_present_without_proposal": sum(r["reference"] == "missing" for r in rows),
        "methods": {},
    }
    present = [r for r in rows if r["reference"] not in {"absent","?"}]
    absent = [r for r in rows if r["reference"] == "absent"]
    for method in METHODS:
        t = Counter(r[f"{method}_result"] for r in present)
        key = f"{method}_result"
        rates = {k:t[k]/len(present) if len(present) else None for k in ("correct","wrong_person","no_box")}
        totals["methods"][method] = {
            "target_present": {k:t[k] for k in ("correct","wrong_person","no_box")},
            "rates_among_target_present":rates,
            "assigned_despite_confirmed_absence": sum(r[key]=="wrong_person" for r in absent),
            "paired_against_largest": {
                "wins":sum(r[key]=="correct" and r["largest_box_result"]!="correct" for r in present),
                "losses":sum(r[key]!="correct" and r["largest_box_result"]=="correct" for r in present),
            },
        }
    return totals


def check_gate(groups):
    primary = groups["routine"]["methods"]
    baseline = primary["largest_box"]["rates_among_target_present"]
    candidate = primary["automatic_tracker"]["rates_among_target_present"]
    required = ["confirmed_crowd", "verified_occlusion_recovery"]
    subgroup_counts = {name:groups[name]["target_present_frames"] for name in required}
    covered = {name for name,size in subgroup_counts.items() if size >= 10}
    adequate = {
        name: groups[name]["methods"]["automatic_tracker"]["rates_among_target_present"]["correct"] >=
            groups[name]["methods"]["largest_box"]["rates_among_target_present"]["correct"]
        for name in covered
    }
    delta = candidate["correct"]-baseline["correct"]
    extra_errors = candidate["wrong_person"]-baseline["wrong_person"]
    return {"passed_frozen_criteria":delta >= .05 and extra_errors <= 0 and all(adequate.values()),
            "automatic_improvement":delta,"automatic_wrong_person_rate_increase":extra_errors,
            "subgroups_with_minimum_support":sorted(covered),"subgroup_correct_rates_no_regression":adequate,
            "target_present_subgroup_counts":subgroup_counts}


def run(args):
    protocol = json.loads(args.protocol.read_text())
    assert protocol["methods"] == list(METHODS)
    if digest(args.pilot_scorer) != protocol["tracker_provenance_sha256"]:
        raise ValueError("Development tracker source differs from the frozen protocol")
    pilot = args.pilot_scorer.read_text()
    core = Path(__file__).with_name("lara_identity_methods.py").read_text()
    original_params = pilot[pilot.index("MAX_LOCAL_GAP = "):pilot.index("METHODS =")]
    original_methods = pilot[pilot.index("def area("):pilot.index("def detection_index(")]
    if original_params not in core or original_methods not in core:
        raise ValueError("The frozen algorithm does not match the development tracker")
    manifest_path = args.work/"holdout_manifest.json"
    review_path = args.work/"reference_review.json"
    manifest = json.loads(manifest_path.read_text())
    review = json.loads(review_path.read_text())
    if digest(args.protocol) != manifest["protocol_sha256"] or digest(args.protocol) != review["protocol_sha256"]:
        raise ValueError("Protocol hash mismatch")
    videos = manifest["videos"]
    assert [v["video_id"] for v in videos] == [v["video_id"] for v in protocol["videos"]]
    assert {v["video_id"] for v in videos} == set(review["videos"])
    archive = pd.read_parquet(args.archive_rgb, columns=["video_id","frame_idx","person_box"])
    archive = archive[archive["video_id"].isin(review["videos"])]
    stored = {(r.video_id,r.frame_idx):np.array(json.loads(r.person_box)) for r in archive.itertuples()}
    baseline_overlaps, rows, details = [], [], []
    for v in videos:
        clip = v["video_id"]
        with gzip.open(args.work/f"{clip}.detections.json.gz","rt",encoding="utf-8") as stream:
            sequence = json.load(stream)
        assert len(sequence) == v["total_frames"]
        refs = review["videos"][clip]
        events = {int(item["frame"]):item for item in refs["frames"]}
        types = {frame:name for name in ("routine","crowded","recovery") for frame in v["anchors"][name]}
        assert len(events) == len(refs["frames"]) and set(events) == set(types)
        manual_seed = refs["seed"]
        if manual_seed is None:
            seed_args = (0, None)  # No confirmed seed in the frozen initialization window.
        else:
            seed_index, seed_choice = manual_seed
            assert seed_index in v["anchors"]["initial"] and seed_index < min(events)
            assert slot(seed_choice) < len(sequence[seed_index])
            seed_args = (seed_index, slot(seed_choice))
        biggest = [largest(detections) for detections in sequence]
        init = next(((i,k) for i,k in enumerate(biggest)
                     if k is not None and sequence[i][k]["box"][3]-sequence[i][k]["box"][1] >= .20*v["image_shape"][0]),
                    (0,None))
        picks = {
            "largest_box":biggest,
            "seeded_tracker":follow(sequence,*seed_args),
            "automatic_tracker":follow(sequence,*init),
        }
        for idx, pick in enumerate(biggest):
            archived = stored.get((clip,idx))
            if archived is not None:
                baseline_overlaps.append(0 if pick is None else iou(archived, np.array(sequence[idx][pick]["box"])))
        start = len(rows)
        for i,event in sorted(events.items()):
            ref = event["reference"]
            assert ref in {"?","missing","absent"} or (ref and all(slot(x)<len(sequence[i]) for x in ref))
            event_type = types[i]
            recovery = bool(event.get("confirmed_occlusion_recovery",False))
            assert not recovery or event_type=="recovery"
            row = {"video_id":clip,"participant_group":v["participant_group"],"scenario":v["scenario"],
                   "frame_idx":i,"timestamp_s":i/10,"sample_type":event_type,"reference":ref,
                   "raw_proposals":len(sequence[i]),"confirmed_crowd":bool(event.get("confirmed_crowd",False)),
                   "verified_occlusion_recovery":recovery,"manual_seed_available":manual_seed is not None,
                   "review_note":event.get("note","")}
            for name, predictions in picks.items():
                k = predictions[i]
                row[name+"_proposal"] = "" if k is None else chr(ord("A")+k)
                row[name+"_result"] = result(ref,k)
            rows.append(row)
        details.append({"video_id":clip,"participant_group":v["participant_group"],"manual_seed":refs["seed"],
                        "automatic_seed":init,"all_anchors":summarize(rows[start:])})
    masks = {
        "all":lambda r:True,
        "routine":lambda r:r["sample_type"]=="routine",
        "crowded_draws":lambda r:r["sample_type"]=="crowded",
        "recovery_draws":lambda r:r["sample_type"]=="recovery",
        "confirmed_crowd":lambda r:r["confirmed_crowd"],
        "verified_occlusion_recovery":lambda r:r["verified_occlusion_recovery"],
        "routine_with_manual_seed":lambda r:r["sample_type"]=="routine" and r["manual_seed_available"],
    }
    groups = {key:summarize([r for r in rows if test(r)]) for key,test in masks.items()}
    participant_ids = sorted({v["participant_group"] for v in videos})
    report = {
        "protocol_sha256":digest(args.protocol),"reference_sha256":digest(review_path),
        "manifest_sha256":digest(manifest_path),
        "tracker_source_development_sha256":digest(args.pilot_scorer),
        "detector_sha256":manifest["weights_sha256"],"test_videos":len(videos),
        "test_participants":len(participant_ids),
        "videos_without_confirmed_manual_seed":[v["video_id"] for v in details if v["manual_seed"] is None],
        "participant_videos":dict(Counter(v["participant_group"] for v in videos)),
        "comparator_reproduction":{"archived_frames_checked":len(baseline_overlaps),
                                   "iou_ge_0_95":sum(i >= .95 for i in baseline_overlaps),
                                   "median_iou":np.median(baseline_overlaps).item()},
        "results":groups,
        "participant_routine":{ident:summarize([r for r in rows if r["participant_group"]==ident and
                                                r["sample_type"]=="routine"]) for ident in participant_ids},
        "per_video":details,"promotion_gate":check_gate(groups),
    }
    with (args.work/"frames_scored.csv").open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.work/"holdout_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"results":groups,"promotion_gate":report["promotion_gate"]},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--archive-rgb",type=Path,required=True)
    parser.add_argument("--pilot-scorer",type=Path,required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
