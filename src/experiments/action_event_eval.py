"""Evaluate a fixed phase model and ergonomic rules on the same author-labelled frames."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build_dataset import infer_video_meta, load_safelift_annotations
from ergonomics import PHASE_NAMES
from train_temporal import ErgonomicWindowDataset, TemporalErgoNet

MIN_EVENT_FRAMES = 3
EVENT_IOU = .30


def f1_counts(tp, fp, fn):
    return {
        "tp":int(tp),"fp":int(fp),"fn":int(fn),
        "precision":float(tp/max(tp+fp,1)),
        "recall":float(tp/max(tp+fn,1)),
        "f1":float(2*tp/max(2*tp+fp+fn,1)),
    }


def match_predictions(frames, checkpoint):
    if frames.empty or frames.duplicated(["video_id","frame_idx"]).any():
        raise ValueError("Expected nonempty, unique recording/frame keys")
    data = frames.sort_values(["video_id","frame_idx"]).reset_index(drop=True)
    windows=ErgonomicWindowDataset(data)
    torch.set_num_threads(4)
    model=TemporalErgoNet().eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    with torch.inference_mode():
        predicted=np.concatenate([
            model(features)[1].argmax(1).numpy()
            for features, _, _ in torch.utils.data.DataLoader(windows,batch_size=128)
        ])
    matched=data.iloc[windows.window_end_rows].copy().rename(columns={"phase":"rules"})
    matched["temporal_ergonet"]=np.asarray(PHASE_NAMES)[predicted]
    return matched


def event_runs(index, positive):
    """Runs of positive predictions on the explicit sampled 10 Hz index grid."""
    ticks=index[positive]
    groups=np.split(ticks,np.flatnonzero(np.diff(ticks)>1)+1)
    return [(int(run[0]),int(run[-1])) for run in groups if len(run)>=MIN_EVENT_FRAMES]


def iou(a,b):
    intersect=max(0,min(a[1],b[1])-max(a[0],b[0])+1)
    return intersect/(max(a[1],b[1])-min(a[0],b[0])+1)


def evaluate(frames, events, labels):
    frame_metrics, event_metrics, detail = {}, {}, []
    evaluated_videos = set(frames["video_id"])
    for label in labels:
        frame_metrics[label]={}
        event_metrics[label]={}
        ground=frames["gold_phase"].eq(label)
        for method in ("rules","temporal_ergonet"):
            pred=frames[method].eq(label)
            frame_metrics[label][method]=f1_counts((ground&pred).sum(),(~ground&pred).sum(),(ground&~pred).sum())
            counts=Counter(no_positive_observations=sum(
                clip not in evaluated_videos and kind == label for clip,kind in events
            ))
            for clip, grp in frames.groupby("video_id",sort=False):
                index=grp["frame_idx"].to_numpy()
                proposal=event_runs(index,grp[method].eq(label).to_numpy())
                actual=events.get((clip,label))
                if actual is not None and not bool(grp["gold_phase"].eq(label).any()):
                    counts["no_positive_observations"]+=1
                    continue
                overlaps=[iou(actual,e) for e in proposal] if actual else []
                best=max(overlaps,default=0)
                tp=int(best>=EVENT_IOU)
                counts["tp"]+=tp
                counts["fp"]+=len(proposal)-tp
                counts["fn"]+=int(actual is not None)-tp
                error=None
                if tp:
                    found=proposal[int(np.argmax(overlaps))]
                    error=[found[0]-actual[0],found[1]-actual[1]]
                detail.append({
                    "video_id":clip,"target_label":label,"method":method,"reference":actual,
                    "predicted_events":proposal,"best_iou":best,"matched":bool(tp),"boundary_error_frames":error,
                })
            event_metrics[label][method]={**f1_counts(counts["tp"],counts["fp"],counts["fn"]),
                                           "reference_without_common_positive_observations":counts["no_positive_observations"]}
    return frame_metrics,event_metrics,detail


def sha(path):
    with path.open("rb") as source:
        return file_digest(source,"sha256").hexdigest()


def safelift(args):
    data_dir=args.data/"data"
    parts={s:sorted(data_dir.glob(f"{s}-*.parquet")) for s in ("train","validation","test")}
    groups={
        split:{group for path in paths for group in
               pd.read_parquet(path,columns=["participant_id"])["participant_id"]}
        for split,paths in parts.items()
    }
    if not all(groups.values()) or sum(map(len,groups.values()))!=len(set.union(*groups.values())):
        raise ValueError("Expected three participant-disjoint SAFELIFT splits")
    cols=[c for c in pq.ParquetFile(parts["test"][0]).schema_arrow.names if c!="image"]
    frames=pd.concat([pd.read_parquet(p,columns=cols) for p in parts["test"]],ignore_index=True)
    frames=frames.rename(columns={"source_video_id":"video_id"})
    source=load_safelift_annotations(args.annotations)
    if len(source)!=182:
        raise ValueError("Expected the complete author annotation file")
    paths={}
    for path in args.videos.rglob("*.mp4"):
        raw_id=infer_video_meta(path,{})["video_id"]
        cleaned="".join(c if (c.isalnum() or c in "-_") else "_" for c in raw_id).strip("_")
        if cleaned in paths:
            raise ValueError(f"Duplicate normalized recording: {cleaned}")
        paths[cleaned]=path
    rows,excluded,events=[],[],{}
    for ident,g in frames.groupby("video_id"):
        path=paths[ident]
        author_key=path.name.removesuffix("_anonymized.mp4")+".mp4" if path.name.endswith("_anonymized.mp4") else path.name
        label=source[author_key]
        start,end=label["action_start"],label["action_end"]
        first,last=float(start["video_second"]),float(end["video_second"])
        change=float(end["box_height_cm"])-float(start["box_height_cm"])
        if not np.isfinite([first,last,change]).all() or first>=last or change==0:
            excluded.append({"video_id":ident,"source_file":author_key,"start_s":first,"end_s":last,"box_height_delta_cm":change})
            continue
        category="lifting" if change>0 else "lowering"
        primary=(round(first*10),round(last*10))
        active=g["frame_idx"].between(*primary)
        if g["gt_active_phase"].isna().any() or not np.array_equal(active.to_numpy(),g["gt_active_phase"].to_numpy()):
            raise ValueError(f"Author timestamp join disagrees with prior annotation join for {ident}")
        copy=g.copy()
        copy["gold_phase"]=np.where(active,category,"other")
        rows.append(copy)
        events[(ident,category)]=primary
    return (
        pd.concat(rows,ignore_index=True),events,("lifting","lowering"),
        {"dataset":"SAFELIFT","data_doi":"10.5281/zenodo.18243098",
         "annotation_file_sha256":sha(args.annotations),"participant_count":len(groups["test"]),
         "valid_reference_events":dict(Counter(label for _,label in events)),
         "excluded_author_intervals":excluded,
         "scope":"Whole-second author start/end and sign of measured box elevation change. Carrying is outside the source taxonomy."},
    )


def utkinect(args):
    features=pd.read_parquet(args.data)
    gold=pd.read_parquet(args.reference)
    if not gold["split"].eq("external_test").all() or gold["video_id"].nunique()!=20:
        raise ValueError("Expected the complete external UTKinect evaluation manifest")
    if not set(features["video_id"]).issubset(gold["video_id"]):
        raise ValueError("Unexpected UTKinect feature sequence")
    events={}
    for row in gold[gold["gold_phase"].eq("carrying")].groupby("video_id")["frame_idx"].agg(["min","max"]).itertuples():
        events[(row.Index,"carrying")]=(int(row.min),int(row.max))
    observed=features.merge(gold[["video_id","frame_idx","gold_phase"]],on=["video_id","frame_idx"],validate="one_to_one",how="left")
    return observed,events,("carrying",),{
        "dataset":"UTKinect-Action3D","source_url":"https://cvrc.ece.utexas.edu/KinectDatasets/HOJ3D.html",
        "reference_parquet_sha256":sha(args.reference),"participant_count":gold["group_id"].nunique(),
        "valid_reference_events":dict(Counter(label for _,label in events)),
        "scope":"Author interval on observed RGB indices. Unannotated frames excluded from metrics. Approximate 15-to-10 Hz resampling; report boundaries as sampled frame offsets, not physical seconds.",
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    modes=parser.add_subparsers(dest="dataset",required=True)
    sf=modes.add_parser("safelift")
    sf.add_argument("--data",type=Path,required=True)
    sf.add_argument("--annotations",type=Path,required=True)
    sf.add_argument("--videos",type=Path,required=True)
    ut=modes.add_parser("utkinect")
    ut.add_argument("--data",type=Path,required=True)
    ut.add_argument("--reference",type=Path,required=True)
    args=parser.parse_args()
    frames,events,labels,meta={"safelift":safelift,"utkinect":utkinect}[args.dataset](args)
    matched=match_predictions(frames,args.checkpoint).dropna(subset=["gold_phase"])
    if matched.empty:
        raise ValueError("There are no common annotated frames")
    values,event_values,detail=evaluate(matched,events,labels)
    result={**meta,"prediction_checkpoint_sha256":sha(args.checkpoint),
            "candidate_frames":len(frames),"evaluated_common_frames":len(matched),
            "evaluated_videos":matched["video_id"].nunique(),
            "gold_support_on_common_frames":matched["gold_phase"].value_counts().to_dict(),
            "frame_metrics":values,"event_metrics":event_values,
            "event_protocol":{"minimum_contiguous_prediction_frames":MIN_EVENT_FRAMES,
                              "minimum_interval_iou":EVENT_IOU,
                              "unscored":"Videos without any common positive reference frame are counted separately."}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    matched[["video_id","frame_idx","gold_phase","rules","temporal_ergonet"]].to_csv(args.out.with_suffix(".csv"),index=False)
    args.out.with_name(args.out.stem+"_event_examples.json").write_text(json.dumps(detail,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
