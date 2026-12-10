"""Measure recovery after a controlled gap in observed detections.

The three frozen selectors receive identical endpoint observations. A controlled
gap removes all proposals immediately before the endpoint. This tests the
tracker's handling of missing detections, independent of the real-scene sample.
"""
import argparse
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path

from lara_identity_methods import largest, follow
from lara_identity_score import result, slot

GAPS = (0, 5, 10, 15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    work = args.work
    report_path = work/"holdout_report.json"
    report = json.loads(report_path.read_text())
    refs = json.loads((work/"reference_review.json").read_text())["videos"]
    manifest = json.loads((work/"holdout_manifest.json").read_text())
    seeds = {v["video_id"]:v for v in report["per_video"]}
    stats = {gap:{name:Counter() for name in ("largest_box","seeded_tracker","automatic_tracker")}
             for gap in GAPS}
    for v in manifest["videos"]:
        clip=v["video_id"]
        with gzip.open(work/f"{clip}.detections.json.gz","rt",encoding="utf-8") as f:
            frames=json.load(f)
        m=seeds[clip]["manual_seed"]
        if m is None:
            continue
        manual=(m[0],slot(m[1]))
        auto=seeds[clip]["automatic_seed"]
        anchors=set(v["anchors"]["routine"])
        for row in refs[clip]["frames"]:
            endpoint,ref=row["frame"],row["reference"]
            if endpoint not in anchors or not ref.isupper():
                continue
            if endpoint-max(GAPS)<=max(manual[0],auto[0]):
                raise ValueError("Controlled gap overlaps an initialization frame")
            for gap in GAPS:
                segment=frames[:endpoint+1]
                segment[endpoint-gap:endpoint]=[[] for _ in range(gap)]
                selection={"largest_box":largest(segment[-1]),
                           "seeded_tracker":follow(segment,*manual)[-1],
                           "automatic_tracker":follow(segment,*auto)[-1]}
                for name,index in selection.items():
                    stats[gap][name][result(ref,index)]+=1
    n=sum(stats[0]["largest_box"].values())
    assert n>0 and all(sum(m.values())==n for methods in stats.values() for m in methods.values())
    assert len({tuple(stats[g]["largest_box"].items()) for g in GAPS})==1
    summary={"holdout_report_sha256":sha256(report_path.read_bytes()).hexdigest(),
             "matched_endpoints":n,
             "protocol":"Independently labelled routine endpoints with a visible matching detection and a confirmed initial human seed. For 5, 10 or 15 frames before each unchanged endpoint, all proposals within the gap are removed, with no synthetic box injection and no method retuning.",
             "scope":"This is a proposal-missing stress test. The separate verified physical occlusion sample remains observational.",
             "by_gap_frames":stats}
    (work/"dropout_report.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
