"""Prepare time-ordered UTKinect RGB and source carry references for local evaluation."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import pandas as pd

SOURCE = "https://cvrc.ece.utexas.edu/KinectDatasets/HOJ3D.html"
EXPECTED_ZIP_BYTES = 1835213149
CLIP = re.compile(r"^(s\d{2}_e\d{2})$")
MEMBER = re.compile(r"^RGB/(s\d{2}_e\d{2})/colorImg(\d+)\.jpg$")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def label_file(source):
    data={}
    for line in source.read_text(encoding="utf-8-sig").splitlines():
        clean=line.strip()
        if not clean:
            continue
        if CLIP.fullmatch(clean):
            clip=clean
            data[clip]={}
            continue
        label,bounds=clean.split(":",1)
        fields=bounds.lower().split()
        if len(fields)!=2 or label in data[clip]:
            raise ValueError(f"Malformed source action row: {line}")
        data[clip][label]=None if "nan" in fields else tuple(map(int,fields))
    if len(data)!=20 or sum(actions.get("carry") is not None for actions in data.values())!=19:
        raise ValueError("Unexpected official UTKinect clip and carry counts")
    return data


def rgb_members(archive):
    result={}
    for name in archive.namelist():
        match=MEMBER.fullmatch(name)
        if match:
            clip,frame=match.groups()
            result.setdefault(clip,[]).append((int(frame),name))
    for files in result.values():
        files.sort()
        if any(a[0]>=b[0] for a,b in zip(files,files[1:])):
            raise ValueError("Duplicate native RGB frame index")
    return result


def retained_frames(files):
    # The authors report about 15 acquired RGB observations per second.
    # No reliable absolute capture timestamps are published alongside these JPEGs.
    return [files[i*3//2] for i in range((len(files)*2+2)//3) if i*3//2 < len(files)]


def encode(archive, files, output, log):
    temporary=output.with_suffix(".partial.mp4")
    cmd=["ffmpeg","-nostdin","-y","-v","error","-threads","2",
         "-f","image2pipe","-framerate","10","-vcodec","mjpeg","-i","pipe:0",
         "-an","-threads","2","-c:v","libx264","-crf","14","-preset","veryfast",
         "-pix_fmt","yuv420p",str(temporary)]
    with log.open("w") as errors, subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=errors) as proc:
        for _, member in files:
            proc.stdin.write(archive.read(member))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Could not encode {output}; see {log}")
    observed=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
                                      "stream=nb_frames,avg_frame_rate","-of","json",str(temporary)])
    stream,=json.loads(observed)["streams"]
    if (int(stream["nb_frames"]),stream["avg_frame_rate"]) != (len(files),"10/1"):
        raise ValueError(f"FFmpeg frame count or cadence mismatch for {output}")
    temporary.replace(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    labels_path=args.source/"actionLabel.txt"
    zip_path=args.source/"RGB.zip"
    if zip_path.stat().st_size!=EXPECTED_ZIP_BYTES:
        raise ValueError("Unexpected official RGB archive byte count")
    reference=label_file(labels_path)
    media=args.out/"nominal_10hz"
    media.mkdir(parents=True,exist_ok=True)
    json_rows=[]
    clips=[]
    zip_hash=sha(zip_path)
    with ZipFile(zip_path) as archive:
        by_clip=rgb_members(archive)
        if set(by_clip)!=set(reference):
            raise ValueError("Mismatched RGB and annotation clip IDs")
        for clip,files in sorted(by_clip.items()):
            chosen=retained_frames(files)
            labels=reference[clip]
            video=media/f"{clip}.mp4"
            encode(archive,chosen,video,media/f"{clip}.log")
            for i,(source_id,member) in enumerate(chosen):
                memberships=[label for label, span in labels.items()
                             if span is not None and span[0]<=source_id<=span[1]]
                action=memberships[0] if len(memberships)==1 else None
                json_rows.append({"video_id":clip,"frame_idx":i,"native_frame_id":source_id,
                                  "native_archive_member":member,"sample_clock_s":i/10,
                                  "group_id":"utkinect_"+clip.split("_")[0],
                                  "split":"external_test","author_activity":action,
                                  "gold_phase":"carrying" if action=="carry" else
                                               ("other" if action is not None else None)})
            clips.append({"video_id":clip,"participant_id":clip.split("_")[0],
                          "original_jpeg_frames":len(files),"sampled_frames":len(chosen),
                          "author_intervals_by_native_id":labels,"nominal_media_sha256":sha(video)})
            print(clip,len(files),len(chosen),flush=True)
    rows=pd.DataFrame(json_rows)
    assert rows.groupby("video_id").group_id.nunique().eq(1).all()
    assert not rows.duplicated(["video_id","frame_idx"]).any()
    assert rows[rows["gold_phase"].eq("carrying")]["video_id"].nunique()==19
    rows.to_parquet(args.out/"reference.parquet",index=False)
    manifest={"name":"UTKinect-Action3D local author carry benchmark","source":SOURCE,
              "source_video_sha256":zip_hash,"source_annotations_sha256":sha(labels_path),
              "license":"The official redistribution terms were not verified. Evaluation locally only.",
              "grouping":"All ten actors held out together; group kept by source subject across episodes.",
              "sampling":"Decreasing nominal observation rate to 10 Hz by an explicit dense-index mapping; original IDs remain authoritative for label membership.",
              "timing":"Source RGB IDs are sparse. Report boundaries in sampled frames; sample_clock_s is not physical elapsed time.",
              "negative_rule":"Explicitly labelled other actions only. Source-unlabelled or overlapping cases stay unknown.",
              "reference_counts":dict(Counter(rows["gold_phase"].dropna())),
              "total_sampled_frames":len(rows),"recordings":clips}
    (args.out/"source_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(manifest["reference_counts"],flush=True)


if __name__=="__main__":
    main()
