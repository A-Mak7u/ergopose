"""Prepare the six synchronized DaRA fixed-camera views as a local RGB supplement."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose_extractors import YOLOPoseExtractor

# Source camera time is n * 1001/30000 seconds. Sample the first source
# frame in each tenth-of-a-second bin, preserving n for the annotation join.
FPS_EXPRESSION = "select=not(eq(floor(n*1001/3000)\\,floor((n-1)*1001/3000))),scale=960:-2"
BATCH = 32


def sampled_source_indices(number_of_frames):
    native = np.arange(number_of_frames)
    return native[native*1001//3000 != (native-1)*1001//3000]


def decode(video, out):
    args = ["ffmpeg", "-y", "-v", "error", "-filter_threads", "1", "-hwaccel", "cuda", "-i", str(video),
            "-vf", FPS_EXPRESSION, "-fps_mode", "vfr", "-q:v", "3", "-start_number", "0", str(out/"%06d.jpg")]
    run = subprocess.run(args, capture_output=True)
    if run.returncode:
        subprocess.run([arg for arg in args if arg not in {"-hwaccel", "cuda"}], check=True, capture_output=True)
    return sorted(out.glob("*.jpg"))


def mask_region(image, bounds):
    height, width = image.shape[:2]
    x0, y0, x1, y1 = bounds
    a, c = np.clip([int(np.floor(x0)), int(np.ceil(x1))], 0, width)
    b, d = np.clip([int(np.floor(y0)), int(np.ceil(y1))], 0, height)
    if c-a < 2 or d-b < 2:
        return None
    patch = image[b:d, a:c]
    # Small constant tiles prevent details from being recovered in small distant faces.
    reduced = cv2.resize(patch, (min(3, c-a), min(3, d-b)), interpolation=cv2.INTER_AREA)
    image[b:d, a:c] = cv2.resize(reduced, (c-a, d-b), interpolation=cv2.INTER_NEAREST)
    return [int(a), int(b), int(c), int(d)]


def redact_person(image, box, kpts, score):
    x0,y0,x1,y1 = box
    width,height = x1-x0, y1-y0
    face = kpts[:5][score[:5] >= .25]
    face = face[np.isfinite(face).all(axis=1)]
    if len(face):
        lo, hi = face.min(axis=0), face.max(axis=0)
        margin_x = max(4, min(.24 * width, .11 * height))
        margin_y = max(5, .10 * height)
        rectangle = [lo[0]-margin_x, lo[1]-1.20*margin_y, hi[0]+margin_x, hi[1]+margin_y]
    else:
        rectangle = [x0, y0, x1, y0+.29*height]
    return mask_region(image, rectangle), bool(len(face))


def save_frame(args):
    redacted, target = args
    encoded, data = cv2.imencode(".jpg", redacted, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not encoded:
        raise OSError(f"Could not encode {target}")
    content = data.tobytes()
    target.write_bytes(content)
    return sha256(content).hexdigest()


def sheet(samples, name, target):
    thumb_size = 470, 292
    output = Image.new("RGB", (thumb_size[0]*2, thumb_size[1]*4+23), "#19212b")
    ImageDraw.Draw(output).text((7,4), name + " | retained RGB redaction review", fill="#ffffff")
    for j, (image, row) in enumerate(samples):
        preview = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        preview.thumbnail((thumb_size[0], thumb_size[1]-23))
        x, y = j%2*thumb_size[0], j//2*thumb_size[1]+23
        output.paste(preview, (x, y+19))
        details = f"{row['native_timestamp_s']:.2f}s | {row['persons_detected']} people | {row['fallback_masks']} fallback masks"
        ImageDraw.Draw(output).text((x+6,y+3),details,fill="#ffffff")
    output.save(target, quality=88, optimize=True)


def process_video(video, source, stage, model, io):
    directory = stage/"images"/video["video_id"]
    directory.mkdir(parents=True, exist_ok=True)
    chosen = sampled_source_indices(int(video["clock"]["nb_frames"]))
    anchor = set(np.linspace(.04,.96,8).round(3) * (len(chosen)-1))
    anchor = {round(i) for i in anchor}
    assert len(anchor) == 8
    frames = []
    review = []
    pose_counts = Counter()
    with TemporaryDirectory(prefix="ergopose-dara-") as temporary:
        image_files = decode(source/"extracted"/video["archive_member"], Path(temporary))
        if len(image_files) != len(chosen):
            raise ValueError(f"Source frame schedule mismatch: {len(image_files)} vs {len(chosen)}")
        for start in range(0,len(image_files),BATCH):
            batch = list(io.map(lambda path: cv2.imread(str(path)), image_files[start:start+BATCH]))
            detections = model.predict_all_batch(batch)
            jobs = []
            metadata = []
            for idx, (frame, people) in enumerate(zip(batch,detections,strict=True), start=start):
                saved = []
                fallback = 0
                for box, kpts, score in people:
                    mask, had_face = redact_person(frame, box, kpts, score)
                    fallback += int(mask is not None and not had_face)
                    saved.append({"person_box": box.round(2).tolist(), "keypoints": kpts.round(2).tolist(),
                                  "confidence": score.round(3).tolist(), "mask_box": mask})
                native = int(chosen[idx])
                relative = directory.relative_to(stage) / f"frame_{native:06d}.jpg"
                row = {"frame_id": f"{video['video_id']}_{native:06d}", "video_id": video["video_id"],
                       "split": video["split"], "group_id": video["group_id"], "native_frame_idx": native,
                       "native_timestamp_s": native*1001/30000, "sample_bin_10hz": idx,
                       "image_path": relative.as_posix(), "persons_detected": len(saved), "fallback_masks": fallback,
                       "people_json": json.dumps(saved, separators=(",",":"), allow_nan=False)}
                metadata.append(row)
                jobs.append((frame, stage/relative))
                pose_counts[len(saved)] += 1
                if idx in anchor:
                    review.append((frame.copy(),row))
            digests = io.map(save_frame, jobs)
            for row, digest in zip(metadata,digests,strict=True):
                row["jpeg_sha256"] = digest
                frames.append(row)
    sheet(review, video["video_id"], stage/"qa"/f"{video['video_id']}.jpg")
    selected = [row for _, row in review]
    return frames, selected, dict(sorted(pose_counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("yolo11s-pose.pt"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = json.loads((args.dataset/"source_verification.json").read_text())
    fixed = [v for v in manifest["videos"] if v["media"] == "fixed"]
    target = args.dataset / "fixed_rgb"
    stage = args.dataset / ".fixed_rgb_assembling"
    if target.exists() or stage.exists():
        raise FileExistsError(target if target.exists() else stage)
    (stage/"qa").mkdir(parents=True)
    model = YOLOPoseExtractor(weights=str(args.weights), device="cuda:0")
    data, review_index, per_video = [], [], []
    with ThreadPoolExecutor(max_workers=6) as io:
        for v in fixed:
            print("Processing",v["video_id"],flush=True)
            frames, chosen, counts = process_video(v,args.source,stage,model,io)
            data.extend(frames)
            review_index.extend({k:value for k,value in row.items() if k != "people_json"} for row in chosen)
            per_video.append({"video_id":v["video_id"],"frames":len(frames),"person_count_histogram":counts})
            print(v["video_id"],len(frames),counts,flush=True)
    table = pd.DataFrame(data)
    truth = pd.read_parquet(args.dataset/"cc01_native_reference.parquet")
    assert len(fixed) == 6 and table["frame_id"].is_unique and table["image_path"].is_unique
    assert table["split"].eq("external_test").all() and table["group_id"].nunique() == 1
    assert len(review_index) == 48 and table.groupby("video_id").size().nunique() == 1
    reference = truth[truth["native_frame_idx"].isin(table["native_frame_idx"])].copy()
    assert len(reference) == table["native_frame_idx"].nunique()*3
    assert not reference.duplicated(["subject_id","native_frame_idx"]).any()
    repeated = table.groupby("jpeg_sha256").agg(frames=("frame_id","size"), cameras=("video_id","nunique"))
    table.to_parquet(stage/"metadata.parquet",index=False,compression="zstd")
    reference.to_parquet(stage/"cc01_reference_at_sampled_frames.parquet",index=False,compression="zstd")
    quality = {"frames":len(table),"videos":len(fixed),"participants_in_recording":3,
               "source_session_hours":float(fixed[0]["clock"]["duration"])/3600,
               "fixed_camera_hours":sum(float(v["clock"]["duration"]) for v in fixed)/3600,
               "unique_jpeg_digests":int(table["jpeg_sha256"].nunique()),
               "duplicate_jpeg_rows":int(len(table)-table["jpeg_sha256"].nunique()),
               "exact_hashes_shared_across_views":int(repeated["cameras"].gt(1).sum()),
               "sampled_subject_label_rows":len(reference),
               "sampled_subject_label_rows_with_consensus":int(reference["consensus_cc01"].notna().sum()),
               "visual_qc_sample_frames":len(review_index),"video_summary":per_video,
               "sha256_weights":sha256(args.weights.read_bytes()).hexdigest(),
               "split":"external_test", "group_id":"dara_session_02",
               "privacy":"Per-person pixelation from observed YOLO face landmarks and top-of-box fallback. Faces missed by the detector require visual audit.",
               "association":"Label rows link to source time and participant. Pose detections have no inferred subject ID.",
               "source_doi":manifest["doi"],"license":manifest["license"]}
    (stage/"verification.json").write_text(json.dumps(quality,indent=2)+"\n")
    (stage/"qa"/"review_index.json").write_text(json.dumps(review_index,indent=2)+"\n")
    assert len(pd.read_parquet(stage/"metadata.parquet",columns=["frame_id"])) == len(table)
    stage.rename(target)
    print(json.dumps(quality,indent=2),flush=True)


if __name__ == "__main__":
    main()
