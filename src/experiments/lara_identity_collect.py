"""Collect detector outputs and blind identity sheets on the fixed LARa holdout."""
import argparse
import gzip
import json
import random
import shutil
import sys
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("data/ergopose-mmh-v2")
SOURCE = Path("data/sources/lara-v3/rgb-v3.zip")
DATASET = ROOT / "lara-v3-rgb-full"
PROCESSOR = ROOT / "lara-v3-full-work/processor"
sys.path.insert(0, str(PROCESSOR))
from build_dataset import decode_video_nvdec
from occlusion_kalman import blur_face_from_keypoints
from pose_extractors import YOLOPoseExtractor

FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
LABEL_COLORS = ("#43edff", "#ffd94f", "#f678b0", "#c0ff86", "#c9a9ff", "#ffa66d")


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def clothing_histogram(hsv, box, kpts, conf):
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    visible = [j for j in (5, 6, 11, 12) if conf[j] >= 0.35]
    if len(visible) >= 3:
        points = kpts[visible]
        a, b = points.min(axis=0)
        c, d = points.max(axis=0)
        if c - a >= 0.12 * width and d - b >= 0.15 * height:
            x0, x1 = a, c
            y0, y1 = b + (d-b)*.05, d
        else:
            x0, y0, x1, y1 = (x0+width*.23, y0+height*.22, x1-width*.23, y0+height*.60)
    else:
        x0, y0, x1, y1 = (x0+width*.23, y0+height*.22, x1-width*.23, y0+height*.60)
    h, w = hsv.shape[:2]
    x0, x1 = np.clip([int(x0), int(np.ceil(x1))], 0, w)
    y0, y1 = np.clip([int(y0), int(np.ceil(y1))], 0, h)
    patch = hsv[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    hue, saturation, value = (patch[..., i] for i in range(3))
    chromatic = (saturation >= 65) & (value >= 55)
    bins = np.where(chromatic, 4 + hue.astype(np.int16) // 15, value.astype(np.int16) // 64)
    counts = np.bincount(bins.ravel(), minlength=16)
    return (counts / counts.sum()).round(5).tolist()


def anchors(sequence, rng, protocol):
    n = len(sequence)
    routine = [round((n - 1)*fraction) for fraction in protocol["routine_fractions"]]
    seeds = [min(n - 1, round(10 * sec)) for sec in protocol["initial_seconds"]]
    crowded = []
    for a, b in ((.18, .48), (.52, .92)):
        pool = [i for i in range(round(n*a), round(n*b))
                if len(sequence[i]) >= 2 and min(abs(i-j) for j in routine) >= 20]
        if pool:
            crowded.append(rng.choice(pool))
    counts = [len(people) for people in sequence]
    recovery = []
    for a,b in ((.23,.58),(.62,.91)):
        pool = []
        for i in range(round(n*a), round(n*b)):
            if counts[i] == 0 or min(abs(i-j) for j in routine + crowded) < 20:
                continue
            middle = min(counts[i-10:i-3])
            if counts[i] > middle and max(counts[i-20:i-11]) > middle:
                pool.append(i)
        if pool:
            recovery.append(rng.choice(pool))
    return {"initial": seeds, "routine": routine, "crowded": crowded, "recovery": recovery}


def panel(path, detections, idx, kind):
    frame = cv2.imread(str(path))
    assert frame is not None
    redacted = frame
    for _, keypoints, confidences in detections:
        redacted = blur_face_from_keypoints(redacted, keypoints, confidences)
    original_h, original_w = frame.shape[:2]
    panel_w = 544
    panel_h = 294
    scale = min(panel_w / original_w, (panel_h - 22) / original_h)
    resized = cv2.resize(redacted, (round(original_w*scale), round(original_h*scale)), interpolation=cv2.INTER_AREA)
    picture = Image.new("RGB", (panel_w, panel_h), "#17212b")
    ox = (panel_w-resized.shape[1])//2
    oy = 22
    picture.paste(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)), (ox,oy))
    draw = ImageDraw.Draw(picture)
    draw.text((6,3), f"{kind} | n={idx:04d} | {idx/10:.1f}s | {len(detections)} detections", fill="#ffffff",font=FONT)
    for j, (box, _, _) in enumerate(detections):
        a, b, c, d = box
        x0,y0,x1,y1 = [round(x) for x in (ox+a*scale, oy+b*scale, ox+c*scale, oy+d*scale)]
        color = LABEL_COLORS[j % len(LABEL_COLORS)]
        label = chr(ord("A")+j)
        draw.rectangle((x0,y0,x1,y1), outline=color, width=2)
        draw.rectangle((x0,y0,x0+15,y0+16),fill=color)
        draw.text((x0+2,y0),label,fill="#14202a",font=FONT)
    return picture


def sheet(path, pictures, title):
    width, height = pictures[0].size
    cols = 2 if len(pictures) <= 8 else 3
    combined = Image.new("RGB", (cols*width, ((len(pictures)+cols-1)//cols)*height+24), "#111923")
    ImageDraw.Draw(combined).text((6,3),title,fill="#ffffff",font=FONT)
    for j, pic in enumerate(pictures):
        combined.paste(pic, (j%cols*width, j//cols*height+24))
    combined.save(path, quality=82, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    protocol_hash = sha256(args.protocol.read_bytes()).hexdigest()
    seed = protocol["sampling_seed"]
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    sheet_dir = args.out / "sheets"
    sheet_dir.mkdir(exist_ok=True)
    manifest = json.loads((DATASET / "sources.json").read_text())
    source_by_id = {r["video_id"]:r for r in manifest["videos"]}
    chosen = [source_by_id[r["video_id"]] for r in protocol["videos"]]
    assert all(v["split"] == "test" for v in chosen)
    assert Counter(r["scenario"] for r in chosen) == {"L01":4,"L02":4,"L03":4}
    assert len({r["participant_group"] for r in chosen}) == 3
    output_manifest = args.out / "holdout_manifest.json"
    weights = Path("yolo11s-pose.pt")
    run = {
        "protocol_sha256": protocol_hash,"sampling_seed": seed, "fps": 10, "videos": [],
        "weights_sha256": sha256(weights.read_bytes()).hexdigest(),
        "processor_sha256": {name: sha256((PROCESSOR/name).read_bytes()).hexdigest()
                             for name in ("build_dataset.py", "pose_extractors.py", "occlusion_kalman.py")},
        "samples": protocol["review"],
    }
    if output_manifest.exists():
        previous = json.loads(output_manifest.read_text())
        if any(previous[k] != value for k,value in run.items() if k != "videos"):
            raise ValueError("Existing result was collected under a different protocol or model")
        run = previous
    completed = {v["video_id"] for v in run["videos"]}
    model = YOLOPoseExtractor(weights=str(weights), device="cuda:0")
    for number, row in enumerate(chosen, 1):
        video = row["video_id"]
        if video in completed:
            continue
        print(f"[{number}/{len(chosen)}] {video} {row['split']}", flush=True)
        with tempfile.TemporaryDirectory(prefix="lara-track-") as tmp:
            tmp = Path(tmp)
            video_path = tmp / f"{video}.mp4"
            with ZipFile(SOURCE) as archive, archive.open(row["source_archive_member"]) as src, video_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            frame_paths = decode_video_nvdec(video_path, tmp/"frames", target_fps=10)
            assert len(frame_paths) == row["decoded_at_10hz"], (video, len(frame_paths), row["decoded_at_10hz"])
            sequences, poses = [], []
            for start in range(0,len(frame_paths),32):
                imgs = [cv2.imread(str(path)) for path in frame_paths[start:start+32]]
                assert all(img is not None for img in imgs)
                detections = model.predict_all_batch(imgs)
                for img, people in zip(imgs, detections, strict=True):
                    # Spatial labels A, B, ... give no hint about either method.
                    people = sorted(people, key=lambda row: (float(row[0][0]), float(row[0][1])))
                    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                    sequences.append([{"box": box.round(2).tolist(), "appearance": clothing_histogram(hsv, box, pts, conf)}
                                      for box, pts, conf in people])
                    poses.append(people)
            a = anchors(sequences, random.Random(f"{seed}/{video}"), protocol)
            for j, endpoint in enumerate(a["recovery"],1):
                sequence = [endpoint-12,endpoint-8,endpoint-4,endpoint]
                tiles = [panel(frame_paths[i], poses[i], i, "recovery endpoint" if i==endpoint else "context")
                         for i in sequence]
                sheet(sheet_dir/f"{number:02d}-recovery{j}.jpg",tiles,f"{video} at {endpoint/10:.1f}s")
            for tag, kinds in (("init", ("initial",)), ("review", ("routine", "crowded"))):
                ordered = sorted((i,k) for k in kinds for i in a[k])
                tiles = [panel(frame_paths[i], poses[i], i, key) for i,key in ordered]
                sheet(sheet_dir/f"{number:02d}-{tag}.jpg", tiles, f"{number:02d} {video} {row['split']} | independent identity review")
            run["videos"].append({**row, "study_id": number, "anchors": a,
                                  "total_frames":len(sequences), "image_shape": list(imgs[-1].shape[:2])})
            with gzip.open(args.out/f"{video}.detections.json.gz", "wt", encoding="utf-8") as f:
                json.dump(sequences, f, separators=(",", ":"))
            temporary = output_manifest.with_suffix(".json.tmp")
            save_json(temporary, run)
            temporary.replace(output_manifest)
            print(f"  frames={len(sequences)} crowded_anchors={len(a['crowded'])}", flush=True)


if __name__ == "__main__":
    main()
