"""Build a grouped YOLO dataset from reviewed and publisher cargo boxes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import tempfile

from PIL import Image, ImageOps


CLASSES = {0: "long_tool", 1: "other_carried_cargo"}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def yolo_label(class_id, xyxy, width, height):
    if class_id not in CLASSES or len(xyxy) != 4 or min(width, height) <= 0:
        raise ValueError("Invalid class, box or image shape")
    x1, y1, x2, y2 = map(float, xyxy)
    if not all(math.isfinite(x) for x in (x1, y1, x2, y2)):
        raise ValueError("Box coordinates must be finite")
    x1, x2 = max(0., x1), min(width, x2)
    y1, y2 = max(0., y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box is empty in the source image")
    return (class_id, (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height)


def assign_splits(rows):
    groups_by_source = defaultdict(set)
    explicit = {}
    for row in rows:
        group, split = row["group"], row.get("split")
        if not group:
            raise ValueError("Every image needs a source group")
        groups_by_source[row["source"]].add(group)
        if split is None:
            continue
        if split not in ("train", "val"):
            raise ValueError(f"Unexpected split {split}")
        if explicit.setdefault(group, split) != split:
            raise ValueError(f"Group {group} appears in both splits")
    result = explicit.copy()
    for groups in groups_by_source.values():
        unwritten = sorted(groups - result.keys(), key=lambda g: hashlib.sha256(g.encode()).hexdigest())
        count = min(len(unwritten) - 1, max(1, round(len(unwritten) * .2))) if len(unwritten) > 1 else 0
        result.update({group: "val" if i < count else "train" for i, group in enumerate(unwritten)})
    return result


def manifest_rows(path):
    contents = json.loads(path.read_text())
    for raw in contents.get("rows", contents.get("images", [])):
        row = dict(raw)
        row["file"] = (path.parent / row.get("file", row.get("image_path"))).resolve()
        row["group"] = row.get("group", row.get("group_id"))
        row["source"] = str(row.get("source", path.parent.name))
        row["boxes"] = row.get("boxes", row.get("objects", []))
        row["input_manifest"] = str(path.resolve())
        yield row


def checked_image(row):
    path = row["file"]
    with Image.open(path) as image:
        image.load()
        width, height = ImageOps.exif_transpose(image).size
    if (row.get("width", width), row.get("height", height)) != (width, height):
        raise ValueError(f"Annotation image size differs from the file: {path}")
    labels = sorted(yolo_label(int(box["class_id"]), box["xyxy"], width, height) for box in row["boxes"])
    if not labels and row.get("negative") is not True:
        raise ValueError(f"Missing explicit negative review for unlabeled image: {path}")
    if labels and row.get("negative") is True:
        raise ValueError(f"An annotated positive image is marked negative: {path}")
    return labels, digest(path)


def holdout_overlap(row, aliases):
    def normalized(value):
        return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(value or ""))

    lineage = tuple(normalized(row.get(key)) for key in ("video_id", "group", "file"))
    return any(alias in value for alias in map(normalized, aliases) if alias for value in lineage)


def export_dataset(manifests, target, exclude_reference=None):
    rows = [row for path in manifests for row in manifest_rows(path)]
    blocked = set()
    if exclude_reference is not None:
        reference = json.loads(exclude_reference.read_text())
        blocked = {clip["video_id"] for clip in reference["clips"]}
        aliases = blocked | {clip["author_video_id"] for clip in reference["clips"] if clip.get("author_video_id")}
        if any(holdout_overlap(row, aliases) for row in rows):
            raise ValueError("A training row comes from the external video holdout")
    splits = assign_splits(rows)
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Dataset export already exists: {target}")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".carry-labels-") as temp:
        staged = Path(temp) / "data"
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (staged / kind / split).mkdir(parents=True)
        output, seen = [], {}
        counts = defaultdict(Counter)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for row, (labels, sha) in zip(rows, pool.map(checked_image, rows), strict=True):
                split, source, group = splits[row["group"]], row["source"], row["group"]
                if sha in seen:
                    if seen[sha] != (split, labels):
                        raise ValueError(f"Duplicate RGB with different split or labels: {row['file']}")
                    continue
                seen[sha] = split, labels
                stem = f"image-{len(output):06}"
                (staged / "images" / split / (stem + row["file"].suffix.lower())).symlink_to(row["file"])
                strings = [" ".join([str(cls), *(f"{value:.8f}" for value in box)]) for cls, *box in labels]
                (staged / "labels" / split / f"{stem}.txt").write_text(
                    "\n".join(strings) + ("\n" if strings else ""),
                )
                counts[(source, split)].update(images=1, explicit_negatives=int(not labels))
                counts[(source, split)].update(f"objects_{key}" for key, *_ in labels)
                output.append({"file": str(row["file"]), "image_sha256": sha, "group": group, "split": split,
                               "source": source, "labels": len(labels), "data_stem": stem,
                               "video_id": row.get("video_id"), "frame_idx": row.get("frame_idx", row.get("tick")),
                               "input_manifest": row["input_manifest"]})
        totals = {split: sum((c for (_, part), c in counts.items() if part == split), Counter())
                  for split in ("train", "val")}
        if any(not totals[split]["images"] for split in totals):
            raise ValueError("Train and validation both require images")
        if any(not totals["train"][f"objects_{key}"] for key in CLASSES):
            raise ValueError("Training needs reviewed examples of both target classes")
        data = {"path": str(target), "train": "images/train", "val": "images/val", "names": CLASSES}
        (staged / "cargo.yaml").write_text(json.dumps(data, indent=2) + "\n")
        summary = {"data_config": str(target / "cargo.yaml"), "class_names": CLASSES,
                   "counts": {f"{source}:{split}": dict(value) for (source, split), value in counts.items()},
                   "totals": {name: dict(value) for name, value in totals.items()},
                   "duplicate_images_with_same_labels_removed": len(rows) - len(output),
                   "input_manifests": {str(f): digest(f) for f in manifests},
                   "excluded_video_ids": sorted(blocked), "group_splits": splits, "rows": output}
        (staged / "dataset_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.replace(target)
    print(json.dumps({"totals": totals, "group_count": len(splits), "data": str(target / "cargo.yaml")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-reference", type=Path)
    args = parser.parse_args()
    export_dataset(args.manifests, args.output, args.exclude_reference)


if __name__ == "__main__":
    main()
