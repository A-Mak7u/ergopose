"""Compare ErgoPose on identical frames against source LARa handling labels.

The output concerns coarse handling (not lift direction or REBA). This is an
exploratory development comparison, using a checkpoint trained on non-LARa data.
"""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablation_and_crossval import interval_scores
from ergonomics import PHASE_NAMES
from train_temporal import ErgonomicWindowDataset, TemporalErgoNet

PREDICTED_HANDLING = {"preparation", "lifting", "lowering"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gold = pd.read_parquet(args.reference, columns=["frame_id", "video_id", "source_activity", "split"])
    if not gold["frame_id"].is_unique or gold["split"].eq("test").any():
        raise ValueError("Expected a unique LARa development reference")
    data = pd.read_parquet(args.rgb)
    data = data[data["video_id"].isin(gold["video_id"].unique())].reset_index(drop=True)
    if data["split"].eq("test").any():
        raise ValueError("Held-out LARa frames must stay out of the diagnostic")
    if not data["frame_id"].is_unique or not set(gold["frame_id"]).issubset(data["frame_id"]):
        raise ValueError("RGB and annotation frame IDs do not match")
    windows = ErgonomicWindowDataset(data)
    torch.set_num_threads(4)
    model = TemporalErgoNet().eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    loader = torch.utils.data.DataLoader(windows, batch_size=128)
    with torch.inference_mode():
        predicted = np.concatenate([model(x)[1].argmax(1).numpy() for x, _, _ in loader])
    inferred = data.iloc[windows.window_end_rows][["frame_id", "video_id", "phase", "split"]].copy()
    inferred["temporal_phase"] = np.asarray(PHASE_NAMES)[predicted]
    matched = gold.merge(inferred, on=["frame_id", "video_id", "split"], validate="one_to_one")
    matched["gt_active_phase"] = matched["source_activity"].str.startswith("Handling(")
    with args.checkpoint.open("rb") as stream:
        checkpoint = file_digest(stream, "sha256").hexdigest()
    results = {
        "scope": "Diagnostic on geometrically aligned development windows. Source Handling(upwards/centred/downwards) describes handling posture; it does not identify lift or lower direction. The comparison uses a proxy from model phases.",
        "predicate": {"source_positive": "source_activity starts with Handling(", "prediction_positive": sorted(PREDICTED_HANDLING)},
        "checkpoint_sha256": checkpoint, "reference_frames": len(gold), "common_frames": len(matched),
        "source_counts_on_common_frames": dict(Counter(matched["source_activity"])),
        "groups": {},
    }
    for name, sub in [("all", matched), *matched.groupby("split")]:
        results["groups"][name] = {
            "videos": sub["video_id"].nunique(), "source_positive_frames": int(sub["gt_active_phase"].sum()),
            "rules": interval_scores(sub, sub["phase"].isin(PREDICTED_HANDLING).to_numpy()),
            "temporal_ergonet": interval_scores(sub, sub["temporal_phase"].isin(PREDICTED_HANDLING).to_numpy()),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    matched.to_csv(args.out.with_suffix(".csv"), index=False)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
