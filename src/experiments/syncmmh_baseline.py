"""Run a subject-held-out, pose-only SyncMMH carry-task baseline."""

import argparse
import csv
import hashlib
import json
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SOURCE = Path("data/sources/syncmmh")
OUTPUT = Path("data/ergopose-mmh-v2/experiments/syncmmh_overnight")
UTKINECT = OUTPUT.parent / "utkinect_author_carry"
UTKINECT_FPS = 10
UTKINECT_WINDOW = 10
UTKINECT_CONFIDENCE = 0.25
MEMBER = "raw_poses_3d_normalized_carry_revised.txt"
METADATA_URL = "https://raw.githubusercontent.com/s2h22/SyncMMH/b55bb2e4d8d2a6d6426510bbf5f13b2e1da20317/data/metadata.txt"
LABELS = ("walk", "carry")
POSE_CODES = {b"4": "walk", b"6": "carry"}
BASE_TAGS = {"walk": {"gcrv", "gfrv"}, "carry": {"ll2rdf", "lr2ldf"}}
HARDNEG_TAGS = {"lift": {"ll2raf", "lr2laf"}, "push": {"gc", "gf"}, "pull": {"gc", "gf"}}
HARDNEG_CODES = {b"0": "push", b"1": "pull", b"5": "lift"}
WINDOW_FRAMES = 60
STRIDE = 2
SEED = 82
TEMPORAL_SEEDS = (82, 83, 84)
TEMPORAL_EPOCHS = 16
TEMPORAL_BATCH = 128
SUBJECTS = range(2, 26)
RECORDING = re.compile(r"(c[1-5])-s(\d+)-([a-z0-9]+)-([a-z0-9]+)")


@dataclass(frozen=True)
class Trial:
    recording: str
    label: str
    camera: str
    subject: int
    start: int
    end: int


def load_metadata(lines, tags=BASE_TAGS):
    recordings = {}
    eligible = None
    for raw in lines:
        line = raw.strip().lower()
        if not line:
            continue
        if "/" in line:
            if eligible:
                start, end = map(int, line.split("/"))
                if not (0 < start <= end):
                    raise ValueError(f"Invalid author interval: {line}")
                recordings[recording].append(Trial(recording, label, camera, subject, start, end))
            continue
        label, recording = line.split("_", 1)
        camera, subject_text, tag, _ = RECORDING.fullmatch(recording).groups()
        subject = int(subject_text)
        eligible = subject in SUBJECTS and tag in tags.get(label, ())
        if eligible:
            if recording in recordings:
                raise ValueError(f"Duplicate author recording: {recording}")
            recordings[recording] = []
    return recordings


def split_subjects(seed=SEED):
    subjects = list(SUBJECTS)
    random.Random(seed).shuffle(subjects)
    return {"train": sorted(subjects[:16]), "val": sorted(subjects[16:20]), "test": sorted(subjects[20:])}


def match_trial(trials, first, last):
    intersecting = [trial for trial in trials if trial.start <= last and first <= trial.end]
    if len(intersecting) == 1:
        trial = intersecting[0]
        if trial.start <= first <= last <= trial.end:
            return trial
    return None


def pose_blocks(lines, metadata, codes=POSE_CODES):
    recording, label, rows = "", "", []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            if rows:
                yield recording, label, rows
            recording, label, rows = "", "", []
            continue
        key, _, payload = raw.partition(b";")
        if key.lower().endswith(b".mp4"):
            if rows:
                yield recording, label, rows
            recording, label, rows = key[:-4].decode("ascii").lower(), codes.get(payload, ""), []
            continue
        if recording in metadata and label:
            rows.append((int(key), payload))
    if rows:
        yield recording, label, rows


def extract_window(rows, trial):
    center = (trial.start + trial.end) // 2
    first = center - WINDOW_FRAMES // 2
    last = first + WINDOW_FRAMES - 1
    if not trial.start <= first <= last <= trial.end:
        return None, "short_author_interval"
    selected = [(frame, coords) for frame, coords in rows if first <= frame <= last]
    if [frame for frame, _ in selected] != list(range(first, last + 1)):
        return None, "missing_or_unordered_center_frames"
    coords = np.fromstring(b",".join(values for _, values in selected[::STRIDE]), dtype=np.float32, sep=",")
    if coords.size != WINDOW_FRAMES // STRIDE * 66 or not np.isfinite(coords).all():
        return None, "invalid_center_coordinates"
    coords = coords.reshape(-1, 22, 3)
    scale = np.linalg.norm(coords[:, :2].mean(axis=1) - coords[:, 12:14].mean(axis=1), axis=-1)
    if np.any(scale < 1e-5):
        return None, "degenerate_torso"
    return coords, "accepted"


def artifact(prefix, suffix):
    return prefix.with_name(f"{prefix.name}_{suffix}")


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(archive, annotation, prefix):
    with annotation.open(encoding="utf-8-sig") as handle:
        metadata = load_metadata(handle)
    partitions = split_subjects()
    partition_by_subject = {subject: split for split, subjects in partitions.items() for subject in subjects}
    author_counts = Counter(trial.label for trials in metadata.values() for trial in trials)
    diagnostics = {label: Counter() for label in LABELS}
    matched = Counter()
    kept = {}
    with ZipFile(archive) as bundle, bundle.open(MEMBER) as stream:
        for recording, label, rows in pose_blocks(stream, metadata):
            diagnostics[label]["eligible_pose_blocks"] += 1
            trials = metadata[recording]
            trial = match_trial(trials, rows[0][0], rows[-1][0])
            if trial is None or trial.label != label:
                diagnostics[label]["unmatched_pose_blocks"] += 1
                continue
            matched[trial] += 1
            diagnostics[label]["matched_pose_blocks"] += 1
            coords, reason = extract_window(rows, trial)
            diagnostics[label][reason] += 1
            if coords is not None:
                kept[trial] = coords

    trials = sorted((trial for trial in kept if matched[trial] == 1),
                    key=lambda trial: (trial.subject, trial.camera, trial.recording, trial.start))
    windows = np.stack([kept[trial] for trial in trials])
    rows = [{**vars(trial), "split": partition_by_subject[trial.subject]} for trial in trials]
    counts = {split: dict(Counter(row["label"] for row in rows if row["split"] == split)) for split in partitions}
    for split, subjects in partitions.items():
        assert all({row["label"] for row in rows if row["subject"] == subject} == set(LABELS) for subject in subjects), split
    split_by_digest = {}
    duplicate_windows = 0
    for window, row in zip(windows, rows, strict=True):
        digest = hashlib.sha256(window.astype("<f4", copy=False).tobytes()).hexdigest()
        if digest in split_by_digest:
            duplicate_windows += 1
        if split_by_digest.setdefault(digest, row["split"]) != row["split"]:
            raise ValueError(f"Identical coordinate window across partitions: {row['recording']}")
    np.savez_compressed(artifact(prefix, "windows.npz"), windows=windows)
    write_json(artifact(prefix, "manifest.json"), rows)
    report = {
        "source": {"metadata_url": METADATA_URL, "metadata_sha256": sha256(annotation), "archive": str(archive),
                   "archive_sha256": sha256(archive), "member": MEMBER, "member_crc_verified_at_eof": True},
        "labels": {"walk": "gcrv/gfrv at regular camera positions", "carry": "ll2rdf/lr2ldf large box, distant shelves, fixed cameras"},
        "scope": "One fully observed author-interval center window per camera trial. Carry-task classification, with no phase-level labels.",
        "window": {"source_frames": WINDOW_FRAMES, "stride": STRIDE, "pose_frames": windows.shape[1]},
        "seed": SEED, "participants": partitions, "author_counts": dict(author_counts),
        "diagnostics": diagnostics, "unique_matched_counts": dict(Counter(trial.label for trial in matched)),
        "ambiguous_trials_dropped": dict(Counter(trial.label for trial, count in matched.items() if count > 1)),
        "retained_counts": counts, "duplicate_windows_within_split": duplicate_windows, "duplicate_windows_across_splits": 0,
    }
    write_json(artifact(prefix, "data.json"), report)
    print(json.dumps({"retained_counts": counts, "diagnostics": diagnostics}, indent=2), flush=True)


def norm(vector):
    return np.linalg.norm(vector, axis=-1)


def cosine(first, second):
    return (first * second).sum(axis=-1) / np.maximum(norm(first) * norm(second), 1e-6)


def symmetric(values):
    return [values.min(axis=2), values.max(axis=2)]


def upper_pose_channels(shoulder, elbow, wrist, hip):
    torso = shoulder.mean(axis=2) - hip.mean(axis=2)
    scale = np.median(norm(torso), axis=1)[:, None]
    channels = {
        "elbow_flexion_cosine": symmetric(cosine(shoulder - elbow, wrist - elbow)),
        "upper_arm_torso_cosine": symmetric(cosine(elbow - shoulder, torso[:, :, None])),
        "forearm_torso_cosine": symmetric(cosine(wrist - elbow, torso[:, :, None])),
        "wrist_to_hip": symmetric(norm(wrist - hip) / scale[:, :, None]),
        "wrist_to_shoulder": symmetric(norm(wrist - shoulder) / scale[:, :, None]),
        "wrist_separation": [norm(wrist[:, :, 0] - wrist[:, :, 1]) / scale],
    }
    return channels, torso, scale


def pose_channels(windows):
    # Normalized Y uses image height. Put it on the image-width scale used by X and Z.
    points = windows * np.array([1.0, 1080 / 1920, 1.0], dtype=np.float32)
    shoulder, elbow, wrist, hip, knee, ankle = (points[:, :, index:index + 2] for index in (0, 2, 4, 12, 14, 16))
    upper_features, torso, scale = upper_pose_channels(shoulder, elbow, wrist, hip)
    lower_features = {
        "knee_flexion_cosine": symmetric(cosine(hip - knee, ankle - knee)),
        "thigh_torso_cosine": symmetric(cosine(knee - hip, torso[:, :, None])),
        "ankle_separation": [norm(ankle[:, :, 0] - ankle[:, :, 1]) / scale],
        "ankle_to_hip": symmetric(norm(ankle - hip) / scale[:, :, None]),
    }
    return upper_features, lower_features


def summarize_pose_channels(channels):
    names, values = [], []
    for name, channel in channels.items():
        for side, series in enumerate(channel):
            names.extend(f"{name}_{side}_{moment}" for moment in ("q10", "median", "q90", "mean_abs_step"))
            values.extend(np.quantile(series, [0.1, 0.5, 0.9], axis=1))
            values.append(np.abs(np.diff(series, axis=1)).mean(axis=1))
    return np.stack(values, axis=1), names


def pose_features(windows):
    upper_features, lower_features = pose_channels(windows)
    upper, upper_names = summarize_pose_channels(upper_features)
    lower, lower_names = summarize_pose_channels(lower_features)
    return {
        "upper": (upper, upper_names),
        "lower": (lower, lower_names),
        "full": (np.column_stack((upper, lower)), upper_names + lower_names),
    }


def scores(y, predicted):
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=LABELS, zero_division=0)
    return {
        "macro_f1": float(f1_score(y, predicted, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, predicted)),
        "confusion_rows_true_cols_predicted": confusion_matrix(y, predicted, labels=LABELS).tolist(),
        "classes": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                            "f1": float(f1[i]), "support": int(support[i])} for i, label in enumerate(LABELS)},
    }


def fit_logistic(X, labels, training, validation):
    tuning, best = {}, None
    for C in (0.01, 0.1, 1.0, 10.0):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
        model.fit(X[training], labels[training])
        score = f1_score(labels[validation], model.predict(X[validation]), labels=LABELS, average="macro")
        tuning[str(C)] = float(score)
        if best is None or score > best[0]:
            best = (score, C, model)
    _, C, model = best
    return model, C, tuning


def load_prepared(prefix):
    with np.load(artifact(prefix, "windows.npz")) as prepared:
        windows = prepared["windows"]
    rows = json.loads(artifact(prefix, "manifest.json").read_text(encoding="utf-8"))
    if len(rows) != len(windows):
        raise ValueError("Prepared window and manifest sizes differ")
    return windows, rows


def train(prefix):
    windows, rows = load_prepared(prefix)
    labels = np.array([row["label"] for row in rows])
    masks = {split: np.array([row["split"] == split for row in rows]) for split in ("train", "val", "test")}
    training, validation, test = (masks[split] for split in ("train", "val", "test"))
    test_rows = [row for row in rows if row["split"] == "test"]
    models, results, predictions = {}, {}, {}
    for name, (X, feature_names) in pose_features(windows).items():
        assert np.isfinite(X).all() and X.shape[1] == len(feature_names)
        model, C, tuning = fit_logistic(X, labels, training, validation)
        prediction = model.predict(X[test])
        per_subject = {subject: np.array([row["subject"] == subject for row in test_rows])
                       for subject in sorted({row["subject"] for row in test_rows})}
        per_camera = {camera: np.array([row["camera"] == camera for row in test_rows])
                      for camera in sorted({row["camera"] for row in test_rows})}
        models[name] = {"model": model, "feature_names": feature_names}
        results[name] = {
            "features": len(feature_names), "chosen_C": C, "validation_macro_f1_by_C": tuning,
            "val": scores(labels[validation], model.predict(X[validation])), "test": scores(labels[test], prediction),
            "test_by_subject": {subject: scores(labels[test][mask], prediction[mask]) for subject, mask in per_subject.items()},
            "test_by_camera": {camera: scores(labels[test][mask], prediction[mask]) for camera, mask in per_camera.items()},
        }
        predictions[name] = prediction

    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((sum(training), 1)), labels[training])
    results["majority"] = {split: scores(labels[mask], dummy.predict(np.zeros((sum(mask), 1))))
                           for split, mask in masks.items() if split != "train"}
    checkpoint = artifact(prefix, "models.joblib")
    joblib.dump({"models": models, "labels": LABELS, "window_frames": WINDOW_FRAMES, "stride": STRIDE}, checkpoint)
    reloaded = joblib.load(checkpoint)
    for name, (X, _) in pose_features(windows[test]).items():
        assert np.array_equal(reloaded["models"][name]["model"].predict(X), predictions[name])

    prediction_fields = [f"pred_{name}" for name in predictions]
    with artifact(prefix, "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*test_rows[0], *prediction_fields])
        writer.writeheader()
        for index, row in enumerate(test_rows):
            writer.writerow({**row, **{f"pred_{name}": predictions[name][index] for name in predictions}})
    write_json(artifact(prefix, "metrics.json"), {
        "primary": "upper", "secondary": ["full", "lower", "majority"], "label_order": LABELS,
        "unit": "camera trial; synchronized views are dependent and assigned together by subject",
        "fit": "Train only; select logistic C with validation macro-F1. Test used for reporting.",
        "input": "Fixed-duration scaled body-relative angles/distances and their within-window motion summaries only.",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "checkpoint_reload_verified": True,
        "models": results,
    })
    print(json.dumps({name: result["test"] for name, result in results.items()}, indent=2), flush=True)


def camera_fold_masks(rows, camera):
    cameras = np.array([row["camera"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    return {
        "train": (splits == "train") & (cameras != camera),
        "val": (splits == "val") & (cameras != camera),
        "test": (splits == "test") & (cameras == camera),
    }


def camera_features(windows):
    features = pose_features(windows)
    upper, names = features["upper"]
    static_columns = [index for index, name in enumerate(names) if not name.endswith("_mean_abs_step")]
    return {
        "upper_dynamic": (upper, names),
        "upper_static": (upper[:, static_columns], [names[index] for index in static_columns]),
        "lower_dynamic": features["lower"],
    }


def coverage_summary(author_trials, rows, group):
    eligible = Counter((group(trial), trial["label"]) for trial in author_trials)
    retained = Counter((group(row), row["label"]) for row in rows)
    return {
        key: {label: {"eligible": eligible[key, label], "retained": retained[key, label],
                      "fraction": retained[key, label] / eligible[key, label] if eligible[key, label] else None}
              for label in LABELS}
        for key in sorted({key for key, _ in eligible})
    }


def cross_camera(prefix, annotation):
    windows, rows = load_prepared(prefix)
    data_report = json.loads(artifact(prefix, "data.json").read_text(encoding="utf-8"))
    if sha256(annotation) != data_report["source"]["metadata_sha256"]:
        raise ValueError("Author metadata differs from that used to prepare windows")
    with annotation.open(encoding="utf-8-sig") as handle:
        metadata = load_metadata(handle)
    author_trials = [vars(trial) for trials in metadata.values() for trial in trials]
    participants = data_report["participants"]
    labels = np.array([row["label"] for row in rows])
    test = np.array([row["split"] == "test" for row in rows])
    test_rows = [row for row in rows if row["split"] == "test"]
    test_author = [row for row in author_trials if row["subject"] in participants["test"]]
    features = camera_features(windows)
    cameras = sorted({trial["camera"] for trial in author_trials})
    models, folds = {}, {}
    predictions = {name: np.full(len(rows), "", dtype=labels.dtype) for name in features}
    times_tested = np.zeros(len(rows), dtype=np.int8)

    for camera in cameras:
        masks = camera_fold_masks(rows, camera)
        train_mask, val_mask, test_mask = (masks[split] for split in ("train", "val", "test"))
        fold_subjects = {}
        for split, mask in masks.items():
            fold_rows = [row for row, selected in zip(rows, mask, strict=True) if selected]
            fold_subjects[split] = sorted({row["subject"] for row in fold_rows})
            if fold_subjects[split] != participants[split] or set(labels[mask]) != set(LABELS):
                raise ValueError(f"Unexpected participant or class coverage in {camera}/{split}")
            assert all((row["camera"] == camera) == (split == "test") for row in fold_rows)
        times_tested[test_mask] += 1
        models[camera], fold_scores = {}, {}
        for name, (X, feature_names) in features.items():
            model, C, tuning = fit_logistic(X, labels, train_mask, val_mask)
            predicted = model.predict(X[test_mask])
            predictions[name][test_mask] = predicted
            models[camera][name] = {"model": model, "feature_names": feature_names}
            fold_scores[name] = {"chosen_C": C, "validation_macro_f1_by_C": tuning,
                                 "val": scores(labels[val_mask], model.predict(X[val_mask])),
                                 "test": scores(labels[test_mask], predicted)}
        folds[camera] = {
            "participants": fold_subjects,
            "cameras": {"train": [other for other in cameras if other != camera],
                        "val": [other for other in cameras if other != camera], "test": [camera]},
            "counts": {split: dict(Counter(labels[mask])) for split, mask in masks.items()},
            "models": fold_scores,
        }
    assert np.array_equal(times_tested, test.astype(np.int8))

    checkpoint = artifact(prefix, "cross_camera_models.joblib")
    joblib.dump({"models": models, "labels": LABELS, "window_frames": WINDOW_FRAMES, "stride": STRIDE}, checkpoint)
    reloaded = joblib.load(checkpoint)
    for camera in cameras:
        mask = camera_fold_masks(rows, camera)["test"]
        for name, (X, _) in features.items():
            actual = reloaded["models"][camera][name]["model"].predict(X[mask])
            assert np.array_equal(actual, predictions[name][mask])

    pooled = {name: scores(labels[test], prediction[test]) for name, prediction in predictions.items()}
    test_by_subject = {}
    for subject in participants["test"]:
        mask = test & np.array([row["subject"] == subject for row in rows])
        test_by_subject[subject] = {name: scores(labels[mask], prediction[mask]) for name, prediction in predictions.items()}
    with artifact(prefix, "cross_camera_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*rows[0], *[f"pred_{name}" for name in features]])
        writer.writeheader()
        for index in np.flatnonzero(test):
            writer.writerow({**rows[index], **{f"pred_{name}": prediction[index] for name, prediction in predictions.items()}})
    report = {
        "unit": "one prediction per eligible held-out camera window; correlated views share four held-out participants",
        "controls": {"upper_dynamic": "Upper body quantities, within-window quantiles and mean absolute step",
                     "upper_static": "Same upper body quantities and quantiles, invariant to frame order",
                     "lower_dynamic": "Lower body quantities, within-window quantiles and mean absolute step"},
        "label_order": LABELS, "participants": participants, "test_coverage": {
            "by_camera": coverage_summary(test_author, test_rows, lambda row: row["camera"]),
            "by_subject": coverage_summary(test_author, test_rows, lambda row: row["subject"]),
            "by_camera_and_subject": coverage_summary(test_author, test_rows, lambda row: f"{row['camera']}/s{row['subject']}"),
        },
        "folds": folds, "pooled_test": pooled, "test_by_subject": test_by_subject,
        "dynamic_minus_static_macro_f1": pooled["upper_dynamic"]["macro_f1"] - pooled["upper_static"]["macro_f1"],
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "checkpoint_reload_verified": True,
    }
    write_json(artifact(prefix, "cross_camera_metrics.json"), report)
    print(json.dumps({"pooled_test": pooled, "test_coverage": report["test_coverage"],
                      "dynamic_minus_static_macro_f1": report["dynamic_minus_static_macro_f1"]}, indent=2), flush=True)


def temporal_data(windows):
    upper, _ = pose_channels(windows)
    names, channels = [], []
    for name, series in upper.items():
        names.extend(f"{name}_{side}" for side in range(len(series)))
        channels.extend(series)
    return np.stack(channels, axis=1), names


def temporal_model(torch, channels):
    nn = torch.nn
    return nn.Sequential(nn.Conv1d(channels, 16, 5, padding=2), nn.ReLU(),
                         nn.Conv1d(16, 16, 5, padding=2), nn.ReLU(),
                         nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(16, len(LABELS)))


def permute_ticks(torch, X, rng):
    order = torch.rand((len(X), X.shape[-1]), generator=rng).argsort(dim=1)
    return X.gather(2, order[:, None].expand_as(X))


def temporal_predict(torch, model, X, shuffled, seed):
    with torch.inference_mode():
        if shuffled:
            X = permute_ticks(torch, X, torch.Generator().manual_seed(seed))
        return model(X).argmax(dim=1).numpy()


def fit_temporal(torch, X, encoded, weights, masks, mode, seed):
    torch.manual_seed(seed)
    batches_rng = torch.Generator().manual_seed(seed + 100)
    permutation_rng = torch.Generator().manual_seed(seed + 200)
    model = temporal_model(torch, X.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss = torch.nn.CrossEntropyLoss(weight=weights)
    train_indices = torch.from_numpy(np.flatnonzero(masks["train"]))
    validation = masks["val"]
    shuffled = mode == "shuffled"
    validation_f1, best = [], None
    for epoch in range(1, TEMPORAL_EPOCHS + 1):
        model.train()
        order = train_indices[torch.randperm(len(train_indices), generator=batches_rng)]
        for batch in order.split(TEMPORAL_BATCH):
            optimizer.zero_grad(set_to_none=True)
            inputs = permute_ticks(torch, X[batch], permutation_rng) if shuffled else X[batch]
            objective = loss(model(inputs), encoded[batch])
            objective.backward()
            optimizer.step()
        model.eval()
        prediction = temporal_predict(torch, model, X[validation], shuffled, seed + 300)
        score = f1_score(encoded[validation].numpy(), prediction, average="macro")
        validation_f1.append(float(score))
        if best is None or score > best[0]:
            best = (score, epoch, {key: value.clone() for key, value in model.state_dict().items()})
    _, epoch, state = best
    model.load_state_dict(state)
    return model, epoch, validation_f1


def temporal_comparison(prefix):
    import torch

    torch.set_num_threads(2)
    windows, rows = load_prepared(prefix)
    X, feature_names = temporal_data(windows)
    X = torch.from_numpy(X)
    labels = np.array([row["label"] for row in rows])
    label_order = np.array(LABELS)
    encoded = torch.from_numpy(np.array([LABELS.index(label) for label in labels]))
    test = np.array([row["split"] == "test" for row in rows])
    modes = ("ordered", "shuffled")
    cameras = sorted({row["camera"] for row in rows})
    predictions = {(seed, mode): np.full(len(rows), "", dtype=labels.dtype) for seed in TEMPORAL_SEEDS for mode in modes}
    checkpoints, fold_results = {}, {}

    for camera in cameras:
        masks = camera_fold_masks(rows, camera)
        fit_data, validation, fold_test = (masks[split] for split in ("train", "val", "test"))
        mean = X[fit_data].mean(dim=(0, 2), keepdim=True)
        scale = X[fit_data].std(dim=(0, 2), keepdim=True).clamp_min(1e-5)
        features = (X - mean) / scale
        class_count = torch.bincount(encoded[fit_data]).float()
        weights = class_count.sum() / (len(LABELS) * class_count)
        checkpoints[camera] = {"mean": mean, "scale": scale, "seeds": {}}
        fold_results[camera] = {}
        for seed in TEMPORAL_SEEDS:
            checkpoints[camera]["seeds"][seed], fold_results[camera][seed] = {}, {}
            for mode in modes:
                model, epoch, validation_f1 = fit_temporal(torch, features, encoded, weights, masks, mode, seed)
                prediction = temporal_predict(torch, model, features[fold_test], mode == "shuffled", seed + 400)
                predictions[seed, mode][fold_test] = label_order[prediction]
                checkpoints[camera]["seeds"][seed][mode] = model.state_dict()
                fold_results[camera][seed][mode] = {
                    "epoch": epoch, "validation_macro_f1_by_epoch": validation_f1,
                    "validation_windows": int(validation.sum()), "test": scores(labels[fold_test], label_order[prediction]),
                }
        print(f"Temporal fold {camera} finished", flush=True)

    checkpoint = artifact(prefix, "temporal_models.pt")
    parameters = sum(parameter.numel() for parameter in temporal_model(torch, X.shape[1]).parameters())
    torch.save({"folds": checkpoints, "labels": LABELS, "feature_names": feature_names}, checkpoint)
    replay = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for camera, fold in replay["folds"].items():
        mask = camera_fold_masks(rows, camera)["test"]
        features = (X[mask] - fold["mean"]) / fold["scale"]
        for seed, seed_models in fold["seeds"].items():
            for mode, state in seed_models.items():
                model = temporal_model(torch, len(feature_names))
                model.load_state_dict(state)
                model.eval()
                actual = temporal_predict(torch, model, features, mode == "shuffled", seed + 400)
                assert np.array_equal(label_order[actual], predictions[seed, mode][mask])

    with artifact(prefix, "temporal_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        prediction_names = {key: f"pred_{key[1]}_{key[0]}" for key in predictions}
        writer = csv.DictWriter(handle, fieldnames=[*rows[0], *prediction_names.values()])
        writer.writeheader()
        for index in np.flatnonzero(test):
            writer.writerow({**rows[index], **{prediction_names[key]: pred[index] for key, pred in predictions.items()}})
    pooled = {seed: {mode: scores(labels[test], predictions[seed, mode][test]) for mode in modes} for seed in TEMPORAL_SEEDS}
    summary = {mode: float(np.mean([pooled[seed][mode]["macro_f1"] for seed in TEMPORAL_SEEDS])) for mode in modes}
    write_json(artifact(prefix, "temporal_metrics.json"), {
        "study": "Same architecture, per-frame features and fixed cross-camera/participant folds for both treatments.",
        "shuffled_control": "Different random per-clip permutation every training step, with all channels kept together. Validation and test each use one fixed, seeded permutation per input for equal inference compute.",
        "model": {"parameters": parameters, "feature_names": feature_names, "seeds": TEMPORAL_SEEDS,
                  "max_epochs": TEMPORAL_EPOCHS, "batch_size": TEMPORAL_BATCH, "epoch_selected_on": "validation macro-F1"},
        "label_order": LABELS, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_reload_verified": True, "pooled_test_by_seed": pooled,
        "mean_pooled_test_macro_f1": summary, "folds": fold_results,
        "ordered_minus_shuffled_mean_macro_f1": summary["ordered"] - summary["shuffled"],
    })
    print(json.dumps({"mean_pooled_test_macro_f1": summary, "pooled_test_by_seed": pooled}, indent=2), flush=True)


def benchmark_temporal_gpu(prefix):
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This benchmark requires a BF16-capable CUDA GPU")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    windows, rows = load_prepared(prefix)
    mask = camera_fold_masks(rows, "c1")["train"]
    values, _ = temporal_data(windows[mask])
    X = torch.from_numpy(values)
    X = ((X - X.mean(dim=(0, 2), keepdim=True)) / X.std(dim=(0, 2), keepdim=True).clamp_min(1e-5)).cuda()
    y = torch.tensor([LABELS.index(row["label"]) for row, include in zip(rows, mask, strict=True) if include], device="cuda")
    class_count = torch.bincount(y).float()
    loss = torch.nn.CrossEntropyLoss(weight=class_count.sum() / (len(LABELS) * class_count))
    rng = torch.Generator().manual_seed(TEMPORAL_SEEDS[0] + 100)
    epochs = [torch.randperm(len(X), generator=rng).cuda().split(TEMPORAL_BATCH) for _ in range(TEMPORAL_EPOCHS)]
    report = {
        "workload": "Ordered Conv1d training on the c1-excluded training cohort with resident batched inputs. Forward, backward and optimizer steps measured together. Compilation applies to the model; optimizer stays eager.",
        "accelerator": torch.cuda.get_device_name(), "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "train_windows": len(X), "batch_size": TEMPORAL_BATCH, "epochs": TEMPORAL_EPOCHS,
        "fixed_fp32_reference": "TF32 disabled", "timing": "Synchronized wall-clock duration per epoch; median of epochs 3–16 is steady state.",
        "results": {},
    }
    destination = artifact(prefix, "temporal_gpu_benchmark.json")
    for name, bf16, compile_model in (("eager_fp32", False, False), ("eager_bf16", True, False), ("compiled_bf16", True, True)):
        print(f"Starting GPU mode {name}", flush=True)
        torch.manual_seed(TEMPORAL_SEEDS[0])
        model = temporal_model(torch, X.shape[1]).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        runner = torch.compile(model) if compile_model else model

        def step(batch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                objective = loss(runner(X[batch]), y[batch])
            objective.backward()
            optimizer.step()
            return objective

        torch.cuda.synchronize()
        epoch_times = []
        for epoch, batches in enumerate(epochs):
            start = time.perf_counter()
            for index, batch in enumerate(batches):
                objective = step(batch)
                if epoch == index == 0:
                    torch.cuda.synchronize()
                    first_step = time.perf_counter() - start
            torch.cuda.synchronize()
            epoch_times.append(time.perf_counter() - start)
        final_loss = float(objective.detach().item())
        if not np.isfinite(final_loss):
            raise ValueError(f"Nonfinite objective in {name}")
        steady = median(epoch_times[2:])
        report["results"][name] = {
            "first_step_s": first_step, "first_epoch_s": epoch_times[0], "steady_median_epoch_s": steady,
            "steady_train_windows_per_s": len(X) / steady, "total_epoch_s": sum(epoch_times),
            "final_batch_loss": final_loss, "epochs_s": epoch_times,
        }
        write_json(destination, report)
    print(json.dumps(report, indent=2), flush=True)


def upper_2d_features(windows):
    # Input: bilateral shoulders, elbows, wrists and hips in same-unit image XY.
    channels, _, _ = upper_pose_channels(*(windows[:, :, index:index + 2] for index in range(0, 8, 2)))
    return summarize_pose_channels(channels)


def load_utkinect(root):
    import pandas as pd

    manifest_path = root / "source_manifest.json"
    reference_path = root / "reference.parquet"
    pose_path = root / "pose_features_external.parquet"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    keys = ["video_id", "frame_idx", "native_frame_id", "group_id"]
    reference = pd.read_parquet(reference_path, columns=[*keys, "author_activity", "gold_phase", "sample_clock_s"])
    raw = pd.read_parquet(pose_path, columns=[*keys, "kpts_rtmpose", "confs_rtmpose"])
    if len(raw.merge(reference, on=keys, validate="one_to_one")) != len(raw):
        raise ValueError("UTKinect pose rows failed the exact native/reference join")
    rows = reference.merge(raw, on=keys, how="left", validate="one_to_one")
    expected_clips = {clip["video_id"] for clip in manifest["recordings"]}
    if set(rows["video_id"]) != expected_clips:
        raise ValueError("UTKinect manifest clips and reference rows differ")
    if not (rows["author_activity"].notna().equals(rows["gold_phase"].notna())
            and rows["author_activity"].eq("carry").equals(rows["gold_phase"].eq("carrying"))):
        raise ValueError("UTKinect action and carry labels disagree")

    clips = []
    for clip in manifest["recordings"]:
        clip_rows = rows[rows["video_id"] == clip["video_id"]].sort_values("frame_idx")
        if not (np.array_equal(clip_rows["frame_idx"], np.arange(len(clip_rows)))
                and np.allclose(clip_rows["sample_clock_s"], np.arange(len(clip_rows)) / UTKINECT_FPS)
                and np.all(np.diff(clip_rows["native_frame_id"]) > 0)
                and set(clip_rows["group_id"]) == {f"utkinect_{clip['participant_id']}"}):
            raise ValueError(f"Invalid UTKinect nominal timeline: {clip['video_id']}")
        clips.append((clip, clip_rows))
    provenance = {path.name: sha256(path) for path in (manifest_path, reference_path, pose_path)}
    provenance["author_action_labels"] = manifest["source_annotations_sha256"]
    return clips, provenance


def parse_utkinect_pose(rows):
    coords = np.array([json.loads(value) for value in rows["kpts_rtmpose"]], dtype=np.float32)
    confidence = np.array([json.loads(value) for value in rows["confs_rtmpose"]], dtype=np.float32)
    if coords.shape != (len(rows), 17, 2) or confidence.shape != (len(rows), 17):
        raise ValueError("Unexpected COCO RTMPose row shape")
    return coords[:, 5:13], confidence[:, 5:13]


def utkinect_windows(root):
    clips, provenance = load_utkinect(root)

    windows, statuses = [], []
    width = UTKINECT_WINDOW
    for clip, clip_rows in clips:
        for label in LABELS:
            span = clip["author_intervals_by_native_id"].get(label)
            if span is None:
                continue
            info = {"clip": clip["video_id"], "subject": clip["participant_id"], "label": label,
                    "source_start": span[0], "source_end": span[1], "window_first_sample": None, "status": "no_reference_samples"}
            statuses.append(info)
            samples = clip_rows.loc[clip_rows["native_frame_id"].between(*span), "frame_idx"]
            if samples.empty:
                continue
            first = (int(samples.iloc[0]) + int(samples.iloc[-1])) // 2 - width // 2
            info["window_first_sample"] = first
            selected = clip_rows.iloc[max(0, first):first + width]
            if first < 0 or len(selected) != width or not selected["author_activity"].eq(label).fillna(False).all():
                info["status"] = "short_or_nonexclusive_reference_window"
                continue
            if selected[["kpts_rtmpose", "confs_rtmpose"]].isna().any().any():
                info["status"] = "missing_pose_frames"
                continue
            coords, confidence = parse_utkinect_pose(selected)
            if not (np.isfinite(coords).all() and np.isfinite(confidence).all()) or (confidence < UTKINECT_CONFIDENCE).any():
                info["status"] = "invalid_or_low_confidence_joints"
                continue
            torso = norm(coords[:, :2].mean(axis=1) - coords[:, 6:8].mean(axis=1))
            if (torso < 1e-5).any():
                info["status"] = "degenerate_torso"
                continue
            windows.append(coords)
            info["status"] = "accepted"
    return np.stack(windows), statuses, provenance


def syncmmh_2d_features(windows):
    # 60 Hz source, archived windows already selected every other source tick. Select 30 -> 10 Hz.
    xy = windows[:, ::3][:, :, [0, 1, 2, 3, 4, 5, 12, 13], :2] * np.array([1.0, 1080 / 1920], dtype=np.float32)
    features, names = upper_2d_features(xy)
    if xy.shape[1:] != (UTKINECT_WINDOW, 8, 2) or not np.isfinite(features).all():
        raise ValueError("Invalid projected SyncMMH features")
    return features, names


def syncmmh_2d_protocol(prefix):
    windows, rows = load_prepared(prefix)
    X, names = syncmmh_2d_features(windows)
    labels = np.array([row["label"] for row in rows])
    masks = {split: np.array([row["split"] == split for row in rows]) for split in ("train", "val", "test")}
    participants = split_subjects()
    for split, mask in masks.items():
        actual = sorted({row["subject"] for row, include in zip(rows, mask, strict=True) if include})
        if actual != participants[split]:
            raise ValueError(f"Prepared SyncMMH does not use the frozen {split} subjects")
    return X, names, labels, masks, rows, participants


def score_utkinect_transfer(prefix, target, model, names, training_report):
    checkpoint = artifact(prefix, "utkinect_models.joblib")
    joblib.dump({"model": model, "feature_names": names, "labels": LABELS}, checkpoint)

    external, statuses, provenance = utkinect_windows(target)
    kept = [row for row in statuses if row["status"] == "accepted"]
    target_X, target_names = upper_2d_features(external)
    if names != target_names or external.shape[1:] != (UTKINECT_WINDOW, 8, 2):
        raise ValueError("UTKinect and SyncMMH feature schemas differ")
    gold, predictions = [row["label"] for row in kept], model.predict(target_X)
    assert np.array_equal(joblib.load(checkpoint)["model"].predict(target_X), predictions)
    for row, prediction in zip(kept, predictions, strict=True):
        row["prediction"] = prediction
    with artifact(prefix, "utkinect_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clip", "subject", "label", "source_start", "source_end",
                                                    "window_first_sample", "status", "prediction"])
        writer.writeheader()
        writer.writerows(statuses)
    report = {
        "scope": "Retrospective frozen transfer onto the previously inspected UTKinect clips. One fixed center window per available author walk/carry interval. The output is interval classification, without event localization or continuous detection.",
        "source_protocol": "2D-only SyncMMH source; authors' normalized x and height-corrected y. Same upper-body features, class-weighted logistic regression and fixed participant split as the original baseline.",
        "target_protocol": "Unfiltered COCO RTMPose XY pixels, joints 5–12 inclusive, with all eight confidences ≥0.25 on all ten ticks in a uniquely labeled interval. Ten observations use the earlier dense nominal 10 Hz mapping, since source RGB IDs are sparse and do not provide exact elapsed time.",
        "external_files_sha256": provenance, "checkpoint_sha256": sha256(checkpoint), "checkpoint_reload_verified": True,
        "label_order": LABELS, **training_report,
        "coverage_by_label": {label: dict(Counter(row["status"] for row in statuses if row["label"] == label)) for label in LABELS},
        "external_test": scores(gold, predictions), "external_people": sorted({row["subject"] for row in kept}),
    }
    write_json(artifact(prefix, "utkinect_metrics.json"), report)
    print(json.dumps(report, indent=2), flush=True)


def transfer_utkinect(prefix, target):
    X, names, labels, masks, _, participants = syncmmh_2d_protocol(prefix)
    model, C, tuning = fit_logistic(X, labels, masks["train"], masks["val"])
    score_utkinect_transfer(prefix, target, model, names, {
        "fit": "Fit only SyncMMH train; choose C only on SyncMMH validation; save checkpoint before reading external poses or labels.",
        "syncmmh_participants": participants,
        "syncmmh_prepared_sha256": {suffix: sha256(artifact(prefix, suffix)) for suffix in ("manifest.json", "windows.npz")},
        "chosen_C": C, "validation_macro_f1_by_C": tuning,
        "syncmmh_validation": scores(labels[masks["val"]], model.predict(X[masks["val"]])),
        "syncmmh_test": scores(labels[masks["test"]], model.predict(X[masks["test"]])),
    })


def extra_negative_windows(archive, annotation, baseline_rows):
    cap = Counter((row["subject"], row["camera"]) for row in baseline_rows
                  if row["label"] == "walk" and row["split"] in {"train", "val"})
    with annotation.open(encoding="utf-8-sig") as handle:
        metadata = {recording: trials for recording, trials in load_metadata(handle, HARDNEG_TAGS).items()
                    if trials and cap[trials[0].subject, trials[0].camera]}
    diagnostics = {label: Counter() for label in HARDNEG_TAGS}
    matched, extracted = Counter(), {}
    with ZipFile(archive) as bundle, bundle.open(MEMBER) as lines:
        for recording, label, samples in pose_blocks(lines, metadata, HARDNEG_CODES):
            trial = match_trial(metadata[recording], samples[0][0], samples[-1][0])
            if trial is None or trial.label != label:
                diagnostics[label]["unmatched_pose_blocks"] += 1
                continue
            matched[trial] += 1
            coords, status = extract_window(samples, trial)
            diagnostics[label][status] += 1
            if coords is not None:
                extracted[trial] = coords

    def selection_order(trial):
        key = f"{trial.recording}:{trial.start}:{trial.end}".encode("ascii")
        return hashlib.sha256(key).digest()

    by_group = Counter()
    selected = []
    for trial in sorted(extracted, key=selection_order):
        key = trial.subject, trial.camera, trial.label
        if matched[trial] == 1 and by_group[key] < cap[trial.subject, trial.camera]:
            by_group[key] += 1
            selected.append(trial)
    if not selected or set(HARDNEG_TAGS) != {trial.label for trial in selected}:
        raise ValueError("Missing an author-labeled action in the added SyncMMH negatives")
    return np.stack([extracted[trial] for trial in selected]), selected, diagnostics


def transfer_utkinect_hardneg(prefix, target, archive, annotation):
    X, names, labels, masks, baseline_rows, participants = syncmmh_2d_protocol(prefix)
    source = json.loads(artifact(prefix, "data.json").read_text(encoding="utf-8"))["source"]
    if (sha256(archive), sha256(annotation)) != (source["archive_sha256"], source["metadata_sha256"]):
        raise ValueError("Extra-negative sources differ from the original SyncMMH archives")
    windows, trials, diagnostics = extra_negative_windows(archive, annotation, baseline_rows)
    additional, added_names = syncmmh_2d_features(windows)
    if names != added_names:
        raise ValueError("Added action feature schema differs")
    subjects_to_split = {subject: split for split, subjects in participants.items() for subject in subjects}
    splits = [subjects_to_split[trial.subject] for trial in trials]
    if set(splits) != {"train", "val"}:
        raise ValueError("Added actions must use only the original source train and validation subjects")
    combined_X = np.vstack((X, additional))
    combined_labels = np.concatenate((labels, np.full(len(trials), "walk")))
    train_mask = np.concatenate((masks["train"], np.array(splits) == "train"))
    val_mask = np.concatenate((masks["val"], np.array(splits) == "val"))
    model, C, tuning = fit_logistic(combined_X, combined_labels, train_mask, val_mask)
    variant = artifact(prefix, "hardneg")
    selected = [{**vars(trial), "split": split} for trial, split in zip(trials, splits, strict=True)]
    write_json(artifact(variant, "selected_negatives.json"), selected)
    added_validation = np.array(splits) == "val"
    added_predictions = model.predict(additional[added_validation])
    added_labels = np.array([trial.label for trial in trials])[added_validation]
    score_utkinect_transfer(variant, target, model, names, {
        "fit": "Fit on original SyncMMH training people plus their labeled non-carry actions; choose C on original validation people with those actions included. Save checkpoint before loading UTKinect inputs.",
        "design": "Retrospective targeted change chosen after inspecting UTKinect false positives. This does not constitute a fresh external test.",
        "negative_label_encoding": "walk is the model's non-carry class; only the extended SyncMMH fit and validation include additional action names in it.",
        "negative_source_tags": {label: sorted(tags) for label, tags in HARDNEG_TAGS.items()},
        "negative_selection": "Same unique interval match and complete centered source window. Per participant/camera the count of each added action is capped at that group's retained walk count; candidates sorted by SHA-256 of recording and bounds.",
        "syncmmh_participants": participants, "additional_source": source, "additional_window_diagnostics": diagnostics,
        "negative_selected_counts": {split: dict(Counter(row["label"] for row in selected if row["split"] == split)) for split in ("train", "val")},
        "chosen_C": C, "validation_macro_f1_by_C": tuning,
        "syncmmh_validation": scores(labels[masks["val"]], model.predict(X[masks["val"]])),
        "syncmmh_augmented_validation": scores(combined_labels[val_mask], model.predict(combined_X[val_mask])),
        "syncmmh_additional_validation_per_action": {label: {"support": int((mask := added_labels == label).sum()),
                                                            "false_carry": int((mask & (added_predictions == "carry")).sum())}
                                                       for label in HARDNEG_TAGS},
        "syncmmh_test": scores(labels[masks["test"]], model.predict(X[masks["test"]])),
    })
    utkinect_sliding(variant, target)


def utkinect_carry_probability(clip, model, feature_names):
    count = len(clip)
    observed = clip[["kpts_rtmpose", "confs_rtmpose"]].notna().all(axis=1).to_numpy()
    probability = np.full(count, np.nan)
    if not observed.any() or count < UTKINECT_WINDOW:
        return probability
    coords, confidence = parse_utkinect_pose(clip[observed])
    torso = norm(coords[:, :2].mean(axis=1) - coords[:, 6:8].mean(axis=1))
    good = (np.isfinite(coords).all(axis=(1, 2)) & np.isfinite(confidence).all(axis=1)
            & (confidence >= UTKINECT_CONFIDENCE).all(axis=1) & (torso >= 1e-5))
    eligible = observed.copy()
    eligible[observed] = good
    starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(eligible, UTKINECT_WINDOW).all(axis=1))
    if len(starts):
        aligned = np.zeros((count, 8, 2), dtype=np.float32)
        aligned[observed] = coords
        features, names = upper_2d_features(aligned[starts[:, None] + np.arange(UTKINECT_WINDOW)])
        if names != feature_names or not np.isfinite(features).all():
            raise ValueError("Unexpected sliding-window model inputs")
        probability[starts + UTKINECT_WINDOW // 2] = model.predict_proba(features)[:, list(model.classes_).index("carry")]
    return probability


def score_utkinect_events(timelines, primary, event_eval):
    # Reuse the existing author's-grid inclusive IoU and minimum event length.
    thresholds = (0.30, 0.50)
    counts = {threshold: Counter() for threshold in thresholds}
    examples, unknown_only = [], 0
    for clip, labels, positive, reference in timelines:
        known = labels != "unknown"
        ranges = event_eval.event_runs(np.arange(len(labels)), positive & known if primary else positive)
        proposals = []
        for start, end in ranges:
            labels_in_range = Counter(labels[start:end + 1].tolist())
            if labels_in_range["unknown"] == end - start + 1:
                unknown_only += 1
                continue
            proposals.append({"start": start, "end": end, "author_labels": dict(labels_in_range),
                              "iou": event_eval.iou(reference, (start, end)) if reference else 0.0})
        best = max((proposal["iou"] for proposal in proposals), default=0.0)
        best_index = next((index for index, proposal in enumerate(proposals) if proposal["iou"] == best), None)
        matches = {}
        for threshold in thresholds:
            tp = int(best >= threshold)
            counts[threshold].update(tp=tp, fp=len(proposals) - tp, fn=int(reference is not None) - tp)
            matches[f"{threshold:.2f}"] = best_index if tp else None
        examples.append({"clip": clip, "reference": reference, "proposals": proposals,
                         "best_iou": best, "matched_proposal_index": matches})
    metrics = {f"{th:.2f}": event_eval.f1_counts(c["tp"], c["fp"], c["fn"]) for th, c in counts.items()}
    return {"metrics": metrics, "unknown_only_proposals": unknown_only}, examples


def utkinect_sliding(prefix, target):
    import pandas as pd
    if __package__:
        from . import action_event_eval as event_eval
    else:
        import action_event_eval as event_eval

    selected_report = json.loads(artifact(prefix, "utkinect_metrics.json").read_text(encoding="utf-8"))
    checkpoint = artifact(prefix, "utkinect_models.joblib")
    digest = sha256(checkpoint)
    if digest != selected_report["checkpoint_sha256"] or event_eval.MIN_EVENT_FRAMES != 3:
        raise ValueError("Sliding protocol checkpoint or existing minimum event length changed")
    protocol = {
        "checkpoint_sha256": digest, "nominal_observations_hz": UTKINECT_FPS,
        "window_offsets_inclusive": [-5, 4], "minimum_each_joint_confidence": UTKINECT_CONFIDENCE,
        "carry_probability_threshold_inclusive": 0.5, "minimum_contiguous_positive_ticks": 3,
        "event_iou_thresholds": [0.30, 0.50], "expected_author_carry_events": 19,
        "missing_window": "nonpositive", "primary": "Score only unambiguous author-labeled ticks; unscored gaps break proposals.",
        "sensitivity": "Form runs across the full nominal timeline, score full durations, and set aside runs containing no author-labeled tick.",
        "scope": "Retrospective bounded-window diagnostic on all existing sampled observations; uses four future ticks and cannot be interpreted as causal detection.",
    }
    if "design" in selected_report:
        protocol["training_design"] = selected_report["design"]
    write_json(artifact(prefix, "utkinect_sliding_protocol.json"), protocol)
    bundle = joblib.load(checkpoint)
    clips, provenance = load_utkinect(target)
    if provenance != selected_report["external_files_sha256"]:
        raise ValueError("Sliding test data differ from the saved selected-window protocol")
    timeline, frame_tables, overlaps, per_clip = [], [], [], {}
    for entry, clip in clips:
        clip_id = entry["video_id"]
        labels = clip["author_activity"].fillna("unknown").to_numpy()
        actual = np.flatnonzero(labels == "carry")
        span = entry["author_intervals_by_native_id"]["carry"]
        expected = clip["native_frame_id"].between(*span).to_numpy() if span else np.zeros(len(labels), dtype=bool)
        if not np.array_equal(actual, np.flatnonzero(expected & (labels != "unknown"))) or np.any(np.diff(actual) != 1):
            raise ValueError(f"UTKinect reference/native carry timeline is ambiguous for {clip_id}")
        overlaps.extend({"clip": clip_id, "frame_idx": int(i), "native_frame_id": int(clip.iloc[i]["native_frame_id"])}
                        for i in np.flatnonzero(expected & (labels == "unknown")))
        reference = (int(actual[0]), int(actual[-1])) if len(actual) else None
        values = utkinect_carry_probability(clip, bundle["model"], bundle["feature_names"])
        valid = np.isfinite(values)
        positive = valid & (values >= protocol["carry_probability_threshold_inclusive"])
        timeline.append((clip_id, labels, positive, reference))
        frame_tables.append(clip[["video_id", "frame_idx", "native_frame_id", "group_id"]].assign(
            author_activity=labels, valid_window=valid, carry_probability=values, predicted_positive=positive))
        per_clip[clip_id] = {"ticks": len(labels), "valid": int(valid.sum()), "carry": len(actual),
                             "valid_carry": int(valid[actual].sum())}
    if len(timeline) != 20 or sum(reference is not None for _, _, _, reference in timeline) != 19:
        raise ValueError("Sliding test requires all 20 clips and 19 author events")
    primary, primary_examples = score_utkinect_events(timeline, primary=True, event_eval=event_eval)
    full_grid, full_grid_examples = score_utkinect_events(timeline, primary=False, event_eval=event_eval)
    frames = pd.concat(frame_tables, ignore_index=True)
    activity_counts = {label: {"ticks": len(rows), "valid": int(rows["valid_window"].sum()),
                               "positive": int(rows["predicted_positive"].sum())}
                       for label, rows in frames.groupby("author_activity")}
    gold = frames["author_activity"].eq("carry")
    known = ~frames["author_activity"].eq("unknown")
    valid, pred = frames["valid_window"], frames["predicted_positive"]
    report = {
        "protocol": protocol, "external_files_sha256": provenance, "clips": len(timeline), "author_carry_events": 19,
        "source_carry_boundary_unknown_ticks": overlaps, "all_ticks": len(frames), "all_valid_windows": int(valid.sum()),
        "author_labeled_ticks": int(known.sum()), "author_labeled_valid_windows": int((known & valid).sum()),
        "carry_ticks": int(gold.sum()), "carry_valid_windows": int((gold & valid).sum()),
        "frame_metrics_all_author_ticks_no_missing_positives": event_eval.f1_counts(
            (gold & pred).sum(), (known & ~gold & pred).sum(), (gold & ~pred).sum()),
        "primary_labeled_grid_events": primary, "full_grid_sensitivity_events": full_grid,
        "counts_by_author_activity": activity_counts, "coverage_by_clip": per_clip,
    }
    write_json(artifact(prefix, "utkinect_sliding_events.json"), {"primary_labeled_grid": primary_examples, "full_grid_sensitivity": full_grid_examples})
    write_json(artifact(prefix, "utkinect_sliding_metrics.json"), report)
    frames.to_csv(artifact(prefix, "utkinect_sliding_frames.csv"), index=False)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "all", "cross-camera", "temporal", "temporal-gpu", "utkinect", "utkinect-sliding", "utkinect-hardneg"))
    parser.add_argument("--archive", type=Path, default=SOURCE / "poses.zip")
    parser.add_argument("--metadata", type=Path, default=SOURCE / "metadata.txt")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Output path prefix")
    parser.add_argument("--utkinect", type=Path, default=UTKINECT, help="Existing local UTKinect benchmark directory")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.stage in {"prepare", "all"}:
        prepare(args.archive, args.metadata, args.output)
    if args.stage in {"train", "all"}:
        train(args.output)
    if args.stage == "cross-camera":
        cross_camera(args.output, args.metadata)
    if args.stage == "temporal":
        temporal_comparison(args.output)
    if args.stage == "temporal-gpu":
        benchmark_temporal_gpu(args.output)
    if args.stage == "utkinect":
        transfer_utkinect(args.output, args.utkinect)
    if args.stage == "utkinect-sliding":
        utkinect_sliding(args.output, args.utkinect)
    if args.stage == "utkinect-hardneg":
        transfer_utkinect_hardneg(args.output, args.utkinect, args.archive, args.metadata)


if __name__ == "__main__":
    main()
