"""Пайплайн Фазы 1-2: NVDEC нарезка видео, извлечение поз (YOLOv11 + RTMPose),
детекция грузов, фильтрация окклюзий Калманом, расчёт REBA и обезличивание для Hugging Face.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from ergonomics import ErgonomicSequenceAnalyzer, compute_biomechanical_angles, compute_reba_score
from occlusion_kalman import FilterConfig, SkeletonOcclusionFilter, redact_frame_faces
from pose_extractors import CargoBoxDetector, RTMPoseONNXExtractor, RTMPoseTRT11Extractor, YOLOPoseExtractor


def decode_video_nvdec(
    video_path: Path, out_dir: Path, target_fps: float = 8.0, *, native_stride: int | None = None,
) -> list[Path]:
    """Декодирует видео через NVIDIA NVDEC (-hwaccel cuda) в JPEG-кадры заданного FPS."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "frame_%06d.jpg")
    sample = f"fps={target_fps}"
    output_mode = []
    if native_stride is not None:
        sample = rf"select=not(mod(n\,{native_stride}))"
        output_mode = ["-fps_mode", "vfr"]
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
        "-i",
        str(video_path),
        "-vf",
        f"{sample},scale=960:-2",
        *output_mode,
        "-q:v",
        "3",
        pattern,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        # Fallback на CPU-декодирование при редких кодеках (AV1/VP9 10-bit)
        cmd_cpu = [c for c in cmd if c not in ("-hwaccel", "cuda")]
        subprocess.run(cmd_cpu, check=True, capture_output=True, text=True)
    return sorted(out_dir.glob("frame_*.jpg"))


def comfi_native_frame_count(video: Path) -> int:
    timestamps = video.with_name(f"{video.stem}_timestamps.csv")
    previous, expected = None, 0
    with timestamps.open(newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            stamp = datetime.fromisoformat(row["timestamp"])
            if int(row["frame_index"]) != index or (previous is not None and stamp <= previous):
                raise ValueError(f"COMFI: разрыв индексов или порядка таймстемпов в {timestamps}")
            previous, expected = stamp, expected + 1
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=avg_frame_rate,nb_read_frames", "-of", "json", str(video),
    ], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
    stream, = json.loads(result.stdout)["streams"]
    actual = int(stream["nb_read_frames"])
    fps = Fraction(stream["avg_frame_rate"])
    if expected <= 0 or actual != expected or fps != 40:
        raise ValueError(f"COMFI: таблица содержит {expected} строк, видео {actual} кадров при {fps} Гц: {video}")
    return expected


def decode_video_schedule(
    videos: list[Path], scratch: Path, fps: float, *, prefetch: bool, native_stride: int | None = None,
) -> Iterator[tuple[Path, Path, list[Path], float]]:
    """Yield videos in input order, with at most one ahead of processing."""
    sampling = {"native_stride": native_stride} if native_stride is not None else {}

    def decode(index: int, video: Path) -> tuple[Path, Path, list[Path], float]:
        directory = scratch / f"{index:06d}"
        started = perf_counter()
        expected = None
        if native_stride is not None:
            expected = (comfi_native_frame_count(video) + native_stride - 1) // native_stride
        frames = decode_video_nvdec(video, directory, target_fps=fps, **sampling)
        if expected is not None and len(frames) != expected:
            raise ValueError(f"COMFI: {video} содержит {len(frames)} кадров после выборки вместо {expected}")
        return video, directory, frames, perf_counter() - started

    inputs = enumerate(videos, 1)
    if not prefetch or len(videos) < 2:
        for item in inputs:
            yield decode(*item)
        return

    with ThreadPoolExecutor(max_workers=1) as decoding:
        next_video = decoding.submit(decode, *next(inputs))
        for item in inputs:
            decoded = next_video.result()
            next_video = decoding.submit(decode, *item)
            yield decoded
        yield next_video.result()


def frame_rejection_reason(
    frame: np.ndarray,
    person_box: np.ndarray | None,
    confs: np.ndarray,
    *,
    min_person_height: float = 0.30,
) -> str | None:
    """Возвращает первую причину отсева кадра, если кадр не прошёл фильтр."""
    if person_box is None:
        return "no_person"
    h, _w = frame.shape[:2]
    box_h = float(person_box[3] - person_box[1])
    if box_h < min_person_height * h:
        return "small_person"

    # Проверка видимости корпуса и хотя бы одной ноги (плечи 5,6; бёдра 11,12; колени 13,14)
    core_ok = (confs[5] > 0.30 or confs[6] > 0.30) and (confs[11] > 0.25 or confs[12] > 0.25)
    legs_ok = confs[13] > 0.25 or confs[14] > 0.25
    valid_cnt = int(np.sum(confs > 0.25))
    if not (core_ok and legs_ok and valid_cnt >= 9):
        return "low_pose_confidence"

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return "blurred_frame" if blur_var < 25.0 else None


def is_valid_frame(
    frame: np.ndarray, person_box: np.ndarray | None, kpts: np.ndarray, confs: np.ndarray
) -> bool:
    return frame_rejection_reason(frame, person_box, confs) is None


def active_interval_label(timestamp: float, start: float, end: float) -> bool | None:
    if not np.isfinite(start) or not np.isfinite(end) or end < start:
        return None
    return start <= timestamp <= end


def _to_float_or_nan(val: object) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def load_safelift_annotations(ann_path: Path | None) -> dict[str, dict]:
    """Загружает физические аннотации SAFELIFT по имени исходного видеофайла."""
    if ann_path is None or not ann_path.exists():
        return {}
    raw_list = json.loads(ann_path.read_text(encoding="utf-8"))
    by_name: dict[str, dict] = {}
    for item in raw_list:
        by_name[str(item["video"])] = item
    return by_name


def infer_video_meta(video_path: Path, ann_by_name: dict[str, dict], source: str = "auto") -> dict:
    """Определяет источник, группу и физические метаданные видео."""
    parent = video_path.parent.name
    if source == "lara-v3":
        match = re.fullmatch(r"L\d+_(S\d+)_R\d+", video_path.stem, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"Имя видео LARa не содержит идентификатор участника: {video_path.name}")
        domain = "lara_v3"
        view = "rgb"
        vid = video_path.stem
        group_id = f"{domain}_{match[1].lower()}"
    elif source == "comfi-v4":
        subject = video_path.parent.parent.name
        if not re.fullmatch(r"\d+", subject) or parent not in {"Lifting", "QuickLifting", "Lower", "Picking"}:
            raise ValueError(f"Ожидается путь COMFI с номером участника и видом испытания: {video_path}")
        if not re.fullmatch(r"camera_[0246]", video_path.stem):
            raise ValueError(f"Неизвестное имя камеры COMFI: {video_path.name}")
        domain = "comfi_v4"
        view = video_path.stem
        vid = f"comfi_{subject}_{parent.lower()}_{view}"
        group_id = f"comfi_{subject}"
    elif "video_env_" in parent:
        env_num = parent.split("video_env_")[1].split("_")[0]
        domain = f"safelift_env{env_num}"
        view = "oblique" if "oblique" in parent else "side"
        vid = f"safelift_e{env_num}_{view}_{video_path.stem}"
        participant = re.split(r"[_-]", video_path.stem, maxsplit=1)[0].lower()
        group_id = f"{domain}_{participant}"
    else:
        domain = "youtube_mmh"
        view = "in_the_wild"
        vid = video_path.stem
        group_id = f"{domain}_{vid}"

    ann_key = video_path.name.replace("_anonymized.mp4", ".mp4")
    ann = ann_by_name.get(ann_key)
    if ann is None:
        return {
            "video_id": vid,
            "group_id": group_id,
            "domain": domain,
            "view": view,
            "act_start_s": float("nan"),
            "act_end_s": float("nan"),
            "subject_height_cm": float("nan"),
            "gt_horiz_cm": float("nan"),
            "gt_asymmetry_deg": float("nan"),
        }

    act_s = ann.get("action_start") or {}
    act_e = ann.get("action_end") or {}
    h_vals = [
        _to_float_or_nan(act_s.get("box_distance_horizontal_from_mid_ankles_cm")),
        _to_float_or_nan(act_e.get("box_distance_horizontal_from_mid_ankles_cm")),
    ]
    valid_h = [v for v in h_vals if not np.isnan(v)]
    asym_vals = [
        _to_float_or_nan(act_s.get("angle_of_asymmetry_degree")),
        _to_float_or_nan(act_e.get("angle_of_asymmetry_degree")),
    ]
    valid_a = [v for v in asym_vals if not np.isnan(v)]
    return {
        "video_id": vid,
        "group_id": group_id,
        "domain": domain,
        "view": view,
        "act_start_s": _to_float_or_nan(act_s.get("video_second")),
        "act_end_s": _to_float_or_nan(act_e.get("video_second")),
        "subject_height_cm": _to_float_or_nan(ann.get("subject_height_cm")),
        "gt_horiz_cm": float(np.nanmean(valid_h)) if valid_h else float("nan"),
        "gt_asymmetry_deg": float(np.nanmax(valid_a)) if valid_a else float("nan"),
    }


def assign_group_splits(df: pd.DataFrame) -> pd.Series:
    """Разбивает по участнику, а для прежних данных без group_id — по видео."""
    targets = {"train": 0.70, "validation": 0.15, "test": 0.15}
    group_column = "group_id" if "group_id" in df.columns else "video_id"
    group_to_split: dict[str, str] = {}

    for _dom, dgrp in df.groupby("domain", sort=False):
        group_counts = dgrp[group_column].value_counts()
        totals = {"train": 0, "validation": 0, "test": 0}
        total_all = max(len(dgrp), 1)
        for i, (group_id, cnt) in enumerate(group_counts.items()):
            empty = [split for split in targets if totals[split] == 0]
            candidates = empty if len(group_counts) - i <= len(empty) else targets
            best_split = max(candidates, key=lambda s: targets[s] - (totals[s] / total_all))
            group_to_split[group_id] = best_split
            totals[best_split] += cnt

    return df[group_column].map(group_to_split)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка, разметка и обезличивание датасета ErgoPose")
    parser.add_argument("--raw-dir", default="data/raw_videos")
    parser.add_argument("--extra-dirs", nargs="*", default=[], help="Доп. каталоги с видео (рекурсивно *.mp4)")
    parser.add_argument("--annotations-json", default="", help="Опциональный annotations.json (SAFELIFT)")
    parser.add_argument("--out-dir", default="data/dataset_hf")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--source", choices=("auto", "lara-v3", "comfi-v4"), default="auto")
    parser.add_argument("--min-person-height", type=float, default=0.30)
    parser.add_argument(
        "--rtmpose-onnx",
        default=str(Path.home() / ".cache/rtmlib/hub/checkpoints/rtmpose_m_256x192.onnx"),
    )
    parser.add_argument("--rtmpose-engine", type=Path, help="TensorRT-движок RTMPose с фиксированным размером пакета")
    parser.add_argument("--yolo-pose-engine", type=Path, help="Фиксированный TensorRT-экспорт YOLO Pose")
    parser.add_argument("--cargo-engine", type=Path, help="Фиксированный TensorRT-экспорт YOLO-World")
    parser.add_argument("--prefetch-video", action="store_true", help="Декодировать следующий ролик параллельно с текущим")
    parser.add_argument("--comfi-native", action="store_true", help="Сохранить исходные индексы кадров COMFI")
    parser.add_argument("--profile-json", type=Path, help="Записать время этапов сборки и общий FPS")
    parser.add_argument("--max-videos", type=int, default=0, help="0 = все видео")
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0.0:
        parser.error("--fps должен быть положительным")
    if not 0.0 < args.min_person_height <= 1.0:
        parser.error("--min-person-height должен быть в диапазоне (0, 1]")
    native_stride = None
    if args.comfi_native:
        native_stride = round(40.0 / args.fps)
        if args.source != "comfi-v4" or native_stride < 1 or not np.isclose(native_stride * args.fps, 40.0):
            parser.error("--comfi-native требует --source comfi-v4 и частоту, делящую исходные 40 Гц")
    started = perf_counter()
    timing: Counter[str] = Counter()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    img_root = out_dir / "images"
    img_root.mkdir(parents=True, exist_ok=True)

    videos: list[Path] = sorted(raw_dir.glob("*.mp4")) if raw_dir.exists() else []
    for ed in args.extra_dirs:
        ep = Path(ed)
        if ep.exists():
            videos.extend(sorted(ep.rglob("*.mp4")))
    if args.max_videos > 0:
        videos = videos[: args.max_videos]
    if not videos:
        raise FileNotFoundError(f"Нет mp4 файлов в {raw_dir} / {args.extra_dirs}")

    ann_by_name = load_safelift_annotations(Path(args.annotations_json) if args.annotations_json else None)

    print(f"Инициализация моделей на Blackwell... Видео: {len(videos)}")
    yolo_pose = YOLOPoseExtractor(weights=str(args.yolo_pose_engine or "yolo11s-pose.pt"), device="cuda:0", use_bf16=False)
    trt_rtm_path = args.rtmpose_engine or Path("models/trt_engines/rtmpose_m_fp16.engine")
    if args.rtmpose_engine or trt_rtm_path.exists():
        rtm_pose = RTMPoseTRT11Extractor(engine_path=trt_rtm_path)
        print(f"RTMPose: TensorRT, batch={rtm_pose.batch_size} ({trt_rtm_path})")
    else:
        rtm_pose = RTMPoseONNXExtractor(onnx_path=args.rtmpose_onnx, use_tensorrt=False)
    cargo_det = CargoBoxDetector(weights=str(args.cargo_engine or "yolov8s-worldv2.pt"), conf=0.22, device="cuda:0")

    cfg = FilterConfig(dt=1.0 / args.fps)
    flt_yolo = SkeletonOcclusionFilter(cfg)
    flt_rtm = SkeletonOcclusionFilter(cfg)
    ergo_raw = ErgonomicSequenceAnalyzer(fps=args.fps)
    ergo_kalman = ErgonomicSequenceAnalyzer(fps=args.fps)

    records: list[dict] = []
    quality_rows: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="ergopose_frames_") as tmp_base, ThreadPoolExecutor(max_workers=8) as io_pool:
        scheduled = decode_video_schedule(
            videos, Path(tmp_base), args.fps, prefetch=args.prefetch_video, native_stride=native_stride,
        )
        for v_idx, (video_path, vid_tmp, frame_files, decode_elapsed) in enumerate(scheduled, 1):
            vmeta = infer_video_meta(video_path, ann_by_name, source=args.source)
            vid = "".join(c if (c.isalnum() or c in "-_") else "_" for c in vmeta["video_id"]).strip("_")
            timing["video_decode_and_jpeg"] += decode_elapsed
            print(f"[{v_idx}/{len(videos)}] {vid} ({vmeta['domain']}): декодировано {len(frame_files)} кадров", flush=True)

            flt_yolo.reset()
            flt_rtm.reset()
            ergo_raw.reset()
            ergo_kalman.reset()
            gap_streak = 0
            kept_vid = 0
            rejected: Counter[str] = Counter()

            vid_img_dir = img_root / vid
            vid_img_dir.mkdir(parents=True, exist_ok=True)
            write_futures = []

            for c_start in range(0, len(frame_files), 256):
                chunk_paths = frame_files[c_start : c_start + 256]
                tick = perf_counter()
                loaded = list(io_pool.map(lambda p: cv2.imread(str(p)), chunk_paths))
                timing["jpeg_read"] += perf_counter() - tick
                valid_raw = [(c_start + idx, img) for idx, img in enumerate(loaded) if img is not None]
                rejected["unreadable_frame"] += len(loaded) - len(valid_raw)
                if not valid_raw:
                    continue

                tick = perf_counter()
                yolo_batch = yolo_pose.predict_all_batch([img for _, img in valid_raw], batch_size=16)
                timing["yolo_pose"] += perf_counter() - tick

                kept_items = []
                for (f_idx, frame), all_people in zip(valid_raw, yolo_batch):
                    if not all_people:
                        pbox, kpts_y, confs_y = None, np.zeros((17, 2)), np.zeros(17)
                    else:
                        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b, _, _ in all_people]
                        pbox, kpts_y, confs_y = all_people[int(np.argmax(areas))]

                    reason = frame_rejection_reason(frame, pbox, confs_y, min_person_height=args.min_person_height)
                    if reason:
                        rejected[reason] += 1
                        kept_items.append((f_idx, frame, None, None, None, None))
                    else:
                        kept_items.append((f_idx, frame, all_people, pbox, kpts_y, confs_y))

                pose_frames = [frame for _, frame, people, _, _, _ in kept_items if people is not None]
                pose_boxes = [box for _, _, people, box, _, _ in kept_items if people is not None]
                tick = perf_counter()
                cargo_iter = iter(cargo_det.detect_batch(pose_frames, batch_size=16))
                timing["yolo_world"] += perf_counter() - tick
                tick = perf_counter()
                rtmpose_iter = iter(rtm_pose.predict_on_boxes(pose_frames, pose_boxes))
                timing["rtmpose"] += perf_counter() - tick

                for f_idx, frame, all_people, pbox, kpts_y, confs_y in kept_items:
                    if all_people is None:
                        gap_streak += 1
                        if gap_streak > int(args.fps):  # >1 сек пропуска — сбрасываем трекеры
                            flt_yolo.reset()
                            flt_rtm.reset()
                            ergo_raw.reset()
                            ergo_kalman.reset()
                        continue

                    gap_streak = 0
                    cargo_boxes = next(cargo_iter)
                    has_cargo = len(cargo_boxes) > 0
                    kpts_r, confs_r = next(rtmpose_iter)

                    kpts_y_flt, occ_y = flt_yolo.update(kpts_y, confs_y, object_boxes=cargo_boxes)
                    kpts_r_flt, occ_r = flt_rtm.update(kpts_r, confs_r, object_boxes=cargo_boxes)

                    m_raw = ergo_raw.step(kpts_r, has_load=has_cargo)
                    m_flt = ergo_kalman.step(kpts_r_flt, has_load=has_cargo)

                    ang_y = compute_biomechanical_angles(kpts_y_flt)
                    reba_y, risk_y = compute_reba_score(ang_y, has_load=has_cargo)

                    # Прогноз Калмана может заметно сместить границы лица в текущем кадре.
                    anon_frame = redact_frame_faces(
                        frame,
                        all_people,
                        observed_primary_keypoints=kpts_r,
                        observed_primary_confidences=confs_r,
                    )
                    rel_img = f"images/{vid}/frame_{f_idx:06d}.jpg"
                    write_futures.append(
                        io_pool.submit(
                            cv2.imwrite,
                            str(out_dir / rel_img),
                            anon_frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 88],
                        )
                    )

                    occ_cnt = int(np.sum(occ_r))
                    if occ_cnt >= 1 and has_cargo:
                        category = "04_box_occlusion"
                    elif m_flt.risk_class >= 2:
                        category = "03_high_critical_risk"
                    elif m_flt.risk_class == 1:
                        category = "02_moderate_risk"
                    else:
                        category = "01_safe_posture"

                    t_sec = f_idx / args.fps
                    gt_active = active_interval_label(t_sec, vmeta["act_start_s"], vmeta["act_end_s"])

                    records.append(
                        {
                            "frame_id": f"{vid}_{f_idx:06d}",
                            "video_id": vid,
                            "group_id": vmeta["group_id"],
                            "domain": vmeta["domain"],
                            "view": vmeta["view"],
                            "frame_idx": f_idx,
                            "timestamp_s": round(t_sec, 3),
                            "face_redaction_method": "observed_face_landmarks",
                            "gt_active_phase": gt_active,
                            "subject_height_cm": vmeta["subject_height_cm"],
                            "gt_horiz_cm": vmeta["gt_horiz_cm"],
                            "gt_asymmetry_deg": vmeta["gt_asymmetry_deg"],
                            "image_path": rel_img,
                            "category": category,
                            "person_box": json.dumps([round(float(x), 1) for x in pbox]),
                            "cargo_boxes": json.dumps([[round(float(x), 1) for x in b] for b in cargo_boxes]),
                            "has_cargo": has_cargo,
                            "kpts_yolo": json.dumps(np.round(kpts_y, 2).tolist()),
                            "confs_yolo": json.dumps(np.round(confs_y, 3).tolist()),
                            "kpts_yolo_kalman": json.dumps(np.round(kpts_y_flt, 2).tolist()),
                            "kpts_rtmpose": json.dumps(np.round(kpts_r, 2).tolist()),
                            "confs_rtmpose": json.dumps(np.round(confs_r, 3).tolist()),
                            "kpts_rtmpose_kalman": json.dumps(np.round(kpts_r_flt, 2).tolist()),
                            "occlusion_mask": json.dumps(occ_r.astype(int).tolist()),
                            "occlusion_count": occ_cnt,
                            "trunk_angle": round(m_flt.trunk_angle, 2),
                            "neck_angle": round(m_flt.neck_angle, 2),
                            "knee_angle": round(m_flt.knee_angle, 2),
                            "upper_arm_angle": round(m_flt.upper_arm_angle, 2),
                            "lower_arm_angle": round(m_flt.lower_arm_angle, 2),
                            "twist_ratio": round(m_flt.twist_ratio, 3),
                            "trunk_vel": round(m_flt.trunk_vel, 2),
                            "knee_vel": round(m_flt.knee_vel, 2),
                            "phase": m_flt.phase,
                            "phase_label_source": "automatic_heuristic",
                            "risk_label_source": "automatic_heuristic",
                            "reba_raw": m_raw.reba_score,
                            "risk_raw": m_raw.risk_class,
                            "reba_kalman": m_flt.reba_score,
                            "risk_kalman": m_flt.risk_class,
                            "reba_yolo_kalman": reba_y,
                            "risk_yolo_kalman": risk_y,
                        }
                    )
                    kept_vid += 1

            for fut in write_futures:
                if not fut.result():
                    raise OSError(f"Не удалось записать JPEG для {vid} в {out_dir}")
            shutil.rmtree(vid_tmp)
            quality_rows.append({
                "video_id": vid,
                "group_id": vmeta["group_id"],
                "decoded": len(frame_files),
                "accepted": kept_vid,
                **rejected,
            })
            print(f"    -> отобрано и размечено: {kept_vid} кадров", flush=True)

    pd.DataFrame(quality_rows).fillna(0).to_csv(out_dir / "frame_quality.csv", index=False)
    if not records:
        raise RuntimeError("Не удалось отобрать ни одного валидного кадра!")

    df = pd.DataFrame(records)
    if native_stride is not None:
        df["native_frame_idx"] = df["frame_idx"] * native_stride
    df["gt_active_phase"] = df["gt_active_phase"].astype("boolean")
    df["split"] = assign_group_splits(df)

    df.to_parquet(out_dir / "metadata.parquet", index=False)
    for sp in ("train", "validation", "test"):
        sub = df[df["split"] == sp]
        sub.to_parquet(out_dir / f"{sp}.parquet", index=False)

    if args.profile_json:
        wall = perf_counter() - started
        args.profile_json.parent.mkdir(parents=True, exist_ok=True)
        args.profile_json.write_text(json.dumps({
            "wall_s": wall,
            "frames_decoded": sum(row["decoded"] for row in quality_rows),
            "frames_accepted": len(df),
            "videos": len(videos),
            "accepted_fps": len(df) / wall,
            "stages_s": dict(timing),
            "rtmpose_batch": getattr(rtm_pose, "batch_size", 1),
            "yolo_pose_batch": yolo_pose.engine_batch or 16,
            "yolo_world_batch": cargo_det.engine_batch or 16,
            "prefetch_video": args.prefetch_video,
            "native_stride": native_stride,
            "scope": "Wall time includes model initialization and output writes, excluding Python imports.",
        }, indent=2) + "\n", encoding="utf-8")

    print("\n=== ИТОГОВАЯ СТАТИСТИКА ДАТАСЕТА ===")
    print(f"Всего кадров: {len(df)} из {df['video_id'].nunique()} видео")
    print("Домены и ракурсы:")
    print(df["domain"].value_counts().to_string())
    print(df["view"].value_counts().to_string())
    print("\nСплиты по группам:")
    print(df["split"].value_counts().to_string())
    print("\nКатегории:")
    print(df["category"].value_counts().to_string())
    print("\nКлассы риска (REBA + Kalman):")
    print(df["risk_kalman"].value_counts().sort_index().to_string())
    print("\nФазы движения:")
    print(df["phase"].value_counts().to_string())


if __name__ == "__main__":
    main()
