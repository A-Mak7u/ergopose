"""Пайплайн Фазы 1-2: NVDEC нарезка видео, извлечение поз (YOLOv11 + RTMPose),
детекция грузов, фильтрация окклюзий Калманом, расчёт REBA и обезличивание для Hugging Face.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ergonomics import ErgonomicSequenceAnalyzer, compute_biomechanical_angles, compute_reba_score
from occlusion_kalman import FilterConfig, SkeletonOcclusionFilter, blur_face_from_keypoints
from pose_extractors import CargoBoxDetector, RTMPoseONNXExtractor, YOLOPoseExtractor


def decode_video_nvdec(video_path: Path, out_dir: Path, target_fps: float = 8.0) -> list[Path]:
    """Декодирует видео через NVIDIA NVDEC (-hwaccel cuda) в JPEG-кадры заданного FPS."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "frame_%06d.jpg")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
        "-i",
        str(video_path),
        "-vf",
        f"fps={target_fps},scale=960:-2",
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


def is_valid_frame(
    frame: np.ndarray,
    person_box: np.ndarray | None,
    kpts: np.ndarray,
    confs: np.ndarray,
) -> bool:
    """Фильтрует размытые кадры, заставки и кадры без видимого корпуса/ног человека."""
    if person_box is None:
        return False
    h, _w = frame.shape[:2]
    box_h = float(person_box[3] - person_box[1])
    if box_h < 0.30 * h:
        return False

    # Проверка видимости корпуса и хотя бы одной ноги (плечи 5,6; бёдра 11,12; колени 13,14)
    core_ok = (confs[5] > 0.30 or confs[6] > 0.30) and (confs[11] > 0.25 or confs[12] > 0.25)
    legs_ok = confs[13] > 0.25 or confs[14] > 0.25
    valid_cnt = int(np.sum(confs > 0.25))
    if not (core_ok and legs_ok and valid_cnt >= 9):
        return False

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return blur_var >= 40.0


def assign_group_splits(df: pd.DataFrame) -> pd.Series:
    """Назначает сплиты train / validation / test строго по video_id без утечек."""
    vid_counts = df["video_id"].value_counts()
    sorted_vids = list(vid_counts.index)
    # Жадно раскладываем видео по 3 корзинам с целевыми долями 70 / 15 / 15
    targets = {"train": 0.70, "validation": 0.15, "test": 0.15}
    totals = {"train": 0, "validation": 0, "test": 0}
    total_all = max(len(df), 1)
    vid_to_split: dict[str, str] = {}

    for vid in sorted_vids:
        cnt = int(vid_counts[vid])
        # Выбираем сплит с максимальным дефицитом относительно целевой доли
        best_split = max(
            targets.keys(),
            key=lambda s: targets[s] - (totals[s] / total_all),
        )
        vid_to_split[vid] = best_split
        totals[best_split] += cnt

    return df["video_id"].map(vid_to_split)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка, разметка и обезличивание датасета ErgoPose")
    parser.add_argument("--raw-dir", default="data/raw_videos")
    parser.add_argument("--out-dir", default="data/dataset_hf")
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument(
        "--rtmpose-onnx",
        default=str(Path.home() / ".cache/rtmlib/hub/checkpoints/rtmpose_m_256x192.onnx"),
    )
    parser.add_argument("--max-videos", type=int, default=0, help="0 = все видео")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    img_root = out_dir / "images"
    img_root.mkdir(parents=True, exist_ok=True)

    videos = sorted(raw_dir.glob("*.mp4"))
    if args.max_videos > 0:
        videos = videos[: args.max_videos]
    if not videos:
        raise FileNotFoundError(f"Нет mp4 файлов в {raw_dir}")

    print(f"Инициализация моделей на Blackwell... Видео: {len(videos)}")
    yolo_pose = YOLOPoseExtractor(weights="yolo11s-pose.pt", device="cuda:0", use_bf16=True)
    rtm_pose = RTMPoseONNXExtractor(onnx_path=args.rtmpose_onnx, use_tensorrt=False)
    cargo_det = CargoBoxDetector(weights="yolov8s-worldv2.pt", conf=0.22, device="cuda:0")

    cfg = FilterConfig(dt=1.0 / args.fps)
    flt_yolo = SkeletonOcclusionFilter(cfg)
    flt_rtm = SkeletonOcclusionFilter(cfg)
    ergo_raw = ErgonomicSequenceAnalyzer(fps=args.fps)
    ergo_kalman = ErgonomicSequenceAnalyzer(fps=args.fps)

    records: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="ergopose_frames_") as tmp_base:
        tmp_path = Path(tmp_base)
        for v_idx, video_path in enumerate(videos, 1):
            vid = video_path.stem
            vid_tmp = tmp_path / vid
            frame_files = decode_video_nvdec(video_path, vid_tmp, target_fps=args.fps)
            print(f"[{v_idx}/{len(videos)}] {vid}: декодировано {len(frame_files)} кадров", flush=True)

            flt_yolo.reset()
            flt_rtm.reset()
            ergo_raw.reset()
            ergo_kalman.reset()
            gap_streak = 0
            kept_vid = 0

            vid_img_dir = img_root / vid
            vid_img_dir.mkdir(parents=True, exist_ok=True)

            for f_idx, fpath in enumerate(frame_files):
                frame = cv2.imread(str(fpath))
                if frame is None:
                    continue

                all_people = yolo_pose.predict_all(frame)
                if not all_people:
                    pbox, kpts_y, confs_y = None, np.zeros((17, 2)), np.zeros(17)
                else:
                    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b, _, _ in all_people]
                    pbox, kpts_y, confs_y = all_people[int(np.argmax(areas))]

                if not is_valid_frame(frame, pbox, kpts_y, confs_y):
                    gap_streak += 1
                    if gap_streak > int(args.fps):  # >1 сек пропуска — сбрасываем трекеры
                        flt_yolo.reset()
                        flt_rtm.reset()
                        ergo_raw.reset()
                        ergo_kalman.reset()
                    continue

                gap_streak = 0
                kpts_r, confs_r = rtm_pose.predict_on_box(frame, pbox)
                cargo_boxes = cargo_det.detect(frame)
                has_cargo = len(cargo_boxes) > 0

                kpts_y_flt, occ_y = flt_yolo.update(kpts_y, confs_y, object_boxes=cargo_boxes)
                kpts_r_flt, occ_r = flt_rtm.update(kpts_r, confs_r, object_boxes=cargo_boxes)

                m_raw = ergo_raw.step(kpts_r, has_load=has_cargo)
                m_flt = ergo_kalman.step(kpts_r_flt, has_load=has_cargo)

                ang_y = compute_biomechanical_angles(kpts_y_flt)
                reba_y, risk_y = compute_reba_score(ang_y, has_load=has_cargo)

                # Обезличивание кадра (блюр лиц всех обнаруженных людей) и сохранение
                anon_frame = frame
                for _, pk, pc in all_people:
                    anon_frame = blur_face_from_keypoints(anon_frame, pk, pc)
                anon_frame = blur_face_from_keypoints(anon_frame, kpts_r_flt, confs_r)
                rel_img = f"images/{vid}/frame_{f_idx:06d}.jpg"
                cv2.imwrite(str(out_dir / rel_img), anon_frame, [cv2.IMWRITE_JPEG_QUALITY, 88])

                occ_cnt = int(np.sum(occ_r))
                if occ_cnt >= 1 and has_cargo:
                    category = "04_box_occlusion"
                elif m_flt.risk_class >= 2:
                    category = "03_high_critical_risk"
                elif m_flt.risk_class == 1:
                    category = "02_moderate_risk"
                else:
                    category = "01_safe_posture"

                records.append(
                    {
                        "frame_id": f"{vid}_{f_idx:06d}",
                        "video_id": vid,
                        "frame_idx": f_idx,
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
                        "reba_raw": m_raw.reba_score,
                        "risk_raw": m_raw.risk_class,
                        "reba_kalman": m_flt.reba_score,
                        "risk_kalman": m_flt.risk_class,
                        "reba_yolo_kalman": reba_y,
                        "risk_yolo_kalman": risk_y,
                    }
                )
                kept_vid += 1

            print(f"    -> отобрано и размечено: {kept_vid} кадров", flush=True)

    if not records:
        raise RuntimeError("Не удалось отобрать ни одного валидного кадра!")

    df = pd.DataFrame(records)
    df["split"] = assign_group_splits(df)

    df.to_parquet(out_dir / "metadata.parquet", index=False)
    for sp in ("train", "validation", "test"):
        sub = df[df["split"] == sp]
        sub.to_parquet(out_dir / f"{sp}.parquet", index=False)

    print("\n=== ИТОГОВАЯ СТАТИСТИКА ДАТАСЕТА ===")
    print(f"Всего кадров: {len(df)} из {df['video_id'].nunique()} видео")
    print("Сплиты (без утечки video_id):")
    print(df["split"].value_counts().to_string())
    print("\nКатегории:")
    print(df["category"].value_counts().to_string())
    print("\nКлассы риска (REBA + Kalman):")
    print(df["risk_kalman"].value_counts().sort_index().to_string())
    print("\nФазы движения:")
    print(df["phase"].value_counts().to_string())


if __name__ == "__main__":
    main()
