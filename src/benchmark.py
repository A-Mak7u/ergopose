"""Фаза 3: Аппаратный (Blackwell sm_120) и качественный бенчмарк ErgoPose."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from ergonomics import compute_biomechanical_angles
from pose_extractors import RTMPoseONNXExtractor


def build_rtmpose_batch_engine(source: Path, target: Path, batch_size: int) -> None:
    """Пересобирает готовый RTMPose ONNX с фиксированным размером пакета."""
    import onnx
    import tensorrt as trt

    model = onnx.load(source)
    tensors = {value.name: value for value in (*model.graph.input, *model.graph.output)}
    if len(model.graph.input) != 1 or set(tensors) != {model.graph.input[0].name, "simcc_x", "simcc_y"}:
        raise ValueError("Expected one RTMPose input and two SimCC outputs")
    for value in tensors.values():
        first_axis = value.type.tensor_type.shape.dim[0]
        if first_axis.dim_value != 1:
            raise ValueError("Engine export expects a batch-1 RTMPose ONNX")
        first_axis.dim_value = batch_size
    onnx.checker.check_model(model)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(model.SerializeToString()):
        raise ValueError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if tuple(network.get_input(0).shape) != (batch_size, 3, 256, 192):
        raise ValueError("Unexpected RTMPose input shape")
    if any(network.get_output(i).shape[0] != batch_size for i in range(network.num_outputs)):
        raise ValueError("The RTMPose ONNX graph does not propagate the requested batch size")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT could not build an RTMPose engine")
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".engine.tmp", delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(bytes(engine))
            output.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def load_test_frames(data_dir: Path, limit: int = 200) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Загружает тестовые кадры и метаданные для бенчмарка."""
    test_df = pd.read_parquet(data_dir / "test.parquet")
    if len(test_df) > limit:
        test_df = test_df.iloc[:limit].reset_index(drop=True)
    frames = []
    for rel in test_df["image_path"]:
        img = cv2.imread(str(data_dir / rel))
        if img is not None:
            frames.append(img)
    return frames, test_df


def measure_yolo_variant(
    name: str,
    model_path: str,
    frames: list[np.ndarray],
    use_bf16: bool = False,
    imgsz: int = 640,
    batch_size: int = 1,
) -> tuple[dict, list[np.ndarray]]:
    """Замеряет скорость (FPS, latency p50/p95, VRAM) и собирает ключевые точки."""
    model = YOLO(model_path)
    is_engine = model_path.endswith(".engine")

    # Прогрев CUDA / TensorRT
    for _ in range(5):
        _ = model.predict(frames[0], imgsz=imgsz, device="cuda:0", verbose=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    all_kpts: list[np.ndarray] = []

    for i in range(0, len(frames), batch_size):
        batch = frames[i : i + batch_size]
        if is_engine and len(batch) < batch_size:
            # TensorRT engine с фиксированным batch требует полный батч
            continue
        t0 = time.perf_counter()
        if is_engine:
            preds = model.predict(batch, imgsz=imgsz, device="cuda:0", verbose=False)
        elif use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = model.predict(batch, imgsz=imgsz, device="cuda:0", verbose=False)
        else:
            preds = model.predict(batch, imgsz=imgsz, device="cuda:0", verbose=False)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms / len(batch))

        for res in preds:
            if res.keypoints is not None and len(res.boxes) > 0:
                areas = (res.boxes.xyxy[:, 2] - res.boxes.xyxy[:, 0]) * (
                    res.boxes.xyxy[:, 3] - res.boxes.xyxy[:, 1]
                )
                idx = int(torch.argmax(areas).item())
                all_kpts.append(res.keypoints.xy[idx].cpu().numpy().astype(np.float64))
            else:
                all_kpts.append(np.zeros((17, 2), dtype=np.float64))

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    mean_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / max(mean_ms, 1e-6)

    stats = {
        "model": name,
        "batch": batch_size,
        "fps": round(fps, 1),
        "lat_mean_ms": round(mean_ms, 2),
        "lat_p50_ms": round(p50_ms, 2),
        "lat_p95_ms": round(p95_ms, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    return stats, all_kpts


def measure_rtmpose_variant(
    name: str,
    onnx_path: str,
    frames: list[np.ndarray],
    boxes: list[np.ndarray],
    use_tensorrt: bool = False,
) -> tuple[dict, list[np.ndarray]]:
    """Замеряет производительность RTMPose ONNX (CUDA EP vs TensorRT EP)."""
    extractor = RTMPoseONNXExtractor(onnx_path=onnx_path, use_tensorrt=use_tensorrt)
    for _ in range(5):
        _ = extractor.predict_on_box(frames[0], boxes[0])

    latencies_ms: list[float] = []
    all_kpts: list[np.ndarray] = []
    for frame, box in zip(frames, boxes):
        t0 = time.perf_counter()
        kpts, _ = extractor.predict_on_box(frame, box)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        all_kpts.append(kpts)

    mean_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))
    return (
        {
            "model": name,
            "batch": 1,
            "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
            "lat_mean_ms": round(mean_ms, 2),
            "lat_p50_ms": round(p50_ms, 2),
            "lat_p95_ms": round(p95_ms, 2),
            "peak_vram_mb": 0.0,  # ONNX Runtime выделяет память вне PyTorch allocator
        },
        all_kpts,
    )


def measure_rtmpose_trt11(
    name: str,
    engine_path: Path,
    frames: list[np.ndarray],
    boxes: list[np.ndarray],
) -> tuple[dict, list[np.ndarray]]:
    """Замеряет нативный TensorRT 11.5 FP16 движок для RTMPose-m через PyTorch CUDA буферы."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context = engine.create_execution_context()

    # Имена тензоров и их формы (batch=1)
    in_name = engine.get_tensor_name(0)
    out_names = [engine.get_tensor_name(i) for i in range(1, engine.num_io_tensors)]

    helper = RTMPoseONNXExtractor.__new__(RTMPoseONNXExtractor)
    helper.in_h, helper.in_w, helper.simcc_split_ratio = 256, 192, 2.0

    inp_gpu = torch.empty((1, 3, 256, 192), dtype=torch.float32, device="cuda:0")
    out_gpus = {
        nm: torch.empty(tuple(engine.get_tensor_shape(nm)), dtype=torch.float32, device="cuda:0")
        for nm in out_names
    }
    context.set_tensor_address(in_name, inp_gpu.data_ptr())
    for nm, tens in out_gpus.items():
        context.set_tensor_address(nm, tens.data_ptr())
    stream = torch.cuda.current_stream()

    # Прогрев
    inp0, _ = helper._preprocess_crop(frames[0], boxes[0])
    inp_gpu.copy_(torch.from_numpy(inp0))
    for _ in range(5):
        context.execute_async_v3(stream_handle=stream.cuda_stream)
    torch.cuda.synchronize()

    latencies_ms: list[float] = []
    all_kpts: list[np.ndarray] = []
    for frame, box in zip(frames, boxes):
        inp, M_inv = helper._preprocess_crop(frame, box)
        t0 = time.perf_counter()
        inp_gpu.copy_(torch.from_numpy(inp))
        context.execute_async_v3(stream_handle=stream.cuda_stream)
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        simcc_x = out_gpus[out_names[0]].cpu().numpy()
        simcc_y = out_gpus[out_names[1]].cpu().numpy()
        x_locs = np.argmax(simcc_x[0], axis=-1).astype(np.float64)
        y_locs = np.argmax(simcc_y[0], axis=-1).astype(np.float64)
        pts_crop = np.stack([x_locs / 2.0, y_locs / 2.0], axis=-1)
        pts_hom = np.concatenate([pts_crop, np.ones((17, 1), dtype=np.float64)], axis=1)
        all_kpts.append((M_inv @ pts_hom.T).T)

    mean_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))
    return (
        {
            "model": name,
            "batch": 1,
            "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
            "lat_mean_ms": round(mean_ms, 2),
            "lat_p50_ms": round(p50_ms, 2),
            "lat_p95_ms": round(p95_ms, 2),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1),
        },
        all_kpts,
    )


def compute_angle_jitter(df: pd.DataFrame, col_name: str) -> tuple[float, float]:
    """Оценка плавности (std 2-й производной углов) строго внутри непрерывных отрезков видео."""
    t_diffs: list[float] = []
    k_diffs: list[float] = []
    for _vid, grp in df.groupby("video_id", sort=False):
        grp = grp.sort_values("frame_idx")
        fidx = grp["frame_idx"].to_numpy()
        trunks, knees = [], []
        for s in grp[col_name]:
            k = np.asarray(json.loads(s), dtype=np.float64)
            if np.all(k == 0):
                trunks.append(np.nan)
                knees.append(np.nan)
            else:
                ang = compute_biomechanical_angles(k)
                trunks.append(ang["trunk_angle"])
                knees.append(ang["knee_angle"])
        trunks_a = np.asarray(trunks)
        knees_a = np.asarray(knees)
        for i in range(2, len(fidx)):
            if (fidx[i] - fidx[i - 1] <= 2) and (fidx[i - 1] - fidx[i - 2] <= 2):
                d2t = trunks_a[i] - 2 * trunks_a[i - 1] + trunks_a[i - 2]
                d2k = knees_a[i] - 2 * knees_a[i - 1] + knees_a[i - 2]
                if not np.isnan(d2t):
                    t_diffs.append(d2t)
                if not np.isnan(d2k):
                    k_diffs.append(d2k)
    t_jitter = float(np.std(t_diffs)) if len(t_diffs) > 5 else 0.0
    k_jitter = float(np.std(k_diffs)) if len(k_diffs) > 5 else 0.0
    return round(t_jitter, 2), round(k_jitter, 2)


def compute_trunk_mae(ref_kpts: list[np.ndarray], cand_kpts: list[np.ndarray]) -> float:
    """Средняя абсолютная разница угла наклона спины относительно FP32-эталона."""
    diffs = []
    for rk, ck in zip(ref_kpts, cand_kpts):
        if np.all(rk == 0) or np.all(ck == 0):
            continue
        a_ref = compute_biomechanical_angles(rk)["trunk_angle"]
        a_cand = compute_biomechanical_angles(ck)["trunk_angle"]
        diffs.append(abs(a_ref - a_cand))
    return round(float(np.mean(diffs)) if diffs else 0.0, 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/dataset_hf")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--build-rtmpose-engine", type=Path, help="Собрать указанный движок из --rtmpose-onnx")
    parser.add_argument("--rtmpose-batch", type=int, default=16, help="Размер фиксированного пакета при сборке")
    parser.add_argument(
        "--rtmpose-onnx",
        default=str(Path.home() / ".cache/rtmlib/hub/checkpoints/rtmpose_m_256x192.onnx"),
    )
    args = parser.parse_args()
    if args.build_rtmpose_engine:
        if args.rtmpose_batch < 1:
            parser.error("--rtmpose-batch должен быть положительным")
        build_rtmpose_batch_engine(Path(args.rtmpose_onnx), args.build_rtmpose_engine, args.rtmpose_batch)
        print(f"RTMPose TensorRT, batch={args.rtmpose_batch}: {args.build_rtmpose_engine}")
        return

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path("models/trt_engines")
    models_dir.mkdir(parents=True, exist_ok=True)

    frames, test_df = load_test_frames(data_dir, limit=args.limit)
    boxes = [np.asarray(json.loads(b), dtype=np.float64) for b in test_df["person_box"]]
    print(f"Бенчмарк на {len(frames)} тестовых кадрах | GPU: {torch.cuda.get_device_name(0)}")

    hw_rows: list[dict] = []

    # 1. PyTorch FP32 & BF16 (YOLO11s-pose и YOLO11n-pose)
    s_fp32, kpts_fp32 = measure_yolo_variant("YOLO11s-Pose (PyTorch FP32)", "yolo11s-pose.pt", frames, use_bf16=False)
    s_fp32["trunk_mae_deg"] = 0.0
    hw_rows.append(s_fp32)

    s_bf16, kpts_bf16 = measure_yolo_variant("YOLO11s-Pose (PyTorch BF16)", "yolo11s-pose.pt", frames, use_bf16=True)
    s_bf16["trunk_mae_deg"] = compute_trunk_mae(kpts_fp32, kpts_bf16)
    hw_rows.append(s_bf16)

    s_n_bf16, kpts_n_bf16 = measure_yolo_variant("YOLO11n-Pose (PyTorch BF16)", "yolo11n-pose.pt", frames, use_bf16=True)
    s_n_bf16["trunk_mae_deg"] = compute_trunk_mae(kpts_fp32, kpts_n_bf16)
    hw_rows.append(s_n_bf16)

    # 2. Экспорт и тест TensorRT 11.5 (ModelOpt FP16 AutoCast, batch=1 и batch=16) на Blackwell
    import shutil
    base_s = YOLO("yolo11s-pose.pt")
    eng_s_fp32 = base_s.export(format="engine", device=0, imgsz=640, batch=1)
    eng_s_fp32_path = models_dir / "yolo11s_pose_fp32_b1.engine"
    shutil.move(str(eng_s_fp32), eng_s_fp32_path)
    s_trt32, kpts_trt32 = measure_yolo_variant("YOLO11s-Pose (TensorRT FP32, b=1)", str(eng_s_fp32_path), frames, batch_size=1)
    s_trt32["trunk_mae_deg"] = compute_trunk_mae(kpts_fp32, kpts_trt32)
    hw_rows.append(s_trt32)

    eng_s_b1 = base_s.export(format="engine", device=0, quantize=16, imgsz=640, batch=1)
    eng_s_b1_path = models_dir / "yolo11s_pose_fp16_b1.engine"
    shutil.move(str(eng_s_b1), eng_s_b1_path)
    s_trt16, kpts_trt16 = measure_yolo_variant("YOLO11s-Pose (TensorRT FP16, b=1)", str(eng_s_b1_path), frames, batch_size=1)
    s_trt16["trunk_mae_deg"] = compute_trunk_mae(kpts_fp32, kpts_trt16)
    hw_rows.append(s_trt16)

    eng_s_b16 = base_s.export(format="engine", device=0, quantize=16, imgsz=640, batch=16)
    eng_s_b16_path = models_dir / "yolo11s_pose_fp16_b16.engine"
    shutil.move(str(eng_s_b16), eng_s_b16_path)
    s_trt16_b16, _ = measure_yolo_variant("YOLO11s-Pose (TensorRT FP16, b=16)", str(eng_s_b16_path), frames, batch_size=16)
    s_trt16_b16["trunk_mae_deg"] = s_trt16["trunk_mae_deg"]
    hw_rows.append(s_trt16_b16)

    base_n = YOLO("yolo11n-pose.pt")
    eng_n_b1 = base_n.export(format="engine", device=0, quantize=16, imgsz=640, batch=1)
    eng_n_b1_path = models_dir / "yolo11n_pose_fp16_b1.engine"
    shutil.move(str(eng_n_b1), eng_n_b1_path)
    s_n_trt16, kpts_n_trt16 = measure_yolo_variant("YOLO11n-Pose (TensorRT FP16, b=1)", str(eng_n_b1_path), frames, batch_size=1)
    s_n_trt16["trunk_mae_deg"] = compute_trunk_mae(kpts_fp32, kpts_n_trt16)
    hw_rows.append(s_n_trt16)

    # 3. RTMPose-m (ONNX CUDA EP vs Native TensorRT 11 FP16)
    s_rtm_cuda, kpts_rtm_cuda = measure_rtmpose_variant("RTMPose-m (ONNX CUDA EP)", args.rtmpose_onnx, frames, boxes, use_tensorrt=False)
    s_rtm_cuda["trunk_mae_deg"] = compute_trunk_mae(kpts_fp32, kpts_rtm_cuda)
    hw_rows.append(s_rtm_cuda)

    rtm_trt_path = models_dir / "rtmpose_m_fp16.engine"
    if rtm_trt_path.exists():
        s_rtm_trt, kpts_rtm_trt = measure_rtmpose_trt11("RTMPose-m (TensorRT 11 FP16)", rtm_trt_path, frames, boxes)
        s_rtm_trt["trunk_mae_deg"] = compute_trunk_mae(kpts_rtm_cuda, kpts_rtm_trt)
        hw_rows.append(s_rtm_trt)

    hw_df = pd.DataFrame(hw_rows)
    hw_df.to_csv(out_dir / "benchmark_blackwell.csv", index=False)
    print("\n=== АППАРАТНЫЙ БЕНЧМАРК BLACKWELL ===")
    print(hw_df.to_string(index=False))

    # 4. Сравнение качества и стабильности (Raw vs Kalman Occlusion Filter) по полному test.parquet
    full_test_df = pd.read_parquet(data_dir / "test.parquet")
    qual_rows = []
    for label, col_name in [
        ("YOLOv11s-Pose (Raw)", "kpts_yolo"),
        ("YOLOv11s-Pose + Kalman", "kpts_yolo_kalman"),
        ("RTMPose-m (Raw)", "kpts_rtmpose"),
        ("RTMPose-m + Kalman (Proposed)", "kpts_rtmpose_kalman"),
    ]:
        tj, kj = compute_angle_jitter(full_test_df, col_name)
        qual_rows.append({"pipeline": label, "trunk_jitter_deg": tj, "knee_jitter_deg": kj})

    qual_df = pd.DataFrame(qual_rows)
    qual_df.to_csv(out_dir / "benchmark_quality.csv", index=False)
    print("\n=== СТАБИЛЬНОСТЬ УГЛОВ (JITTER НА ПОЛНОМ TEST-СПЛИТЕ) ===")
    print(qual_df.to_string(index=False))


if __name__ == "__main__":
    main()
