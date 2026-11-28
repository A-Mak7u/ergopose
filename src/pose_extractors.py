"""Единый интерфейс извлечения SOTA-поз (YOLOv11-Pose + RTMPose ONNX/TRT) и детекции груза."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO


@dataclass
class PoseDetectionResult:
    """Результат детекции человека и груза на одном кадре."""

    person_box: Optional[np.ndarray]       # (4,) [x1, y1, x2, y2]
    keypoints: np.ndarray                  # (17, 2)
    confidences: np.ndarray                # (17,)
    cargo_boxes: list[list[float]]         # [[x1, y1, x2, y2], ...]


def _select_primary_person(boxes: np.ndarray) -> int:
    """Выбирает индекс наиболее крупного (основного) человека в кадре."""
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return int(np.argmax(areas))


class YOLOPoseExtractor:
    """Обёртка над Ultralytics YOLOv11-Pose с поддержкой BF16/FP16 и TensorRT Engine."""

    def __init__(
        self,
        weights: str = "yolo11s-pose.pt",
        device: str = "cuda:0",
        use_bf16: bool = False,
        imgsz: int = 640,
    ) -> None:
        self.weights = weights
        self.device = device
        self.use_bf16 = use_bf16
        self.imgsz = imgsz
        self.model = YOLO(weights)
        self.is_engine = weights.endswith(".engine")

    def predict(self, frame: np.ndarray) -> tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
        """Возвращает (person_box, keypoints(17,2), confidences(17,)) для основного человека."""
        all_res = self.predict_all(frame)
        if not all_res:
            return None, np.zeros((17, 2), dtype=np.float64), np.zeros(17, dtype=np.float64)
        boxes = np.array([r[0] for r in all_res])
        idx = _select_primary_person(boxes)
        return all_res[idx]

    def _parse_results(self, res) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        out = []
        for idx in range(len(boxes)):
            kpts = res.keypoints.xy[idx].cpu().numpy().astype(np.float64)
            if res.keypoints.conf is not None:
                confs = res.keypoints.conf[idx].cpu().numpy().astype(np.float64)
            else:
                confs = np.ones(17, dtype=np.float64)
            out.append((boxes[idx], kpts, confs))
        return out

    def predict_all(self, frame: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Возвращает список (box, keypoints, confidences) для всех людей на кадре."""
        if self.is_engine:
            res = self.model.predict(frame, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        elif self.use_bf16 and torch.cuda.is_available():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                res = self.model.predict(frame, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        else:
            res = self.model.predict(frame, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        return self._parse_results(res)

    def predict_all_batch(
        self, frames: Sequence[np.ndarray], batch_size: int = 16
    ) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """Батчевый FP16-инференс для ускоренной обработки видео."""
        if not frames:
            return []
        use_half = (not self.is_engine) and torch.cuda.is_available()
        all_out: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        for i in range(0, len(frames), batch_size):
            chunk = list(frames[i : i + batch_size])
            preds = self.model.predict(
                chunk, imgsz=self.imgsz, device=self.device, half=use_half, verbose=False
            )
            for res in preds:
                all_out.append(self._parse_results(res))
        return all_out


class CargoBoxDetector:
    """Zero-shot детектор грузов (коробки, ящики, посылки) на базе YOLO-World."""

    DEFAULT_CLASSES = ["cardboard box", "box", "crate", "package", "parcel"]

    def __init__(
        self,
        weights: str = "yolov8s-worldv2.pt",
        classes: Optional[Sequence[str]] = None,
        conf: float = 0.20,
        device: str = "cuda:0",
    ) -> None:
        self.conf = conf
        self.device = device
        self.model = YOLO(weights)
        self.model.set_classes(list(classes or self.DEFAULT_CLASSES))

    def detect(self, frame: np.ndarray) -> list[list[float]]:
        """Возвращает список bbox грузов [[x1, y1, x2, y2], ...]."""
        res = self.model.predict(frame, conf=self.conf, imgsz=640, device=self.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        return res.boxes.xyxy.cpu().numpy().astype(float).tolist()

    def detect_batch(self, frames: Sequence[np.ndarray], batch_size: int = 16) -> list[list[list[float]]]:
        """Батчевая FP16-детекция грузов для массовой обработки кадров."""
        if not frames:
            return []
        use_half = torch.cuda.is_available()
        out: list[list[list[float]]] = []
        for i in range(0, len(frames), batch_size):
            chunk = list(frames[i : i + batch_size])
            preds = self.model.predict(
                chunk, conf=self.conf, imgsz=640, device=self.device, half=use_half, verbose=False
            )
            for res in preds:
                if res.boxes is None or len(res.boxes) == 0:
                    out.append([])
                else:
                    out.append(res.boxes.xyxy.cpu().numpy().astype(float).tolist())
        return out


class RTMPoseONNXExtractor:
    """Инференс RTMPose-m (SimCC) через ONNX Runtime CUDA / TensorRT EP на Blackwell."""

    MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def __init__(
        self,
        onnx_path: str | Path = "models/rtmpose/end2end.onnx",
        use_tensorrt: bool = False,
        trt_cache_dir: str = "models/trt_cache",
        simcc_split_ratio: float = 2.0,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX-файл RTMPose не найден: {self.onnx_path}")
        self.simcc_split_ratio = simcc_split_ratio

        providers: list = []
        if use_tensorrt:
            os.makedirs(trt_cache_dir, exist_ok=True)
            providers.append(
                (
                    "TensorrtExecutionProvider",
                    {
                        "trt_fp16_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": trt_cache_dir,
                    },
                )
            )
        providers.extend(["CUDAExecutionProvider", "CPUExecutionProvider"])

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=sess_opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        in_shape = self.session.get_inputs()[0].shape  # [N, 3, H, W] -> обычно [1, 3, 256, 192]
        self.in_h = int(in_shape[2]) if isinstance(in_shape[2], int) else 256
        self.in_w = int(in_shape[3]) if isinstance(in_shape[3], int) else 192

    def _preprocess_crop(self, frame: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Аффинный кроп человека с сохранением пропорций (aspect ratio 192:256)."""
        x1, y1, x2, y2 = [float(v) for v in box]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bw, bh = max(x2 - x1, 10.0) * 1.25, max(y2 - y1, 10.0) * 1.25
        aspect = self.in_w / self.in_h
        if bw > aspect * bh:
            bh = bw / aspect
        else:
            bw = bh * aspect

        src_pts = np.array(
            [
                [cx - bw * 0.5, cy - bh * 0.5],
                [cx + bw * 0.5, cy - bh * 0.5],
                [cx - bw * 0.5, cy + bh * 0.5],
            ],
            dtype=np.float32,
        )
        dst_pts = np.array(
            [[0.0, 0.0], [self.in_w - 1.0, 0.0], [0.0, self.in_h - 1.0]],
            dtype=np.float32,
        )
        M = cv2.getAffineTransform(src_pts, dst_pts)
        M_inv = cv2.getAffineTransform(dst_pts, src_pts)
        crop = cv2.warpAffine(frame, M, (self.in_w, self.in_h), flags=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        normed = (rgb - self.MEAN) / self.STD
        tensor = np.transpose(normed, (2, 0, 1))[None, ...].astype(np.float32)
        return tensor, M_inv

    def _decode_simcc(self, simcc_x: np.ndarray, simcc_y: np.ndarray, M_inv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_locs = np.argmax(simcc_x[0], axis=-1).astype(np.float64)
        y_locs = np.argmax(simcc_y[0], axis=-1).astype(np.float64)
        max_x = np.max(simcc_x[0], axis=-1)
        max_y = np.max(simcc_y[0], axis=-1)
        confs = np.clip(np.minimum(max_x, max_y), 0.0, 1.0).astype(np.float64)
        pts_crop = np.stack([x_locs / self.simcc_split_ratio, y_locs / self.simcc_split_ratio], axis=-1)
        ones = np.ones((17, 1), dtype=np.float64)
        pts_hom = np.concatenate([pts_crop, ones], axis=1)
        kpts_orig = (M_inv @ pts_hom.T).T
        return kpts_orig, confs

    def predict_on_box(self, frame: np.ndarray, person_box: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Предсказывает COCO-17 позы на заданном bbox человека."""
        if person_box is None:
            return np.zeros((17, 2), dtype=np.float64), np.zeros(17, dtype=np.float64)

        inp, M_inv = self._preprocess_crop(frame, person_box)
        simcc_x, simcc_y = self.session.run(None, {self.input_name: inp})
        return self._decode_simcc(simcc_x, simcc_y, M_inv)


class RTMPoseTRT11Extractor(RTMPoseONNXExtractor):
    """Ускоренный инференс RTMPose-m через нативный TensorRT 11 FP16 Engine (~1570 FPS)."""

    def __init__(self, engine_path: str | Path, simcc_split_ratio: float = 2.0) -> None:
        import tensorrt as trt

        engine_path = Path(engine_path)
        if not engine_path.exists():
            raise FileNotFoundError(f"TRT engine не найден: {engine_path}")
        self.simcc_split_ratio = simcc_split_ratio
        self.in_h, self.in_w = 256, 192
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        self.context = self.engine.create_execution_context()
        self.in_name = self.engine.get_tensor_name(0)
        self.out_names = [self.engine.get_tensor_name(i) for i in range(1, self.engine.num_io_tensors)]
        self.inp_gpu = torch.empty((1, 3, self.in_h, self.in_w), dtype=torch.float32, device="cuda:0")
        self.out_gpus = {
            nm: torch.empty(tuple(self.engine.get_tensor_shape(nm)), dtype=torch.float32, device="cuda:0")
            for nm in self.out_names
        }
        self.context.set_tensor_address(self.in_name, self.inp_gpu.data_ptr())
        for nm, tens in self.out_gpus.items():
            self.context.set_tensor_address(nm, tens.data_ptr())

    def predict_on_box(self, frame: np.ndarray, person_box: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if person_box is None:
            return np.zeros((17, 2), dtype=np.float64), np.zeros(17, dtype=np.float64)
        inp, M_inv = self._preprocess_crop(frame, person_box)
        self.inp_gpu.copy_(torch.from_numpy(inp))
        self.context.execute_async_v3(stream_handle=torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        sx = self.out_gpus[self.out_names[0]].cpu().numpy()
        sy = self.out_gpus[self.out_names[1]].cpu().numpy()
        return self._decode_simcc(sx, sy, M_inv)


class MediaPipePoseExtractor:
    """Обёртка над MediaPipe PoseLandmarker (BlazePose) с маппингом 33 -> COCO-17."""

    # Соответствие индексов MediaPipe 33 -> COCO 17
    MP_TO_COCO = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)

    def __init__(
        self,
        model_path: str | Path = "models/pose_landmarker_full.task",
        min_conf: float = 0.25,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_py
        from mediapipe.tasks.python import vision

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Модель MediaPipe не найдена: {model_path}")
        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_py.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=min_conf,
            min_pose_presence_confidence=min_conf,
        )
        self.detector = vision.PoseLandmarker.create_from_options(opts)

    def predict(
        self, frame: np.ndarray, person_box: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Возвращает (keypoints(17,2), confidences(17,)) в координатах кадра."""
        h, w = frame.shape[:2]
        x1, y1 = 0, 0
        roi = frame
        if person_box is not None:
            bx1, by1, bx2, by2 = [int(v) for v in person_box]
            pad_x = max(20, int(0.15 * (bx2 - bx1)))
            pad_y = max(20, int(0.15 * (by2 - by1)))
            x1 = max(0, bx1 - pad_x)
            y1 = max(0, by1 - pad_y)
            x2 = min(w, bx2 + pad_x)
            y2 = min(h, by2 + pad_y)
            if x2 > x1 + 10 and y2 > y1 + 10:
                roi = frame[y1:y2, x1:x2]

        rh, rw = roi.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self.detector.detect(mp_img)
        if not res.pose_landmarks:
            return np.zeros((17, 2), dtype=np.float64), np.zeros(17, dtype=np.float64)

        lms = res.pose_landmarks[0]
        kpts = np.zeros((17, 2), dtype=np.float64)
        confs = np.zeros(17, dtype=np.float64)
        for coco_idx, mp_idx in enumerate(self.MP_TO_COCO):
            lm = lms[mp_idx]
            kpts[coco_idx] = [x1 + lm.x * rw, y1 + lm.y * rh]
            confs[coco_idx] = float(np.clip(lm.visibility, 0.0, 1.0))
        return kpts, confs

    def close(self) -> None:
        self.detector.close()
