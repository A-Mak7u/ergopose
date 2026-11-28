"""Интерактивное демо ErgoPose (Streamlit + OpenCV + Plotly) для защиты проекта."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ergonomics import RISK_NAMES, ErgonomicSequenceAnalyzer
from occlusion_kalman import BONE_TREE, FilterConfig, SkeletonOcclusionFilter, blur_face_from_keypoints
from pose_extractors import CargoBoxDetector, RTMPoseONNXExtractor, YOLOPoseExtractor

RISK_COLORS_BGR = {
    0: (60, 200, 60),    # Зелёный — Норма
    1: (0, 210, 255),    # Жёлтый — Умеренный
    2: (0, 140, 255),    # Оранжевый — Высокий
    3: (40, 40, 240),    # Красный — Критический
}


@st.cache_resource
def load_models(model_choice: str):
    """Кэширует тяжёлые модели в памяти GPU."""
    device = "cuda:0" if cv2.cuda.getCudaEnabledDeviceCount() >= 0 else "cpu"
    try:
        import torch
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"

    yolo = YOLOPoseExtractor(weights="yolo11s-pose.pt", device=device, use_bf16=(device != "cpu"))
    cargo = CargoBoxDetector(weights="yolov8s-worldv2.pt", conf=0.22, device=device)
    rtm = None
    if "RTMPose" in model_choice:
        rtm_path = Path.home() / ".cache/rtmlib/hub/checkpoints/rtmpose_m_256x192.onnx"
        if rtm_path.exists():
            rtm = RTMPoseONNXExtractor(onnx_path=rtm_path, use_tensorrt=False)
    return yolo, cargo, rtm


def draw_skeleton(
    frame: np.ndarray,
    kpts: np.ndarray,
    occ_mask: np.ndarray,
    risk_class: int,
) -> np.ndarray:
    """Отрисовывает скелет цветом риска и выделяет восстановленные при окклюзии суставы."""
    vis = frame.copy()
    color = RISK_COLORS_BGR.get(risk_class, (255, 255, 255))
    for p_idx, c_idx in BONE_TREE:
        p1, p2 = kpts[p_idx], kpts[c_idx]
        if np.all(p1 == 0) or np.all(p2 == 0):
            continue
        cv2.line(vis, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, 3, cv2.LINE_AA)

    for idx in range(5, 17):
        pt = kpts[idx]
        if np.all(pt == 0):
            continue
        if occ_mask[idx]:
            # Сустав восстановлен фильтром Калмана при окклюзии — голубая обводка
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 7, (255, 220, 0), 2, cv2.LINE_AA)
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 4, color, -1, cv2.LINE_AA)
        else:
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 4, color, -1, cv2.LINE_AA)
    return vis


def main() -> None:
    st.set_page_config(page_title="ErgoPose — Оценка эргономических рисков", layout="wide")
    st.title("ErgoPose: непрерывная оценка эргономических рисков по видео")
    st.caption("SOTA Pose Estimation + Кинематический фильтр Калмана при окклюзиях + Стандарт REBA")

    with st.sidebar:
        st.header("Настройки конвейера")
        model_choice = st.selectbox(
            "Модель оценки позы",
            ["RTMPose-m (ONNX CUDA)", "YOLOv11s-Pose (BF16)"],
        )
        use_kalman = st.checkbox("Фильтр Калмана + компенсация окклюзий", value=True)
        blur_faces = st.checkbox("Обезличивание лиц (Privacy Blur)", value=True)
        stride = st.slider("Шаг обработки кадров", min_value=1, max_value=5, value=2)
        max_frames = st.slider("Макс. кадров для анализа", min_value=50, max_value=600, value=200)

    uploaded = st.file_uploader("Загрузите видео (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw_videos"
    sample_videos = sorted(raw_dir.glob("*.mp4")) if raw_dir.exists() else []
    selected_sample = None
    if sample_videos and uploaded is None:
        selected_sample = st.selectbox("Или выберите тестовое видео из репозитория", sample_videos, format_func=lambda p: p.name)

    video_path: Path | None = None
    if uploaded is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded.name}")
        tmp.write(uploaded.read())
        tmp.flush()
        video_path = Path(tmp.name)
    elif selected_sample is not None:
        video_path = selected_sample

    if video_path is None:
        st.info("Загрузите видеофайл для запуска анализа позы и расчёта эргономических рисков REBA.")
        return

    if st.button("Запустить анализ", type="primary"):
        yolo, cargo_det, rtm = load_models(model_choice)
        cap = cv2.VideoCapture(str(video_path))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        eff_fps = src_fps / stride

        flt = SkeletonOcclusionFilter(FilterConfig(dt=1.0 / max(eff_fps, 1.0)))
        ergo = ErgonomicSequenceAnalyzer(fps=eff_fps)

        col_vid, col_hud = st.columns([2, 1])
        frame_slot = col_vid.empty()
        kpi_slot = col_hud.empty()
        progress = st.progress(0.0)

        history: list[dict] = []
        idx = 0
        processed = 0

        while processed < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % stride != 0:
                idx += 1
                continue

            all_people = yolo.predict_all(frame)
            if not all_people:
                idx += 1
                continue

            areas = [(b[2] - b[0]) * (b[3] - b[1]) for b, _, _ in all_people]
            pbox, kpts_y, confs_y = all_people[int(np.argmax(areas))]
            if rtm is not None:
                kpts_raw, confs_raw = rtm.predict_on_box(frame, pbox)
            else:
                kpts_raw, confs_raw = kpts_y, confs_y

            cargo_boxes = cargo_det.detect(frame)
            has_cargo = len(cargo_boxes) > 0

            if use_kalman:
                kpts_use, occ_mask = flt.update(kpts_raw, confs_raw, object_boxes=cargo_boxes)
            else:
                kpts_use, occ_mask = kpts_raw, (confs_raw < 0.45)

            m = ergo.step(kpts_use, has_load=has_cargo)

            vis = frame.copy()
            if blur_faces:
                for _, pk, pc in all_people:
                    vis = blur_face_from_keypoints(vis, pk, pc)
                vis = blur_face_from_keypoints(vis, kpts_use, confs_raw)

            for bx in cargo_boxes:
                cv2.rectangle(vis, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (255, 180, 0), 2)
            vis = draw_skeleton(vis, kpts_use, occ_mask, m.risk_class)

            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            frame_slot.image(rgb, caption=f"Кадр {idx} | Фаза: {m.phase} | REBA: {m.reba_score} ({RISK_NAMES[m.risk_class]})", use_container_width=True)

            with kpi_slot.container():
                st.metric("REBA Score", f"{m.reba_score} / 15", RISK_NAMES[m.risk_class])
                st.metric("Наклон спины", f"{m.trunk_angle:.1f}°")
                st.metric("Сгиб коленей", f"{m.knee_angle:.1f}°")
                st.metric("Окклюзии (Калман)", f"{int(np.sum(occ_mask))} суставов")
                st.write(f"**Фаза движения:** `{m.phase}`")

            history.append(
                {
                    "frame": idx,
                    "time_s": round(idx / src_fps, 2),
                    "reba": m.reba_score,
                    "risk_class": m.risk_class,
                    "trunk_deg": round(m.trunk_angle, 1),
                    "knee_deg": round(m.knee_angle, 1),
                    "occluded_joints": int(np.sum(occ_mask)),
                    "phase": m.phase,
                }
            )
            processed += 1
            idx += 1
            progress.progress(min(processed / max_frames, 1.0))

        cap.release()
        if history:
            hdf = pd.DataFrame(history)
            st.subheader("Итоговая статистика эргономической смены")
            c1, c2, c3, c4 = st.columns(4)
            high_pct = 100.0 * float((hdf["risk_class"] >= 2).mean())
            c1.metric("Обработано кадров", len(hdf))
            c2.metric("Доля высокого/крит. риска", f"{high_pct:.1f}%")
            c3.metric("Макс. наклон спины", f"{hdf['trunk_deg'].max():.1f}°")
            c4.metric("Кадров с окклюзией", int((hdf["occluded_joints"] > 0).sum()))

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hdf["time_s"], y=hdf["reba"], mode="lines+markers", name="REBA Score (1-15)"))
            fig.add_trace(go.Scatter(x=hdf["time_s"], y=hdf["trunk_deg"] / 10.0, mode="lines", name="Угол спины (° / 10)"))
            fig.update_layout(title="Динамика эргономического риска во времени", xaxis_title="Время, с", yaxis_title="Значение")
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
