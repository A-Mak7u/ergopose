"""Генерация публикационных графиков (300 DPI) для научной статьи."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ergonomics import compute_biomechanical_angles
from occlusion_kalman import BONE_TREE


def draw_sample_panel(df: pd.DataFrame, data_dir: Path, out_path: Path) -> None:
    """Создаёт 2x2 коллаж обезличенных примеров с наложенным скелетом и оценкой REBA."""
    import cv2

    cats = [
        ("01_safe_posture", "Норма (Safe Squat / Posture)", (46, 204, 113)),
        ("02_moderate_risk", "Умеренный риск (Moderate)", (241, 196, 15)),
        ("03_high_critical_risk", "Высокий/критический риск", (231, 76, 60)),
        ("04_box_occlusion", "Окклюзия грузом (Kalman)", (52, 152, 219)),
    ]
    preferred_vids = ("z4epeIusue0", "c_yOXufO5wg", "zss9jRW4oWw", "J3-5DPWQlj8", "Dcf9bT9DK94")
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.8))
    for ax, (cat, title, rgb_col) in zip(axes.flat, cats):
        sub = df[(df["category"] == cat) & (df["occlusion_count"] <= 3)]
        pref = sub[sub["video_id"].isin(preferred_vids)]
        if len(pref) > 0:
            sub = pref
        if len(sub) == 0:
            sub = df[df["category"] == cat]
        if len(sub) == 0:
            ax.axis("off")
            continue
        row = sub.iloc[min(len(sub) // 3, len(sub) - 1)]
        img = cv2.imread(str(data_dir / row["image_path"]))
        if img is None:
            ax.axis("off")
            continue
        kpts = np.asarray(json.loads(row["kpts_rtmpose_kalman"]), dtype=np.float64)
        occ = np.asarray(json.loads(row["occlusion_mask"]), dtype=int)
        cboxes = json.loads(row["cargo_boxes"])
        bgr_col = (rgb_col[2], rgb_col[1], rgb_col[0])

        for bx in cboxes:
            cv2.rectangle(img, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (255, 190, 0), 2)
        for p, c in BONE_TREE:
            p1, p2 = kpts[p], kpts[c]
            if np.all(p1 == 0) or np.all(p2 == 0):
                continue
            cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), bgr_col, 3, cv2.LINE_AA)
        for j in range(5, 17):
            pt = kpts[j]
            if np.all(pt == 0):
                continue
            col = (0, 220, 255) if occ[j] else bgr_col
            cv2.circle(img, (int(pt[0]), int(pt[1])), 5 if occ[j] else 4, col, -1, cv2.LINE_AA)

        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"{title}\nREBA={row['reba_kalman']} | trunk={row['trunk_angle']:.0f}° | phase={row['phase']}",
            fontsize=9.5,
        )
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/dataset_hf")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="article/figures")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_dir / "metadata.parquet")

    # 1. Распределение классов риска и категорий в датасете
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    risk_counts = df["risk_kalman"].value_counts().sort_index()
    risk_labels = ["0: Норма", "1: Умеренный", "2: Высокий", "3: Критический"]
    colors = ["#2ca02c", "#f1c40f", "#e67e22", "#d62728"]
    axes[0].bar([risk_labels[i] for i in risk_counts.index], risk_counts.values, color=[colors[i] for i in risk_counts.index])
    axes[0].set_title("Распределение кадров по классам REBA")
    axes[0].set_ylabel("Число кадров")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(axis="y", alpha=0.3)

    cat_counts = df["category"].value_counts()
    axes[1].barh(cat_counts.index, cat_counts.values, color="#3b7ddd")
    axes[1].set_title("Распределение кадров по категориям сцен")
    axes[1].set_xlabel("Число кадров")
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "dataset_distribution.png", dpi=300)
    plt.close()

    # 2. Аппаратный бенчмарк Blackwell RTX 5060 Ti
    hw_csv = res_dir / "benchmark_blackwell.csv"
    if hw_csv.exists():
        hw = pd.read_csv(hw_csv)
        fig, ax = plt.subplots(figsize=(9.0, 4.5))
        y_pos = np.arange(len(hw))
        bars = ax.barh(y_pos, hw["fps"], color="#1f77b4")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(hw["model"])
        ax.invert_yaxis()
        ax.set_xlabel("Throughput (FPS) на RTX 5060 Ti (Blackwell sm_120)")
        ax.set_title("Производительность на RTX 5060 Ti (Blackwell)", fontsize=11.5)
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(0, float(hw["fps"].max()) * 1.16)
        for bar, fps in zip(bars, hw["fps"]):
            ax.text(bar.get_width() + 15, bar.get_y() + bar.get_height() / 2, f"{fps:.1f} FPS", va="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(out_dir / "benchmark_blackwell.png", dpi=300)
        plt.close()

    # 3. Пример сглаживания траектории угла спины при окклюзиях (Raw vs Kalman)
    occ_vids = df[df["occlusion_count"] >= 2]["video_id"].value_counts()
    if len(occ_vids) > 0:
        vid = occ_vids.index[0]
        sub = df[df["video_id"] == vid].sort_values("frame_idx").iloc[:120]
        raw_trunks = [compute_biomechanical_angles(np.asarray(json.loads(s)))["trunk_angle"] for s in sub["kpts_rtmpose"]]
        flt_trunks = sub["trunk_angle"].to_numpy()
        t_axis = np.arange(len(sub)) / 10.0

        fig, ax = plt.subplots(figsize=(9.0, 4.0))
        ax.plot(t_axis, raw_trunks, label="RTMPose Raw (без фильтрации)", alpha=0.65, linestyle="--", color="#d62728")
        ax.plot(t_axis, flt_trunks, label="RTMPose + Kalman Occlusion Filter", linewidth=2.0, color="#1f77b4")
        occ_mask = sub["occlusion_count"].to_numpy() > 0
        if np.any(occ_mask):
            ax.scatter(t_axis[occ_mask], flt_trunks[occ_mask], color="#ff7f0e", s=22, zorder=5, label="Активна компенсация окклюзии")
        ax.set_xlabel("Время клипа, с")
        ax.set_ylabel("Угол наклона корпуса, град")
        ax.set_title(f"Стабилизация угла спины при окклюзии грузом (клип {vid})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "occlusion_smoothing.png", dpi=300)
        plt.close()

    draw_sample_panel(df, data_dir, out_dir / "dataset_samples.png")
    print(f"Графики сохранены в {out_dir}")


if __name__ == "__main__":
    main()
