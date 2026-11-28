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
    preferred_vids = ("z4epeIusue0", "c_yOXufO5wg", "zss9jRW4oWw", "M32JRrVoVhQ", "safelift_e3_side_vp_0001_dg")
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2))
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
    plt.tight_layout(h_pad=1.6, w_pad=1.0)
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
        t_axis = sub["timestamp_s"].to_numpy() if "timestamp_s" in sub.columns else np.arange(len(sub)) / 12.0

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

    # 4. Ablation Study под контролируемой окклюзией (Joint-Angle RMSE) и 3-Way сравнение экстракторов
    abl_csv = res_dir / "ablation_occlusion.csv"
    m3_csv = res_dir / "benchmark_3models.csv"
    if abl_csv.exists():
        abl = pd.read_csv(abl_csv)
        fig, axes = plt.subplots(1, 2 if m3_csv.exists() else 1, figsize=(11.5 if m3_csv.exists() else 6.5, 4.3))
        ax_l = axes[0] if m3_csv.exists() else axes

        occ_lens = sorted(abl["occ_frames"].unique())
        variants = list(abl["variant"].unique())
        short_names = {
            "1_Raw_NoFilter": "Raw Pose",
            "2_Simple_Kalman": "Simple Kalman",
            "3_Kalman_CargoBox": "Kalman + Box",
            "4_Full_ErgoPose": "Full ErgoPose",
        }
        v_colors = ["#d62728", "#ff7f0e", "#3b7ddd", "#2ca02c"]
        x = np.arange(len(occ_lens))
        width = 0.19
        for idx, (var, col) in enumerate(zip(variants, v_colors)):
            sub_v = abl[abl["variant"] == var].set_index("occ_frames").reindex(occ_lens)
            vals = sub_v["mean_angle_rmse_deg"].to_numpy()
            bars = ax_l.bar(x + (idx - 1.5) * width, vals, width, label=short_names.get(var, var), color=col)
            for b, val in zip(bars, vals):
                ax_l.text(b.get_x() + b.get_width() / 2, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0)
        ax_l.set_xticks(x)
        ax_l.set_xticklabels([f"L={l} кадр." for l in occ_lens])
        ax_l.set_ylim(0, float(abl["mean_angle_rmse_deg"].max()) * 1.24)
        ax_l.set_ylabel("Mean Joint-Angle RMSE, град (ниже лучше)")
        ax_l.set_title("Абляция фильтра при окклюзии грузом")
        ax_l.legend(fontsize=7.8, loc="upper right", ncol=2, frameon=True)
        ax_l.grid(axis="y", alpha=0.3)

        if m3_csv.exists():
            m3 = pd.read_csv(m3_csv)
            ax_r = axes[1]
            y_pos = np.arange(len(m3))
            bars_r = ax_r.barh(y_pos, m3["det_rate_anon_pct"], color=["#1f77b4", "#2ca02c", "#9467bd"][: len(m3)])
            ax_r.set_yticks(y_pos)
            ax_r.set_yticklabels(m3["model"])
            ax_r.invert_yaxis()
            ax_r.set_xlim(0, 118)
            ax_r.set_xlabel("Доля валидных детекций на обезлич. кадрах, %")
            ax_r.set_title("Устойчивость экстракторов к блюру лиц")
            ax_r.grid(axis="x", alpha=0.3)
            for b, row_m in zip(bars_r, m3.itertuples()):
                ax_r.text(
                    min(row_m.det_rate_anon_pct + 1.5, 102),
                    b.get_y() + b.get_height() / 2,
                    f"{row_m.det_rate_anon_pct:.1f}% | {row_m.fps:.0f} FPS",
                    va="center",
                    fontsize=8.2,
                )

        plt.tight_layout()
        plt.savefig(out_dir / "ablation_and_3models.png", dpi=300)
        plt.close()

    draw_sample_panel(df, data_dir, out_dir / "dataset_samples.png")
    print(f"Графики сохранены в {out_dir}")


if __name__ == "__main__":
    main()
