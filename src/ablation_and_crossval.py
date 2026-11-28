"""Google-Scholar уровень оценки ErgoPose:
1. Ablation Study фильтра окклюзий на синтетической маскировке (L=5,10,15 кадров): Joint-Angle RMSE, REBA MAE, QWK.
2. 3-way бенчмарк экстракторов позы на Blackwell (YOLOv11s-Pose vs RTMPose-m vs MediaPipe PoseLandmarker).
3. Физическая и временная валидация на корпусе SAFELIFT (NIOSH H, асимметрия, интервалы action_start/end).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from ergonomics import compute_biomechanical_angles, compute_reba_score
from occlusion_kalman import FilterConfig, SkeletonOcclusionFilter
from pose_extractors import MediaPipePoseExtractor, RTMPoseONNXExtractor, YOLOPoseExtractor


OCCLUDED_JOINTS = [7, 8, 9, 10, 11, 12, 13, 14]  # локти, запястья, таз, колени за крупным коробом


def _contiguous_segments(df: pd.DataFrame, min_len: int = 28) -> list[pd.DataFrame]:
    """Выделяет непрерывные последовательности кадров с высокой уверенностью позы."""
    segs: list[pd.DataFrame] = []
    for _vid, grp in df.groupby("video_id", sort=False):
        grp = grp.sort_values("frame_idx").reset_index(drop=True)
        fidx = grp["frame_idx"].to_numpy()
        breaks = np.where(np.diff(fidx) > 2)[0]
        starts = [0] + [int(b + 1) for b in breaks]
        ends = [int(b + 1) for b in breaks] + [len(grp)]
        for s, e in zip(starts, ends):
            if e - s < min_len:
                continue
            sub = grp.iloc[s:e].reset_index(drop=True)
            confs = np.array([json.loads(c) for c in sub["confs_rtmpose"]], dtype=np.float64)
            if float(np.median(confs[:, 5:17])) >= 0.60:
                segs.append(sub)
    return segs


def run_occlusion_ablation(test_df: pd.DataFrame, out_csv: Path, seed: int = 42) -> pd.DataFrame:
    """Парная абляция 4 вариантов фильтрации под контролируемой окклюзией грузом длины L."""
    segments = _contiguous_segments(test_df, min_len=28)
    print(f"[Ablation] Отобрано {len(segments)} чистых непрерывных фрагментов test-сплита")

    variants = [
        ("1_Raw_NoFilter", "raw", False, 10.0),
        ("2_Simple_Kalman", "kalman", False, 10.0),
        ("3_Kalman_CargoBox", "kalman", True, 10.0),
        ("4_Full_ErgoPose", "kalman", True, 0.15),
    ]

    rows: list[dict] = []
    for occ_len in (5, 10, 15):
        for v_name, mode, use_box, bone_tol in variants:
            sq_err_trunk, sq_err_knee, sq_err_arm = [], [], []
            reba_errs, risk_gt, risk_pred = [], [], []

            for seg_idx, seg in enumerate(segments):
                n = len(seg)
                if n < occ_len + 12:
                    continue
                # Одинаковый ГПСЧ на (occ_len, seg_idx) -> честное парное сравнение всех 4 методов
                rng = np.random.default_rng(seed + seg_idx * 100 + occ_len)
                kpts_seq = np.array([json.loads(s) for s in seg["kpts_rtmpose_kalman"]], dtype=np.float64)
                confs_clean = np.full((n, 17), 0.90, dtype=np.float64)

                # Стабильный прогрев + окно окклюзии в середине фрагмента
                occ_start = min(max(8, (n - occ_len) // 2), n - occ_len - 2)
                occ_end = occ_start + occ_len

                # Реалистичная окклюзия картонной коробкой:
                # ложные срабатывания на переднюю грань коробки (conf=0.56 > 0.45) + провалы детекции (conf=0.10)
                corrupt_kpts = kpts_seq.copy()
                corrupt_confs = confs_clean.copy()
                sim_boxes: list[list[list[float]] | None] = [None] * n

                for t in range(occ_start, occ_end):
                    pts_occ = corrupt_kpts[t, OCCLUDED_JOINTS]
                    bx1, by1 = float(np.min(pts_occ[:, 0]) - 15.0), float(np.min(pts_occ[:, 1]) - 15.0)
                    bx2, by2 = float(np.max(pts_occ[:, 0]) + 15.0), float(np.max(pts_occ[:, 1]) + 15.0)
                    sim_boxes[t] = [[bx1, by1, bx2, by2]]
                    box_cx = 0.5 * (bx1 + bx2) + 45.0
                    box_cy = 0.5 * (by1 + by2) - 25.0

                    for j in OCCLUDED_JOINTS:
                        if rng.random() < 0.55:
                            # Ложное прилипание точки к кромке коробки при уверенности 0.56
                            corrupt_kpts[t, j] = np.array([box_cx, box_cy]) + rng.normal(0.0, 14.0, size=2)
                            corrupt_confs[t, j] = 0.56
                        else:
                            # Срыв детекции с выбросом
                            corrupt_kpts[t, j] += rng.normal(0.0, 65.0, size=2)
                            corrupt_confs[t, j] = 0.10

                flt = SkeletonOcclusionFilter(
                    FilterConfig(dt=0.1, box_margin_px=12.0 if use_box else -1e9, bone_tol=bone_tol)
                )

                for t in range(n):
                    if mode == "raw":
                        est = corrupt_kpts[t]
                    else:
                        boxes_t = sim_boxes[t] if use_box else None
                        est, _ = flt.update(corrupt_kpts[t], corrupt_confs[t], object_boxes=boxes_t)

                    if occ_start <= t < occ_end:
                        ang_gt = compute_biomechanical_angles(kpts_seq[t])
                        ang_est = compute_biomechanical_angles(est)
                        reba_g, cls_g = compute_reba_score(ang_gt, has_load=True)
                        reba_e, cls_e = compute_reba_score(ang_est, has_load=True)

                        sq_err_trunk.append((ang_est["trunk_angle"] - ang_gt["trunk_angle"]) ** 2)
                        sq_err_knee.append((ang_est["knee_angle"] - ang_gt["knee_angle"]) ** 2)
                        sq_err_arm.append((ang_est["upper_arm_angle"] - ang_gt["upper_arm_angle"]) ** 2)
                        reba_errs.append(abs(reba_e - reba_g))
                        risk_gt.append(cls_g)
                        risk_pred.append(cls_e)

            trunk_rmse = float(np.sqrt(np.mean(sq_err_trunk)))
            knee_rmse = float(np.sqrt(np.mean(sq_err_knee)))
            arm_rmse = float(np.sqrt(np.mean(sq_err_arm)))
            mean_rmse = float(np.mean([trunk_rmse, knee_rmse, arm_rmse]))
            rows.append(
                {
                    "occ_frames": occ_len,
                    "variant": v_name,
                    "n_eval_frames": len(risk_gt),
                    "trunk_rmse_deg": round(trunk_rmse, 2),
                    "knee_rmse_deg": round(knee_rmse, 2),
                    "arm_rmse_deg": round(arm_rmse, 2),
                    "mean_angle_rmse_deg": round(mean_rmse, 2),
                    "reba_mae": round(float(np.mean(reba_errs)), 3),
                    "risk_acc": round(float(accuracy_score(risk_gt, risk_pred)), 4),
                    "risk_macro_f1": round(float(f1_score(risk_gt, risk_pred, average="macro", zero_division=0)), 4),
                    "risk_qwk": round(float(cohen_kappa_score(risk_gt, risk_pred, weights="quadratic")), 4),
                }
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_csv, index=False)
    print("\n=== АВТО-АБЛЯЦИЯ ПОД ОККЛЮЗИЕЙ (RMSE в градусах, REBA MAE, Cohen QWK) ===")
    print(res_df.to_string(index=False))
    return res_df


def run_three_model_benchmark(
    data_dir: Path,
    test_df: pd.DataFrame,
    out_csv: Path,
    rtmpose_onnx: str,
    mediapipe_task: str,
    limit: int = 300,
) -> pd.DataFrame:
    """Сравнивает YOLOv11s-Pose, RTMPose-m (CUDA) и MediaPipe PoseLandmarker на обезличенных кадрах."""
    sub = test_df.iloc[:limit].reset_index(drop=True)
    frames, boxes = [], []
    for _, row in sub.iterrows():
        img = cv2.imread(str(data_dir / row["image_path"]))
        if img is None:
            continue
        frames.append(img)
        boxes.append(np.asarray(json.loads(row["person_box"]), dtype=np.float64))

    yolo = YOLOPoseExtractor(weights="yolo11s-pose.pt", device="cuda:0", use_bf16=False)
    rtm = RTMPoseONNXExtractor(onnx_path=rtmpose_onnx, use_tensorrt=False)
    mp_ext = MediaPipePoseExtractor(model_path=mediapipe_task, min_conf=0.20)

    # Прогрев
    for _ in range(3):
        _ = yolo.predict(frames[0])
        _ = rtm.predict_on_box(frames[0], boxes[0])
        _ = mp_ext.predict(frames[0], boxes[0])

    # Эталон углов — RTMPose-m
    results_rows: list[dict] = []
    rtm_kpts_list, rtm_lat, rtm_ok = [], [], 0
    for f, b in zip(frames, boxes):
        t0 = time.perf_counter()
        k, c = rtm.predict_on_box(f, b)
        rtm_lat.append((time.perf_counter() - t0) * 1000.0)
        rtm_kpts_list.append((k, c))
        if float(np.mean(c[5:17])) >= 0.25 and not np.all(k[5:17] == 0):
            rtm_ok += 1

    yolo_kpts_list, yolo_lat, yolo_ok = [], [], 0
    for f in frames:
        t0 = time.perf_counter()
        _, k, c = yolo.predict(f)
        yolo_lat.append((time.perf_counter() - t0) * 1000.0)
        yolo_kpts_list.append((k, c))
        if float(np.mean(c[5:17])) >= 0.25 and not np.all(k[5:17] == 0):
            yolo_ok += 1

    mp_kpts_list, mp_lat, mp_ok = [], [], 0
    for f, b in zip(frames, boxes):
        t0 = time.perf_counter()
        k, c = mp_ext.predict(f, b)
        mp_lat.append((time.perf_counter() - t0) * 1000.0)
        mp_kpts_list.append((k, c))
        if float(np.mean(c[5:17])) >= 0.25 and not np.all(k[5:17] == 0):
            mp_ok += 1
    mp_ext.close()

    for model_name, preds, lats, ok_cnt in [
        ("RTMPose-m (ONNX CUDA)", rtm_kpts_list, rtm_lat, rtm_ok),
        ("YOLOv11s-Pose (FP32)", yolo_kpts_list, yolo_lat, yolo_ok),
        ("MediaPipe PoseLandmarker", mp_kpts_list, mp_lat, mp_ok),
    ]:
        diffs_trunk = []
        for (k_ref, c_ref), (k_c, c_c) in zip(rtm_kpts_list, preds):
            if np.all(k_ref[5:17] == 0) or np.all(k_c[5:17] == 0):
                continue
            if float(np.mean(c_c[5:17])) < 0.25:
                continue
            a_ref = compute_biomechanical_angles(k_ref)["trunk_angle"]
            a_c = compute_biomechanical_angles(k_c)["trunk_angle"]
            diffs_trunk.append(abs(a_ref - a_c))

        mean_ms = float(np.mean(lats))
        results_rows.append(
            {
                "model": model_name,
                "n_frames": len(frames),
                "det_rate_anon_pct": round(100.0 * ok_cnt / max(len(frames), 1), 1),
                "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
                "lat_mean_ms": round(mean_ms, 2),
                "trunk_mae_vs_rtm_deg": round(float(np.mean(diffs_trunk)) if diffs_trunk else 0.0, 2),
            }
        )

    out_df = pd.DataFrame(results_rows)
    out_df.to_csv(out_csv, index=False)
    print("\n=== 3-WAY БЕНЧМАРК ЭКСТРАКТОРОВ ПОЗЫ (НА ОБЕЗЛИЧЕННЫХ КАДРАХ) ===")
    print(out_df.to_string(index=False))
    return out_df


def run_safelift_validation(meta_df: pd.DataFrame, out_json: Path) -> dict:
    """Физическая и временная валидация ErgoPose на аннотированном корпусе SAFELIFT."""
    if "domain" not in meta_df.columns:
        return {"available": False}
    sl = meta_df[meta_df["domain"].str.startswith("safelift_")].copy()
    if sl.empty:
        return {"available": False}

    # 1. Валидация динамического распознавания фазы подъёма против [action_start, action_end]
    pred_active = sl["phase"].isin(["preparation", "lifting", "lowering"]).to_numpy()
    gt_active = sl["gt_active_phase"].astype(bool).to_numpy()
    tp = int(np.sum(pred_active & gt_active))
    fp = int(np.sum(pred_active & ~gt_active))
    fn = int(np.sum(~pred_active & gt_active))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    act_f1 = 2 * prec * rec / max(prec + rec, 1e-9)

    # 2. Корреляция горизонтального вылета рук (NIOSH H_norm) внутри активной фазы с физическим gt_horiz_cm / height
    # и сравнение twist_ratio между асимметричными и симметричными подъёмами
    h_pred_list, h_gt_list = [], []
    asym_twists, sym_twists = [], []

    for _vid, grp in sl.groupby("video_id"):
        act_sub = grp[grp["gt_active_phase"].astype(bool)]
        if act_sub.empty:
            act_sub = grp

        subj_h = float(grp["subject_height_cm"].dropna().iloc[0]) if grp["subject_height_cm"].notna().any() else np.nan
        gt_h = float(grp["gt_horiz_cm"].dropna().iloc[0]) if grp["gt_horiz_cm"].notna().any() else np.nan
        gt_asym = float(grp["gt_asymmetry_deg"].dropna().iloc[0]) if grp["gt_asymmetry_deg"].notna().any() else np.nan

        if not np.isnan(subj_h) and not np.isnan(gt_h) and subj_h > 100:
            ratios = []
            for _, r in act_sub.iterrows():
                k = np.asarray(json.loads(r["kpts_rtmpose_kalman"]), dtype=np.float64)
                mid_ank_x = 0.5 * (k[15, 0] + k[16, 0])
                mid_wrist_x = 0.5 * (k[9, 0] + k[10, 0])
                body_px = max(abs(0.5 * (k[15, 1] + k[16, 1]) - k[0, 1]), 50.0)
                ratios.append(abs(mid_wrist_x - mid_ank_x) / body_px)
            if ratios:
                h_pred_list.append(float(np.percentile(ratios, 75)))
                h_gt_list.append(gt_h / subj_h)

        mean_twist = float(act_sub["twist_ratio"].mean())
        if not np.isnan(gt_asym):
            if gt_asym >= 15.0:
                asym_twists.append(mean_twist)
            elif gt_asym == 0.0:
                sym_twists.append(mean_twist)

    # 3. Различие по ракурсам (side vs oblique)
    side_sub = sl[sl["view"] == "side"]
    obl_sub = sl[sl["view"] == "oblique"]

    pearson_r, pearson_p = (0.0, 1.0)
    spearman_r = 0.0
    if len(h_pred_list) >= 5:
        pr = pearsonr(h_pred_list, h_gt_list)
        sr = spearmanr(h_pred_list, h_gt_list)
        pearson_r, pearson_p = float(pr.statistic), float(pr.pvalue)
        spearman_r = float(sr.statistic)

    report = {
        "available": True,
        "safelift_frames": int(len(sl)),
        "safelift_videos": int(sl["video_id"].nunique()),
        "side_frames": int(len(side_sub)),
        "oblique_frames": int(len(obl_sub)),
        "active_phase_precision": round(prec, 4),
        "active_phase_recall": round(rec, 4),
        "active_phase_f1": round(act_f1, 4),
        "niosh_h_samples": len(h_pred_list),
        "niosh_h_pearson_r": round(pearson_r, 4),
        "niosh_h_spearman_rho": round(spearman_r, 4),
        "niosh_h_p_value": float(f"{pearson_p:.2e}"),
        "sym_twist_ratio_mean": round(float(np.mean(sym_twists)) if sym_twists else 0.0, 4),
        "asym_twist_ratio_mean": round(float(np.mean(asym_twists)) if asym_twists else 0.0, 4),
        "mean_reba_side": round(float(side_sub["reba_kalman"].mean()), 2) if len(side_sub) else 0.0,
        "mean_reba_oblique": round(float(obl_sub["reba_kalman"].mean()), 2) if len(obl_sub) else 0.0,
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ФИЗИЧЕСКАЯ ВАЛИДАЦИЯ НА SAFELIFT (NIOSH + РАКУРСЫ) ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Абляция, 3-way бенчмарк и SAFELIFT-валидация")
    parser.add_argument("--data-dir", default="data/dataset_hf")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument(
        "--rtmpose-onnx",
        default=str(Path.home() / ".cache/rtmlib/hub/checkpoints/rtmpose_m_256x192.onnx"),
    )
    parser.add_argument("--mediapipe-task", default="models/pose_landmarker_full.task")
    parser.add_argument("--limit-3way", type=int, default=300)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_parquet(data_dir / "test.parquet")
    meta_df = pd.read_parquet(data_dir / "metadata.parquet")

    run_occlusion_ablation(test_df, out_dir / "ablation_occlusion.csv")
    run_three_model_benchmark(
        data_dir,
        test_df,
        out_dir / "benchmark_3models.csv",
        rtmpose_onnx=args.rtmpose_onnx,
        mediapipe_task=args.mediapipe_task,
        limit=args.limit_3way,
    )
    run_safelift_validation(meta_df, out_dir / "safelift_validation.json")


if __name__ == "__main__":
    main()
