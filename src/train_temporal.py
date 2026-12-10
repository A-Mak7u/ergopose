"""Фаза 3: Обучение пространственно-временного классификатора эргономических рисков (BF16 + torch.compile на Blackwell)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset

from ergonomics import PHASE_NAMES

PHASE_TO_IDX = {p: i for i, p in enumerate(PHASE_NAMES)}


def build_feature_vector(row: pd.Series) -> np.ndarray:
    """Формирует 60-мерный вектор признаков кадра (нормированный скелет + окклюзии + биомеханика)."""
    kpts = np.asarray(json.loads(row["kpts_rtmpose_kalman"]), dtype=np.float32).reshape(17, 2)
    occ = np.asarray(json.loads(row["occlusion_mask"]), dtype=np.float32).reshape(17)

    mid_hip = 0.5 * (kpts[11] + kpts[12])
    mid_sh = 0.5 * (kpts[5] + kpts[6])
    torso_scale = max(float(np.linalg.norm(mid_sh - mid_hip)), 20.0)
    norm_kpts = ((kpts - mid_hip) / torso_scale).reshape(-1)  # 34

    bio = np.array(
        [
            float(row["trunk_angle"]) / 90.0,
            float(row["neck_angle"]) / 90.0,
            float(row["knee_angle"]) / 120.0,
            float(row["upper_arm_angle"]) / 120.0,
            float(row["lower_arm_angle"]) / 120.0,
            float(row["twist_ratio"]),
            np.clip(float(row["trunk_vel"]) / 180.0, -2.0, 2.0),
            np.clip(float(row["knee_vel"]) / 180.0, -2.0, 2.0),
            1.0 if bool(row["has_cargo"]) else 0.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([norm_kpts, occ, bio], axis=0)  # 34 + 17 + 9 = 60


class ErgonomicWindowDataset(Dataset):
    """Скользящие окна длины T из последовательных кадров одного видео."""

    def __init__(self, df: pd.DataFrame, seq_len: int = 16) -> None:
        self.seq_len = seq_len
        self.samples: list[tuple[np.ndarray, int, int]] = []
        self.window_end_rows: list[int] = []

        for _vid, grp in df.reset_index(drop=True).groupby("video_id", sort=False):
            grp = grp.sort_values("frame_idx")
            if len(grp) < seq_len:
                continue
            feats = np.stack([build_feature_vector(grp.iloc[i]) for i in range(len(grp))], axis=0)
            fidx = grp["frame_idx"].to_numpy()
            risks = grp["risk_kalman"].to_numpy(dtype=np.int64)
            phases = grp["phase"].map(lambda p: PHASE_TO_IDX.get(p, 0)).to_numpy(dtype=np.int64)

            for end in range(seq_len - 1, len(grp)):
                start = end - seq_len + 1
                # Допускаем только непрерывные отрезки (разрыв <= 3 кадра)
                if np.any(np.diff(fidx[start : end + 1]) > 3):
                    continue
                self.samples.append((feats[start : end + 1], int(risks[end]), int(phases[end])))
                self.window_end_rows.append(int(grp.index[end]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y_risk, y_phase = self.samples[idx]
        return torch.from_numpy(x), torch.tensor(y_risk, dtype=torch.long), torch.tensor(y_phase, dtype=torch.long)


class TemporalErgoNet(nn.Module):
    """Двунаправленная GRU + Self-Attention сеть для оценки риска REBA и фазы подъёма."""

    def __init__(self, in_dim: int = 60, hidden_dim: int = 128, num_risks: int = 4, num_phases: int = 5) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True,
        )
        self.attn = nn.MultiheadAttention(hidden_dim * 2, num_heads=4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.head_risk = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_risks),
        )
        self.head_phase = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_phases),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.proj(x)
        h_seq, _ = self.gru(h)
        attn_out, _ = self.attn(h_seq, h_seq, h_seq)
        h_ctx = self.norm(h_seq + attn_out)
        feat = h_ctx[:, -1, :]  # представление последнего кадра в окне с учётом истории
        return self.head_risk(feat), self.head_phase(feat)


def window_flip_rates(
    frames: pd.DataFrame, predictions: list[int]
) -> tuple[tuple[float, float, float], int]:
    """Сравнивает три ряда риска на общих соседних кадрах внутри видео."""
    if len(frames) != len(predictions):
        raise ValueError("Каждый прогноз должен соответствовать одному концу окна")
    video = frames["video_id"].to_numpy()
    indices = frames["frame_idx"].to_numpy()
    adjacent = (video[1:] == video[:-1]) & (np.diff(indices) == 1)
    transitions = int(np.count_nonzero(adjacent))
    if transitions == 0:
        return (0.0, 0.0, 0.0), 0

    values = np.column_stack((frames["risk_raw"], frames["risk_kalman"], predictions))
    raw, kalman, temporal = (values[1:] != values[:-1])[adjacent].mean(axis=0)
    return (float(raw), float(kalman), float(temporal)), transitions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/dataset_hf")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--out-model", default="models/temporal_ergonet_bf16.pt")
    parser.add_argument("--out-metrics", default="results/temporal_eval.json")
    parser.add_argument("--train-domain-prefix", default="", help="Фильтр доменов для train/val")
    parser.add_argument("--test-domain-prefix", default="", help="Фильтр доменов для test")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    data_dir = Path(args.data_dir)
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "validation.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    if args.train_domain_prefix and "domain" in train_df.columns:
        train_df = train_df[train_df["domain"].str.startswith(args.train_domain_prefix)].reset_index(drop=True)
        val_df = val_df[val_df["domain"].str.startswith(args.train_domain_prefix)].reset_index(drop=True)
    if args.test_domain_prefix and "domain" in test_df.columns:
        all_meta = pd.read_parquet(data_dir / "metadata.parquet")
        test_df = all_meta[all_meta["domain"].str.startswith(args.test_domain_prefix)].reset_index(drop=True)

    train_ds = ErgonomicWindowDataset(train_df, seq_len=args.seq_len)
    val_ds = ErgonomicWindowDataset(val_df, seq_len=args.seq_len)
    test_ds = ErgonomicWindowDataset(test_df, seq_len=args.seq_len)
    print(f"Окна (T={args.seq_len}): train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    if len(train_ds) < 32 or len(test_ds) < 10:
        raise RuntimeError("Слишком мало последовательных окон для обучения/теста.")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    # Балансировка весов классов риска (чтобы редкий критический риск не терялся)
    y_train_risks = np.array([s[1] for s in train_ds.samples])
    counts = np.bincount(y_train_risks, minlength=4).astype(np.float32)
    weights = np.where(counts > 0, counts.sum() / (4.0 * np.maximum(counts, 1.0)), 1.0)
    risk_weights = torch.tensor(np.clip(weights, 0.5, 5.0), device=device)

    model = TemporalErgoNet().to(device)
    compiled_model = model
    if device.type == "cuda":
        try:
            compiled_model = torch.compile(model, mode="reduce-overhead")
        except Exception as e:
            print(f"torch.compile fallback: {e}")

    crit_risk = nn.CrossEntropyLoss(weight=risk_weights)
    crit_phase = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val_f1 = -1.0
    Path(args.out_model).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_metrics).parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        compiled_model.train()
        total_loss = 0.0
        for xb, yr, yp in train_loader:
            xb = xb.to(device, non_blocking=True)
            yr = yr.to(device, non_blocking=True)
            yp = yp.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lr_logits, lp_logits = compiled_model(xb)
                loss = crit_risk(lr_logits, yr) + 0.5 * crit_phase(lp_logits, yp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item()) * len(xb)
        sched.step()

        # Валидация
        compiled_model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for xb, yr, _ in val_loader:
                xb = xb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    lr_logits, _ = compiled_model(xb)
                val_preds.extend(lr_logits.argmax(dim=-1).cpu().tolist())
                val_true.extend(yr.tolist())

        val_f1 = f1_score(val_true, val_preds, average="macro", zero_division=0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), args.out_model)
        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={total_loss/len(train_ds):.4f} | val_macro_f1={val_f1:.4f}")

    train_time = time.perf_counter() - t0
    model.load_state_dict(torch.load(args.out_model, map_location=device))
    model.eval()

    test_r_preds, test_r_true, test_p_preds, test_p_true = [], [], [], []
    with torch.no_grad():
        for xb, yr, yp in test_loader:
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lr_logits, lp_logits = model(xb)
            test_r_preds.extend(lr_logits.argmax(dim=-1).cpu().tolist())
            test_r_true.extend(yr.tolist())
            test_p_preds.extend(lp_logits.argmax(dim=-1).cpu().tolist())
            test_p_true.extend(yp.tolist())

    test_acc = float(accuracy_score(test_r_true, test_r_preds))
    test_f1 = float(f1_score(test_r_true, test_r_preds, average="macro", zero_division=0))
    test_kappa = float(cohen_kappa_score(test_r_true, test_r_preds, weights="quadratic"))
    phase_acc = float(accuracy_score(test_p_true, test_p_preds))
    phase_f1 = float(f1_score(test_p_true, test_p_preds, average="macro", zero_division=0))

    window_frames = test_df.iloc[test_ds.window_end_rows]
    (raw_flip, kalman_flip, temporal_flip), flip_transitions = window_flip_rates(window_frames, test_r_preds)

    metrics = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "bf16": use_bf16,
        "train_domain_prefix": args.train_domain_prefix or "all",
        "test_domain_prefix": args.test_domain_prefix or "all",
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
        "train_time_sec": round(train_time, 2),
        "best_val_macro_f1": round(best_val_f1, 4),
        "test_risk_acc": round(test_acc, 4),
        "test_risk_macro_f1": round(test_f1, 4),
        "test_risk_kappa_qwk": round(test_kappa, 4),
        "test_phase_acc": round(phase_acc, 4),
        "test_phase_macro_f1": round(phase_f1, 4),
        "flip_rate_raw_reba": round(raw_flip, 4),
        "flip_rate_kalman_reba": round(kalman_flip, 4),
        "flip_rate_temporal_bf16": round(temporal_flip, 4),
        "flip_transition_count": flip_transitions,
        "classification_report": classification_report(test_r_true, test_r_preds, output_dict=True, zero_division=0),
    }
    Path(args.out_metrics).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ИТОГ ОБУЧЕНИЯ TEMPORAL ERGONET (BF16) ===")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
