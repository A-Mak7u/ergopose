"""Фаза 4: Проверка anti-leakage, упаковка с Image() feature и публикация датасета на Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, Features, Image, Value
from huggingface_hub import HfApi

DATASET_CARD_TEMPLATE = """---
language:
- en
- ru
license: mit
task_categories:
- image-classification
- keypoint-detection
tags:
- computer-vision
- pose-estimation
- ergonomics
- reba
- occupational-safety
- manual-material-handling
size_categories:
- 10K<n<100K
---

# ErgoPose-MMH: Vision-Based Ergonomic Risk Assessment Dataset

Публичный обезличенный датасет для непрерывной оценки эргономических рисков при ручном подъёме и перемещении грузов (Manual Material Handling, MMH) по видео.

## Статистика

- **Всего кадров:** {total_frames} (из {total_videos} видеопоследовательностей)
- **Сплиты (строгий Group Split по `video_id` без утечек):**
  - `train`: {n_train}
  - `validation`: {n_val}
  - `test`: {n_test}
- **Категории сцен:** `01_safe_posture`, `02_moderate_risk`, `03_high_critical_risk`, `04_box_occlusion`
- **Приватность:** все лица на кадрах автоматически обезличены (Gaussian Blur).

## Схема данных

- `image`: обезличенный кадр (JPEG, 960px по ширине)
- `frame_id`, `video_id`, `frame_idx`, `category`
- `person_box`, `cargo_boxes`, `has_cargo`
- `kpts_yolo`, `confs_yolo`, `kpts_yolo_kalman` (COCO-17)
- `kpts_rtmpose`, `confs_rtmpose`, `kpts_rtmpose_kalman` (COCO-17)
- `occlusion_mask`, `occlusion_count`
- `trunk_angle`, `neck_angle`, `knee_angle`, `upper_arm_angle`, `lower_arm_angle`, `twist_ratio`
- `trunk_vel`, `knee_vel`, `phase` (`idle`, `preparation`, `lifting`, `carrying`, `lowering`)
- `reba_raw`, `risk_raw`, `reba_kalman`, `risk_kalman` (`0`: Норма, `1`: Умеренный, `2`: Высокий, `3`: Критический)

## Использование

```python
from datasets import load_dataset

ds = load_dataset("{repo_id}")
print(ds)
```

Код, бенчмарки и демо: [github.com/A-Mak7u/ergopose](https://github.com/A-Mak7u/ergopose)
"""


def build_hf_split(df: pd.DataFrame, data_dir: Path) -> Dataset:
    """Конвертирует DataFrame сплита в Hugging Face Dataset с колонкой Image."""
    df = df.copy()
    df["image"] = [str((data_dir / rel).resolve()) for rel in df["image_path"]]
    keep_cols = [
        "image",
        "frame_id",
        "video_id",
        "domain",
        "view",
        "frame_idx",
        "category",
        "person_box",
        "cargo_boxes",
        "has_cargo",
        "kpts_yolo",
        "confs_yolo",
        "kpts_yolo_kalman",
        "kpts_rtmpose",
        "confs_rtmpose",
        "kpts_rtmpose_kalman",
        "occlusion_mask",
        "occlusion_count",
        "trunk_angle",
        "neck_angle",
        "knee_angle",
        "upper_arm_angle",
        "lower_arm_angle",
        "twist_ratio",
        "trunk_vel",
        "knee_vel",
        "phase",
        "reba_raw",
        "risk_raw",
        "reba_kalman",
        "risk_kalman",
        "gt_active_phase",
    ]
    df = df[[c for c in keep_cols if c in df.columns]]
    ds = Dataset.from_pandas(df, preserve_index=False)
    ds = ds.cast_column("image", Image())
    return ds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/dataset_hf")
    parser.add_argument("--repo-id", default="A-Mak7u/ergopose-mmh")
    parser.add_argument("--push", action="store_true", help="Отправить датасет в Hugging Face Hub")
    parser.add_argument("--save-disk", default="", help="Опционально сохранить локальный HF arrow-датасет")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "validation.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    # Проверка отсутствия утечки video_id между сплитами
    v_tr, v_va, v_te = set(train_df["video_id"]), set(val_df["video_id"]), set(test_df["video_id"])
    assert not (v_tr & v_va) and not (v_tr & v_te) and not (v_va & v_te), "Обнаружена утечка video_id!"
    total = len(train_df) + len(val_df) + len(test_df)
    assert total > 1000, f"Недостаточно кадров: {total}"
    n_videos = len(v_tr | v_va | v_te)

    print(f"Проверка пройдена: {total} кадров, {n_videos} видео, 0 утечек video_id.")
    ds_dict = DatasetDict(
        {
            "train": build_hf_split(train_df, data_dir),
            "validation": build_hf_split(val_df, data_dir),
            "test": build_hf_split(test_df, data_dir),
        }
    )

    readme_text = DATASET_CARD_TEMPLATE.format(
        total_frames=total,
        total_videos=n_videos,
        n_train=len(train_df),
        n_val=len(val_df),
        n_test=len(test_df),
        repo_id=args.repo_id,
    )
    (data_dir / "README.md").write_text(readme_text, encoding="utf-8")

    if args.save_disk:
        ds_dict.save_to_disk(args.save_disk)
        print(f"Сохранено локально в {args.save_disk}")

    if args.push:
        print(f"Выгрузка на Hugging Face Hub: {args.repo_id}...")
        ds_dict.push_to_hub(args.repo_id, private=False, max_shard_size="250MB")
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(data_dir / "README.md"),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="dataset",
        )
        print(f"Готово! Датасет доступен: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
