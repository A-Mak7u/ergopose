# ErgoPose

Vision-Based Continuous Ergonomic Risk Assessment in Manual Material Handling Using Spatio-Temporal Pose Estimation and Occlusion Filtering.

## Ключевые результаты

- **Датасет `ErgoPose-MMH`:** **35 420 обезличенных кадров** из **214 видео** (24 188 кадров *in-the-wild* YouTube MMH + 11 232 кадра корпуса [SAFELIFT](https://zenodo.org/records/18243098) в боковом и косом ракурсах), строгое разбиение без утечек `video_id` (`24 756 train / 5 327 val / 5 337 test`).
- **Абляция окклюзий ($L=15$ кадров):** `Full ErgoPose` снижает среднюю ошибку углов (RMSE) на **40.7%** (`59.47° → 35.29°`), ошибку балла REBA до `1.554` и повышает согласие с эталоном по Коэну (`QWK`) в **2.57×** (`0.240 → 0.616`).
- **`TemporalErgoNet` (BiGRU + Self-Attention, BF16):** точность классификации риска **80.30%** (`Macro-F1 = 79.64%`, `QWK = 0.8602`), точность 5 фаз движения **67.36%**, снижение межкадровых скачков (`flip_rate`) с `24.21%` до `15.41%`, подтверждённый кросс-доменный zero-shot перенос (`YouTube → SAFELIFT`: `68.41%` Acc, `QWK = 0.706`).
- **3-Model & Blackwell Benchmark (RTX 5060 Ti, TensorRT 11.5 FP16):** `RTMPose-m` до **1543.6 FPS** (`0.65 мс`), `YOLOv11s-Pose` до **365.0 FPS** (`b=16`, $\Delta\theta_{\text{trunk}}=0.124^\circ$), устойчивость к размытию лиц `76.0%` против `59.3%` у `MediaPipe PoseLandmarker`.

## Структура проекта

- `src/pose_extractors.py` — интерфейс `YOLOv11-Pose`, `RTMPose` (ONNX CUDA / нативный TensorRT 11 FP16), `MediaPipe PoseLandmarker` и `YOLO-World` (детекция грузов).
- `src/occlusion_kalman.py` — кинематический 2D-фильтр Калмана с детектором окклюзий грузом и анатомическими ограничениями длин костей COCO-17; модуль обезличивания лиц (`blur_face_from_keypoints`).
- `src/ergonomics.py` — расчёт биомеханических углов, угловых скоростей, сегментация фаз движения (`idle`, `preparation`, `lifting`, `carrying`, `lowering`) и скоринг по стандарту **REBA** (`0..3`).
- `src/build_dataset.py` — батчевый NVDEC + TRT11 конвейер сборки и обезличивания датасета.
- `src/train_temporal.py` — обучение `TemporalErgoNet` (BF16 + `torch.compile`, поддержка кросс-доменных режимов).
- `src/benchmark.py` и `src/ablation_and_crossval.py` — аппаратный бенчмарк Blackwell, абляция по окклюзиям, 3-модельное сравнение и физическая валидация SAFELIFT (NIOSH).
- `src/test_ergo_kalman.py` — юнит-тесты фильтра Калмана и калькулятора REBA.
- `demo/app.py` — интерактивное веб-демо (Streamlit + OpenCV + Plotly).
- `article/` — исходники научной статьи (шаблон `misis-article-latex`, XeLaTeX).
- `results/` — сводные таблицы (`CSV`/`JSON`) экспериментов.

## Быстрый старт и тесты

```bash
pip install -r requirements.txt
pytest -v src/test_ergo_kalman.py
streamlit run demo/app.py
```
