# ErgoPose

Vision-Based Continuous Ergonomic Risk Assessment in Manual Material Handling Using Spatio-Temporal Pose Estimation and Occlusion Filtering.

## Ключевые результаты

- **Датасет `ErgoPose-MMH` v1.** 35 420 кадров из 214 видео (24 188 кадров YouTube MMH и 11 232 кадра [SAFELIFT](https://zenodo.org/records/18243098)). Первый сплит разделял видео. В повторном эксперименте SAFELIFT разделён по участникам.
- **Локальное расширение содержит 260 947 RGB-кадров** из LARa, SAFELIFT и DaRA. Отдельный пакет Virginia Tech содержит 538 160 отсчётов Kinect. Эти пакеты готовились для локальных экспериментов.
- **Абляция окклюзий ($L=15$ кадров).** Относительно опорной траектории RTMPose `Full ErgoPose` снижает RMSE углов на **40,7%** (`59.47° → 35.29°`), ошибку расчётного балла REBA до `1.554` и повышает `QWK` с `0.240` до `0.616`.
- **`TemporalErgoNet` (BiGRU + Self-Attention, BF16).** На сплите v1 точность риска по расчётным меткам **80,30%** (`Macro-F1 = 79,64%`, `QWK = 0,8602`). При новом разбиении SAFELIFT по участникам точность на общем тесте **80,19%** (`Macro-F1 = 80,66%`, `QWK = 0,8466`).
- **Blackwell, RTX 5060 Ti, TensorRT 11.5 FP16.** Тест этапа `RTMPose-m` дал **1 543,6 кропа/с** при batch 1, включая копирование входа на GPU. Тест `YOLO11s-Pose` дал **365,0 кадра/с** при batch 16. Это показатели отдельных этапов. В таблицах описаны также точность углов и частота детекций после размытия. [Таблица скорости](results/benchmark_blackwell.csv) · [Сравнение трёх экстракторов](results/benchmark_3models.csv)

## Первые независимые тесты событий

| Действие | Источник | Эталонные интервалы | F1 правил | F1 TemporalErgoNet |
|---|---|---:|---:|---:|
| Подъём | SAFELIFT | 15 | 0,448 | 0,433 |
| Опускание | SAFELIFT | 16 | 0,204 | 0,273 |
| Переноска | UTKinect-Action3D | 19 | 0,000 | 0,000 |

SAFELIFT включает 31 видео от трёх отложенных участников. Переноску проверяли на 20 внешних видео от десяти участников UTKinect. Прогнозы сравнивали на общих размеченных кадрах. Совпадение события требует временного IoU от 0,30. Результаты предварительные. Точность оценок риска по независимым экспертным баллам REBA пока не измерена. [Покадровые и событийные метрики](results/independent_events_pilot.csv)

## Структура проекта

- `src/pose_extractors.py` — интерфейс `YOLOv11-Pose`, `RTMPose` (ONNX CUDA / нативный TensorRT 11 FP16), `MediaPipe PoseLandmarker` и `YOLO-World` (детекция грузов).
- `src/occlusion_kalman.py` — кинематический 2D-фильтр Калмана с детектором окклюзий грузом и анатомическими ограничениями длин костей COCO-17; модуль обезличивания лиц (`blur_face_from_keypoints`).
- `src/ergonomics.py` — расчёт биомеханических углов и скоростей, сегментация фаз движения и оценка четырёх классов риска по приближённому расчёту REBA.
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
pytest -v src
streamlit run demo/app.py
```
