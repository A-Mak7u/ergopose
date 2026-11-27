# ErgoPose

Vision-Based Continuous Ergonomic Risk Assessment in Manual Material Handling Using Spatio-Temporal Pose Estimation and Occlusion Filtering.

## Структура проекта

- `src/pose_extractors.py` — единый интерфейс для SOTA-моделей оценки позы (`YOLOv11-Pose` в PyTorch/BF16/TensorRT и `RTMPose` через ONNX Runtime CUDA/TensorRT EP) + zero-shot детекция грузов (`YOLO-World`).
- `src/occlusion_kalman.py` — кинематический 2D-фильтр Калмана с детектором окклюзий грузом и анатомическими ограничениями длин костей COCO-17; модуль обезличивания лиц (`blur_face_from_keypoints`).
- `src/ergonomics.py` — расчёт биомеханических углов (наклон корпуса, шея, колени, отведение плеч, локти, скручивание), угловых скоростей, сегментация фаз движения (`idle`, `preparation`, `lifting`, `carrying`, `lowering`) и скоринг по стандарту **REBA** (`0..3`).
- `src/test_ergo_kalman.py` — юнит-тесты фильтра Калмана и калькулятора REBA.
- `demo/` — интерактивное веб-демо (Streamlit + OpenCV).
- `article/` — исходники научной статьи (шаблон `misis-article-latex`, XeLaTeX).
- `results/` — сводные таблицы и графики экспериментов.

## Быстрый старт и тесты

```bash
pip install -r requirements.txt
pytest -v src/test_ergo_kalman.py
```
