# Эксперименты на авторской разметке

Команды рассчитаны на запуск из корня проекта на `userpc`. Ниже используются Python 3.12, FFmpeg и окружение ErgoPose. Построение RGB DaRA использует веса `yolo11s-pose.pt` и CUDA.

## LARa v3

Для опыта нужен локальный `lara-v3-rgb-full` с манифестом и метаданными. Аннотированный архив MoCap опубликован на [Zenodo](https://doi.org/10.5281/zenodo.8189341). Скачанный архив `OMoCap data (annotated)_ csv.zip` соответствует MD5 `806558edd258d131351d68cb87f53ba5`. В командах ниже он сохранён как `annotated-mocap.zip`. При чтении каждого файла проверяется его CRC32.

```bash
base=data/ergopose-mmh-v2
mocap=data/sources/lara-v3/official-annotated
archive="$mocap/annotated-mocap.zip"
ids=src/experiments/lara_alignment_development.json
analysis="$base/experiments"
ref="$base/lara-v3-author-activity-dev"

.venv/bin/python src/experiments/fetch_lara_annotations.py \
  --rgb-manifest "$base/lara-v3-rgb-full/sources.json" --out-dir "$mocap" \
  --local-archive "$archive" --coordinate-videos "$ids"
.venv/bin/python src/experiments/lara_label_inventory.py \
  --source "$mocap" --out "$analysis/lara_official_label_inventory.json"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python src/experiments/lara_alignment.py \
  --mocap "$mocap" --rgb "$base/lara-v3-rgb-full/metadata.parquet" \
  --video-list "$ids" --out "$analysis/lara_geometry_alignment_dev.json"
.venv/bin/python src/experiments/lara_transfer_labels.py \
  --alignment "$analysis/lara_geometry_alignment_dev.json" --mocap-source "$mocap" \
  --rgb "$base/lara-v3-rgb-full/metadata.parquet" --out "$ref"
.venv/bin/python src/experiments/lara_handling_diagnostic.py \
  --reference "$ref/author_activity_reference.parquet" --rgb "$base/lara-v3-rgb-full/metadata.parquet" \
  --checkpoint "$analysis/participant_split_temporal.pt" --out "$analysis/lara_author_handling_diagnostic.json"
```

Совпадение имени файла показывает только наличие пары. Выравнивание оценивается по проекции 3D-суставов в одном окне и проверяется в двух других. Метки переносятся только в контрольных окнах прошедших роликов. Категории Handling описывают положение при манипуляции с предметом. Сравнение по этим категориям не измеряет качество определения направления движения или оценку REBA.

## DaRA

Архивы видео и аннотаций доступны в [записи авторов](https://doi.org/10.5281/zenodo.15118022) под CC BY-NC 4.0. Положите `Video__Data__CC01-CC04_CC11_CC12.zip` как `core-videos.zip`, а `Video__Test_Annotations_and_Revised_Test_Annotations.zip` как `annotations.zip`. Оригинальные видео остаются локально.

```bash
source=data/sources/dara-revised-tests
target=data/ergopose-mmh-v2/dara-revised-tests
unzip -nq "$source/core-videos.zip" -d "$source/extracted"
.venv/bin/python src/experiments/dara_revised_labels.py --source "$source" --out "$target"
.venv/bin/python src/experiments/dara_fixed_rgb.py --source "$source" --dataset "$target"
```

Все ракурсы относятся к одной сессии трёх участников и составляют одну внешнюю группу. Строки авторской разметки соединяются с видео по индексу исходного кадра. Для каждой строки CC01 сохраняются числа голосов и согласие, а порог 75% определяет поднабор для оценки. У поз нескольких людей в кадре нет автоматически присвоенного ID участника. Локальный пакет включает метаданные, хеши кадров и контактные листы для визуальной проверки.

## Идентичность в LARa на отложенных участниках

В `lara_identity_holdout_protocol.json` записаны 12 роликов, выбор контрольных кадров и критерий замены метода. Сборщик использует исходный ZIP, замороженный конвейер из `lara-v3-full-work/processor` и `yolo11s-pose.pt`. Их расположение указано в `lara_identity_collect.py`. На `userpc` сохранены сжатые предложения детектора и контактные листы. Разметка `reference_review.json` создана по этим листам до просмотра прогнозов, а подлинность файла фиксирует итоговый отчёт.

```bash
base=data/ergopose-mmh-v2
exp="$base/experiments"
work="$exp/lara_identity_holdout"
protocol=src/experiments/lara_identity_holdout_protocol.json
.venv/bin/python src/experiments/lara_identity_collect.py --protocol "$protocol" --out "$work"
.venv/bin/python src/experiments/lara_identity_score.py --protocol "$protocol" --work "$work" \
  --archive-rgb "$base/lara-v3-rgb-full/metadata.parquet" \
  --pilot-scorer "$exp/lara_tracking_pilot/score.py"
.venv/bin/python src/experiments/lara_identity_dropout.py --work "$work"
```

Для пересчёта `holdout_report.json` и `frames_scored.csv` используйте сохранённую разметку и тот же `score.py` пилота. Все 12 роликов принадлежат тестовому сплиту. Метрики на реальных перекрытиях и метрики при искусственном отключении детекций сохраняются отдельно. Колонки `wrong_person` и `no_box` различают ошибочный выбор человека и пропуск.

## Подъём, опускание и переноска

На `userpc` доступен использованный чекпойнт `participant_split_temporal.pt`. Для SAFELIFT нужны локальный RGB-пакет, `annotations.json` и исходные видео. Для UTKinect нужны `RGB.zip` и `actionLabel.txt` с [сайта авторов](https://cvrc.ece.utexas.edu/KinectDatasets/HOJ3D.html). Исходные файлы и все производные изображения UTKinect предназначены для локального теста. `source_manifest.json` сохраняет контрольные суммы входных файлов и интервалы в исходных индексах.

```bash
base=data/ergopose-mmh-v2
exp="$base/experiments"
ut="$exp/utkinect_author_carry"
checkpoint="$exp/participant_split_temporal.pt"
.venv/bin/python src/experiments/action_event_eval.py \
  --out "$exp/safelift_direction_holdout.json" --checkpoint "$checkpoint" safelift \
  --data "$base/safelift-rgb" --annotations data/safelift/annotations.json --videos data/safelift/videos
.venv/bin/python src/experiments/utkinect_carry_prepare.py \
  --source data/sources/utkinect-action3d --out "$ut"
.venv/bin/python src/build_dataset.py --raw-dir "$ut/nominal_10hz" \
  --out-dir "$ut/pose_staging" --fps 10 --min-person-height 0.20
.venv/bin/python src/experiments/action_event_eval.py \
  --out "$ut/author_carry_report.json" --checkpoint "$checkpoint" utkinect \
  --data "$ut/pose_staging/metadata.parquet" --reference "$ut/reference.parquet"
.venv/bin/python src/experiments/utkinect_carry_verify.py --work "$ut"
```

Для UTKinect последовательность JPEG сортируется по исходному индексу и приводится с номинальной частоты 15 к 10 Гц с сохранением этого индекса. Это сетка наблюдений, поэтому ошибки границ выражены в сохранённых кадрах. Оценка использует только кадры с однозначным авторским классом и прогнозами обоих методов. Сопоставление событий допускает совпадения один к одному при временном IoU от 0,30 на общей сетке. Предсказанные отрезки короче трёх кадров отбрасываются. Рядом с каждым JSON отчётом сохраняются покадровый CSV и отдельный JSON с примерами расхождений.

## Сводка источников и дубли

```bash
base=data/ergopose-mmh-v2
exp="$base/experiments"
.venv/bin/python src/experiments/package_duplicate_audit.py \
  --base "$base" --out "$exp/package_duplicate_audit.json"
.venv/bin/python src/experiments/source_inventory.py \
  --base "$base" --safelift-videos data/safelift/videos --out "$exp/source_inventory.json"
```

В сводку входят готовые локальные пакеты LARa, SAFELIFT, DaRA и Virginia Tech. Полная сборка LARa хранится на `userpc` в `data/ergopose-mmh-v2/lara-v3-full-work/`. Там же есть сценарии поэтапного инференса и сборки пакета. Сводка считает часы RGB по ракурсам и часы Kinect по сетке сохранённых наблюдений. Проверка дублей сравнивает исходные байты JPEG и полные численные траектории Kinect. Похожие позы и перекодированные версии такой анализ может пропустить.

## Ускоренная сборка на RTX 5060 Ti

Для воспроизводимых пересчётов обычный запуск использует тот же движок RTMPose batch 1 с очередью на отдельном CUDA-потоке. Для скоростного запуска на `userpc` доступны три фиксированных FP16-движка batch 16. Время и число принятых кадров записываются в JSON по флагу `--profile-json`.

```bash
engines=models/trt_engines
raw=data/sources/comfi/pilot-1012-lifting
output=$(mktemp -d data/blackwell-fp16.XXXXXX)
.venv/bin/python src/build_dataset.py --raw-dir "$raw" --out-dir "$output" \
  --fps 10 --min-person-height 0.20 \
  --yolo-pose-engine "$engines/yolo11s_pose_fp16_b16.engine" \
  --cargo-engine "$engines/yolov8s_worldv2_fp16_b16_384x640.engine" \
  --rtmpose-engine "$engines/rtmpose_m_fp16_b16.engine" \
  --profile-json "$output/profile.json"
```

Для замера базового режима используйте запуск с теми же входами, параметрами отбора и новым выходным каталогом. Флаги трёх файлов движков выбирают ускоренный вариант. На COMFI также измерялся прямоугольный экспорт `yolo11s_pose_fp16_b16_384x640.engine`. Параметры кадра экспорта влияют на результат детектора. Отчёт `data/ergopose-mmh-v2/experiments/blackwell_pipeline.json` содержит контрольные суммы движков и покадровые расхождения. Для сопоставления скорости берите несколько последовательных прогонов каждого варианта на одной машине.

Флаг `--prefetch-video` перекрывает декодирование следующего ролика с обработкой текущего. Размер очереди ограничен одним роликом. В повторных прогонах на 8 записях COMFI метаданные, причины отбора и SHA-256 всех 3 184 JPEG совпали. Суммарные секунды декодирования могут пересекаться по времени с другими этапами. Сравнивайте сквозной `wall_s`.

Готовый FP16 ONNX с batch 1 можно использовать для пересборки RTMPose на целевом GPU.

```bash
.venv/bin/python src/benchmark.py \
  --rtmpose-onnx models/trt_engines/rtmpose_m_fp16.onnx \
  --build-rtmpose-engine models/trt_engines/rtmpose_m_fp16_b16.engine \
  --rtmpose-batch 16
```

## COMFI v4 с оптическим эталоном

```bash
root=data/sources/comfi/v4-lifting
out=data/ergopose-mmh-v2/experiments/overnight-20261129
.venv/bin/python -u src/experiments/comfi_fetch.py "$root" \
  --subjects 1012 1118 1508 1602 1847 2112 2198 2307 3361 4162 4216 4279 4509 4612 4665 4687 4801 4827 \
  --workers 4
.venv/bin/python -u src/experiments/comfi_geometry.py "$root" "$out/comfi-geometry-v4" --cameras 0 2 4 6 --figure
.venv/bin/python -u src/build_dataset.py --raw-dir "$root" --extra-dirs "$root" \
  --source comfi-v4 --comfi-native --prefetch-video --fps 10 --min-person-height 0.20 \
  --out-dir data/ergopose-mmh-v2/comfi-v4-rgb --profile-json "$out/comfi-v4-build.json"
.venv/bin/python src/experiments/package_duplicate_audit.py \
  --comfi-package data/ergopose-mmh-v2/comfi-v4-rgb --out "$out/comfi-v4-audit.json"
```

Геометрический тест читает нативные кадры по каждому четвёртому индексу 40 Гц. Для 2D оптические точки проецируются с поправкой на дисторсию. Для 3D берутся пары предсказаний с разницей таймстемпов до 25 мс. Ошибка углов вычисляется по одинаково определённым сегментам для обеих сторон сравнения. Угол корпуса отсчитывается от вертикали изображения в 2D и от мировой оси Z в 3D. Для точек единицы — пиксели в 2D и метры в 3D. Сборка RGB с `--comfi-native` сохраняет `native_frame_idx` и сверяет полный счёт кадров с таблицей таймстемпов. Для связи с оптическими центрами используйте строки с `index_join_available=True` из `comfi_optical_alignment.csv`. [Источник и лицензия](https://zenodo.org/records/17223909)

Для парного сравнения фильтров используйте кэш RTMPose из сборки RGB. Один и тот же набор допустимых кадров участвует в ошибке каждого метода. Покрытие рассчитывается отдельно. Версия сценария и список визуально проверенных перекрытий фиксируются в `comfi_occlusion_protocol.json`.

```bash
exp=data/ergopose-mmh-v2/experiments
work="$exp/goal-ergopose"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.experiments.comfi_occlusion \
  --source data/sources/comfi/v4-lifting --metadata data/ergopose-mmh-v2/comfi-v4-rgb/metadata.parquet \
  --alignment "$exp/overnight-20261129/comfi_optical_alignment.csv" \
  --real-occlusions "$work/comfi_real_occlusion_review.json" --split test \
  --output "$work/comfi_occlusion_test_same_mask.json"
```

Удержание точки с рамкой груза использует ту же маску, что и полный метод. Отчёт с этим вариантом включает ретроспективное сравнение на зафиксированном тесте. Отдельный прогон `--split train` на других участниках COMFI служит воспроизведением без настройки варианта на этих участниках. Пакет для экспертной оценки находится в `$work/reba/comfi_metadata_test_packet.zip`. Операторские ключи и замороженные прогнозы хранятся отдельно.

## Поднятие и постановка предмета на целых видео MEVA

Шесть полных роликов, условия отбора, исходные ID и таймстемпы, авторские рамки и их контрольные суммы хранятся в `source-pilot/meva-pickup-setdown/`. Перекрытия с прежними 27 окнами исключены по времени и исходным SHA-256. Состав участников у разных записей не установлен. Метки авторов `person_picks_up_object` и `person_puts_down_object` относятся к видимому взаимодействию с опорой.

```bash
exp=data/ergopose-mmh-v2/experiments
h="$exp/goal-ergopose/source-pilot/meva-pickup-setdown"
engine=models/trt_engines/rtmpose_m_fp16_b16.engine
.venv/bin/python -m src.experiments.carry_person_native extract --raw-dir "$h/rgb" \
  --output "$h/detections" --person-imgsz 960 --cargo-imgsz 960 --batch 8 --pose-engine "$engine"
.venv/bin/python -m src.experiments.handling_stream extract-reference \
  --rgb "$h/rgb" --reference "$h/reference.json" --actor-reference "$h/actor_reference.json" \
  --author-boxes "$h/author_geometry_10hz.parquet" --pose-engine "$engine" --output "$h/author-pose"
.venv/bin/python -m src.experiments.handling_stream score --detections "$h/detections" \
  --reference "$h/reference.json" --actor-reference "$h/actor_reference.json" \
  --author-boxes "$h/author_geometry_10hz.parquet" --reference-poses "$h/author-pose" \
  --checkpoint "$exp/participant_split_temporal.pt" --device cuda --output "$h/stream_metrics_reviewed.json"
```

В автоматическом режиме учитывается полная размеченная шкала. Режим с авторским ID использует только те такты, где опубликована геометрия, а режим с прямой вырезкой дополнительно получает размеченные границы действия и до 15 предшествующих тактов. Эти два режима служат диагностикой покрытия и качества на заданном интервале. Их ложные тревоги по часам сравнивать с полным автоматическим режимом нельзя. Для прогона скорости извлечения `extract` поддерживает `--prefetch-batches`. Профиль сохраняет число обработанных кадров, время и SHA-256 таблицы.

В тех же шести роликах проверена отдельная авторская категория `person_carries_heavy_object`. Повторный расчёт использует тот же кэш и замороженную модель переноски SyncMMH. Оценщик хранится рядом с отдельной разметкой.

```bash
.venv/bin/python -m src.experiments.carry_person_native link --detections "$h/detections" \
  --checkpoint "$exp/syncmmh_overnight_utkinect_models.joblib" --persist-ticks 8 --output "$h/carry-linked"
PYTHONPATH=.:src .venv/bin/python "$h/heavy-carry/replay_score.py"
```

## SyncMMH и переноска

Воспроизведение базовой модели с группировкой по участникам из скачанного `data/sources/syncmmh/poses.zip`.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -u src/experiments/syncmmh_baseline.py all
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -u src/experiments/syncmmh_baseline.py cross-camera
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -u src/experiments/syncmmh_baseline.py temporal
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -u src/experiments/syncmmh_baseline.py utkinect
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -u src/experiments/syncmmh_baseline.py utkinect-sliding
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -u src/experiments/syncmmh_baseline.py utkinect-hardneg
```

Одно окно наблюдений вокруг центра авторского интервала относится к испытанию одной камеры. Пять ракурсов одного человека остаются в одной части разбиения. Сохраняются объёмы, отказы сопоставления, параметры, чекпойнт и предсказания. [Разметка и позы авторов](https://github.com/s2h22/SyncMMH)

## События переноски с траекторией груза

Запуск после извлечения `kpts_rtmpose`, `confs_rtmpose` и `cargo_boxes` обычным `build_dataset.py` на номинальной сетке 10 Гц. Внешний эталон содержит по каждому видео длину сетки, включительные интервалы переноски и интервалы с известной авторской меткой.

```bash
r=data/ergopose-mmh-v2/experiments/carry-motion
m=data/sources/mindseye2015-carry-pilot
ckpt=data/ergopose-mmh-v2/experiments/syncmmh_overnight_utkinect_models.joblib
.venv/bin/python src/experiments/carry_motion.py --checkpoint "$ckpt" \
  --historical-utkinect data/ergopose-mmh-v2/experiments/utkinect_author_carry --output "$r/utkinect-v2"
.venv/bin/python src/experiments/carry_motion.py --checkpoint "$ckpt" \
  --poses "$r/mind-pose/metadata.parquet" --reference "$m/carry_reference_10hz.json" \
  --frozen-policy "$r/utkinect-v2/frozen_policy.json" --output "$r/mind-final"
```

Опция `--object-reference` заменяет предсказанные рамки на авторские только для диагностики. Её результаты сохраняются в отдельный каталог. Оценка сопоставляет события один к одному, максимизируя число пар выше заданного IoU, затем суммарный IoU. Отчёт показывает, какие совпадения базового метода исчезли после фильтра.

### Поиск предмета вокруг кистей и восстановление трека

Для сравнения областей поиска один YOLO-World использует одинаковые классы и порог на полном кадре и в кропах вокруг кистей. Оба варианта читают один кэш кадров из `build_dataset.py`. Кроп по положению кисти масштабируется по длине корпуса. Близкие кисти используют один общий кроп. Детекции переводятся в координаты кадра и отбираются по расстоянию до кисти. Проводится отдельная абляция с геометрической связью и с трекером по движению и внешнему виду. На 10 Гц трекер допускает до пяти пропущенных отсчётов и передаёт в оценку только наблюдавшиеся рамки.

```bash
base=data/ergopose-mmh-v2/experiments
r="$base/carry-wrist-roi/meva-kf1"
poses="$r/poses/metadata.parquet"
ckpt="$base/syncmmh_overnight_utkinect_models.joblib"
policy="$base/carry-motion/utkinect-v2/frozen_policy.json"

.venv/bin/python src/build_dataset.py --raw-dir "$r/rgb" --out-dir "$r/poses" \
  --fps 10 --min-person-height .08 --prefetch-video
.venv/bin/python src/experiments/carry_wrist_roi.py detect --poses "$poses" --output "$r/detection"
.venv/bin/python src/experiments/carry_wrist_roi.py track --poses "$poses" \
  --candidates "$r/detection/wrist-roi.parquet" --output "$r/detection/wrist-tracked.parquet"
.venv/bin/python src/experiments/carry_wrist_roi.py filter --poses "$poses" \
  --candidates "$r/detection/global-expanded.parquet" --output "$r/detection/global-wrist-filtered.parquet"
.venv/bin/python src/experiments/carry_wrist_roi.py track --poses "$poses" \
  --candidates "$r/detection/global-wrist-filtered.parquet" --output "$r/detection/global-wrist-tracked.parquet"

for variant in original global-expanded global-wrist-filtered global-wrist-tracked wrist-roi wrist-tracked; do
  cargo=()
  if [[ "$variant" != original ]]; then cargo=(--cargo-input "$r/detection/$variant.parquet"); fi
  .venv/bin/python src/experiments/carry_motion.py --checkpoint "$ckpt" --poses "$poses" \
    --reference "$r/scoring_reference_10hz.json" --frozen-policy "$policy" \
    --output "$r/eval/$variant" "${cargo[@]}"
done
```

### Дообучение детектора инструментов и грузов

Используются две категории. NVidia RTX 5060 Ti дообучает COCO-веса YOLO11s. Рамки LVIS и COCO дают категории предмета. MINDSEYE даёт авторские рамки переносимых предметов без названий подтипов. Вручную проверенные кадры MEVA дают примеры с камер и явные отрицательные кропы. Учётные единицы разбиения для видео — физические съёмки, а для фото — исходные ID. Экспорт проверяет размеры, геометрию рамок, хеши RGB и отсутствие видео из последующего теста.

```bash
base=data/ergopose-mmh-v2/experiments
r="$base/carry-detector-finetune"
h="$r/holdout"
.venv/bin/python src/experiments/carry_detector_dataset.py \
  --manifests "$r/mind/manifest.json" "$r/reviewed/annotations.json" "$r/external/manifest.json" \
  --exclude-reference "$h/reference.json" --output "$r/training"
.venv/bin/yolo detect train model=yolo11s.pt data="$r/training/cargo.yaml" \
  epochs=20 imgsz=704 batch=0.65 workers=6 cache=ram device=0 amp=True seed=26 \
  optimizer=AdamW lr0=0.002 cos_lr=True mosaic=0.35 close_mosaic=4 patience=10 plots=True \
  project="$PWD/$r/runs" name=cargo_yolo11s
.venv/bin/yolo detect train model=yolo11s.pt data="$r/training/cargo.yaml" \
  epochs=14 imgsz=704 batch=0.68 workers=6 cache=ram device=0 amp=True seed=26 freeze=10 \
  optimizer=AdamW lr0=0.0015 warmup_epochs=2 warmup_bias_lr=0.005 cos_lr=True \
  mosaic=0.15 close_mosaic=4 patience=8 plots=False project="$PWD/$r/runs" name=cargo_yolo11s_frozen
```

На целых видео используется одна таблица поз для всех вариантов. Веса с лучшим mAP50–95 на валидации изображений доступны по пути `$r/selected/best.pt` и указаны в `training_selection.json`. Дообученный детектор проходит ту же геометрию целого кадра и перекрывающихся участков. Во втором варианте новый детектор добавляет рамки к сохранённым рамкам YOLO-World, а их признаки внешнего вида идут вместе с соответствующими координатами. Порог обученного детектора 0,25 зафиксирован до проверки.

```bash
.venv/bin/python src/experiments/carry_person_native.py extract --raw-dir "$h/rgb" --output "$h/native"
.venv/bin/python src/experiments/carry_cargo_refine.py --raw-dir "$h/rgb" --detections "$h/native" \
  --output "$h/open" --batch 12
.venv/bin/python src/experiments/carry_cargo_refine.py --raw-dir "$h/rgb" --detections "$h/native" \
  --output "$h/learned" --batch 12 --trained-weights "$r/selected/best.pt" --confidence .25
.venv/bin/python src/experiments/carry_cargo_refine.py --raw-dir "$h/rgb" --detections "$h/open" \
  --fuse-with "$h/learned" --output "$h/fused"
.venv/bin/python src/build_dataset.py --raw-dir "$h/rgb" --out-dir "$h/pose-baseline" \
  --fps 10 --min-person-height .08 --prefetch-video
for variant in open learned fused; do
  .venv/bin/python src/experiments/carry_person_native.py link --detections "$h/$variant" \
    --checkpoint "$base/syncmmh_overnight_utkinect_models.joblib" --output "$h/linked-$variant" --persist-ticks 8
  .venv/bin/python src/experiments/carry_person_native.py evaluate --linked "$h/linked-$variant" \
    --baseline "$h/pose-baseline/metadata.parquet" --checkpoint "$base/syncmmh_overnight_utkinect_models.joblib" \
    --reference "$h/reference.json" --actor-reference "$h/actor_reference.json" --output "$h/metrics-$variant.json"
done
```

В `scoring_reference_10hz.json` идентификаторы приведены к именам из `build_dataset.py`. Исходные имена и контрольная сумма авторской разметки сохранены. Все методы проверяются на одних окнах позы. `events.json` содержит границы и совпадения для каждого видео, `metrics.json` содержит суммарные оценки и точный список потерянных совпадений.

### Аудит пропусков и поиск дальних людей

По готовым рамкам, трекам и предложениям временной модели аудит восстанавливает путь каждого авторского эпизода до окончательного сопоставления. Для диагностики пространственное покрытие считается на всей длине авторского события. Для метрики требуется пространственное совпадение на половине авторских кадров внутри временного пересечения.

```bash
base=data/ergopose-mmh-v2/experiments
dev="$base/carry-detector-finetune/holdout"
r="$base/carry-recall"
ckpt="$base/syncmmh_overnight_utkinect_models.joblib"
.venv/bin/python -m src.experiments.carry_recall_audit \
  --actor-reference "$dev/actor_reference.json" --scene-reference "$dev/reference.json" \
  --author-boxes "$dev/author_person_boxes_10hz.parquet" --metrics "$dev/metrics-fused.json" \
  --linked-dir "$dev/linked-fused" --detections-dirs "$dev/fused-first" "$dev/fused-second" \
  --checkpoint "$ckpt" --output "$r/development_loss_audit.json"
```

Повторный поиск людей принимает уже готовый кэш с рамками груза и штатными рамками людей. Он добавляет новые рамки с перекрывающихся участков кадра и пересчитывает позы для добавленных рамок. Офлайн-отбор сохраняет длительные или подтверждённые исходные тревоги, допускает замену коротких и ограничивает число предложений по людям и по сцене отдельно на каждом видео. В дополнительной конфигурации короткие разрывы объединяются только внутри одного ID одного варианта трекера.

```bash
h="$r/holdout"
.venv/bin/python src/experiments/carry_person_recall.py enhance --raw-dir "$h/rgb" \
  --detections "$h/fused-first" "$h/fused-0" "$h/fused-1" --output "$h/enhanced"
.venv/bin/python src/experiments/carry_person_native.py link --detections "$h/enhanced" \
  --checkpoint "$ckpt" --output "$h/linked-enhanced" --persist-ticks 8
.venv/bin/python src/experiments/carry_person_recall.py score --baseline "$h/linked-baseline" \
  --enhanced "$h/linked-enhanced" --reference "$h/reference.json" \
  --actor-reference "$h/actor_reference.json" --output "$h/recall_metrics.json"
```

Проверка ID отдельно подставляет рамки MINDSEYE2015 и удаляет только заданные наблюдения одного предмета. Для воспроизведения использует контрольные суммы исходных файлов и проверяет соответствие исходных кадров кадрам 10 Гц.

```bash
mind=data/sources/mindseye2015-carry-pilot
.venv/bin/python src/experiments/carry_object_gap_audit.py \
  --videos "$base/carry-motion/mind-rgb" --native-videos "$mind/rgb" \
  --reference "$mind/reference" --out "$base/carry-wrist-roi/object_gap_audit.json"
```

### Переноска по трекам людей в исходном разрешении

Для частоты 30 Гц используются исходные кадры 0, 3, 6 и далее. Для заранее пересэмплированных видео 10 Гц читается каждый кадр. В обоих случаях входное изображение сохраняет размеры исходной камеры. YOLO11s-Pose использует вход 1280, позы уточняет RTMPose TensorRT FP16 по всем найденным людям, а YOLO-World ищет предметы на всей площади изображения. Трекер людей использует геометрию, движение, видимые суставы и признаки одежды. Для предметов используется отдельный трекер. При неоднозначной близости к кистям нескольких людей рамка остаётся без владельца. Сигнал движения предмета считается внутри одного ID человека и одного ID предмета. Видимая передача груза разрывает историю прежней пары.

```bash
base=data/ergopose-mmh-v2/experiments
r="$base/carry-person-native/meva-close"
ckpt="$base/syncmmh_overnight_utkinect_models.joblib"
.venv/bin/python src/experiments/carry_person_native.py extract --raw-dir "$r/rgb" --output "$r/native"
.venv/bin/python src/experiments/carry_person_native.py link --detections "$r/native" \
  --checkpoint "$ckpt" --output "$r/linked"
.venv/bin/python src/build_dataset.py --raw-dir "$r/rgb" --out-dir "$r/baseline" \
  --fps 10 --min-person-height .08 --prefetch-video
.venv/bin/python src/experiments/carry_person_native.py evaluate --linked "$r/linked" \
  --baseline "$r/baseline/metadata.parquet" --checkpoint "$ckpt" \
  --reference "$r/reference.json" --actor-reference "$r/actor_reference.json" \
  --output "$r/pairwise_metrics.json"
```

`extract` и `link` используют только видео и модели. Разметка открывается в `evaluate`. Отчёт содержит оценку уровня сцены и конкретного человека с рамками в исходных координатах, ложные тревоги на камеру-минуту, точные ID потерянных и восстановленных событий и покрытие размеченного человека хотя бы одной детекцией и одним стабильным треком. По умолчанию сравниваются временные IoU 0,30 и 0,50. Для оценки человека требуется пространственный IoU от 0,50 минимум на половине размеченных кадров своего временного пересечения и минимум на двух кадрах.

### Разбор пропусков груза и кистей

Для диагностики один и тот же фрагмент пересчитывается с четырьмя комбинациями. Используются исходные оценки, ручная рамка предмета, ручная точка кисти и обе подстановки. Полностью видимые предметы и видимые фрагменты оцениваются отдельно. Подстановка движения использует только последовательные кадры с надёжно размеченным хватом.

```bash
base=data/ergopose-mmh-v2/experiments
dev="$base/carry-person-native/meva-close"
r="$base/carry-object-wrist-audit"
.venv/bin/python src/experiments/carry_observation_audit.py \
  --annotations "$r/dev_annotations.json" --native-dir "$dev/native-first" \
  --linked-dir "$dev/linked-v2" --rgb-dir "$dev/rgb" --pairwise "$dev/pairwise_metrics_v2.json" \
  --output "$r/paired_observation_diagnostic_v1.json"
```

На независимых видео повторный YOLO-World со словарём инструментов обрабатывает полный кадр и четыре перекрывающихся участка. Рамки возвращаются в исходные координаты и объединяются с исходными детекциями. Координаты людей и их признаки в парном сравнении совпадают. Порог длительности выбрали на предыдущих шести записях. При 10 Гц тревога короче восьми кадров сохраняется только при наблюдаемом согласованном движении груза и кисти одного человека. Длинные тревоги сохраняются при скудных наблюдениях предмета.

```bash
holdout="$r/holdout"
ckpt="$base/syncmmh_overnight_utkinect_models.joblib"
.venv/bin/python src/experiments/carry_person_native.py extract --raw-dir "$holdout/rgb" \
  --output "$holdout/native"
.venv/bin/python src/experiments/carry_cargo_refine.py --raw-dir "$holdout/rgb" \
  --detections "$holdout/native" --output "$holdout/refined" --batch 12
.venv/bin/python src/build_dataset.py --raw-dir "$holdout/rgb" --out-dir "$holdout/baseline" \
  --fps 10 --min-person-height .08 --prefetch-video
for variant in native refined; do
  .venv/bin/python src/experiments/carry_person_native.py link --detections "$holdout/$variant" \
    --checkpoint "$ckpt" --output "$holdout/linked-$variant" --persist-ticks 8
  .venv/bin/python src/experiments/carry_person_native.py evaluate --linked "$holdout/linked-$variant" \
    --baseline "$holdout/baseline/metadata.parquet" --checkpoint "$ckpt" \
    --reference "$holdout/reference.json" --actor-reference "$holdout/actor_reference.json" \
    --output "$holdout/metrics-$variant.json"
done
```

## Последовательное исследование от 29 ноября 2026

Порядок, входы и критерии в [плане R00–R11](../../docs/superpowers/plans/2026-11-29-ergopose-research.md). Каждая сессия и точная команда подготовки источников описаны в [журнале](../../docs/superpowers/plans/ergopose-research-progress.md). Основные команды для `userpc`, рабочая папка `~/cv_project`:

```bash
w=data/ergopose-mmh-v2/experiments/research-program
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python "$w/freeze_r07_policy.py" --check
bash "$w/run_r07_final.sh"
bash "$w/run_r07_comfi.sh"
.venv/bin/python "$w/audit_r07_events.py"
.venv/bin/python "$w/audit_r07_geometry.py"
.venv/bin/python "$w/run_r08_native_benchmark.py"
.venv/bin/python "$w/run_r08_decode_compare.py"
.venv/bin/python "$w/audit_r08_benchmark.py"
```

Сценарии используют сохранённые шесть групп MEVA и три группы COMFI, соответствующие авторские эталоны, чекпойнт риска и веса, указанные в `r07_frozen_policy.json`. Основной замер скорости использует целое валидационное видео G330. Профили, сырые прогнозы, риски и квитанции отдельных прогонов сохраняются в `research-program/r08-native-benchmark/`. Пакет независимой разметки и скорер `score_r05_experts.py` описаны в [журнале](../../docs/superpowers/plans/ergopose-research-progress.md). Команду подсчёта выполняют после получения заполненных бланков.

Сборка проверенной локальной выборки выполняется через `.venv/bin/python "$w/build_r09_release_candidate.py"` после получения входной разметки и визуальных квитанций. На Mac пробный пакет можно проверить `python3.12 "$w/verify_r09_local_import.py" "$w/r09-release-smoke" --out "$w/r09_local_import.json"` с PyArrow и Pillow. [Манифест](../../data/ergopose-mmh-v2/experiments/research-program/r09-release-candidate/manifest.json)

Для проверки реального интерфейса на CPU использована команда `CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv/bin/python "$w/r10_demo_check.py"`. Тестовый сценарий выбирает три ранее проверенных фрагмента и прогоняет штатный Streamlit с настоящими весами.
