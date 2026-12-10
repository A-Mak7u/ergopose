# ErgoPose

[Русский](README.md) · [Dataset on Hugging Face](https://huggingface.co/datasets/Mak7u/ergopose-mmh)

ErgoPose estimates human posture during manual material handling. The project studies how occlusion affects joint-angle estimates and how reliably video models can identify lifting and carrying events.

## Public dataset

| Configuration | Observation | Size | Participants |
| --- | --- | ---: | ---: |
| COMFI v4 | 960 × 540 RGB frame with predicted keypoints and computed scores | 84,484 frames from 243 camera recordings | 18 |
| Virginia Tech Kinect | Kinematic sample with activity and load information | 538,160 samples from 479 trials | 40 |

The two sources cover different cohorts. Each configuration has participant-disjoint training, validation and test splits. COMFI phase labels and REBA scores are algorithmic estimates. Independent expert validation of these scores is still open. Both adaptations are distributed under CC BY 4.0. [Dataset card, original sources and loading example](https://huggingface.co/datasets/Mak7u/ergopose-mmh)

## Independent evaluation

- **COMFI, three held-out participants.** Under real occlusion, holding the last visible position reduced right-knee angle RMSE from 73.10° to 14.57°. For the right elbow with a hidden wrist, error rose from 27.19° to 76.62°. The effect depended on the joint.
- **MEVA, eight full recordings.** At temporal IoU ≥ 0.30 with person matching, a wider search with an alarm limit detected 11 of 103 lifts, up from 5. False alarms fell from 627 to 621. The revised method recovered nine missed lifts and lost three baseline matches.

## Earlier experiments

The original development corpus contained 35,420 frames from 214 recordings (24,188 YouTube frames and 11,232 SAFELIFT frames). A subsequent local expansion covered 260,947 RGB frames from LARa, SAFELIFT and DaRA. The table above describes the public release.

- **Synthetic occlusion.** For 15-frame gaps, angle RMSE against the RTMPose reference trajectory fell from 59.47° to 35.29°. Mean absolute error for the computed REBA score fell to 1.554 and quadratic weighted kappa rose from 0.240 to 0.616. [Occlusion ablation](results/ablation_occlusion.csv)
- **TemporalErgoNet.** Agreement with the computed risk classes reached 80.30% accuracy on the original split (macro-F1 79.64%, quadratic weighted kappa 0.8602). With SAFELIFT participants kept in separate splits, accuracy on the combined test set was 80.19% (macro-F1 80.66%, kappa 0.8466).
- **RTX 5060 Ti, TensorRT 11.5 FP16.** RTMPose-m processed 1,543.6 person crops/s at batch size 1, including input transfer to the GPU. YOLO11s-Pose processed 365.0 frames/s at batch size 16. These timings measure individual model stages. [Hardware benchmark](results/benchmark_blackwell.csv) · [Extractor comparison](results/benchmark_3models.csv)

The early independent event pilot used 31 SAFELIFT videos from three held-out participants and 20 UTKinect videos from ten participants. Predictions were matched on the annotated frames at temporal IoU ≥ 0.30. [Event metrics](results/independent_events_pilot.csv)

| Event | Source | Reference intervals | Rules F1 | TemporalErgoNet F1 |
| --- | --- | ---: | ---: | ---: |
| Lift | SAFELIFT | 15 | 0.448 | 0.433 |
| Lower | SAFELIFT | 16 | 0.204 | 0.273 |
| Carry | UTKinect-Action3D | 19 | 0.000 | 0.000 |

## Run the tests and demo

```bash
pip install -r requirements.txt
pytest -v src
streamlit run demo/app.py
```

## Repository guide

- [Pose extractors](src/pose_extractors.py) and [occlusion filtering](src/occlusion_kalman.py) estimate joints and filter their trajectories when a load blocks the view.
- [Ergonomic scoring](src/ergonomics.py) computes angles, movement phases and approximate REBA risk classes. [TemporalErgoNet training](src/train_temporal.py) fits the sequence model.
- [Dataset preparation](src/build_dataset.py), [hardware benchmarking](src/benchmark.py) and [ablation experiments](src/ablation_and_crossval.py) contain the experiment entry points.
- [Tests](src/test_ergo_kalman.py), [Streamlit demo](demo/app.py), [article sources](article.tex) and [result tables](results/) are available in this repository.
