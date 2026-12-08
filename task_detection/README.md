# The task: YOLOv12 on the TUT Indoor Object Detection dataset

> Train an object detection model with YOLOv12 on the Indoor Object Detection dataset for all seven classes, and evaluate it per class
> and on the whole validation set. Use a train/val/test split of 80/10/10 % with all classes in each split. Show good and bad examples on
> the validation set.

**YOLOv12-S at 960 px, with printer and screen images oversampled 3×, trained on two T4s. Validation mAP@0.5 0.969 and mAP@0.5:0.95
0.849; every class reaches at least 0.87 mAP@0.5.** Everything below comes from
[`indoor_object_detection_yolov12.ipynb`](indoor_object_detection_yolov12.ipynb), which has all the outputs.

## The split

A random split can leave the rare classes (there are only 81 printer boxes) out of val or test, so I used iterative multi-label
stratification (Sechidis et al., 2011, seed 42). It places the rarest class first and sends each frame to the split that needs its
classes most. The split is saved in [`results/split.json`](results/split.json).

Images that contain each class:

| | images | chair | clock | exit | fire ext. | printer | screen | trash bin |
|---|---|---|---|---|---|---|---|---|
| train | 1,770 (80 %) | 680 | 221 | 403 | 654 | 65 | 75 | 136 |
| val | 222 (10 %) | 85 | 28 | 50 | 82 | 8 | 10 | 17 |
| test | 221 (10 %) | 85 | 28 | 51 | 82 | 8 | 9 | 17 |

## Validation results

| | instances | P | R | mAP@0.5 | mAP@0.5:0.95 | 95 % CI (mAP@0.5:0.95) |
|---|---|---|---|---|---|---|
| **whole validation set** | 442 | **0.979** | **0.934** | **0.969** | **0.849** | 0.804–0.884 |
| chair | 165 | 0.979 | 0.858 | 0.980 | 0.828 | 0.782–0.871 |
| clock | 28 | 0.961 | 0.964 | 0.996 | 0.890 | 0.842–0.933 |
| exit | 52 | 0.988 | 0.923 | 0.959 | 0.829 | 0.770–0.881 |
| fire extinguisher | 159 | 0.994 | 0.969 | 0.999 | 0.856 | 0.831–0.877 |
| printer | 8 | 0.981 | 0.875 | 0.871 | 0.812 | 0.548–0.995 |
| screen | 11 | 0.968 | 1.000 | 1.000 | 0.884 | 0.803–0.962 |
| trash bin | 19 | 0.979 | 0.947 | 0.976 | 0.844 | 0.735–0.948 |

On the test set: mAP@0.5 0.992 and mAP@0.5:0.95 0.855 ([`results/test_metrics.csv`](results/test_metrics.csv)).

The metrics come from the Ultralytics validator (confidence 0.001, NMS IoU 0.7). The confidence intervals come from resampling the
validation images 300 times, and they matter for the rare classes: with 8 printers, a single miss moves the AP by more than 0.1.

The same recipe on a single T4 ([`notebooks/single_t4_colab_run.ipynb`](notebooks/single_t4_colab_run.ipynb)) gave 0.831 on val and
0.854 on test, so the result is reproducible.

<p align="center"><img src="figures/val_per_class_map.png" width="720" alt="Per-class mAP with confidence intervals"></p>

The model never confuses one class with another; every error is a missed object or a detection with no matching label. At the strict
IoU thresholds, chairs and exit signs lose the most: chairs overlap each other, and exit signs are often seen at a steep angle.

## Good and bad examples

Green: correct. Red: false detection. Orange dashed: missed object.

<p align="center"><img src="figures/val_good_examples.jpg" width="900" alt="Good validation examples"></p>

<p align="center"><img src="figures/val_bad_examples.jpg" width="900" alt="Bad validation examples"></p>

The bad ones fall into a few groups: tiny signs far down a corridor, an exit sign seen almost edge-on, crowded chairs where a loose box
counts as both a false detection and a miss, objects nobody annotated (the chair in `frame_s2_179`, the monitor in `frame_s3_172`), and
plain mistakes such as the round white air vent in `frame_s1_121` taken for a clock. At confidence 0.25 there are 48 false detections (34 on
background, 7 loose boxes, 7 duplicates) and only 6 missed objects out of 442.

## The annotations

Many of the model's most confident "false detections" are real objects that were never labelled: at least 11 of the top 15 are chairs,
bins, signs, a monitor and a clock. Going through all 443 val and test frames, I found about 1 in 7 objects without a label, mostly chairs
further back, objects cut off by the frame edge, and fire-extinguisher signs.

<p align="center"><img src="figures/val_unlabelled_objects.jpg" width="860" alt="Confident detections with no matching label"></p>

The metrics use the official labels unchanged, as the task requires, so precision is understated a little. The gaps also hurt training,
since every unlabelled chair teaches the model that chairs are background. Using the dataset paper's timing (10.15 s to draw a box,
5.20 s to correct one), starting annotation from this model's predictions would take the 903 val/test boxes from 2.5 hours to about
7 minutes.

## Why this model and image size

The random split can't separate the options: 96–98 % of val and test frames have their neighbouring frame in train, so nano and large
score almost the same. I made every choice on a split that holds out whole videos instead (train on 1, 3, 4, 5; validate on 6; test on 2),
changing one thing at a time. Test mAP@0.5:0.95 on the unseen video ([`results/experiments_summary.csv`](results/experiments_summary.csv)):

| Question | Result | Choice |
|---|---|---|
| Model size, N / S / M / L | 0.594 / 0.586 / 0.560 / 0.597 | size doesn't matter, so a small model |
| N vs S, both with oversampling | 0.599 vs **0.611** | **S** |
| 640 vs 960 px | +0.02, with and without oversampling | **960 px** |
| Oversample printer and screen 3× | 0.566 → 0.596 | **yes** |
| Extra augmentation (blur, rotation, shear) | +0.02 val, −0.02 test | no |

Then 960 vs 1280 px on two GPUs, since the frames are 1280 px wide:

| | val mAP@0.5 | val mAP@0.5:0.95 | training time (2×T4) |
|---|---|---|---|
| **960 px** | **0.969** | **0.849** | 2.5 h |
| 1280 px | 0.968 | 0.842 | 5.9 h |

1280 px is no better and takes 2.4 times as long, so 960 px stays. The S model has 9.3 M parameters (18 MB) and runs in 23.5 ms per image
on a T4 with FP16. Two GPUs halve the training time per epoch; gradients accumulate to the same nominal batch of 64, so the result doesn't
depend on the number of GPUs.

## Compared with the dataset paper

| Model | mAP@0.5 | FPS |
|---|---|---|
| SSD MobileNet (paper's best) | 97.7 % | 27.4 |
| Faster R-CNN ResNet50 (paper) | 96.5 % | 11.8 |
| **YOLOv12-S, 960 px** | **96.9 % val, 99.2 % test** | **42.5 (T4)** |

Similar accuracy, faster. The splits and hardware differ, so I wouldn't read more into it.

## In a room it has never seen

Trained on four videos and tested on another, the same recipe reaches mAP@0.5:0.95 0.61. Clocks, exit and fire-extinguisher signs and
printers carry over well (0.73–0.79). Chairs (0.29) and screens (0.35) don't, because the armchairs and monitors in video 2 look like
nothing in the training videos. For a product that sees a new home every time, this is the number to watch.

<p align="center"><img src="figures/generalisation_unseen_rooms.png" width="760" alt="Per-class mAP: random split vs unseen room"></p>

## What would improve it

1. More varied rooms, especially chairs and screens.
2. Fixing the missing labels with the model-assisted loop above.
3. Choosing models on held-out rooms rather than held-out frames.
4. Tiling for tiny distant signs, and Soft-NMS for rows of chairs.

## Files

| | |
|---|---|
| [`indoor_object_detection_yolov12.ipynb`](indoor_object_detection_yolov12.ipynb) | the task notebook, run on two T4s on Kaggle (also runs on one T4 on Colab) |
| [`notebooks/single_t4_colab_run.ipynb`](notebooks/single_t4_colab_run.ipynb) | the same recipe on one T4 |
| [`notebooks/experiments_phase2.ipynb`](notebooks/experiments_phase2.ipynb) | the 12 model-selection runs |
| `weights/yolov12s_960_final.pt` (+ `.onnx`) | the task model |
| `weights/yolov12s_960_heldout.pt` | trained on videos 1, 3, 4 and 5 only; used for honest tests on videos 2 and 6 |
| `weights/yolov12n_960_final.pt` | nano version (test mAP@0.5:0.95 0.839, 24 ms) |
| [`results/`](results/) | metrics, confidence intervals, thresholds, training logs, split, all experiments |
| [`figures/`](figures/) | the figures above and a few more |

```bash
indoorvision detect path/to/images/
indoorvision evaluate yolo_dataset/data.yaml --split val
```

```python
from ultralytics import YOLO
model = YOLO("task_detection/weights/yolov12s_960_final.pt")
results = model.predict("frame.jpg", imgsz=960, conf=0.25)
```
