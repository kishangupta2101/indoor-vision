# YOLOv12-S on the Indoor Object Detection Dataset

**Split:** stratified 80/10/10 (1770 / 222 / 221 images), every class in every split.
**Model:** yolo12s.pt (COCO-pretrained), 960 px, printer/screen images oversampled 3×, 120 epochs (best 118), trained on 2× Tesla T4 with DDP.
**Data:** https://zenodo.org/api/records/2654485/files/Indoor%20Object%20Detection%20Dataset.zip/content — MD5 a6c008910749bc9392df6a3f049de29a matches the checksum published by Zenodo.

## 960 px vs 1280 px (validation)
| run           |   imgsz |   val_mAP50 |   val_mAP50_95 |   ms_per_image |    fps |
|:--------------|--------:|------------:|---------------:|---------------:|-------:|
| yolov12s_960  |     960 |       0.969 |          0.849 |         24.528 | 40.77  |
| yolov12s_1280 |    1280 |       0.968 |          0.842 |         23.06  | 43.364 |

## Validation set
| class | images | instances | P | R | mAP50 | mAP50_95 | mAP50_95 95% CI |
|---|---|---|---|---|---|---|---|
| **all (whole set)** | 222 | 442 | 0.979 | 0.934 | 0.969 | 0.849 | 0.804–0.884 |
| chair | 85 | 165 | 0.979 | 0.858 | 0.980 | 0.828 | 0.782–0.871 |
| clock | 28 | 28 | 0.961 | 0.964 | 0.996 | 0.890 | 0.842–0.933 |
| exit | 50 | 52 | 0.988 | 0.923 | 0.959 | 0.829 | 0.770–0.881 |
| fireextinguisher | 82 | 159 | 0.994 | 0.969 | 0.999 | 0.856 | 0.831–0.877 |
| printer | 8 | 8 | 0.981 | 0.875 | 0.871 | 0.812 | 0.548–0.995 |
| screen | 10 | 11 | 0.968 | 1.000 | 1.000 | 0.884 | 0.803–0.962 |
| trashbin | 17 | 19 | 0.979 | 0.947 | 0.976 | 0.844 | 0.735–0.948 |

## Test set
| class | images | instances | P | R | mAP50 | mAP50_95 | mAP50_95 95% CI |
|---|---|---|---|---|---|---|---|
| **all (whole set)** | 221 | 461 | 0.957 | 0.970 | 0.992 | 0.855 | 0.831–0.878 |
| chair | 85 | 165 | 0.950 | 0.923 | 0.953 | 0.854 | 0.790–0.899 |
| clock | 28 | 28 | 0.940 | 1.000 | 1.000 | 0.887 | 0.833–0.928 |
| exit | 51 | 54 | 0.963 | 0.926 | 0.995 | 0.852 | 0.810–0.892 |
| fireextinguisher | 82 | 173 | 0.994 | 0.979 | 0.998 | 0.854 | 0.831–0.877 |
| printer | 8 | 8 | 0.853 | 1.000 | 1.000 | 0.865 | 0.803–0.939 |
| screen | 9 | 10 | 1.000 | 1.000 | 1.000 | 0.873 | 0.790–0.963 |
| trashbin | 17 | 23 | 1.000 | 0.965 | 1.000 | 0.797 | 0.726–0.871 |

## Speed (Tesla T4, FP16, 960 px, batch 1)
23.5 ms per image end to end (43 FPS, p95 25.6 ms); 9.3 M parameters, 18 MB weights.

## Against the dataset paper (Adhikari et al. 2018, mAP@0.5, 80/20 split in video order)
Best in paper: SSD MobileNet 97.73 % at 27.4 FPS. This model: val 96.88 %, test 99.22 % at 43 FPS (Tesla T4). Splits differ, so indicative only.

## Model-assisted annotation (the paper's workload model)
443 held-out frames, 903 boxes: 2.55 h by hand vs 0.11 h correcting this model's proposals at conf 0.55 (42 additions + 37 removals) → 96% less manual time.

## Figures
class_balance.png, training_curves.png, val_per_class_map.png, val_confusion_matrix.png, val_good_examples.png, val_bad_examples.png, annotation_workload.png
