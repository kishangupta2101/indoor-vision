# Indoor Vision

Object detection for indoor scenes with YOLOv12, and two things built on top of it: an object inventory and 3D map from a walkthrough
video, and detection in 360° panoramas, including rebuilding a room from a single panorama.

It started as a task: train YOLOv12 on the TUT Indoor Object Detection dataset, report validation mAP per class and for the
whole validation set, and show good and bad examples. That part lives in [`task_detection/`](task_detection/). The other two folders
are what I built afterwards to see how far the model goes when the question becomes *which objects are in this place, how many, and
where?*

<p align="center">
  <img src="walkthrough_inventory_map/media/walkthrough_map_video6.gif" width="900" alt="Walkthrough with each object labelled by its 3D id, beside the map as it is built">
  <br><sub>A walkthrough the detector never saw in training: every object is detected, tracked, placed in 3D and counted once.</sub>
</p>

<p align="center">
  <img src="indoor_360_panoramas/media/real_indoor_hdri_003.jpg" width="430" alt="Chairs and monitors detected in a 360° panorama">
  <img src="indoor_360_panoramas/media/pointcloud_hilo_base_spin.gif" width="430" alt="An office rebuilt from one 360° panorama">
  <br><sub>360° panoramas from other buildings: detections on the sphere, and an office rebuilt from one panorama.</sub>
</p>

## Results

| | |
|---|---|
| **The task** | YOLOv12-S at 960 px, stratified 80/10/10 split with all 7 classes in every split. **Validation mAP@0.5 0.969, mAP@0.5:0.95 0.849**, every class at least 0.87 mAP@0.5. Test 0.992 / 0.855. 43 FPS on a T4 |
| **Model choice** | 12 controlled runs on a split that holds out whole videos, plus 960 vs 1280 px on two GPUs. A small model with rare-class oversampling generalises best; bigger models and 1280 px don't help |
| **Annotations** | About 1 object in 7 is not annotated. Starting labelling from the model's predictions would cut annotation time by 96 % |
| **Walkthrough inventory** | On two videos the model never saw, 94 % of inventory items are real objects and each object is counted 1.23 times on average. Video 6: 440 detections become 22 items |
| **3D object map** | 22 items become 16 physical objects in video 6, at believable heights (signs 2.1–2.6 m, chairs below 0.6 m) without any tuning. Automatic checks reject reconstructions that went wrong |
| **360° panoramas** | Detecting in perspective views and merging on the sphere keeps 96 % of the accuracy on normal photos (mAP@0.5 0.80 vs 0.83); running the detector on the panorama directly keeps 59 % |
| **A room from one panorama** | Depth, point cloud and plan from a single 360° photo, with the detected objects placed in it |

## How it fits together

```mermaid
flowchart TB
    A[TUT Indoor dataset] --> B[Stratified 80/10/10 split]
    A --> D[Held-out-video split<br/>12 runs for the model choice]
    B --> C[YOLOv12-S, 960 px]
    D --> C
    C --> E[Task: metrics, examples,<br/>annotation analysis]
    C --> F[Walkthrough inventory<br/>tracking]
    F --> G[3D object map<br/>VGGT]
    C --> I[360° detection<br/>views + spherical NMS]
    I --> R[Room from one panorama<br/>Depth Anything V2]
```

| Folder | What's in it |
|---|---|
| [`task_detection/`](task_detection/) | The task: notebook with all outputs, weights, metrics, examples, and why this model |
| [`walkthrough_inventory_map/`](walkthrough_inventory_map/) | Inventory and 3D map of walkthroughs: notebook, videos, plans, point clouds |
| [`indoor_360_panoramas/`](indoor_360_panoramas/) | 360° detection, its benchmark, real panoramas, rooms from one panorama |
| [`indoorvision/`](indoorvision/) | The Python package and command-line tool behind all three |

## Data and models

| | Used for | Licence |
|---|---|---|
| [TUT Indoor Object Detection](https://zenodo.org/records/2654485) (Adhikari, Peltomäki & Huttunen, 2018): 2,213 frames from 6 videos in one university building, 7 classes | everything; downloaded from Zenodo and checked against its MD5 | CC BY 4.0 |
| [YOLOv12](https://docs.ultralytics.com/models/yolo12/) via Ultralytics | the detector | AGPL-3.0 |
| BoT-SORT via Ultralytics (ByteTrack and OC-SORT compared) | tracking objects across frames | AGPL-3.0 |
| [VGGT-1B](https://github.com/facebookresearch/vggt) (Meta, CVPR 2025) | camera poses and depth for the walkthrough maps | non-commercial weights |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), metric indoor Base (NeurIPS 2024) | depth for rooms from one panorama | CC BY-NC 4.0 |

## Install

```bash
git clone https://github.com/kishangupta2101/indoor-vision.git
cd indoor-vision
pip install -r requirements.txt
pip install -e . --no-deps
```

The weights, saved reconstructions and point clouds are in the repository, so nothing else needs downloading apart from the dataset
(`indoorvision download`). A GPU is used when there is one; everything runs on a CPU too, except reconstructing a new walkthrough with
VGGT, which needs `pip install --no-deps git+https://github.com/facebookresearch/vggt.git` and a GPU.

## Use

```bash
indoorvision download --out data

indoorvision detect path/to/images/                     # annotated images + detections.json
indoorvision detect walkthrough.mp4 --conf 0.5          # annotated video

indoorvision inventory --sequence 6 --data data --video
indoorvision map --sequence 6 --data data --npz walkthrough_inventory_map/results/vggt_video6.npz --video

indoorvision panorama pano.jpg                          # curved boxes, close-ups, JSON
indoorvision panorama pano.jpg --room --room-height 1.6 # plus depth, point cloud and plan
```

To train again:

```bash
indoorvision prepare --data data --out yolo_dataset     # stratified 80/10/10, printer and screen oversampled 3x
indoorvision train yolo_dataset/data.yaml               # YOLOv12-S, 960 px, 120 epochs; --device 0,1 for two GPUs
indoorvision evaluate yolo_dataset/data.yaml --weights runs/yolov12s_960/weights/best.pt
```

`--split sequence` gives the held-out-video split used for choosing the model. Each command has `--help`.

## Notebooks

| | Runtime (T4) |
|---|---|
| [`summary.ipynb`](summary.ipynb): a short tour of all three parts, fetching everything from this repository | 15 min |
| [`task_detection/indoor_object_detection_yolov12.ipynb`](task_detection/indoor_object_detection_yolov12.ipynb): the task, trained on two GPUs | 2.5 h, plus 5.9 h for the 1280 px comparison |
| [`walkthrough_inventory_map/walkthrough_inventory_map.ipynb`](walkthrough_inventory_map/walkthrough_inventory_map.ipynb) | 20 min |
| [`indoor_360_panoramas/indoor_360_panoramas.ipynb`](indoor_360_panoramas/indoor_360_panoramas.ipynb) | 25 min |

They run on Kaggle or Colab and download the dataset themselves.

## Limits

- All training data comes from one building. In a room held out from training, mAP@0.5:0.95 drops from 0.85 to 0.61, and in other
  buildings lounge chairs, framed pictures and similar things get mixed up. More varied rooms would help more than anything else.
- The annotations are incomplete. All metrics use them as they are, as the task asks.
- Walkthrough maps need a steady walk: two of five videos pass the quality checks. Their scale comes from an assumed 1.5 m camera height.
- Depth from one panorama is only right to about ±20–25 % in scale unless the camera height is known.

## Licence and credits

My code is MIT-licensed. Ultralytics is AGPL-3.0, so the trained weights and anything deployed with them fall under AGPL-3.0 unless you
have an Ultralytics enterprise licence. The VGGT-1B and Depth Anything V2 Base weights are for non-commercial use. The dataset is by
Adhikari, Peltomäki and Huttunen (Tampere University of Technology). The 360° panoramas are from Wikimedia Commons; credits are in
[`indoor_360_panoramas/`](indoor_360_panoramas/README.md#credits).
