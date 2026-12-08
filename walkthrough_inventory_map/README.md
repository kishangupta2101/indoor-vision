# From a walkthrough video to an object inventory and a 3D map

A detector tells you what is in a frame. To document a property you want to know which objects are in the place, how many there are,
and where they are. This folder turns the frames of a walkthrough into exactly that, in two steps, with a check after each.

<p align="center">
  <img src="media/walkthrough_map_video6.gif" width="900" alt="Frame with 3D object ids beside the map as it is built"><br>
  <sub>Video 6, never seen by the detector in training. Objects in the current frame are ringed on the map.</sub>
</p>

## Pipeline

```mermaid
flowchart TB
    subgraph S1 [Inventory]
        direction TB
        D[Detect every frame] --> T[Track with BoT-SORT]
        T --> K[Drop short and weak tracks]
        K --> J[Join fragments that look alike]
    end
    subgraph S2 [3D map]
        direction TB
        V[VGGT: camera poses and depth] --> L[Place each item in 3D]
        L --> M[Merge revisits of the same object]
        M --> Q{Quality checks}
    end
    J --> L
    Q --> P[Plan, object table,<br/>point cloud, video]
```

## Step 1: the inventory

Every frame is detected at a low confidence threshold, so the tracker can use weak detections to get through difficult frames. BoT-SORT
links the detections from frame to frame. Its camera-motion compensation matters here: in a hand-held walk the whole image shifts between
frames, and the same object overlaps itself by an IoU of only 0.26–0.49 from one frame to the next (0.85 in the densely sampled video 3). Tracks shorter than 3 frames or with a
mean confidence under 0.4 are dropped. Pieces of the same object are joined when they never appear at the same time, are at most 15
frames apart, and look alike to the detector's own embedding.

Tested on the two videos the held-out model never saw (2 and 6; chairs left out, because so many of them are unlabelled):

| Tracker | Step | Items | Real objects | Coverage | Items per object |
|---|---|---|---|---|---|
| ByteTrack | filtered | 13.5 | 0.96 | 0.36 | 1.09 |
| OC-SORT | filtered | 13.0 | 0.97 | 0.35 | 1.20 |
| BoT-SORT | raw tracks | 38.0 | 0.84 | 0.72 | 1.73 |
| BoT-SORT | filtered | 21.5 | 0.95 | 0.66 | 1.37 |
| **BoT-SORT** | **filtered + joined** | **15.0** | **0.94** | **0.66** | **1.23** |

*Real objects* is the share of items that match a real object, *coverage* the share of labelled boxes that end up in some item, and
*items per object* how often an object gets counted (1.0 would be perfect). ByteTrack and OC-SORT are precise but find only half as
much, because without motion compensation they lose objects whenever the camera turns.

<p align="center">
  <img src="media/inventory_heldout_video6.jpg" width="900" alt="Inventory of video 6: one zoomed view per item"><br>
  <sub>The inventory of video 6: one view per item, at its largest.</sub>
</p>

| | video 1 | video 2 | video 3 | video 4 | video 5 | video 6 |
|---|---|---|---|---|---|---|
| items | 15 | 25 | 61 | 27 | 20 | 22 |
| detections at conf ≥ 0.25 | 247 | 392 | 2,935 | 476 | 502 | 440 |

A 2D inventory has one blind spot: an object that leaves the view and comes back much later is counted twice. Step 2 fixes that.

## Step 2: the 3D map

VGGT-1B (Meta, CVPR 2025) reconstructs every second frame in one pass, giving the camera poses and a depth map per frame in about 75 s on
a T4. Then:

- "Up" is the normal of the plane the camera moves in, since a hand-held walk stays at about the same height. On video 6 it agrees with
  the images' own down direction to within 3°.
- The scale comes from the floor, assuming the camera is held 1.5 m above it.
- Each item is placed at the median depth of the middle of its box, over all the frames it appears in.
- Items of the same class less than 0.75 m apart are merged into one object, unless they appear together in some frame.

### Quality checks

A reconstruction can go wrong without any error, so each map is checked against what a real walk must look like:

| | video 6 | video 1 | video 4 | video 5 | video 2 | limit |
|---|---|---|---|---|---|---|
| camera height variation | 0.13 m | 0.20 m | 0.25 m | 0.27 m | 0.21 m | < 0.3 m |
| ceiling height | 2.69 m | 2.85 m | 3.13 m | 3.04 m | 2.33 m | 2.2–3.6 m |
| two "up" estimates agree within | 3.1° | 4.1° | 0.8° | 2.4° | 5.5° | < 15° |
| median camera step | 0.53 m | 0.87 m | 1.77 m | 1.30 m | 1.83 m | < 1.0 m |
| **result** | **pass** | **pass** | fail | fail | fail | |
| items → objects | 22 → 16 | 15 → 13 | | | | |

The failed walks circle rooms full of furniture with big jumps between frames, and the camera jumps around in their reconstructions
([video 4's plan](media/plan_video4.jpg)). Their plans are still drawn, marked as unreliable.

### Plan view

<p align="center"><img src="media/plan_video6.png" width="900" alt="Plan view of video 6"></p>

Grey: walls and furniture. Blue: the camera path. Numbers: object ids. Hollow markers: position uncertain by more than 0.5 m.
[Video 1's plan](media/plan_video1.png) passes the checks but is noisier.

### Heights as a sanity check

Nothing was tuned to get the heights right, and the scale only comes from the camera-height assumption, so the objects' heights are a fair
test. Reliably placed objects in videos 6 and 1:

| | count | median | range |
|---|---|---|---|
| exit signs | 6 | 2.39 m | 2.07–2.55 m |
| fire-extinguisher signs | 5 | 2.20 m | 1.06–2.39 m |
| clock | 1 | 2.14 m | |
| screen | 1 | 1.24 m | |
| chairs | 5 | 0.47 m | 0.33–0.55 m |
| trash bins | 2 | 0.38 m | 0.29–0.48 m |

The one outlier is a fire-extinguisher sign at 1.06 m in video 1, the noisier map. ("Fireextinguisher" in this dataset is the red sign
above the extinguisher, which is why it sits so high.)

<p align="center"><img src="media/merges_video6.jpg" width="640" alt="Sightings merged because they sit at the same place in 3D"><br>
<sub>A merge: the same sign seen at frames 28–89 and again at 162–186 lands on the same spot.</sub></p>

### Point cloud

VGGT's depth turns the frames into a coloured point cloud, saved as `.ply` (MeshLab, CloudCompare, Blender), with the ceiling cut away
and the objects on top. There is also an interactive version, [`results/pointcloud_video6.html`](results/pointcloud_video6.html);
download it and open it in a browser.

<p align="center">
  <img src="media/pointcloud_video6.jpg" width="620" alt="Point cloud of video 6 with the mapped objects">
  <img src="media/pointcloud_video6_spin.gif" width="400" alt="Rotating point cloud">
</p>

### Videos

[`media/inventory_video6.mp4`](media/inventory_video6.mp4) shows every item boxed and numbered with a running count, and
[`media/walkthrough_map_video6.mp4`](media/walkthrough_map_video6.mp4) is the map video from the top of this page.

<p align="center"><img src="media/inventory_video6.gif" width="560" alt="Inventory video excerpt"></p>

The results on this page were made with the single-T4 model (val mAP@0.5:0.95 0.831), before the two-GPU final model existed. The
evaluation uses the held-out model, which hasn't changed. With the final model, video 6 gives 21 items instead of 22 and the same 16
objects.

## Run it

```bash
indoorvision inventory --sequence 6 --data data --video --out outputs/inventory6
indoorvision map --sequence 6 --data data --npz walkthrough_inventory_map/results/vggt_video6.npz --video --out outputs/map6
```

Use `--frames path/to/frames/` for your own walkthrough. Without `--npz`, `map` runs VGGT first, which needs a GPU. The notebook
[`walkthrough_inventory_map.ipynb`](walkthrough_inventory_map.ipynb) does all of this, including the evaluation, in about 20 minutes on a T4.

## Limits and next steps

- Video 3 (1,154 frames) is too long for one VGGT pass on 16 GB. Reconstructing long walks in overlapping chunks (VGGT-Long, MapAnything)
  would handle it and probably the failed walks too.
- The scale depends on the camera height. A known object size or the phone's motion sensors would make it truly metric.
- VGGT's depth is only 518 × 294 per frame. Aligning a sharper single-image depth map to it, frame by frame, would give denser point clouds.
- The plan is a point density. Fitting wall lines to it would give a proper floor plan.
- VGGT-1B's weights are for non-commercial use; Meta also publishes a commercially licensed checkpoint.

## Files

| | |
|---|---|
| [`walkthrough_inventory_map.ipynb`](walkthrough_inventory_map.ipynb) | the notebook, with outputs |
| [`media/`](media/) | videos, GIFs, plans of all five videos, galleries, point-cloud views |
| [`results/`](results/) | inventories, tracker comparison, map quality, object tables, point clouds, VGGT reconstructions of videos 6 and 1 |
