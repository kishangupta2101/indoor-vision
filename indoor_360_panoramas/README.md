# Objects in 360° panoramas, and a room from a single panorama

360° cameras save an equirectangular image: longitude across, latitude down. It's a handy format but not a photo. Straight lines bend,
anything away from the horizon gets stretched, and objects can be split at the left and right edges. The detector from the task was
trained on normal phone frames, so the question is whether it can be used on panoramas without retraining. It can, and one panorama is
also enough to rebuild the room around the camera and place the objects in it.

<p align="center">
  <img src="media/real_indoor_hdri_003.jpg" width="860" alt="A computer lab panorama with the office chairs and monitors detected"><br>
  <sub>A computer lab in another building: chairs and monitors detected along the benches, with close-ups rendered from the sphere.</sub>
</p>
<p align="center">
  <img src="media/room_hilo_base.jpg" width="860" alt="Plan view and point cloud of an office from one panorama"><br>
  <sub>An office rebuilt from one panorama, with the detected TV, clock, bin and sign placed in 3D.</sub>
</p>

## How it works

1. The panorama is cut into 36 normal perspective views of 60°, close to the training camera's 58°, plus 18 wider views of 100° for
   big objects close to the camera.
2. Each view is detected, and every box goes back onto the sphere as four corner directions. On the panorama it becomes a curved outline.
3. Duplicates from overlapping views are removed on the sphere. A box cut off by the edge of its view loses to the same object seen whole
   in a neighbouring view.
4. One physical rule: a chair, printer or bin can't sit more than 10° above the horizon. On real panoramas this removes exactly the
   ceiling lights that were read as printers or chairs.

<p align="center"><img src="media/views.jpg" width="760" alt="The perspective views on a panorama"></p>

## A test with known answers

There are no labelled 360° images of these seven classes, so I made some. Each synthetic panorama takes four labelled frames from videos 2
and 6 (never seen by the held-out model) and places them on the sphere the way a 360° camera would see them: random directions, tilted up
to 35°, sometimes across the left/right edge. The true boxes are then known exactly on the sphere.

| Method (100 panoramas, 400 frames) | mAP@0.5 | mAP@0.5:0.95 | seconds per panorama (T4) |
|---|---|---|---|
| original frames, for reference | 0.832 | 0.592 | 0.22 per frame |
| the whole panorama at once | 0.488 | 0.294 | 0.14 |
| tiles cut straight from the panorama | 0.707 | 0.424 | 1.4 |
| **perspective views** | **0.798** | **0.487** | 6.4 |

<p align="center"><img src="media/synthetic_by_position.png" width="700" alt="mAP@0.5 by position on the sphere"></p>

The views keep 96 % of the accuracy on normal photos wherever the object is: 0.82 near the horizon, 0.83 when tilted 24–35°, and 0.85
across the left/right edge, where the whole-panorama approach drops to 0.41. Tiles have the same resolution as the views but stay
distorted, and they lose most on big boxy objects (printers 0.56 vs 0.86).

## Real panoramas

Nine panoramas from Wikimedia Commons, up to 16K wide: offices, a computer lab, a reception, a hallway, a library, a living room and a
church.

<p align="center"><img src="media/real_bexhill_town_council.jpg" width="860" alt="Reception with the armchairs detected"></p>
<p align="center"><img src="media/real_hilo_base.jpg" width="860" alt="Office with the TV, clock, bin and sign detected"></p>

Where things look like the dataset, it works without any 360° training: the chairs and monitors in the lab, the reception's armchairs, the
office's TV, clock and bin. The mistakes are what you'd expect from a model that has seen one building: framed pictures and a shop window
read as screens, a chair back read as a bin, and sofas and lounge chairs missed. See [the other six panoramas](media/real_others.jpg) and
[the counts per panorama](results/real_panorama_summary.csv).

## A room from one panorama

A panorama sees the whole room from one spot, so one depth estimate is enough to rebuild it.

1. Depth Anything V2 (metric indoor, NeurIPS 2024) estimates depth in metres on 62 overlapping 60° views. Using 60° views matters. A
   single image can only judge distance from how big things look, so the views have to look like the photos the model was trained on. My
   first try with six 100° cubemap faces put everything about 2.5 times too far away.
2. Each view is rescaled to agree with its neighbours where they overlap, and all are blended into one depth map. On a synthetic box room
   with ±15 % errors per view, this gets the room right to within 3 cm.
3. Floor and ceiling are the main flat surfaces below and above the camera. That gives the camera height and the ceiling height, which is
   a check on the scale.
4. Each detection is placed with the depth inside its box. Objects on the floor also get a second distance from where their box touches
   the floor.

<p align="center">
  <img src="media/pointcloud_hilo_base_spin.gif" width="420" alt="Rotating point cloud of the office">
  <img src="media/pointcloud_indoor_hdri_003_spin.gif" width="420" alt="Rotating point cloud of the computer lab">
</p>

| | camera height | ceiling | two distance estimates agree within |
|---|---|---|---|
| [office (Hilo)](media/room_hilo_base.jpg) | 1.53 m | 3.49 m | 17 % |
| [reception (Bexhill)](media/room_bexhill_town_council.jpg) | 1.92 m | 3.74 m | 17 % |
| [computer lab](media/room_indoor_hdri_003.jpg) | 2.05 m | 4.47 m | 11 % |

The rooms look like the rooms: the office is a square of about 7 × 7 m with the desk and meeting table in place, the reception shows its
curved counter, the lab its benches along three walls. Nothing was calibrated. The office's numbers are believable; the lab comes out about
25 % too large (its desk monitors end up 1.1–1.5 m high). That is the usual limit of depth from a single image. If you know the tripod
height, pass it (`--room-height`, or `CAM_HEIGHT` in the notebook) and the whole room scales to it.

<p align="center"><img src="media/room_indoor_hdri_003.jpg" width="860" alt="Plan view and point cloud of the computer lab"></p>

Depth from one image struggles with glass, mirrors and far walls seen through doors, and a single panorama can't see behind furniture.
Several panoramas per property, aligned to each other, would fill those gaps.

## Run it

```bash
indoorvision panorama pano.jpg --out outputs/panorama           # curved boxes, close-ups, JSON
indoorvision panorama pano.jpg --room --room-height 1.6         # plus depth map, plan, point cloud and object table
```

```python
from indoorvision.panorama import detect_panorama, load_panorama, to_full_sphere
from indoorvision import pano_depth

dets = detect_panorama("task_detection/weights/yolov12s_960_final.pt", "pano.jpg", out_dir="out")
pano, _ = to_full_sphere(load_panorama("pano.jpg"))
room = pano_depth.reconstruct(pano, dets)
```

The notebook [`indoor_360_panoramas.ipynb`](indoor_360_panoramas.ipynb) runs everything in about 25 minutes on a T4.

## Next steps

- Boxes drawn on views of real panoramas map straight back to the sphere, so labelling a few panoramas from the target buildings is cheap,
  and it would fix most of the mistakes above.
- Aligning neighbouring panoramas would give a whole floor, and place wall-mounted objects by triangulation.
- Room-layout networks for panoramas (HorizonNet, LGT-Net) find the wall corners directly; the 3D object positions drop straight into
  that layout.

## Files

| | |
|---|---|
| [`indoor_360_panoramas.ipynb`](indoor_360_panoramas.ipynb) | the notebook, with outputs |
| [`media/`](media/) | detections, depth maps, plans, point clouds, benchmark figures |
| [`results/`](results/) | benchmark tables, counts per panorama, room geometry, objects in 3D, point clouds (`.ply`, `.html`) |

## Credits

All panoramas are from Wikimedia Commons; each file page lists its author and licence:
[Indoor HDRI 003](https://commons.wikimedia.org/wiki/File:Indoor_HDRI_003_16K.jpg) (computer lab),
[Indoor HDRI 001](https://commons.wikimedia.org/wiki/File:IndoorHDRI001_16K-TONEMAPPED.jpg) (living room),
[Hilo Base Facility director's office](https://commons.wikimedia.org/wiki/File:Hilo_Base_Facility_Director_Office_360_Panorama_(2022_03_29_Hilo_360_Director_Office-CC).jpg),
[Gemini South office](https://commons.wikimedia.org/wiki/File:Gemini_South_Office_360_Panorama_(2022_04_07_Pano360_GeminiS_Office-CC).jpg),
[Bexhill Town Council office](https://commons.wikimedia.org/wiki/File:Bexhill_Town_Council_office,_Western_Road,_Bexhill_(360_panorama).jpg),
[ALMA Santiago office](https://commons.wikimedia.org/wiki/File:ALMA_Santiago_Central_Office_building_(hallways-offices-pano).jpg),
[Estonian University of Life Sciences](https://commons.wikimedia.org/wiki/File:360%C2%B0_panoramas_Estonian_University_of_Life_Sciences,_International_Office.jpg),
[Gustav Landauer Bibliothek](https://commons.wikimedia.org/wiki/File:Gustav_Landauer_Bibliothek_Witten_Panorama.jpg),
[Dijon Notre-Dame](https://commons.wikimedia.org/wiki/File:Dijon_Notre-Dame.jpg), and as the benchmark background
[Linia 23](https://commons.wikimedia.org/wiki/File:10-11_Linia_23_2016-06_1465213772.jpg). Only downscaled figures are included here.
