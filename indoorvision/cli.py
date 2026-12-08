"""Command line: `indoorvision <command> --help` for the options of each command."""

from __future__ import annotations

import argparse, json, os, sys

from .constants import default_weights


def _frames(a):
    from .data import find_root, list_frames, load_sequence

    if a.sequence:
        root = find_root(a.data) if a.data else None
        if not root:
            sys.exit("--sequence needs --data pointing at the dataset (run `indoorvision download` first)")
        return load_sequence(root, a.sequence)[0], f"video {a.sequence}"
    if not a.frames:
        sys.exit("give --frames <folder or glob> or --sequence <1-6> --data <dataset folder>")
    frames = list_frames(a.frames)
    if not frames:
        sys.exit(f"no frames found at {a.frames}")
    return frames, os.path.basename(os.path.normpath(a.frames))


def cmd_download(a):
    from .data import download_dataset

    print("dataset root:", download_dataset(a.out))


def cmd_prepare(a):
    from .data import download_dataset, prepare

    print("data.yaml:", prepare(download_dataset(a.data), a.out, a.split, a.oversample, a.seed, a.split_file))


def cmd_train(a):
    from .train import train

    print(
        "best weights:",
        train(a.data_yaml, a.model, a.imgsz, a.epochs, a.patience, a.batch, a.device, a.project, a.name),
    )


def cmd_evaluate(a):
    from .evaluate import evaluate

    T = evaluate(a.weights or default_weights(), a.data_yaml, a.split, a.imgsz, a.device)
    print(T.to_string())
    if a.csv:
        T.to_csv(a.csv)


def cmd_detect(a):
    from .data import list_frames
    from .detect import detect

    if not os.path.isfile(a.source) and not list_frames(a.source):
        sys.exit(f"no images found at {a.source}")
    out = detect(a.weights or default_weights(), a.source, a.out, a.conf, a.imgsz, a.device)
    print(f"{sum(len(v) for v in out.values())} detections in {len(out)} images/frames -> {a.out}")


def _inventory(a, frames):
    from ultralytics import YOLO
    from .inventory import build_inventory

    model = YOLO(a.weights or default_weights())
    return model, build_inventory(frames, model=model, device=a.device)


def cmd_inventory(a):
    from .inventory import gallery, render_video, summary, to_records

    frames, title = _frames(a)
    os.makedirs(a.out, exist_ok=True)
    _, items = _inventory(a, frames)
    json.dump(to_records(items), open(f"{a.out}/inventory.json", "w"), indent=1)
    gallery(items, frames, f"{a.out}/inventory_gallery.jpg", f"Inventory of {title}: {len(items)} items")
    print(f"{title}: {len(items)} items", summary(items))
    if a.video:
        print("video:", render_video(items, frames, f"{a.out}/inventory_video.mp4", title=title))


def cmd_map(a):
    from . import mapping3d as m3

    frames, title = _frames(a)
    os.makedirs(a.out, exist_ok=True)
    _, items = _inventory(a, frames)
    npz = a.npz or m3.reconstruct(frames, f"{a.out}/vggt.npz", a.stride)
    if not npz:
        sys.exit("reconstruction failed (out of GPU memory even with fewer frames)")
    M = m3.build_map(npz, items, frames, a.cam_height, a.merge_m)
    q = M["quality"]
    json.dump(q, open(f"{a.out}/map_quality.json", "w"), indent=1)
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in q.items()}))
    m3.plan(
        M,
        title=f"{title}: plan view" + ("" if q["looks_reliable"] else " — FAILED THE QUALITY CHECKS"),
        path=f"{a.out}/plan.png",
    )
    T = m3.object_table(M)
    T.to_csv(f"{a.out}/objects.csv")
    print(T.round(2).to_string())
    if not q["looks_reliable"] and not a.force:
        print(
            "the reconstruction failed the quality checks: plan and table written, point cloud and video skipped (use --force)"
        )
        return
    xyz, rgb = m3.coloured_points(M)
    m3.write_ply(f"{a.out}/pointcloud.ply", xyz, rgb)
    m3.plot_pointcloud(xyz, rgb, T, f"{a.out}/pointcloud.jpg")
    try:
        m3.pointcloud_html(xyz, rgb, T, f"{a.out}/pointcloud.html")
    except ImportError:
        pass
    if a.video:
        print("video:", m3.render_map_video(M, f"{a.out}/map_video.mp4", title=title))
    print("outputs in", a.out)


def cmd_panorama(a):
    from ultralytics import YOLO
    from .data import list_frames
    from .panorama import detect_panorama, place

    model = YOLO(a.weights or default_weights())
    paths = [a.image] if os.path.isfile(a.image) else list_frames(a.image)
    if not paths:
        sys.exit(f"no panoramas found at {a.image}")
    for p in paths:
        dets = detect_panorama(model, p, a.out, a.conf, a.cam_height, a.device)
        print(os.path.basename(p), [f"{r['cls']} {r['score']:.2f}" for r in (place(d) for d in dets)])
        if a.room:
            import pandas as pd
            from . import pano_depth as pdp
            from .mapping3d import write_ply
            from .panorama import load_panorama, to_full_sphere

            pano, _ = to_full_sphere(load_panorama(p))
            R = pdp.reconstruct(pano, dets, device=a.device, cam_height=a.room_height)
            n = os.path.splitext(os.path.basename(p))[0]
            pdp.depth_figure(pano, R["dist"], f"{a.out}/{n}_depth.jpg")
            pdp.plan_figure(R["xyz"], R["geo"], R["objects"], f"{a.out}/{n}_plan.png")
            write_ply(f"{a.out}/{n}_pointcloud.ply", R["xyz"], R["rgb"])
            pd.DataFrame(R["objects"]).round(2).to_csv(f"{a.out}/{n}_objects.csv")
            print(
                f"  room: camera {R['geo']['camera_height_m']:.2f} m above the floor, ceiling {R['geo']['ceiling_height_m']:.2f} m"
            )
    print("outputs in", a.out)


def main(argv=None):
    P = argparse.ArgumentParser(
        "indoorvision", description="Indoor object detection, walkthrough inventory and 3D map, 360° panoramas"
    )
    S = P.add_subparsers(dest="cmd", required=True)

    def common(p, weights=True):
        if weights:
            p.add_argument("--weights", help="model weights (default: task_detection/weights/yolov12s_960_final.pt)")
        p.add_argument("--device", default=None, help="0, 0,1 or cpu (default: GPU if available)")

    p = S.add_parser("download", help="download the dataset from Zenodo and verify its checksum")
    p.add_argument("--out", default="data")
    p.set_defaults(f=cmd_download)

    p = S.add_parser("prepare", help="split and write a YOLO dataset (rare classes oversampled)")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="yolo_dataset")
    p.add_argument(
        "--split",
        choices=["stratified", "sequence"],
        default="stratified",
        help="stratified 80/10/10, or held-out videos (train 1,3,4,5 / val 6 / test 2)",
    )
    p.add_argument("--split-file", help="reuse a saved split.json, e.g. task_detection/results/split.json")
    p.add_argument("--oversample", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(f=cmd_prepare)

    p = S.add_parser("train", help="train with the final recipe")
    p.add_argument("data_yaml")
    p.add_argument("--model", default="yolo12s.pt")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--batch", default="auto")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="yolov12s_960")
    common(p, False)
    p.set_defaults(f=cmd_train)

    p = S.add_parser("evaluate", help="per-class and whole-set metrics")
    p.add_argument("data_yaml")
    p.add_argument("--split", default="val")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--csv")
    common(p)
    p.set_defaults(f=cmd_evaluate)

    p = S.add_parser("detect", help="detect objects in an image, a folder, a glob or a video file")
    p.add_argument("source")
    p.add_argument("--out", default="outputs/detections")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=960)
    common(p)
    p.set_defaults(f=cmd_detect)

    for name, fn, hlp in [
        ("inventory", cmd_inventory, "count each object of a walkthrough once"),
        (
            "map",
            cmd_map,
            "inventory + 3D object map, plan view, point cloud (needs VGGT and a GPU unless --npz is given)",
        ),
    ]:
        p = S.add_parser(name, help=hlp)
        p.add_argument("--frames", help="folder or glob of the walkthrough frames, in order")
        p.add_argument("--sequence", type=int, help="or a video of the dataset (1-6) ...")
        p.add_argument("--data", default="data", help="... in this dataset folder")
        p.add_argument("--out", default=f"outputs/{name}")
        p.add_argument("--video", action="store_true", help="also render an MP4")
        if name == "map":
            p.add_argument("--npz", help="saved VGGT reconstruction (skips VGGT)")
            p.add_argument("--stride", type=int, default=2)
            p.add_argument("--cam-height", type=float, default=1.5)
            p.add_argument("--merge-m", type=float, default=0.75)
            p.add_argument(
                "--force", action="store_true", help="write the point cloud and video even if the quality checks fail"
            )
        common(p)
        p.set_defaults(f=fn)

    p = S.add_parser("panorama", help="detect objects in 360° equirectangular panoramas")
    p.add_argument("image", help="a panorama or a folder of them")
    p.add_argument("--out", default="outputs/panorama")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--cam-height", type=float, default=1.5)
    p.add_argument(
        "--room",
        action="store_true",
        help="also metric depth, point cloud and plan (Depth Anything V2; needs transformers)",
    )
    p.add_argument(
        "--room-height",
        type=float,
        default=None,
        help="known camera height (m) to fix the room's scale; default: the depth model's own scale",
    )
    common(p)
    p.set_defaults(f=cmd_panorama)

    a = P.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
