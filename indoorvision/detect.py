"""Inference on images, folders, globs or video files: annotated output plus a JSON of all detections."""

from __future__ import annotations

import json, os

import cv2
import numpy as np

from .constants import CLASSES, COLORS_BGR
from .data import list_frames

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def draw(img, boxes, scores, classes, thick=3):
    for b, s, c in zip(boxes.astype(int), scores, classes):
        col = COLORS_BGR[c]
        lab = f"{CLASSES[c]} {s:.2f}"
        org = (b[0], max(22, b[1] - 8))
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, thick)
        cv2.putText(img, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.putText(img, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    return img


def _result(r):
    b = r.boxes
    return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)


def detect(
    weights: str,
    source: str,
    out_dir: str = "detections",
    conf: float = 0.25,
    imgsz: int = 960,
    device=None,
    save_images: bool = True,
) -> dict:
    """Run the detector on `source` and write annotated images (or an annotated video) and detections.json to `out_dir`."""
    from ultralytics import YOLO

    model = YOLO(weights)
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    if source.lower().endswith(VIDEO_EXT):
        cap = cv2.VideoCapture(source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        writer = None
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            xyxy, sc, cl = _result(model.predict(frame, imgsz=imgsz, conf=conf, verbose=False, device=device)[0])
            out[f"frame_{i:06d}"] = [
                dict(cls=CLASSES[c], score=round(float(s), 4), box=[round(float(v), 1) for v in b])
                for b, s, c in zip(xyxy, sc, cl)
            ]
            if save_images:
                if writer is None:
                    writer = cv2.VideoWriter(
                        os.path.join(out_dir, os.path.splitext(os.path.basename(source))[0] + "_detections.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (frame.shape[1], frame.shape[0]),
                    )
                writer.write(draw(frame, xyxy, sc, cl))
            i += 1
        cap.release()
        if writer is not None:
            writer.release()
    else:
        paths = [source] if os.path.isfile(source) else list_frames(source)
        for p in paths:
            r = model.predict(p, imgsz=imgsz, conf=conf, verbose=False, device=device)[0]
            xyxy, sc, cl = _result(r)
            out[os.path.basename(p)] = [
                dict(cls=CLASSES[c], score=round(float(s), 4), box=[round(float(v), 1) for v in b])
                for b, s, c in zip(xyxy, sc, cl)
            ]
            if save_images:
                cv2.imwrite(os.path.join(out_dir, os.path.basename(p)), draw(cv2.imread(p), xyxy, sc, cl))
    with open(os.path.join(out_dir, "detections.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out
