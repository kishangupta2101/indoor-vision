"""Evaluation: per-class and whole-set metrics with the Ultralytics validator (COCO-style protocol)."""

from __future__ import annotations

import pandas as pd

from .constants import CLASSES


def evaluate(
    weights: str, data_yaml: str, split: str = "val", imgsz: int = 960, device=None, plots: bool = False
) -> pd.DataFrame:
    """P, R, mAP@0.5 and mAP@0.5:0.95 for every class and for the whole split (confidence 0.001, NMS IoU 0.7)."""
    from ultralytics import YOLO

    m = YOLO(weights).val(
        data=data_yaml, split=split, imgsz=imgsz, conf=0.001, iou=0.7, device=device, plots=plots, verbose=False
    )
    rows = {"all (whole set)": dict(P=m.box.mp, R=m.box.mr, mAP50=m.box.map50, mAP50_95=m.box.map)}
    for i, c in enumerate(m.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        rows[CLASSES[int(c)]] = dict(P=p, R=r, mAP50=ap50, mAP50_95=ap)
    return pd.DataFrame(rows).T.round(4)
