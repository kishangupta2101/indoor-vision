"""Training with the recipe used for the final model."""

from __future__ import annotations

import os

import torch

RECIPE = dict(model="yolo12s.pt", imgsz=960, epochs=120, patience=40, seed=42, nbs=64)


def auto_batch(model: str, imgsz: int, frac: float = 0.75, candidates=(32, 24, 16, 12, 8, 6, 4, 2, 1)) -> int:
    """Largest per-GPU batch whose forward+backward stays under `frac` of GPU memory (measured, not guessed)."""
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        return 4
    m = YOLO(model).model.cuda().train()
    for p in m.parameters():
        p.requires_grad_(True)
    total = torch.cuda.get_device_properties(0).total_memory

    def flat(o):
        if torch.is_tensor(o):
            return [o]
        if isinstance(o, dict):
            o = list(o.values())
        return [t for x in o for t in flat(x)] if isinstance(o, (list, tuple)) else []

    for bs in candidates:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            x = torch.randn(bs, 3, imgsz, imgsz, device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = sum(t.float().mean() for t in flat(m(x)))
            loss.backward()
            if torch.cuda.max_memory_allocated() < frac * total:
                del m
                torch.cuda.empty_cache()
                return bs
        except torch.OutOfMemoryError:
            pass
        m.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    return 1


def train(
    data_yaml: str,
    model: str = RECIPE["model"],
    imgsz: int = RECIPE["imgsz"],
    epochs: int = RECIPE["epochs"],
    patience: int = RECIPE["patience"],
    batch: int | str = "auto",
    device=None,
    project: str = "runs",
    name: str = "yolov12s_960",
    workers: int = 4,
    **kw,
) -> str:
    """Train (or resume an interrupted run) and return the path of best.pt.
    With several GPUs, pass device="0,1": Ultralytics runs DDP and gradients accumulate to a nominal batch of 64,
    so the result does not depend on the number of GPUs."""
    from ultralytics import YOLO

    n_gpu = torch.cuda.device_count()
    if device is None:
        device = ",".join(map(str, range(n_gpu))) if n_gpu > 1 else (0 if n_gpu else "cpu")
    if batch == "auto":
        batch = auto_batch(model, imgsz) * max(1, n_gpu if isinstance(device, str) and "," in device else 1)
    last = os.path.join(project, name, "weights", "last.pt")
    if os.path.exists(last):
        YOLO(last).train(resume=True, device=device, batch=batch, workers=workers)
    else:
        YOLO(model).train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            seed=RECIPE["seed"],
            deterministic=True,
            device=device,
            workers=workers,
            project=project,
            name=name,
            exist_ok=True,
            **kw,
        )
    return os.path.join(project, name, "weights", "best.pt")
