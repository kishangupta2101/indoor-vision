"""Depth, point cloud and plan view from a single 360° panorama.

Depth Anything V2 (metric indoor) runs on 62 overlapping 60° views. 60° because that is roughly the field of view it was trained
on; wider views make everything look smaller and therefore farther away. The views are scaled to agree where they overlap and
stitched into one distance map. Floor and ceiling are the dominant horizontal planes below and above the camera.

Coordinates: x right, y down, z forward, in metres. Heights are measured up from the floor.
"""

from __future__ import annotations

import cv2
import numpy as np

from .constants import CLASSES, COLORS, MARKERS
from .panorama import FLOOR_CLASSES, dir_from_lonlat, intr, lonlat_from_dir, lonlat_from_px, px_from_lonlat, rot, view

FACES = [(y, p) for p in (-60, -30, 0, 30, 60) for y in range(-180, 180, 30)] + [
    (0, 90),
    (0, -90),
]  # (yaw, pitch), 62 views
FACE_FOV, FACE_SIZE = 60, 518
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"


# Per-face depth
def render_faces(pano, size=FACE_SIZE, fov=FACE_FOV):
    return [view(pano, y, p, fov, size, size) for y, p in FACES]


_MODEL = {}


def face_depths(faces, model_id=DEPTH_MODEL, device=None):
    """Metric z-depth (metres) for each face with Depth Anything V2 (Hugging Face transformers)."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    if model_id not in _MODEL:
        _MODEL[model_id] = (
            AutoImageProcessor.from_pretrained(model_id),
            AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval(),
        )
    proc, model = _MODEL[model_id]
    out = []
    for f in faces:
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            pred = model(**proc(images=im, return_tensors="pt").to(device)).predicted_depth
        d = torch.nn.functional.interpolate(pred[:, None], size=f.shape[:2], mode="bicubic", align_corners=False)[0, 0]
        out.append(d.clamp(min=0.05).cpu().numpy().astype(np.float32))
    return out


# Stitching
def _face_lookup(D, yaw, pitch, fov=FACE_FOV):
    """For every direction in D (..., 3): pixel coordinates in the face, the ray's z in face coordinates, and validity."""
    n = FACE_SIZE
    K = intr(n, n, fov)
    c = D @ rot(yaw, pitch)  # world -> face camera
    z = c[..., 2]
    ok = z > 1e-3
    u = np.where(ok, K[0, 0] * c[..., 0] / np.maximum(z, 1e-3) + K[0, 2], -1)
    v = np.where(ok, K[1, 1] * c[..., 1] / np.maximum(z, 1e-3) + K[1, 2], -1)
    ok &= (u >= 0) & (u <= n - 1) & (v >= 0) & (v <= n - 1)
    return u, v, z, ok


def stitch(depths, width=1024, fov=FACE_FOV, iterations=4):
    """View z-depths -> one equirectangular map of distance along each ray (metres). Each view's scale is refined so that it agrees
    with the blend of all the others in their overlaps; the horizon views keep their average scale (they look like the training
    photos). Returns (distance map, per-view scale factors)."""
    H = width // 2
    lon, lat = lonlat_from_px(*np.meshgrid(np.arange(width) + 0.5, np.arange(H) + 0.5), width, H)
    D = dir_from_lonlat(lon, lat)
    dist, wts = [], []
    for (y, p), dz in zip(FACES, depths):
        u, v, z, ok = _face_lookup(D, y, p, fov)
        r = cv2.remap(dz, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR) / np.maximum(
            z, 1e-3
        )  # z-depth -> distance
        dist.append(np.where(ok, r, np.nan).astype(np.float32))
        wts.append(np.where(ok, z**8, 0).astype(np.float32))  # trust view centres most
    scale = np.ones(len(FACES))
    num_all = sum(np.nan_to_num(d) * w for d, w in zip(dist, wts))
    den_all = sum(wts)
    for _ in range(iterations):
        num_all = sum(np.nan_to_num(d * s) * w for d, s, w in zip(dist, scale, wts))
        new = scale.copy()
        for i in range(len(FACES)):
            den = den_all - wts[i]
            ref = (num_all - np.nan_to_num(dist[i] * scale[i]) * wts[i]) / np.maximum(den, 1e-12)
            m = np.isfinite(dist[i]) & (den > 1e-6) & (wts[i] > 1e-6)
            if m.sum() > 50:
                new[i] = float(np.median(ref[m] / dist[i][m]))
        horizon = [i for i, (_, p) in enumerate(FACES) if p == 0]
        scale = new / np.median(new[horizon])
    num = sum(np.nan_to_num(d * s) * w for d, s, w in zip(dist, scale, wts))
    return (num / np.maximum(den_all, 1e-12)).astype(np.float32), scale


# Geometry
def _plane_mode(values, bin_m=0.02):
    """Height of the dominant horizontal plane: the most common value (2 cm bins, lightly smoothed)."""
    v = values[np.isfinite(values) & (values > 0.2)]
    lo, hi = np.percentile(v, 1) - 0.2, np.percentile(v, 99) + 0.2
    h, e = np.histogram(v, bins=max(10, int((hi - lo) / bin_m)), range=(lo, hi))
    h = np.convolve(h, np.array([1, 2, 3, 2, 1]) / 9, mode="same")  # triangular: smooths without moving the peak
    i = int(np.argmax(h))
    return float((e[i] + e[i + 1]) / 2)


def room_geometry(dist):
    """Camera height above the floor and ceiling height: the dominant horizontal planes seen 15–75° below and above the horizon."""
    H, W = dist.shape
    lon, lat = lonlat_from_px(*np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5), W, H)
    y = dir_from_lonlat(lon, lat)[..., 1] * dist  # y points down
    band = lambda a, b: (np.abs(lat) > np.radians(a)) & (np.abs(lat) < np.radians(b))
    cam_h = _plane_mode(y[band(15, 75) & (lat < 0)])
    up = _plane_mode(-y[band(15, 75) & (lat > 0)])
    return dict(camera_height_m=cam_h, ceiling_height_m=cam_h + up)


def point_cloud(dist, pano, geo, step=1):
    """Coloured points (x, z on the floor plane, h = height above the floor) from the distance map."""
    H, W = dist.shape
    lon, lat = lonlat_from_px(*np.meshgrid(np.arange(0, W, step) + 0.5, np.arange(0, H, step) + 0.5), W, H)
    P = dir_from_lonlat(lon, lat) * dist[::step, ::step, None]
    col = cv2.resize(pano, (W, H), interpolation=cv2.INTER_AREA)[::step, ::step, ::-1]
    xyz = np.stack([P[..., 0], P[..., 2], geo["camera_height_m"] - P[..., 1]], -1).reshape(-1, 3)
    rgb = col.reshape(-1, 3)
    ok = np.isfinite(xyz).all(1) & (xyz[:, 2] > -0.2) & (xyz[:, 2] < geo["ceiling_height_m"] - 0.1)
    return xyz[ok], rgb[ok]


def place_objects(dets, dist, geo):
    """3D position of each detection: median distance over the central half of its box. Objects standing on the floor are
    also placed from where their box meets the floor; the two estimates agreeing is a check on the depth."""
    H, W = dist.shape
    rows = []
    for d in dets:
        C = d["C"]
        ts = np.linspace(0.25, 0.75, 7)
        S = []
        for a in ts:
            for b in ts:
                q = (1 - b) * ((1 - a) * C[0] + a * C[1]) + b * ((1 - a) * C[3] + a * C[2])
                S.append(q / np.linalg.norm(q))
        S = np.array(S)
        lon, lat = lonlat_from_dir(S)
        x, y = px_from_lonlat(lon, lat, W, H)
        r = float(np.nanmedian(dist[np.clip(y.astype(int), 0, H - 1), np.clip(x.astype(int), 0, W - 1)]))
        c = C.mean(0)
        c /= np.linalg.norm(c)
        P = c * r
        row = dict(
            cls=CLASSES[d["cls"]],
            score=round(d["score"], 2),
            x_m=float(P[0]),
            y_m=float(P[2]),
            height_m=float(geo["camera_height_m"] - P[1]),
            distance_m=float(np.hypot(P[0], P[2])),
            floor_distance_m=np.nan,
        )
        if row["cls"] in FLOOR_CLASSES:
            b = C[2] + C[3]
            b /= np.linalg.norm(b)
            if b[1] > 0.05:
                row["floor_distance_m"] = float(geo["camera_height_m"] / b[1] * np.hypot(b[0], b[2]))
        rows.append(row)
    return rows


# Figures
def depth_figure(pano, dist, path, vmax=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(16, 4.2))
    ax[0].imshow(cv2.resize(pano, (dist.shape[1], dist.shape[0]))[..., ::-1])
    ax[0].set_title("panorama")
    ax[0].axis("off")
    im = ax[1].imshow(dist, cmap="turbo", vmin=0, vmax=vmax or np.nanpercentile(dist, 98))
    ax[1].set_title("distance from the camera (m)")
    ax[1].axis("off")
    plt.colorbar(im, ax=ax[1], fraction=0.025)
    plt.tight_layout()
    plt.savefig(path, dpi=80, bbox_inches="tight", pil_kwargs={"quality": 82})
    plt.close(fig)
    return path


def plan_figure(xyz, geo, objects, path, title="", extent=None):
    """Top view: grey = walls and furniture (points between 0.2 m and the ceiling minus 0.2 m), the camera at the centre,
    objects as markers (number = row in the object table)."""
    import matplotlib.patheffects as pe, matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    m = (xyz[:, 2] > 0.2) & (xyz[:, 2] < geo["ceiling_height_m"] - 0.2)
    Q = xyz[m, :2]
    lo, hi = np.percentile(Q, 1, 0) - 0.5, np.percentile(Q, 99, 0) + 0.5
    if extent:
        lo, hi = np.maximum(lo, -extent), np.minimum(hi, extent)
    Hh, *_ = np.histogram2d(
        Q[:, 0],
        Q[:, 1],
        bins=[max(10, int((hi[0] - lo[0]) / 0.04)), max(10, int((hi[1] - lo[1]) / 0.04))],
        range=[[lo[0], hi[0]], [lo[1], hi[1]]],
    )
    fig, ax = plt.subplots(figsize=(9, 9 * (hi[1] - lo[1]) / (hi[0] - lo[0]) + 0.8))
    ax.imshow(
        np.log1p(Hh.T),
        origin="lower",
        extent=[lo[0], hi[0], lo[1], hi[1]],
        cmap="Greys",
        vmax=np.log1p(np.percentile(Hh[Hh > 0], 98)),
    )
    ax.scatter(0, 0, s=140, marker="*", c="#08519c", edgecolor="w", zorder=6)
    present = set()
    for i, o in enumerate(objects):
        c = CLASSES.index(o["cls"])
        present.add(c)
        ax.scatter(o["x_m"], o["y_m"], marker=MARKERS[c], s=110, c=[COLORS[c]], edgecolor="k", zorder=5)
        ax.annotate(
            str(i),
            (o["x_m"], o["y_m"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            weight="bold",
            path_effects=[pe.withStroke(linewidth=3, foreground="w")],
        )
    handles = [
        Line2D(
            [],
            [],
            marker=MARKERS[c],
            ls="",
            markersize=8,
            markerfacecolor=COLORS[c],
            markeredgecolor="k",
            label=CLASSES[c],
        )
        for c in sorted(present)
    ]
    handles.append(
        Line2D([], [], marker="*", ls="", markersize=12, markerfacecolor="#08519c", markeredgecolor="w", label="camera")
    )
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=len(handles), fontsize=9, frameon=False
    )
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xlabel("metres")
    ax.set_ylabel("metres")
    ax.set_title(
        title
        or f"plan view · camera {geo['camera_height_m']:.2f} m above the floor · ceiling {geo['ceiling_height_m']:.2f} m"
    )
    plt.tight_layout()
    plt.savefig(path, dpi=85, bbox_inches="tight")
    plt.close(fig)
    return path


def reconstruct(pano, dets=(), width=1024, model_id=DEPTH_MODEL, device=None, cam_height=None):
    """Everything in one call: views -> metric depth -> stitched distance map -> geometry, point cloud, object positions.
    With cam_height (metres, e.g. a known tripod height) the whole reconstruction is rescaled to it; otherwise the model's
    metric scale is kept and the estimated camera height is the check on it."""
    faces = render_faces(pano)
    depths = face_depths(faces, model_id, device)
    dist, scale = stitch(depths, width)
    geo = room_geometry(dist)
    geo["estimated_camera_height_m"] = geo["camera_height_m"]
    geo["view_scale_spread"] = float(np.percentile(scale, 90) / np.percentile(scale, 10))
    if cam_height:
        k = cam_height / geo["camera_height_m"]
        dist = dist * k
        geo = dict(geo, camera_height_m=cam_height, ceiling_height_m=geo["ceiling_height_m"] * k)
    xyz, rgb = point_cloud(dist, pano, geo)
    return dict(dist=dist, geo=geo, xyz=xyz, rgb=rgb, objects=place_objects(list(dets), dist, geo))
