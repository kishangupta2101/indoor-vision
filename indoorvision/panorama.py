"""Object detection in 360° equirectangular panoramas with a detector trained on ordinary photos.

The panorama is cut into perspective views, each view is detected, and the boxes go back onto the sphere, where duplicates
from overlapping views are removed. A box on the sphere is kept as its 4 corner directions (its edges are great circles).

Conventions: x right, y down, z forward; longitude in [-pi, pi) from left to right, latitude from +pi/2 (up) to -pi/2 (down).
"""

from __future__ import annotations

import json, os

import cv2
import numpy as np

from .constants import CLASSES, COLORS_BGR


def dir_from_lonlat(lon, lat):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)


def lonlat_from_dir(d):
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return np.arctan2(d[..., 0], d[..., 2]), np.arcsin(np.clip(-d[..., 1], -1, 1))


def rot(yaw, pitch):
    """camera-to-world rotation for a camera turned by yaw (right +) and pitch (up +), degrees."""
    y, p = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Ry @ Rx


def intr(w, h, hfov):
    f = (w / 2) / np.tan(np.radians(hfov) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def px_from_lonlat(lon, lat, W, H):
    return (lon / (2 * np.pi) + 0.5) * W, (0.5 - lat / np.pi) * H


def lonlat_from_px(x, y, W, H):
    return (np.asarray(x) / W - 0.5) * 2 * np.pi, (0.5 - np.asarray(y) / H) * np.pi


def to_full_sphere(img):
    """a 360° strip with a partial vertical field of view, assumed centred on the horizon -> padded 2:1 panorama."""
    H, W = img.shape[:2]
    if W / H <= 2.02:
        return img, 90.0
    pad = (W // 2 - H) // 2
    return cv2.copyMakeBorder(img, pad, W // 2 - H - pad, 0, 0, cv2.BORDER_CONSTANT, value=0), 90.0 * H / (
        W / 2
    )  # (panorama, half the vertical span in degrees)


# Equirect -> perspective view
def view(pano, yaw, pitch, hfov=60, w=1280, h=720):
    H, W = pano.shape[:2]
    K = intr(w, h, hfov)
    R = rot(yaw, pitch)
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    r = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ R.T
    lon, lat = lonlat_from_dir(r)
    x, y = px_from_lonlat(lon, lat, W, H)
    return cv2.remap(
        pano, (x - 0.5).astype(np.float32), (y - 0.5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    )


# Perspective frame -> equirect (synthetic panoramas)
def paste(pano, img, yaw, pitch, hfov, idmap=None, idx=1):
    H, W = pano.shape[:2]
    h, w = img.shape[:2]
    K = intr(w, h, hfov)
    R = rot(yaw, pitch)
    # only the equirect window that can contain the frame
    half = np.degrees(np.arctan(np.hypot(w, h) / 2 / K[0, 0])) + 1
    la0, la1 = max(-90, pitch - half), min(90, pitch + half)
    y0, y1 = int(max(0, (0.5 - la1 / 180) * H)), int(min(H, (0.5 - la0 / 180) * H + 1))
    xs = np.arange(W) + 0.5
    ys = np.arange(y0, y1) + 0.5
    lon, lat = lonlat_from_px(*np.meshgrid(xs, ys), W, H)
    d = dir_from_lonlat(lon, lat) @ R
    ok = d[..., 2] > 1e-3
    u = np.where(ok, K[0, 0] * d[..., 0] / np.maximum(d[..., 2], 1e-3) + K[0, 2], -1)
    v = np.where(ok, K[1, 1] * d[..., 1] / np.maximum(d[..., 2], 1e-3) + K[1, 2], -1)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    warped = cv2.remap(img, (u - 0.5).astype(np.float32), (v - 0.5).astype(np.float32), cv2.INTER_LINEAR)
    sub = pano[y0:y1]
    sub[inside] = warped[inside]
    if idmap is not None:
        idmap[y0:y1][inside] = idx
    return pano


# Spherical boxes: a box in a perspective view = 4 corner directions joined by great circles
def box_corners(box, yaw, pitch, hfov, w, h):
    K = intr(w, h, hfov)
    R = rot(yaw, pitch)
    x0, y0, x1, y1 = box
    p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    r = np.c_[(p[:, 0] - K[0, 2]) / K[0, 0], (p[:, 1] - K[1, 2]) / K[1, 1], np.ones(4)] @ R.T
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def great_arc(a, b, n=24):
    om = np.arccos(np.clip(a @ b, -1, 1))
    if om < 1e-9:
        return np.repeat(a[None], n, 0)
    t = np.linspace(0, 1, n)[:, None]
    return (np.sin((1 - t) * om) * a + np.sin(t * om) * b) / np.sin(om)


def sbox_outline(C, n=24):
    """outline points (unit vectors) of a spherical box given by 4 corners (great-circle edges)."""
    return np.concatenate([great_arc(C[i], C[(i + 1) % 4], n) for i in range(4)])


def ebox_outline(box, W, H, n=24):
    """outline of an axis-aligned box drawn directly on the equirect image (edges: 2 meridians, 2 parallels)."""
    x0, y0, x1, y1 = box
    t = np.linspace(0, 1, n)
    xs = np.r_[x0 + (x1 - x0) * t, np.full(n, x1), x1 - (x1 - x0) * t, np.full(n, x0)]
    ys = np.r_[np.full(n, y0), y0 + (y1 - y0) * t, np.full(n, y1), y1 - (y1 - y0) * t]
    return dir_from_lonlat(*lonlat_from_px(xs, ys, W, H))


def _tangent(c):
    c = c / np.linalg.norm(c)
    a = np.array([0, -1.0, 0]) if abs(c[1]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(a, c)
    e1 /= np.linalg.norm(e1)
    return c, e1, np.cross(c, e1)


def gnomonic(P, c):
    c, e1, e2 = _tangent(c)
    z = P @ c
    return np.c_[(P @ e1) / np.maximum(z, 1e-6), (P @ e2) / np.maximum(z, 1e-6)], z


def sph_iou(A, B, res=160, mode="iou"):
    """IoU of two spherical regions given as outline point sets, by rasterising them on the tangent plane at their joint centre."""
    c = A.mean(0) + B.mean(0)
    pa, za = gnomonic(A, c)
    pb, zb = gnomonic(B, c)
    if (za <= 0.05).any() or (zb <= 0.05).any():
        return 0.0
    lo = np.minimum(pa.min(0), pb.min(0))
    hi = np.maximum(pa.max(0), pb.max(0))
    if (np.minimum(pa.max(0), pb.max(0)) <= np.maximum(pa.min(0), pb.min(0))).any():
        return 0.0
    s = (res - 1) / max(hi - lo)
    ma = np.zeros((res, res), np.uint8)
    mb = np.zeros_like(ma)
    cv2.fillPoly(ma, [np.round((pa - lo) * s * 8).astype(np.int32)], 1, shift=3)
    cv2.fillPoly(mb, [np.round((pb - lo) * s * 8).astype(np.int32)], 1, shift=3)
    i = np.logical_and(ma, mb).sum()
    if mode == "iomin":
        return i / max(1, min(ma.sum(), mb.sum()))
    return i / max(1, np.logical_or(ma, mb).sum())


def plane_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


# The projection pipeline
def view_grid(hfov=60, yaw_step=30, pitches=(-36, 0, 36)):
    return [(y, p) for p in pitches for y in np.arange(-180, 180, yaw_step)]


def detect_pano(
    model,
    pano,
    views,
    hfov=60,
    w=1280,
    h=720,
    conf=0.25,
    imgsz=960,
    device=None,
    batch=12,
    edge=6,
    iou_thr=0.5,
    lat_limit=90,
):
    """detect in perspective views, map to the sphere, spherical NMS. Returns list of dicts(cls, score, C(4x3), outline, cut).
    lat_limit: for a strip panorama padded to a full sphere, detections centred outside the real image band are dropped.
    """
    dets = []
    for i in range(0, len(views), batch):
        vb = views[i : i + batch]
        ims = [view(pano, y, p, hfov, w, h) for y, p in vb]
        for (y, p), r in zip(vb, model.predict(ims, imgsz=imgsz, conf=conf, verbose=False, device=device)):
            b = r.boxes
            for bx, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
                cut = bx[0] < edge or bx[1] < edge or bx[2] > w - edge or bx[3] > h - edge
                C = box_corners(bx, y, p, hfov, w, h)
                if abs(np.degrees(lonlat_from_dir(C.mean(0))[1])) > lat_limit:
                    continue
                dets.append(
                    dict(cls=int(c), score=float(s), C=C, outline=sbox_outline(C, 12), cut=bool(cut), view=(y, p))
                )
    return sph_nms(dets, iou_thr)


def sph_nms(dets, iou_thr=0.5, iomin_thr=0.6):
    order = sorted(
        dets, key=lambda d: (d["cut"], -d["score"])
    )  # boxes fully inside a view win over boxes cut by the view edge
    keep = []
    for d in order:
        ctr = d["C"].mean(0)
        ctr /= np.linalg.norm(ctr)
        dup = False
        for k in keep:
            if k["cls"] != d["cls"]:
                continue
            kc = k["C"].mean(0)
            kc /= np.linalg.norm(kc)
            if kc @ ctr < np.cos(np.radians(60)):
                continue
            if sph_iou(k["outline"], d["outline"]) > iou_thr or (
                d["cut"] and sph_iou(k["outline"], d["outline"], mode="iomin") > iomin_thr
            ):
                dup = True
                k["score"] = max(k["score"], d["score"])
                break
        if not dup:
            keep.append(d)
    return keep


def detect_direct(model, pano, imgsz=1920, conf=0.25, device=None):
    H, W = pano.shape[:2]
    r = model.predict(pano, imgsz=imgsz, conf=conf, verbose=False, device=device)[0].boxes
    return [
        dict(cls=int(c), score=float(s), box=bx, outline=ebox_outline(bx, W, H, 12))
        for bx, s, c in zip(r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy().astype(int))
    ]


# Drawing
def draw_outline(img, P, color, thick=3):
    H, W = img.shape[:2]
    lon, lat = lonlat_from_dir(P)
    x, y = px_from_lonlat(lon, lat, W, H)
    pts = np.c_[x, y]
    jumps = np.where(np.abs(np.diff(x)) > W / 2)[0] + 1
    for seg in np.split(pts, jumps):
        if len(seg) > 1:
            cv2.polylines(img, [np.round(seg).astype(np.int32)], False, color, thick, cv2.LINE_AA)
    return img


# Evaluation (VOC-style all-point AP)
def average_precision(preds, gts, iou_fn, n_cls, thr=0.5):
    """preds: list of (img_id, cls, score, region); gts: list of (img_id, cls, region)."""
    aps = {}
    for c in range(n_cls):
        G = [g for g in gts if g[1] == c]
        if not G:
            continue
        byimg = {}
        for j, g in enumerate(G):
            byimg.setdefault(g[0], []).append(j)
        used = np.zeros(len(G), bool)
        P = sorted([p for p in preds if p[1] == c], key=lambda p: -p[2])
        tp = []
        for img, _, s, r in P:
            best, bj = 0, -1
            for j in byimg.get(img, []):
                v = iou_fn(r, G[j][2])
                if v > best:
                    best, bj = v, j
            if best >= thr and not used[bj]:
                used[bj] = True
                tp.append(1)
            else:
                tp.append(0)
        tp = np.array(tp, float)
        fp = 1 - tp
        rec = np.cumsum(tp) / len(G) if len(tp) else np.array([0.0])
        prec = np.cumsum(tp) / np.maximum(1, np.cumsum(tp) + np.cumsum(fp)) if len(tp) else np.array([0.0])
        mrec = np.r_[0, rec, 1]
        mpre = np.r_[0, prec, 0]
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        i = np.where(mrec[1:] != mrec[:-1])[0]
        aps[c] = float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))
    return aps


def detect_tiled(model, pano, tile=(960, 540), step=(640, 360), lat_max=62, conf=0.25, device=None, batch=12, edge=6):
    """baseline: tiles cut straight from the equirect image (same pixel density as the views, but no undistortion)."""
    H, W = pano.shape[:2]
    tw, th = tile
    y_lo = int((0.5 - lat_max / 180) * H)
    y_hi = int((0.5 + lat_max / 180) * H)
    ys = list(range(y_lo, max(y_lo + 1, y_hi - th + 1), step[1]))
    ys[-1] = min(ys[-1], H - th)
    if ys[-1] + th < y_hi:
        ys.append(y_hi - th)
    tiles = [(x, y) for y in ys for x in range(0, W, step[0])]
    dets = []
    for i in range(0, len(tiles), batch):
        tb = tiles[i : i + batch]
        ims = [np.take(pano[y : y + th], np.arange(x, x + tw), axis=1, mode="wrap") for x, y in tb]
        for (x, y), r in zip(tb, model.predict(ims, imgsz=max(tile), conf=conf, verbose=False, device=device)):
            b = r.boxes
            for bx, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
                cut = bx[0] < edge or bx[1] < edge or bx[2] > tw - edge or bx[3] > th - edge
                g = bx + [x, y, x, y]
                o = ebox_outline(g, W, H, 12)
                dets.append(dict(cls=int(c), score=float(s), C=o, outline=o, cut=bool(cut), box=g))
    return sph_nms(dets)


RINGS = [
    (60, 30, (-36, 0, 36)),  # 36 views like the training camera
    (100, 60, (-35, 0, 35)),
]  # 18 wide views, for objects too big to fit whole in one narrow view


def detect_rings(model, pano, rings=RINGS, conf=0.25, device=None, lat_limit=90, **kw):
    dets = []
    for hfov, step, pitches in rings:
        dets += detect_pano(
            model,
            pano,
            view_grid(hfov, step, pitches),
            hfov,
            conf=conf,
            device=device,
            lat_limit=lat_limit,
            iou_thr=1.1,
            **kw,
        )
    return sph_nms(dets)


# Loading, plausibility, floor placement and the end-to-end call
FLOOR_CLASSES = {"chair", "printer", "trashbin"}


def download_commons(filename, out_dir="panoramas", width=8192):
    """Download a panorama from Wikimedia Commons by its file name (scaled to `width` pixels) and return the local path."""
    import urllib.parse
    import urllib.request

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename.replace(" ", "_"))
    if not os.path.exists(path):
        url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{urllib.parse.quote(filename)}?width={width}"
        req = urllib.request.Request(url, headers={"User-Agent": "indoorvision/1.0 (research demo)"})
        with urllib.request.urlopen(req) as r, open(path, "wb") as f:
            f.write(r.read())
    return path


def load_panorama(path, max_width=8192):
    """Read a panorama, halving it while it is wider than max_width (JPEG draft mode: a 16K panorama never sits in memory
    at full size). Returns a BGR array."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path)
    if im.width > max_width:
        im.draft("RGB", (im.width // 2, im.height // 2))
    im = im.convert("RGB")
    if im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def angular_size(d):
    """Diagonal of a spherical box, degrees."""
    return float(np.degrees(np.arccos(np.clip(d["C"][0] @ d["C"][2], -1, 1))))


def plausible(d, max_floor_elevation=10.0, max_size=80.0):
    """Physical sanity for a level panorama: things that stand on the floor (chair, printer, bin) can't be centred well above
    the horizon, i.e. in the ceiling, and no single object spans most of the view. Removes ceiling lights read as printers.
    """
    elev = float(np.degrees(lonlat_from_dir(d["C"].mean(0))[1]))
    if CLASSES[d["cls"]] in FLOOR_CLASSES and elev > max_floor_elevation:
        return False
    return angular_size(d) <= max_size


def place(d, cam_height=1.5):
    """Bearing and elevation of a detection; for floor-standing classes also its floor position, from where the bottom
    of the box meets the floor (panorama taken level, camera cam_height metres above the floor)."""
    lon, lat = lonlat_from_dir(d["C"].mean(0))
    row = dict(
        cls=CLASSES[d["cls"]],
        score=round(d["score"], 3),
        bearing_deg=round(float(np.degrees(lon)), 1),
        elevation_deg=round(float(np.degrees(lat)), 1),
        floor_x_m=None,
        floor_y_m=None,
        distance_m=None,
    )
    if CLASSES[d["cls"]] in FLOOR_CLASSES:
        b = d["C"][2] + d["C"][3]
        b /= np.linalg.norm(b)  # middle of the bottom edge
        if b[1] > 0.05:  # below the horizon: the ray meets the floor
            t = cam_height / b[1]
            row.update(
                floor_x_m=round(float(t * b[0]), 2),
                floor_y_m=round(float(t * b[2]), 2),
                distance_m=round(float(t * np.hypot(b[0], b[2])), 2),
            )
    return row


def annotate(pano, dets, width=2400):
    """Panorama (resized to `width`) with every detection drawn as a curved outline and labelled."""
    small = cv2.resize(pano, (width, width // 2))
    for d in dets:
        draw_outline(small, d["outline"], COLORS_BGR[d["cls"]], 4)
        lon, lat = lonlat_from_dir(d["C"][0])
        x, y = px_from_lonlat(lon, lat, width, width // 2)
        lab = f"{CLASSES[d['cls']]} {d['score']:.2f}"
        cv2.putText(small, lab, (int(x), int(y) - 8), 0, 0.9, (255, 255, 255), 5)
        cv2.putText(small, lab, (int(x), int(y) - 8), 0, 0.9, COLORS_BGR[d["cls"]], 2)
    return small


def close_up(pano, d, w=480, h=360):
    """Perspective view centred on a detection, rendered straight from the sphere."""
    lon, lat = lonlat_from_dir(d["C"].mean(0))
    size = np.degrees(np.arccos(np.clip(d["C"][0] @ d["C"][2], -1, 1)))
    return view(pano, np.degrees(lon), np.degrees(lat), min(110, max(20, 1.5 * size)), w, h)


def detect_panorama(weights_or_model, image, out_dir=None, conf=0.4, cam_height=1.5, device=None):
    """End to end: load (pad a partial-height strip to a full sphere), detect with RINGS, drop physically implausible
    boxes, and optionally write
    <name>_detections.jpg, a close-up per detection and <name>_detections.json. Returns the list of detections."""
    if isinstance(weights_or_model, str):
        from ultralytics import YOLO

        model = YOLO(weights_or_model)
    else:
        model = weights_or_model
    pano = load_panorama(image) if isinstance(image, str) else image
    pano, half_span = to_full_sphere(pano)
    dets = [d for d in detect_rings(model, pano, conf=conf, device=device, lat_limit=half_span) if plausible(d)]
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        name = os.path.splitext(os.path.basename(image))[0] if isinstance(image, str) else "panorama"
        cv2.imwrite(
            os.path.join(out_dir, f"{name}_detections.jpg"), annotate(pano, dets), [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        for i, d in enumerate(sorted(dets, key=lambda d: -d["score"])):
            cv2.imwrite(os.path.join(out_dir, f"{name}_closeup{i:02d}_{CLASSES[d['cls']]}.jpg"), close_up(pano, d))
        with open(os.path.join(out_dir, f"{name}_detections.json"), "w") as f:
            json.dump([place(d, cam_height) for d in dets], f, indent=1)
    return dets
