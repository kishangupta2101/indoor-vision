"""3D object map of a walkthrough: VGGT camera poses and depth, inventory items lifted to 3D, revisits merged,
an upright metric frame (floor, up, scale), a plan view, a coloured point cloud and a map video."""

from __future__ import annotations

import collections, os, tempfile, time

import cv2
import numpy as np
import pandas as pd

from .constants import CLASSES, COLORS, COLORS_BGR, MARKERS
from .inventory import encode

W_IN, H_IN = 518, 294  # VGGT input size for 16:9 frames
CAM_HEIGHT = 1.5  # assumed camera height above the floor (metres): sets the scale
MERGE_M = 0.75  # same-class items closer than this are one physical object
QUALITY_LIMITS = dict(camera_height_std_m=0.3, ceiling_m=(2.2, 3.6), up_vs_image_axis_deg=15, median_step_m=1.0)


# Reconstruction
_VGGT = None


def reconstruct(frames, out_npz, stride=2, max_tries=3):
    """VGGT-1B on every `stride`-th frame (one forward pass); on out-of-memory, retries with fewer frames.
    Saves poses, intrinsics, depth and depth confidence; frame ids are 1-based positions in `frames`."""
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    global _VGGT
    if _VGGT is None:
        _VGGT = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda").eval()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    for st in range(stride, stride + max_tries):
        ids = list(range(1, len(frames) + 1, st))
        x = (
            torch.from_numpy(
                np.stack(
                    [
                        cv2.resize(
                            cv2.cvtColor(cv2.imread(frames[i - 1]), cv2.COLOR_BGR2RGB),
                            (W_IN, H_IN),
                            interpolation=cv2.INTER_AREA,
                        )
                        for i in ids
                    ]
                )
            )
            .permute(0, 3, 1, 2)
            .float()
            .div(255)
            .to("cuda")
        )
        try:
            t = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                pred = _VGGT(x)
            extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], x.shape[-2:])
            np.savez_compressed(
                out_npz,
                frame_ids=np.array(ids),
                stride=st,
                extrinsic=extr[0].float().cpu().numpy(),
                intrinsic=intr[0].float().cpu().numpy(),
                depth=pred["depth"][0, ..., 0].float().cpu().numpy().astype(np.float16),
                depth_conf=pred["depth_conf"][0].float().cpu().numpy().astype(np.float16),
            )
            print(
                f"{len(ids)} frames reconstructed in {time.time() - t:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
            )
            del pred, x
            torch.cuda.empty_cache()
            return out_npz
        except torch.OutOfMemoryError:
            del x
            torch.cuda.empty_cache()
            print(f"out of memory with every {st}th frame, trying fewer")
    return None


def load(npz):
    d = np.load(npz)
    E = d["extrinsic"].astype(float)
    K = d["intrinsic"].astype(float)
    cams = {}
    for i, f in enumerate(d["frame_ids"]):
        R, t = E[i][:, :3], E[i][:, 3]
        cams[int(f)] = dict(
            R=R,
            t=t,
            C=-R.T @ t,
            K=K[i],
            depth=d["depth"][i].astype(np.float32),
            conf=d["depth_conf"][i].astype(np.float32),
        )
    return cams, int(d["stride"]) if "stride" in d else 2


# Geometry
def unproject(c, u, v, z):
    """VGGT pixel (u, v) with depth z -> world point (OpenCV convention, x_cam = R X + t)."""
    K = c["K"]
    x = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    return (x - c["t"]) @ c["R"]


def lift_box(c, box, sx, sy, inner=0.5):
    """3D point of a box: median depth over its central part."""
    x1, y1, x2, y2 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = max(1, (x2 - x1) * inner / 2), max(1, (y2 - y1) * inner / 2)
    xa, xb, ya, yb = (
        int(max(0, cx - hw)),
        int(min(W_IN, cx + hw + 1)),
        int(max(0, cy - hh)),
        int(min(H_IN, cy + hh + 1)),
    )
    z = c["depth"][ya:yb, xa:xb].ravel()
    if len(z) == 0:
        return None
    return unproject(c, np.array(cx), np.array(cy), np.array(float(np.median(z))))


def lift_item(cams, item, sx, sy):
    P, F = [], []
    for f, b in zip(item["frames"], item["boxes"]):
        if f in cams:
            p = lift_box(cams[f], b, sx, sy)
            if p is not None:
                P.append(p)
                F.append(f)
    if len(P) < 2:
        return None
    P = np.array(P)
    med = np.median(P, 0)
    dev = np.linalg.norm(P - med, axis=1)
    ok = dev <= max(np.median(dev) * 3, 1e-6)
    X = np.median(P[ok], 0)
    return dict(
        X=X,
        n=int(ok.sum()),
        spread=float(np.median(np.linalg.norm(P[ok] - X, axis=1))),
        frames=[F[i] for i in np.flatnonzero(ok)],
    )


def frame_points(cams, step=6, keep_frac=0.5, max_per_frame=1500, seed=0):
    """Grid of back-projected pixels per frame, keeping the more confident half (VGGT's confidence is relative)."""
    rng = np.random.default_rng(seed)
    pts = []
    for c in cams.values():
        v, u = np.mgrid[0:H_IN:step, 0:W_IN:step]
        z = c["depth"][v, u]
        w = c["conf"][v, u]
        m = w >= np.quantile(w, 1 - keep_frac)
        p = unproject(c, u[m].astype(float), v[m].astype(float), z[m])
        if len(p) > max_per_frame:
            p = p[rng.choice(len(p), max_per_frame, replace=False)]
        pts.append(p)
    return np.concatenate(pts)


def ground_frame(cams):
    """Up = normal of the plane the camera moves in (a hand-held walk keeps a near-constant height), else the image's down axis."""
    down = np.mean([c["R"].T @ np.array([0, 1.0, 0]) for c in cams.values()], 0)
    down /= np.linalg.norm(down)
    C = np.array([c["C"] for c in cams.values()])
    _, S, Vt = np.linalg.svd(C - C.mean(0))
    up = Vt[2] if S[1] > 3 * S[2] else -down
    if up @ down > 0:
        up = -up
    Ch = C - np.outer(C @ up, up)
    _, _, Vt2 = np.linalg.svd(Ch - Ch.mean(0))
    a1 = Vt2[0] - (Vt2[0] @ up) * up
    a1 /= np.linalg.norm(a1)
    a2 = np.cross(up, a1)
    return up, a1, a2, float(np.degrees(np.arccos(np.clip(-down @ up, -1, 1))))


def metric_scale(cams, pts, up, a1, a2, cam_height_m=CAM_HEIGHT, radius_frac=0.25):
    """Floor = 2nd percentile of point heights near the camera path; scale so the camera sits cam_height_m above it."""
    C = np.array([c["C"] for c in cams.values()])
    hc = np.median(C @ up)
    ext = np.ptp(np.c_[C @ a1, C @ a2], 0).max() + 1e-6
    radius = max(radius_frac * ext, 0.05)
    P2 = np.c_[pts @ a1, pts @ a2]
    C2 = np.c_[C @ a1, C @ a2]
    near = np.min(np.linalg.norm(P2[:, None, :] - C2[None, ::3, :], axis=2), axis=1) < radius
    h = pts[near] @ up - hc
    floor, ceil = np.percentile(h, 2), np.percentile(h, 98)
    s = cam_height_m / -floor
    return s, dict(hc=float(hc), cam_height_m=cam_height_m, ceiling_height_m=float((ceil - floor) * s))


def merge3d(objs, dist_m, s):
    """Same-class items closer than dist_m become one object, unless they are visible in the same frame (then they are two)."""
    parent = list(range(len(objs)))
    fr = [set(o["all_frames"]) for o in objs]

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    pairs = sorted(
        (np.linalg.norm(objs[i]["X"] - objs[j]["X"]) * s, i, j)
        for i in range(len(objs))
        for j in range(i + 1, len(objs))
        if objs[i]["cls"] == objs[j]["cls"]
    )
    for d, i, j in pairs:
        if d >= dist_m:
            break
        ri, rj = root(i), root(j)
        if ri != rj and not fr[ri] & fr[rj]:
            parent[rj] = ri
            fr[ri] |= fr[rj]
    groups = {}
    for i in range(len(objs)):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def build_map(npz, items, frames, cam_height_m=CAM_HEIGHT, merge_m=MERGE_M):
    """Everything needed for the plan, table, point cloud and video, plus quality checks (`quality['looks_reliable']`)."""
    cams, stride = load(npz)
    H, W = cv2.imread(frames[0]).shape[:2]
    sx, sy = W_IN / W, H_IN / H
    pts = frame_points(cams)
    up, a1, a2, tilt = ground_frame(cams)
    s, sc = metric_scale(cams, pts, up, a1, a2, cam_height_m)
    objs = []
    for k, t in items.items():
        r = lift_item(cams, t, sx, sy)
        if r:
            objs.append(dict(cls=t["cls"], item=k, all_frames=t["frames"], **r))
    groups = merge3d(objs, merge_m, s)
    C = np.array([cams[f]["C"] for f in sorted(cams)])
    q = dict(
        frames=len(cams),
        camera_height_std_m=float((C @ up).std() * s),
        up_vs_image_axis_deg=tilt,
        ceiling_height_m=sc["ceiling_height_m"],
        median_step_m=float(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)) * s),
        path_extent_m=float(np.ptp(np.c_[C @ a1, C @ a2], 0).max() * s),
        items_2d=len(items),
        placed=len(objs),
        physical_objects=len(groups),
    )
    L = QUALITY_LIMITS
    q["looks_reliable"] = bool(
        q["camera_height_std_m"] < L["camera_height_std_m"]
        and L["ceiling_m"][0] <= q["ceiling_height_m"] <= L["ceiling_m"][1]
        and q["up_vs_image_axis_deg"] < L["up_vs_image_axis_deg"]
        and q["median_step_m"] < L["median_step_m"]
    )
    return dict(
        cams=cams,
        stride=stride,
        pts=pts,
        up=up,
        a1=a1,
        a2=a2,
        s=s,
        sc=sc,
        objs=objs,
        groups=groups,
        quality=q,
        frames=frames,
        items=items,
    )


def obj_pos(M, g):
    return np.median([M["objs"][i]["X"] for i in g], 0)


def obj_reliable(M, g):
    return max(M["objs"][i]["spread"] for i in g) * M["s"] < 0.5


def to_xy(M, X):
    return np.c_[np.atleast_2d(X) @ M["a1"], np.atleast_2d(X) @ M["a2"]] * M["s"]


def height(M, X):
    return (np.atleast_2d(X) @ M["up"] - M["sc"]["hc"]) * M["s"] + M["sc"]["cam_height_m"]


def object_table(M) -> pd.DataFrame:
    rows = []
    for gi, g in enumerate(M["groups"]):
        o = [M["objs"][i] for i in g]
        X = obj_pos(M, g)
        x, y = to_xy(M, X)[0]
        rows.append(
            dict(
                object=gi,
                cls=CLASSES[o[0]["cls"]],
                x_m=x,
                y_m=y,
                height_m=float(height(M, X)[0]),
                sightings=len(g),
                frames=", ".join(
                    f"{min(q['all_frames'])}–{max(q['all_frames'])}"
                    for q in sorted(o, key=lambda q: min(q["all_frames"]))
                ),
                spread_m=max(q["spread"] for q in o) * M["s"],
            )
        )
    T = pd.DataFrame(rows).set_index("object")
    T["reliable"] = T["spread_m"] < 0.5
    return T


# Plan view
def plan(M, ax=None, upto=None, title=None, highlight=(), path=None):
    """Top view: grey = walls and furniture (points between floor and ceiling), blue = camera path, markers = objects
    (hollow = position uncertain by > 0.5 m). With `upto`, draws the map as it was at that frame (for the video)."""
    import matplotlib.patheffects as pe, matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    own = ax is None
    video = upto is not None
    sc = M["sc"]
    h = height(M, M["pts"])
    Q = to_xy(M, M["pts"][(h > 0.25) & (h < sc["ceiling_height_m"] - 0.25)])
    fr = sorted(M["cams"])
    Cxy = to_xy(M, np.array([M["cams"][f]["C"] for f in fr]))
    lo = np.maximum(np.percentile(Q, 0.5, 0), Cxy.min(0) - 5)
    hi = np.minimum(np.percentile(Q, 99.5, 0), Cxy.max(0) + 5)
    if own:
        fig, ax = plt.subplots(figsize=(13, max(4.5, 13 * (hi[1] - lo[1] + 2) / (hi[0] - lo[0] + 2) + 1.2)))
    Hh, *_ = np.histogram2d(
        Q[:, 0],
        Q[:, 1],
        bins=[max(10, int((hi[0] - lo[0]) / 0.08)), max(10, int((hi[1] - lo[1]) / 0.08))],
        range=[[lo[0], hi[0]], [lo[1], hi[1]]],
    )
    ax.imshow(
        np.log1p(Hh.T),
        origin="lower",
        extent=[lo[0], hi[0], lo[1], hi[1]],
        cmap="Greys",
        vmax=np.log1p(np.percentile(Hh[Hh > 0], 97)),
    )
    n = len(fr) if upto is None else int(np.searchsorted(fr, upto, side="right"))
    for i in range(max(0, n - 1)):
        if fr[i + 1] - fr[i] <= 3 * M["stride"]:
            ax.plot(Cxy[i : i + 2, 0], Cxy[i : i + 2, 1], "-", c="#3182bd", lw=1.6, alpha=0.85)
    if video and n:
        ax.scatter(*Cxy[n - 1], s=110, c="#08519c", edgecolor="w", lw=2, zorder=6)
    present = set()
    for gi, g in enumerate(M["groups"]):
        if video and min(min(M["objs"][i]["all_frames"]) for i in g) > upto:
            continue
        c = M["objs"][g[0]]["cls"]
        x, y = to_xy(M, obj_pos(M, g))[0]
        ok = obj_reliable(M, g)
        present.add(c)
        ax.scatter(
            x,
            y,
            marker=MARKERS[c],
            s=95 if video else 110,
            facecolor=COLORS[c] if ok else "white",
            edgecolor="k" if ok else COLORS[c],
            lw=0.8 if ok else 2,
            zorder=5,
        )
        if not video or gi in highlight:
            if video:
                ax.scatter(x, y, s=330, facecolor="none", edgecolor="#08519c", lw=2, zorder=6)
            ax.annotate(
                str(gi),
                (x, y),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=9 if video else 8,
                weight="bold",
                color="k",
                path_effects=[pe.withStroke(linewidth=3, foreground="w")],
                zorder=7,
            )
    ax.set_xlim(lo[0] - 0.5, hi[0] + 0.5)
    ax.set_ylim(lo[1] - 0.5, hi[1] + 0.5)
    ax.set_aspect("equal")
    if video:
        ax.set_xticks([])
        ax.set_yticks([])
        return ax
    ax.annotate("start", Cxy[0], xytext=(-10, -14), textcoords="offset points", color="#2c7fb8", fontsize=9)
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
    handles += [
        Line2D([], [], color="#3182bd", lw=2, label="camera path"),
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            markersize=8,
            markerfacecolor="white",
            markeredgecolor="0.3",
            markeredgewidth=2,
            label="uncertain position",
        ),
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(handles), fontsize=8.5, frameon=False
    )
    ax.set_xlabel("metres (approx.)", labelpad=2)
    ax.set_ylabel("metres (approx.)")
    if title:
        ax.set_title(title)
    if own:
        plt.tight_layout()
        if path:
            plt.savefig(path, dpi=85, bbox_inches="tight")
        plt.close(fig)
    return ax


# Point cloud
def coloured_points(M, step=3, keep_frac=0.5, max_per_frame=4000, seed=0):
    """Coloured points in metric, upright coordinates (x, y on the floor, z = height above the floor), ceiling removed."""
    rng = np.random.default_rng(seed)
    P, RGB = [], []
    for f, c in M["cams"].items():
        img = cv2.resize(
            cv2.cvtColor(cv2.imread(M["frames"][f - 1]), cv2.COLOR_BGR2RGB), (W_IN, H_IN), interpolation=cv2.INTER_AREA
        )
        v, u = np.mgrid[0:H_IN:step, 0:W_IN:step]
        w = c["conf"][v, u]
        m = w >= np.quantile(w, 1 - keep_frac)
        p = unproject(c, u[m].astype(float), v[m].astype(float), c["depth"][v[m], u[m]])
        col = img[v[m], u[m]]
        if len(p) > max_per_frame:
            k = rng.choice(len(p), max_per_frame, replace=False)
            p, col = p[k], col[k]
        P.append(p)
        RGB.append(col)
    P, RGB = np.concatenate(P), np.concatenate(RGB)
    xyz = np.c_[to_xy(M, P), height(M, P)]
    ok = (xyz[:, 2] > -0.3) & (xyz[:, 2] < M["sc"]["ceiling_height_m"] - 0.15)
    return xyz[ok], RGB[ok]


def write_ply(path, xyz, rgb):
    head = (
        "ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(xyz)
    )
    rec = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz.T
    rec["r"], rec["g"], rec["b"] = rgb.T
    with open(path, "wb") as f:
        f.write(head.encode())
        f.write(rec.tobytes())
    return path


def plot_pointcloud(xyz, rgb, table, path, elev=35, azim=-70):
    """Static oblique view of the cloud with the reliably placed objects; the empty margin is trimmed."""
    import matplotlib.pyplot as plt

    lo, hi = np.percentile(xyz, 1, 0), np.percentile(xyz, 99, 0)
    m = ((xyz >= lo - 0.5) & (xyz <= hi + 0.5)).all(1)
    k = np.random.default_rng(0).choice(np.flatnonzero(m), min(int(m.sum()), 150000), replace=False)
    fig = plt.figure(figsize=(13, 7))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.scatter(xyz[k, 0], xyz[k, 1], xyz[k, 2], c=rgb[k] / 255, s=1.2, depthshade=False, linewidths=0)
    for c_ in table["cls"].unique():
        t = table[(table["cls"] == c_) & table["reliable"]]
        ci = CLASSES.index(c_)
        ax.scatter(
            t["x_m"],
            t["y_m"],
            t["height_m"],
            marker=MARKERS[ci],
            s=110,
            c=[COLORS[ci]],
            edgecolor="k",
            depthshade=False,
            label=c_,
            zorder=10,
        )
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_position([-0.1, -0.15, 1.2, 1.3])
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=7,
        fontsize=9,
        frameon=False,
    )
    plt.savefig(path, dpi=80, pil_kwargs={"quality": 82})
    plt.close(fig)
    im = cv2.imread(path)
    ys, xs = np.where(im.min(2) < 235)
    cv2.imwrite(
        path,
        im[max(0, ys.min() - 15) : ys.max() + 15, max(0, xs.min() - 15) : xs.max() + 15],
        [cv2.IMWRITE_JPEG_QUALITY, 82],
    )
    return path


def pointcloud_html(xyz, rgb, table, path, n=60000):
    """Interactive (drag to rotate) plotly view, saved as a standalone HTML page."""
    import plotly.graph_objects as go

    k = np.random.default_rng(1).choice(len(xyz), min(len(xyz), n), replace=False)
    data = [
        go.Scatter3d(
            x=xyz[k, 0],
            y=xyz[k, 1],
            z=xyz[k, 2],
            mode="markers",
            name="points",
            hoverinfo="skip",
            marker=dict(size=1.2, color=[f"rgb({r},{g},{b})" for r, g, b in rgb[k]]),
        )
    ]
    T = table[table["reliable"]]
    for c_ in T["cls"].unique():
        t = T[T["cls"] == c_]
        ci = CLASSES.index(c_)
        data.append(
            go.Scatter3d(
                x=t["x_m"],
                y=t["y_m"],
                z=t["height_m"],
                mode="markers+text",
                text=[str(i) for i in t.index],
                name=c_,
                marker=dict(
                    size=7,
                    color="rgb(%d,%d,%d)" % tuple(int(255 * v) for v in COLORS[ci]),
                    line=dict(color="black", width=1),
                ),
            )
        )
    fig = go.Figure(data=data)
    fig.update_layout(
        height=650,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="height (m)"),
    )
    fig.write_html(path, include_plotlyjs="cdn")
    return path


# Map video
def render_map_video(M, out_mp4, fps=6, width=1280, title="walkthrough"):
    """Each frame with its objects labelled by 3D object id, beside the plan as it was at that moment."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    i2o = {M["objs"][i]["item"]: gi for gi, g in enumerate(M["groups"]) for i in g}
    tmp = tempfile.mkdtemp()
    boxes = collections.defaultdict(list)
    for k, t in M["items"].items():
        for f, b in zip(t["frames"], t["boxes"]):
            boxes[f].append((k, t["cls"], b))
    for n, p in enumerate(M["frames"], 1):
        im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        for k, c, b in boxes.get(n, []):
            col = tuple(int(255 * v) for v in COLORS[c])
            b = b.astype(int)
            lab = f"{CLASSES[c]} #{i2o[k]}" if k in i2o else CLASSES[c]
            org = (b[0], max(40, b[1] - 10))
            cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), col, 4)
            cv2.putText(im, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 8)
            cv2.putText(im, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 1.5, col, 3)
        fig = plt.figure(figsize=(16, 4.6))
        a0 = fig.add_axes([0.0, 0.0, 0.5, 1.0])
        a1 = fig.add_axes([0.53, 0.1, 0.45, 0.82])
        a0.imshow(im)
        a0.axis("off")
        a0.set_title(f"{title}, frame {n}", fontsize=11)
        plan(M, ax=a1, upto=n, highlight={i2o[k] for k, _, _ in boxes.get(n, []) if k in i2o})
        a1.set_title("map so far (blue dot = camera, ringed = objects in this frame)", fontsize=10)
        fig.savefig(f"{tmp}/{n:05d}.png", dpi=80)
        plt.close(fig)
    encode(f"{tmp}/%05d.png", out_mp4, fps, width)
    return out_mp4
