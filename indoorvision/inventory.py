"""Object inventory from a walkthrough: detect every frame, track, filter, and join fragments, so each object is counted once.

An item is a dict: cls, frames (1-based frame numbers), boxes (xyxy per frame), score (mean confidence), n (frames seen).
"""

from __future__ import annotations

import collections, os, subprocess, tempfile

import cv2
import numpy as np

from .constants import CLASSES, COLORS_BGR

DET_CONF = 0.05  # low: the tracker's second association stage uses weak detections too
MIN_LEN, MIN_SCORE = 3, 0.40
MERGE_GAP, MERGE_SIM = 15, 0.90


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def detect_frames(model, frames, imgsz=960, conf=DET_CONF, device=None):
    dets = []
    for p in frames:
        b = model.predict(p, imgsz=imgsz, conf=conf, iou=0.7, verbose=False, device=device)[0].boxes
        dets.append((b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)))
    return dets


def track(dets, frames, kind="botsort", **overrides):
    """Run an Ultralytics tracker over per-frame detections. BoT-SORT uses the frames for camera-motion compensation."""
    import torch, yaml, ultralytics
    from ultralytics.engine.results import Boxes
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.trackers import BOTSORT, BYTETracker

    kinds = {"botsort": BOTSORT, "bytetrack": BYTETracker}
    try:
        from ultralytics.trackers.oc_sort import OCSORT

        kinds["ocsort"] = OCSORT
    except ImportError:
        pass
    cfg = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "trackers", f"{kind}.yaml")
    a = yaml.safe_load(open(cfg))
    a.update(overrides)
    t = kinds[kind](args=IterableSimpleNamespace(**a))
    H, W = cv2.imread(frames[0]).shape[:2]
    per = []
    for i, (xyxy, conf, cls) in enumerate(dets):
        data = torch.tensor(np.c_[xyxy, conf, cls], dtype=torch.float32).reshape(-1, 6)
        img = cv2.imread(frames[i]) if kind == "botsort" else np.zeros((H, W, 3), np.uint8)
        r = t.update(Boxes(data, (H, W)), img)
        per.append(np.asarray(r)[:, :7] if len(r) else np.zeros((0, 7)))
    T = collections.defaultdict(list)
    for f, rows in enumerate(per, 1):
        for r in rows:
            T[int(r[4])].append((f, r[:4].copy(), float(r[5]), int(r[6])))
    return {
        k: dict(
            cls=collections.Counter(c for *_, c in v).most_common(1)[0][0],
            frames=[f for f, *_ in v],
            boxes=[b for _, b, *_ in v],
            score=float(np.mean([x for _, _, x, _ in v])),
            n=len(v),
        )
        for k, v in T.items()
    }


def keep(items, min_len=MIN_LEN, min_score=MIN_SCORE):
    return {k: t for k, t in items.items() if t["n"] >= min_len and t["score"] >= min_score}


def embeddings(model, items, frames, k=3):
    """Appearance embedding per item: mean of the detector's own embeddings of its k largest crops."""
    E = {}
    for key, t in items.items():
        vecs = []
        for i in np.argsort([-(b[2] - b[0]) * (b[3] - b[1]) for b in t["boxes"]])[:k]:
            im = cv2.imread(frames[t["frames"][i] - 1])
            H, W = im.shape[:2]
            b = t["boxes"][i].astype(int)
            x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            v = model.embed(im[y1:y2, x1:x2], imgsz=224, verbose=False)[0].cpu().numpy().ravel()
            vecs.append(v / (np.linalg.norm(v) + 1e-9))
        if vecs:
            m = np.mean(vecs, 0)
            E[key] = m / (np.linalg.norm(m) + 1e-9)
    return E


def join(items, E, gap=MERGE_GAP, sim=MERGE_SIM):
    """Join same-class fragments that never overlap in time, are close in time and look alike."""
    parent = {k: k for k in items}

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    pairs = []
    for a in items:
        for b in items:
            if a >= b or items[a]["cls"] != items[b]["cls"] or a not in E or b not in E:
                continue
            fa, fb = set(items[a]["frames"]), set(items[b]["frames"])
            if fa & fb:
                continue
            g = min(abs(min(fb) - max(fa)), abs(min(fa) - max(fb)))
            s = float(E[a] @ E[b])
            if g <= gap and s >= sim:
                pairs.append((s, a, b))
    for s, a, b in sorted(pairs, reverse=True):
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        fa = {f for k in items if root(k) == ra for f in items[k]["frames"]}
        fb = {f for k in items if root(k) == rb for f in items[k]["frames"]}
        if not fa & fb:
            parent[rb] = ra
    out = {}
    for k, t in items.items():
        o = out.setdefault(root(k), dict(cls=t["cls"], frames=[], boxes=[], score=0.0, n=0))
        o["frames"] += t["frames"]
        o["boxes"] += t["boxes"]
        o["score"] += t["score"] * t["n"]
        o["n"] += t["n"]
    for o in out.values():
        idx = np.argsort(o["frames"])
        o["frames"] = [o["frames"][i] for i in idx]
        o["boxes"] = [o["boxes"][i] for i in idx]
        o["score"] /= o["n"]
    return out


def build_inventory(frames, weights=None, model=None, imgsz=960, device=None, dets=None):
    """frames (ordered paths) -> {item_id: item}. The full pipeline: detect, BoT-SORT, filter, join."""
    if model is None:
        from ultralytics import YOLO

        model = YOLO(weights)
    dets = dets if dets is not None else detect_frames(model, frames, imgsz, device=device)
    kept = keep(track(dets, frames, "botsort"))
    return join(kept, embeddings(model, kept, frames))


def best_view(t):
    i = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in t["boxes"]]))
    return t["frames"][i], t["boxes"][i]


def summary(items):
    return dict(sorted(collections.Counter(CLASSES[t["cls"]] for t in items.values()).items()))


def to_records(items):
    return [
        dict(
            cls=CLASSES[t["cls"]],
            first_frame=t["frames"][0],
            last_frame=t["frames"][-1],
            frames_seen=t["n"],
            mean_confidence=round(t["score"], 3),
            best_view_frame=best_view(t)[0],
            best_view_box=[round(float(v), 1) for v in best_view(t)[1]],
        )
        for t in sorted(items.values(), key=lambda t: (t["cls"], t["frames"][0]))
    ]


# Evaluation against ground truth (dataset videos)
def evaluate(items, gt, skip=("chair",)):
    """item precision (items that match a real object), coverage (share of annotated boxes inside some item), items per object.
    Identities of real objects come from tracking the ground-truth boxes themselves."""
    ref = track(
        [(g[:, :4], np.ones(len(g)), g[:, 4].astype(int)) for g in gt],
        _dummy_frames(len(gt)),
        "bytetrack",
        track_buffer=60,
        match_thresh=0.9,
    )
    owner = {}
    for k, t in ref.items():
        for f, b in zip(t["frames"], t["boxes"]):
            g = gt[f - 1]
            if len(g):
                owner[(f, int(np.argmax([iou(b, x[:4]) for x in g])))] = k
    covered = set()
    per = collections.defaultdict(lambda: dict(items=0, matched=0, frag=collections.Counter()))
    for t in items.values():
        r = per[CLASSES[t["cls"]]]
        r["items"] += 1
        hit = collections.Counter()
        for f, b in zip(t["frames"], t["boxes"]):
            for j, g in enumerate(gt[f - 1]):
                if g[4] == t["cls"] and iou(b, g[:4]) >= 0.5:
                    covered.add((f, j))
                    hit[owner.get((f, j))] += 1
        if hit:
            r["matched"] += 1
            r["frag"][hit.most_common(1)[0][0]] += 1
    n_box = sum(1 for g in gt for x in g if CLASSES[int(x[4])] not in skip)
    n_cov = sum(1 for (f, j) in covered if CLASSES[int(gt[f - 1][j][4])] not in skip)
    kept = {c: r for c, r in per.items() if c not in skip}
    frag = [v for r in kept.values() for v in r["frag"].values()]
    n_items = sum(r["items"] for r in kept.values())
    return dict(
        items=n_items,
        item_precision=sum(r["matched"] for r in kept.values()) / max(1, n_items),
        coverage=n_cov / max(1, n_box),
        items_per_object=float(np.mean(frag)) if frag else float("nan"),
    )


def _dummy_frames(n):
    p = os.path.join(tempfile.gettempdir(), "_blank_1280x720.jpg")
    if not os.path.exists(p):
        cv2.imwrite(p, np.zeros((720, 1280, 3), np.uint8))
    return [p] * n


# Outputs
def gallery(items, frames, path, title="", cols=6):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    its = sorted(items.values(), key=lambda t: (t["cls"], t["frames"][0]))
    rows = max(1, (len(its) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.7 * rows))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, t in zip(np.atleast_1d(axes).flat, its):
        f, b = best_view(t)
        im = cv2.cvtColor(cv2.imread(frames[f - 1]), cv2.COLOR_BGR2RGB)
        H, W = im.shape[:2]
        b = b.astype(int)
        cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (255, 30, 30), 4)
        pad = int(0.6 * max(b[2] - b[0], b[3] - b[1])) + 30
        crop = im[max(0, b[1] - pad) : min(H, b[3] + pad), max(0, b[0] - pad) : min(W, b[2] + pad)]
        ax.imshow(crop)
        ax.set_title(f"{CLASSES[t['cls']]} · frames {t['frames'][0]}–{t['frames'][-1]}", fontsize=9)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=72, bbox_inches="tight", pil_kwargs={"quality": 82})
    plt.close(fig)
    return path


def render_video(items, frames, out_mp4, fps=6, width=960, title="walkthrough"):
    """MP4 with every item boxed and numbered, and a running item count."""
    tmp = tempfile.mkdtemp()
    order = sorted(items, key=lambda k: (items[k]["cls"], items[k]["frames"][0]))
    num = {k: i + 1 for i, k in enumerate(order)}
    boxes = collections.defaultdict(list)
    for k, t in items.items():
        for f, b in zip(t["frames"], t["boxes"]):
            boxes[f].append((k, t["cls"], b))
    for n, p in enumerate(frames, 1):
        im = cv2.imread(p)
        H = im.shape[0]
        for k, c, b in boxes.get(n, []):
            col = COLORS_BGR[c]
            b = b.astype(int)
            lab = f"{CLASSES[c]} #{num[k]}"
            org = (b[0], max(40, b[1] - 10))
            cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), col, 4)
            cv2.putText(im, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 7)
            cv2.putText(im, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3)
        txt = f"{title}  frame {n}  |  items so far: {sum(1 for t in items.values() if t['frames'][0] <= n)}"
        cv2.putText(im, txt, (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 5)
        cv2.putText(im, txt, (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)
        cv2.imwrite(f"{tmp}/{n:05d}.jpg", im)
    encode(f"{tmp}/%05d.jpg", out_mp4, fps, width)
    return out_mp4


def encode(pattern, out_mp4, fps, width):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            pattern,
            "-vf",
            f"scale={width}:-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            out_mp4,
        ],
        check=True,
    )
