"""Dataset: download from Zenodo (checksum-verified), parse the dlib XML annotations, split, and write a YOLO dataset."""

from __future__ import annotations

import collections, glob, hashlib, json, os, random, re, shutil, tempfile, urllib.request, zipfile
import xml.etree.ElementTree as ET

import numpy as np

from .constants import CLASSES, CLASS_ID, RARE_CLASSES, ZENODO_MD5, ZENODO_URL


# Download
def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def find_root(path: str) -> str | None:
    """Folder that holds `annotation/` and `sequence_*/`, searched below `path`."""
    hits = glob.glob(os.path.join(path, "**", "annotation", "annotation_s1.xml"), recursive=True)
    return os.path.dirname(os.path.dirname(sorted(hits, key=len)[0])) if hits else None


def download_dataset(dest: str = "data") -> str:
    """Download the dataset from Zenodo, verify its MD5 against the published checksum, unzip; returns the dataset root."""
    root = find_root(dest)
    if root:
        return root
    os.makedirs(dest, exist_ok=True)
    z = os.path.join(tempfile.gettempdir(), "indoor_object_detection_dataset.zip")
    print("downloading the dataset from Zenodo (about 1 GB) ...")
    urllib.request.urlretrieve(ZENODO_URL, z)
    got = md5(z)
    if got != ZENODO_MD5:
        raise RuntimeError(f"checksum mismatch: {got} != {ZENODO_MD5}")
    zipfile.ZipFile(z).extractall(dest)
    os.remove(z)
    print("MD5 verified against Zenodo")
    return find_root(dest)


# Annotations
def _boxes(im, W=1280, H=720, min_size=2):
    out, raw = [], []
    for b in im.findall("box"):
        lab = (b.findtext("label") or "").strip().lower()
        if lab not in CLASS_ID:
            continue
        raw.append(CLASS_ID[lab])
        l, t, w, h = (int(b.get(k)) for k in ("left", "top", "width", "height"))
        x1, y1, x2, y2 = max(0, l), max(0, t), min(W, l + w), min(H, t + h)
        if x2 - x1 >= min_size and y2 - y1 >= min_size:
            out.append((CLASS_ID[lab], x1, y1, x2, y2))
    return out, raw


def parse_annotations(root: str) -> list[dict]:
    """One record per annotated frame: name, path, sequence, boxes [(cls, x1, y1, x2, y2)], raw class ids."""
    recs = []
    for xf in sorted(glob.glob(os.path.join(root, "annotation", "annotation_s*.xml"))):
        seq = int(re.search(r"_s(\d+)", os.path.basename(xf)).group(1))
        for im in ET.parse(xf).getroot().iter("image"):
            p = os.path.join(root, f"sequence_{seq}", os.path.basename(im.get("file")))
            if not os.path.exists(p):
                continue
            boxes, raw = _boxes(im)
            recs.append(dict(name=os.path.basename(p), path=p, seq=seq, boxes=boxes, raw_cls=raw))
    return recs


def load_sequence(root: str, s: int):
    """Frames of one video in order, and per frame an array of ground-truth boxes [x1, y1, x2, y2, cls]."""
    ims = {
        int(os.path.basename(im.get("file")).rsplit("_", 1)[1][:-4]): im
        for im in ET.parse(f"{root}/annotation/annotation_s{s}.xml").getroot().iter("image")
    }
    frames, gt = [], []
    for i in sorted(ims):
        frames.append(f"{root}/sequence_{s}/frame_s{s}_{i}.jpg")
        b, _ = _boxes(ims[i], min_size=1)
        gt.append(np.array([[x1, y1, x2, y2, c] for c, x1, y1, x2, y2 in b], float).reshape(-1, 5))
    return frames, gt


def natural_sort(paths):
    return sorted(paths, key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(p))])


def list_frames(source: str) -> list[str]:
    """Frame paths from a folder or a glob, in natural order (frame_2 before frame_10)."""
    if os.path.isdir(source):
        source = os.path.join(source, "*")
    return natural_sort([p for p in glob.glob(source) if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))])


# Splits
def iterative_stratify(recs, ratios=(("train", 0.8), ("val", 0.1), ("test", 0.1)), seed=42) -> dict:
    """Multi-label iterative stratification (Sechidis et al., 2011): every class ends up in every split."""
    rng = random.Random(seed)
    names = [n for n, _ in ratios]
    r = np.array([v for _, v in ratios])
    Y = np.zeros((len(recs), len(CLASSES)), int)
    for i, rec in enumerate(recs):
        for c in rec["raw_cls"]:
            Y[i, c] = 1
    want_tot = r * len(recs)
    want_lab = np.outer(r, Y.sum(0)).astype(float)
    assign = -np.ones(len(recs), int)
    todo = {i for i in range(len(recs)) if Y[i].any()}
    while todo:
        counts = Y[list(todo)].sum(0).astype(float)
        counts[counts == 0] = np.inf
        lab = int(np.argmin(counts))
        idx = [i for i in todo if Y[i, lab]]
        rng.shuffle(idx)
        for i in idx:
            cand = np.flatnonzero(want_lab[:, lab] == want_lab[:, lab].max())
            if len(cand) > 1:
                cand = cand[want_tot[cand] == want_tot[cand].max()]
            k = int(rng.choice(list(cand)))
            assign[i] = k
            want_lab[k] -= Y[i]
            want_tot[k] -= 1
            todo.discard(i)
    for i in np.flatnonzero(assign < 0):
        k = int(np.argmax(want_tot))
        assign[i] = k
        want_tot[k] -= 1
    return {n: [recs[i]["name"] for i in np.flatnonzero(assign == k)] for k, n in enumerate(names)}


def sequence_split(recs, train=(1, 3, 4, 5), val=(6,), test=(2,)) -> dict:
    """Held-out-video split: no frame of a val/test video is ever seen in training."""
    return {k: [r["name"] for r in recs if r["seq"] in v] for k, v in (("train", train), ("val", val), ("test", test))}


def split_summary(recs, split) -> dict:
    by = {r["name"]: r for r in recs}
    return {
        k: dict(
            images=len(v),
            **{
                CLASSES[c]: n
                for c, n in sorted(
                    collections.Counter(c for name in v for c in {b[0] for b in by[name]["boxes"]}).items()
                )
            },
        )
        for k, v in split.items()
    }


# YOLO dataset
def write_yolo(recs, split, out_dir, oversample=3, rare=RARE_CLASSES, W=1280, H=720) -> str:
    """YOLO-format dataset. Training frames with a rare class are listed `oversample` times (`__dupK` copies,
    each augmented independently); val and test are untouched. Returns the path of data.yaml."""
    shutil.rmtree(out_dir, ignore_errors=True)
    by = {r["name"]: r for r in recs}
    rare_ids = {CLASS_ID[c] for c in rare}
    for k, names in split.items():
        os.makedirs(f"{out_dir}/images/{k}")
        os.makedirs(f"{out_dir}/labels/{k}")
        for n in names:
            r = by[n]
            lines = [
                f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
                for c, x1, y1, x2, y2 in r["boxes"]
            ]
            copies = [""]
            if k == "train" and oversample > 1 and any(b[0] in rare_ids for b in r["boxes"]):
                copies += [f"__dup{j}" for j in range(1, oversample)]
            for suf in copies:
                stem = os.path.splitext(n)[0] + suf
                dst = f"{out_dir}/images/{k}/{stem}.jpg"
                try:
                    os.symlink(os.path.abspath(r["path"]), dst)
                except OSError:
                    shutil.copy(r["path"], dst)
                with open(f"{out_dir}/labels/{k}/{stem}.txt", "w") as f:
                    f.write("\n".join(lines))
    yaml = f"{out_dir}/data.yaml"
    with open(yaml, "w") as f:
        f.write(
            f"path: {os.path.abspath(out_dir)}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: {len(CLASSES)}\nnames: {CLASSES}\n"
        )
    return yaml


def prepare(root, out_dir="yolo_dataset", split="stratified", oversample=3, seed=42, split_file=None):
    """Parse, split and write the YOLO dataset. `split` is "stratified" (80/10/10) or "sequence" (held-out videos).
    `split_file` reuses a saved split.json instead, e.g. task_detection/results/split.json for the final model's exact split.
    """
    recs = parse_annotations(root)
    if split_file:
        names = {r["name"] for r in recs}
        sp = {k: [n for n in v if n in names] for k, v in json.load(open(split_file)).items()}
    elif split == "stratified":
        sp = iterative_stratify(recs, seed=seed)
        summary = split_summary(recs, sp)
        missing = [(k, c) for k in sp for c in CLASSES if c not in summary[k]]
        assert not missing, f"classes missing from splits: {missing}"
    else:
        sp = sequence_split(recs)
    yaml = write_yolo(recs, sp, out_dir, oversample)
    json.dump(sp, open(os.path.join(out_dir, "split.json"), "w"), indent=1)
    return yaml
