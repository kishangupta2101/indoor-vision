"""Shared constants: classes, colours, dataset source and the default weight files."""

from pathlib import Path

CLASSES = ["chair", "clock", "exit", "fireextinguisher", "printer", "screen", "trashbin"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
RARE_CLASSES = ["printer", "screen"]  # oversampled during training

COLORS = [
    (0.122, 0.467, 0.706),
    (1.0, 0.498, 0.055),
    (0.173, 0.627, 0.173),
    (0.839, 0.153, 0.157),
    (0.580, 0.404, 0.741),
    (0.549, 0.337, 0.294),
    (0.890, 0.467, 0.761),
]
COLORS_BGR = [tuple(int(255 * v) for v in c[::-1]) for c in COLORS]
MARKERS = ["s", "o", "^", "D", "P", "X", "v"]

# TUT Indoor Object Detection Dataset (Adhikari, Peltomäki & Huttunen, 2018), Zenodo record 2654485
ZENODO_URL = "https://zenodo.org/records/2654485/files/Indoor%20Object%20Detection%20Dataset.zip?download=1"
ZENODO_MD5 = "a6c008910749bc9392df6a3f049de29a"

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "task_detection" / "weights"
WEIGHTS = {
    "final": WEIGHTS_DIR / "yolov12s_960_final.pt",  # the task model (stratified 80/10/10 split)
    "heldout": WEIGHTS_DIR
    / "yolov12s_960_heldout.pt",  # trained on videos 1, 3, 4, 5 only (for honest tests on videos 2 and 6)
    "nano": WEIGHTS_DIR / "yolov12n_960_final.pt",  # lightweight alternative
}


def default_weights(kind: str = "final") -> str:
    p = WEIGHTS[kind]
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Pass --weights explicitly.")
    return str(p)
