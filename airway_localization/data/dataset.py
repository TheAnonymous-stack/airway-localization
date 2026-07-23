"""Data pipeline: parse the airway dataset, remap to 26 classes, order frames by
filename index, split by patient, and expose torch Datasets for the frame-level
baseline and the video-level temporal model.

Directory layout:
    <root>/Train_crop/<patient>/<video>_crop/{<frames>.png, labels.json}
labels.json: [{"filename": "000001.png", "label": <orig id>}, ...]

The metadata layer (VideoMeta / build_index / patient_split / class_weights) is
pure-Python and unit-testable without torch or image files. Torch is only needed
for the Dataset classes that actually load pixels.
"""
from __future__ import annotations
import glob
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

from . import tree

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Videos excluded from training. Key = "<patient>/<video>".
# (272/12_crop was excluded for an impossible RUL->RB4 transition; its labels have
#  since been corrected to RML->RB4, so it is included again. Kept for future use.)
EXCLUDE_VIDEOS: set[str] = set()


def frame_index(filename: str) -> int:
    """Integer index parsed from a frame filename (first digit run).
    '000042.png' -> 42, 'Capture_7_0_0_0.png' -> 7."""
    m = re.search(r"\d+", os.path.basename(filename))
    if m is None:
        raise ValueError(f"no frame index in {filename!r}")
    return int(m.group())


@dataclass
class VideoMeta:
    patient: str
    video: str                       # e.g. "12_crop"
    dir: str                         # absolute/relative path to the video folder
    frames: list[str]                # frame filenames, ordered by index
    classes: list[int]               # class ids 0..25, aligned with frames
    indices: list[int]               # integer frame index, aligned with frames

    @property
    def key(self) -> str:
        return f"{self.patient}/{self.video}"

    def __len__(self) -> int:
        return len(self.frames)


def parse_video(video_dir: str) -> VideoMeta | None:
    """Parse one <video>_crop folder. Returns None if it has no usable data
    (missing labels.json, no images, or label/image mismatch)."""
    jf = os.path.join(video_dir, "labels.json")
    if not os.path.exists(jf):
        return None
    entries = json.load(open(jf))
    pngs = {os.path.basename(p) for p in glob.glob(os.path.join(video_dir, "*.png"))}
    if not pngs:
        return None

    rows = []
    for e in entries:
        fn = e["filename"]
        if fn not in pngs:                       # label without an image on disk
            continue
        orig = e["label"]
        if orig == tree.IGNORED_ORIG:            # drop LB7
            continue
        if orig not in tree.ORIG_TO_CLASS:
            raise ValueError(f"unknown label {orig} in {jf}")
        rows.append((frame_index(fn), fn, tree.ORIG_TO_CLASS[orig]))
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])                # frame-index-aware ordering

    parts = os.path.normpath(video_dir).split(os.sep)
    patient, video = parts[-2], parts[-1]
    return VideoMeta(
        patient=patient, video=video, dir=video_dir,
        indices=[r[0] for r in rows],
        frames=[r[1] for r in rows],
        classes=[r[2] for r in rows],
    )


def build_index(root: str, split_dir: str = "Train_crop",
                exclude: set[str] | None = None) -> list[VideoMeta]:
    """Parse every video under <root>/<split_dir>, sorted by (patient, video).
    Videos whose key is in `exclude` (default: EXCLUDE_VIDEOS) are dropped."""
    exclude = EXCLUDE_VIDEOS if exclude is None else set(exclude)
    base = os.path.join(root, split_dir)
    metas = []
    for jf in sorted(glob.glob(os.path.join(base, "*", "*", "labels.json"))):
        m = parse_video(os.path.dirname(jf))
        if m is not None and m.key not in exclude:
            metas.append(m)
    metas.sort(key=lambda m: (m.patient, m.video))
    return metas


def patients_of(metas: list[VideoMeta]) -> list[str]:
    return sorted({m.patient for m in metas})


def patient_split(
    metas: list[VideoMeta],
    val_patients: list[str] | None = None,
    n_val: int = 2,
    seed: int = 0,
) -> tuple[list[VideoMeta], list[VideoMeta]]:
    """Split videos into (train, val) by PATIENT so no patient leaks across.
    If val_patients is None, pick n_val patients deterministically from `seed`."""
    all_pat = patients_of(metas)
    if val_patients is None:
        rng = np.random.default_rng(seed)
        val_patients = sorted(rng.choice(all_pat, size=n_val, replace=False).tolist())
    val_set = set(val_patients)
    unknown = val_set - set(all_pat)
    if unknown:
        raise ValueError(f"val patients not in dataset: {sorted(unknown)}")
    train = [m for m in metas if m.patient not in val_set]
    val = [m for m in metas if m.patient in val_set]
    return train, val


def class_counts(metas: list[VideoMeta]) -> np.ndarray:
    counts = np.zeros(tree.NUM_CLASSES, dtype=np.int64)
    for m in metas:
        for c in m.classes:
            counts[c] += 1
    return counts


def class_weights(metas: list[VideoMeta], cap: float = 20.0) -> np.ndarray:
    """Inverse-frequency weights (normalized to mean 1), capped to avoid a few
    rare segments dominating the loss. Absent classes get weight = cap."""
    counts = class_counts(metas).astype(np.float64)
    with np.errstate(divide="ignore"):
        w = counts.sum() / (tree.NUM_CLASSES * counts)
    w[~np.isfinite(w)] = cap
    w = np.minimum(w, cap)
    w = w / w.mean()
    return w.astype(np.float32)


# --------------------------------------------------------------------------- #
# Torch datasets (import torch lazily so the metadata layer works without it)  #
# --------------------------------------------------------------------------- #
def load_image(path: str, size: int = 224):
    import torch
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _make_frame_dataset():
    import torch

    class FrameDataset(torch.utils.data.Dataset):
        """Flat (image, class_id) over all frames — for the backbone baseline."""

        def __init__(self, metas: list[VideoMeta], size: int = 224):
            self.size = size
            self.samples = [
                (os.path.join(m.dir, fn), c)
                for m in metas for fn, c in zip(m.frames, m.classes)
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, i):
            path, c = self.samples[i]
            return load_image(path, self.size), c

    return FrameDataset


def _make_video_dataset():
    import torch

    class VideoDataset(torch.utils.data.Dataset):
        """One item = one whole video: (images [T,3,H,W], labels [T]).

        The temporal head consumes ordered sequences, so batching is per-video
        (or use a collate that pads). If `feature_dir` is given, loads cached
        per-frame features (<key>.npy of shape [T, D]) instead of pixels.
        """

        def __init__(self, metas: list[VideoMeta], size: int = 224,
                     feature_dir: str | None = None):
            self.metas = metas
            self.size = size
            self.feature_dir = feature_dir

        def __len__(self):
            return len(self.metas)

        def __getitem__(self, i):
            m = self.metas[i]
            labels = torch.tensor(m.classes, dtype=torch.long)
            if self.feature_dir is not None:
                feats = np.load(os.path.join(self.feature_dir, m.patient,
                                             f"{m.video}.npy"))
                return torch.from_numpy(feats).float(), labels, m.key
            imgs = torch.stack([load_image(os.path.join(m.dir, fn), self.size)
                                for fn in m.frames])
            return imgs, labels, m.key

    return VideoDataset


def FrameDataset(*args, **kwargs):
    return _make_frame_dataset()(*args, **kwargs)


def VideoDataset(*args, **kwargs):
    return _make_video_dataset()(*args, **kwargs)
