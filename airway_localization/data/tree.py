"""Airway anatomy: label scheme, tree topology, depth levels, and the monotonic
transition mask used by the decoder.

Source of truth:
  - label.txt (original label ids -> anatomical names)
  - AirwayLocalization.pptx slide 3 (which segments belong to which lobe/main)

Label 18 (LB7) is intentionally dropped (0 frames in the data, mentor-confirmed),
leaving 26 classes. We map the original ids to contiguous class ids 0..25 in a
fixed, human-readable order: trachea, mains, lobes, then segments.
"""
from __future__ import annotations
import numpy as np

# ---- original label ids (from label.txt) ------------------------------------
ORIG_NAME = {
    0: "LB1+2", 1: "LB3", 2: "LB4", 3: "LB5", 4: "LB6", 5: "LB8", 6: "LB9",
    7: "LB10", 8: "RB1", 9: "RB2", 10: "RB3", 11: "RB4", 12: "RB5", 13: "RB6",
    14: "RB7", 15: "RB8", 16: "RB9", 17: "RB10", 18: "LB7",  # 18 is dropped
    100: "trachea", 101: "Left", 102: "Right",
    107: "Left Upper Lobe", 108: "Left Lower Lobe",
    109: "Right Upper Lobe", 110: "Right Middle Lobe", 111: "Right Lower Lobe",
}

IGNORED_ORIG = 18  # LB7

# ---- contiguous class order (fixed) -----------------------------------------
# 0: trachea | 1-2: mains | 3-7: lobes | 8-25: segments (orig id = idx - 8)
KEPT_ORIG = [100, 101, 102, 107, 108, 109, 110, 111] + list(range(0, 18))
assert IGNORED_ORIG not in KEPT_ORIG
NUM_CLASSES = len(KEPT_ORIG)  # 26

ORIG_TO_CLASS = {orig: i for i, orig in enumerate(KEPT_ORIG)}
CLASS_TO_ORIG = {i: orig for i, orig in enumerate(KEPT_ORIG)}
CLASS_NAME = {i: ORIG_NAME[orig] for i, orig in CLASS_TO_ORIG.items()}

# ---- tree topology, in ORIGINAL ids (from slide 3) --------------------------
CHILDREN_ORIG = {
    100: [101, 102],                # trachea -> L / R main
    101: [107, 108],                # Left main -> LUL, LLL
    102: [109, 110, 111],           # Right main -> RUL, RML, RLL
    107: [0, 1, 2, 3],              # LUL -> LB1+2, LB3, LB4, LB5
    108: [4, 5, 6, 7],              # LLL -> LB6, LB8, LB9, LB10  (LB7 dropped)
    109: [8, 9, 10],                # RUL -> RB1, RB2, RB3
    110: [11, 12],                  # RML -> RB4, RB5
    111: [13, 14, 15, 16, 17],      # RLL -> RB6..RB10
}

# ---- depth per class --------------------------------------------------------
# 0: trachea | 1: main | 2: lobe | 3: segment
def _depth_orig(orig: int) -> int:
    if orig == 100:
        return 0
    if orig in (101, 102):
        return 1
    if 107 <= orig <= 111:
        return 2
    if 0 <= orig <= 17:
        return 3
    raise ValueError(f"no depth for orig id {orig}")

DEPTH = np.array([_depth_orig(CLASS_TO_ORIG[i]) for i in range(NUM_CLASSES)], dtype=np.int64)

# ---- parent/children in CLASS-id space + ancestor relation ------------------
_children_class: dict[int, list[int]] = {i: [] for i in range(NUM_CLASSES)}
_parent_class: dict[int, int | None] = {i: None for i in range(NUM_CLASSES)}
for p_orig, kids in CHILDREN_ORIG.items():
    p = ORIG_TO_CLASS[p_orig]
    for k_orig in kids:
        k = ORIG_TO_CLASS[k_orig]
        _children_class[p].append(k)
        _parent_class[k] = p


def is_ancestor(a: int, b: int) -> bool:
    """True if class `a` is a strict ancestor of class `b` in the airway tree."""
    cur = _parent_class[b]
    while cur is not None:
        if cur == a:
            return True
        cur = _parent_class[cur]
    return False


def parent_of(c: int) -> int | None:
    """Immediate parent class of `c` in the airway tree (None for trachea)."""
    return _parent_class[c]


def build_anatomical_mask() -> np.ndarray:
    """[C, C] bool. Strict textbook nesting: stay, or advance to a descendant on
    the same root->leaf path. Mentor-confirmed correct: the only training video
    that violated it (Train_crop/272/12_crop, an impossible RUL -> RB4) is invalid
    and excluded (see dataset.EXCLUDE_VIDEOS). This is the decoder's default prior.
    DEPTH_MONOTONIC_MASK remains as a looser fallback if ever needed.
    """
    C = NUM_CLASSES
    mask = np.zeros((C, C), dtype=bool)
    for i in range(C):
        mask[i, i] = True
        for j in range(C):
            if DEPTH[j] > DEPTH[i] and is_ancestor(i, j):
                mask[i, j] = True
    return mask


def build_depth_monotonic_mask() -> np.ndarray:
    """[C, C] bool. The invariant that holds for 100% of videos (0 revisits,
    depth non-decreasing): stay in the same class, or move to any *strictly
    deeper* class. Never caps ground-truth reachability. Decoder default.
    """
    C = NUM_CLASSES
    mask = np.zeros((C, C), dtype=bool)
    for i in range(C):
        mask[i, i] = True
        for j in range(C):
            if DEPTH[j] > DEPTH[i]:
                mask[i, j] = True
    return mask


def build_empirical_mask(sequences, base: np.ndarray | None = None) -> np.ndarray:
    """[C, C] bool of transitions actually observed in `sequences` (each a list
    of class ids), optionally OR-ed onto a `base` prior. Self-transitions always
    allowed. Captures data quirks (e.g. RUL->RB4) while pruning never-seen ones.
    """
    C = NUM_CLASSES
    mask = np.zeros((C, C), dtype=bool) if base is None else base.copy()
    np.fill_diagonal(mask, True)
    for seq in sequences:
        for a, b in zip(seq, seq[1:]):
            mask[a, b] = True
    return mask


ANATOMICAL_MASK = build_anatomical_mask()
DEPTH_MONOTONIC_MASK = build_depth_monotonic_mask()

MAX_DEPTH = int(DEPTH.max())          # 3
MAX_BLOCKS = MAX_DEPTH + 1            # 4 (trachea->main->lobe->segment)
