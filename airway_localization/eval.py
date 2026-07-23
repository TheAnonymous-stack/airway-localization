"""Evaluation metrics.

Two families, per the plan:
  - frame-level, class-balanced (so a model can't win by only nailing the common
    trachea/main frames): per-class recall, macro-F1, balanced accuracy, confusion.
  - sequence-level (per video, frames in order): per-video accuracy, per-depth-level
    accuracy, block-sequence edit distance, and boundary-localization F1.

`evaluate_videos` takes a list of (y_true, y_pred) arrays (one per video) so it can
report both families, and is meant to be called twice -- with and without the
monotonic decoder -- to isolate the decoder's contribution.
"""
from __future__ import annotations
import numpy as np
from collections import Counter
from itertools import groupby

from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)

from .data import tree


# --------------------------------------------------------------------------- #
# frame-level                                                                  #
# --------------------------------------------------------------------------- #
def frame_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(tree.NUM_CLASSES))
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "per_class_recall": recall_score(y_true, y_pred, labels=labels,
                                         average=None, zero_division=0),
    }


def per_depth_accuracy(y_true, y_pred) -> dict:
    """Accuracy computed within each anatomical depth level (which frames truly
    belong to trachea / main / lobe / segment)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    names = {0: "trachea", 1: "main", 2: "lobe", 3: "segment"}
    out = {}
    for d, name in names.items():
        m = tree.DEPTH[y_true] == d
        out[name] = float((y_true[m] == y_pred[m]).mean()) if m.any() else float("nan")
    return out


def confusion(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(tree.NUM_CLASSES)))


# --------------------------------------------------------------------------- #
# sequence-level                                                               #
# --------------------------------------------------------------------------- #
def collapse_blocks(labels):
    """[labels] -> list of (label, start, end_exclusive) contiguous runs."""
    out, i = [], 0
    for lab, grp in groupby(labels):
        n = len(list(grp))
        out.append((int(lab), i, i + n))
        i += n
    return out


def block_label_sequence(labels):
    return [lab for lab, _ in groupby(labels)]


def block_edit_distance(y_true, y_pred) -> int:
    """Levenshtein distance between the two block-label sequences (how many block
    insert/delete/substitutions to turn predicted structure into the true one)."""
    a = block_label_sequence(y_true)
    b = block_label_sequence(y_pred)
    m, n = len(a), len(b)
    dp = np.zeros((m + 1, n + 1), dtype=np.int64)
    dp[:, 0] = np.arange(m + 1)
    dp[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return int(dp[m, n])


def _boundaries(labels):
    """Frame positions where the label changes (start index of each new block>0)."""
    return {s for _, s, _ in collapse_blocks(labels)[1:]}


def boundary_prf(y_true, y_pred, tol: int = 3) -> tuple[int, int, int]:
    """Match predicted block boundaries to true ones within +/- tol frames.
    Returns (true_positives, n_pred, n_true) for later aggregation into P/R/F1."""
    gt = sorted(_boundaries(y_true))
    pr = sorted(_boundaries(y_pred))
    used = [False] * len(gt)
    tp = 0
    for p in pr:
        for k, g in enumerate(gt):
            if not used[k] and abs(p - g) <= tol:
                used[k] = True
                tp += 1
                break
    return tp, len(pr), len(gt)


# --------------------------------------------------------------------------- #
# aggregate                                                                    #
# --------------------------------------------------------------------------- #
def evaluate_videos(pairs, boundary_tol: int = 3) -> dict:
    """pairs: iterable of (y_true, y_pred) arrays, one per video.

    Frame metrics are pooled over all frames; sequence metrics are averaged per
    video (so a long video doesn't dominate), except boundary P/R/F1 which is
    micro-averaged over all boundaries.
    """
    pairs = [(np.asarray(t), np.asarray(p)) for t, p in pairs]
    all_true = np.concatenate([t for t, _ in pairs])
    all_pred = np.concatenate([p for _, p in pairs])

    fm = frame_metrics(all_true, all_pred)
    per_video_acc = np.mean([(t == p).mean() for t, p in pairs])
    edit = np.mean([block_edit_distance(t, p) for t, p in pairs])

    tp = fp_denom = fn_denom = 0
    for t, p in pairs:
        b_tp, n_pred, n_true = boundary_prf(t, p, tol=boundary_tol)
        tp += b_tp; fp_denom += n_pred; fn_denom += n_true
    prec = tp / fp_denom if fp_denom else float("nan")
    rec = tp / fn_denom if fn_denom else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if prec and rec and prec + rec > 0 else 0.0

    return {
        "n_videos": len(pairs),
        "n_frames": int(len(all_true)),
        "frame_accuracy": fm["accuracy"],
        "balanced_accuracy": fm["balanced_accuracy"],
        "macro_f1": fm["macro_f1"],
        "per_video_accuracy": float(per_video_acc),
        "per_depth_accuracy": per_depth_accuracy(all_true, all_pred),
        "block_edit_distance": float(edit),
        "boundary_precision": float(prec),
        "boundary_recall": float(rec),
        "boundary_f1": float(f1),
        "per_class_recall": fm["per_class_recall"],
    }


def format_report(metrics: dict, title: str = "") -> str:
    lines = [f"== {title} ==" if title else "=="]
    for k in ["n_videos", "n_frames", "frame_accuracy", "balanced_accuracy",
              "macro_f1", "per_video_accuracy", "block_edit_distance",
              "boundary_precision", "boundary_recall", "boundary_f1"]:
        v = metrics[k]
        lines.append(f"  {k:22s}: {v:.4f}" if isinstance(v, float) else
                     f"  {k:22s}: {v}")
    lines.append("  per_depth_accuracy   : " +
                 ", ".join(f"{k}={v:.3f}" for k, v in metrics["per_depth_accuracy"].items()))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# error analysis (where do mistakes go?)                                       #
# --------------------------------------------------------------------------- #
def _stack(pairs):
    yt = np.concatenate([np.asarray(t) for t, _ in pairs])
    yp = np.concatenate([np.asarray(p) for _, p in pairs])
    return yt, yp


def confusion_report(pairs, top_k: int = 3) -> str:
    """Per-class accuracy + where the errors go, plus an anatomical breakdown of
    segment mistakes (parent lobe vs sibling segment vs wrong branch)."""
    yt, yp = _stack(pairs)
    cm = confusion(yt, yp)
    name = tree.CLASS_NAME

    lines = ["\n== per-class error distribution (true -> predicted) =="]
    for c in range(tree.NUM_CLASSES):
        support = int(cm[c].sum())
        if support == 0:
            lines.append(f"  {name[c]:20s} (absent in eval set)")
            continue
        acc = cm[c, c] / support
        row = cm[c].copy(); row[c] = 0
        top = [(j, row[j]) for j in np.argsort(row)[::-1] if row[j] > 0][:top_k]
        wr = ", ".join(f"{name[j]} {100*ct/support:.0f}%" for j, ct in top) or "-"
        lines.append(f"  {name[c]:20s} n={support:5d} acc={acc:.2f} | top wrong: {wr}")

    # anatomical breakdown of SEGMENT errors
    seg = tree.DEPTH[yt] == 3
    wrong = seg & (yt != yp)
    buckets = Counter()
    for a, b in zip(yt[wrong], yp[wrong]):
        parent = tree.parent_of(a)
        if b == parent:
            buckets["predicted the PARENT lobe"] += 1
        elif tree.DEPTH[b] == 3 and tree.parent_of(b) == parent:
            buckets["SIBLING segment (same lobe)"] += 1
        elif tree.is_ancestor(b, a):
            buckets["coarser ancestor (main/trachea)"] += 1
        else:
            buckets["OTHER branch (gross error)"] += 1
    n_seg_wrong = int(wrong.sum())
    lines.append(f"\n  segment frames misclassified: {n_seg_wrong} "
                 f"(of {int(seg.sum())} segment frames)")
    for k, v in buckets.most_common():
        lines.append(f"    {k:34s}: {v:5d} ({100*v/max(n_seg_wrong,1):.0f}%)")
    return "\n".join(lines)


def error_locality_report(pairs, tol: int = 3) -> str:
    """Split mispredictions by *where in the block* they occur: near a true label
    transition (tolerable jitter) vs deep inside a block (serious). Also reports
    'interior accuracy' -- accuracy on frames far from any boundary, the frames
    the model really should get right."""
    b_err = i_err = 0
    i_frames = i_correct = b_frames = b_correct = 0
    for yt, yp in pairs:
        yt = np.asarray(yt); yp = np.asarray(yp)
        n = len(yt)
        changes = np.where(yt[1:] != yt[:-1])[0] + 1          # block-start indices
        if len(changes) == 0:                                  # single-block video
            dist = np.full(n, n + 1)
        else:
            idx = np.arange(n)
            dist = np.min(np.abs(idx[:, None] - changes[None, :]), axis=1)
        near = dist <= tol
        err = yt != yp
        b_err += int((err & near).sum()); i_err += int((err & ~near).sum())
        i_frames += int((~near).sum()); i_correct += int((~err & ~near).sum())
        b_frames += int(near.sum()); b_correct += int((~err & near).sum())

    total = b_err + i_err
    lines = [f"\n== error locality (boundary tolerance = +/-{tol} frames) =="]
    lines.append(f"  misclassified frames: {total}")
    if total:
        lines.append(f"    at a boundary : {b_err:5d} ({100*b_err/total:3.0f}%)  <- tolerable jitter")
        lines.append(f"    interior      : {i_err:5d} ({100*i_err/total:3.0f}%)  <- serious")
    if i_frames:
        lines.append(f"  INTERIOR accuracy (frames >{tol} from any boundary): "
                     f"{i_correct/i_frames:.3f}   [{i_correct}/{i_frames}]")
    if b_frames:
        lines.append(f"  boundary-region accuracy: {b_correct/b_frames:.3f}")
    return "\n".join(lines)


def save_confusion_png(pairs, path: str, normalize: bool = True):
    """Row-normalized confusion heatmap (true rows, predicted cols)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yt, yp = _stack(pairs)
    cm = confusion(yt, yp).astype(float)
    if normalize:
        with np.errstate(invalid="ignore"):
            cm = cm / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)
    names = [tree.CLASS_NAME[i] for i in range(tree.NUM_CLASSES)]
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(tree.NUM_CLASSES)); ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticks(range(tree.NUM_CLASSES)); ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Confusion (row-normalized)")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=140)
    plt.close(fig)
    print("wrote", path)
