"""Global monotonic decoding.

Given per-frame class scores for one video, find the single highest-scoring label
sequence that respects the airway structure (a monotonic descent: stay in a class
or move strictly deeper, no revisits). This is Viterbi over a constrained
transition graph -- it decides all block boundaries jointly instead of committing
greedily frame by frame, so a noisy frame is outvoted by its neighbours.

The number of blocks (1..4) falls out of the DP automatically: staying gives 1
block; each allowed advance adds one, and depth caps at 4 levels.
"""
from __future__ import annotations
import numpy as np

NEG_INF = -1e30


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise log-softmax for [T, C] logits."""
    z = logits - logits.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def viterbi_decode(
    log_probs: np.ndarray,
    transition_mask: np.ndarray,
    switch_penalty: float = 0.0,
    start_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Constrained Viterbi.

    Args:
        log_probs: [T, C] per-frame log-probabilities (emissions).
        transition_mask: [C, C] bool; mask[i, j] = i may be followed by j.
        switch_penalty: >= 0, subtracted from the score whenever the label
            changes (i != j). Discourages spurious over-segmentation.
        start_mask: optional [C] bool of classes allowed at frame 0 (default: any).

    Returns:
        (labels [T] int64, total_score float).
    """
    log_probs = np.asarray(log_probs, dtype=np.float64)
    T, C = log_probs.shape
    assert transition_mask.shape == (C, C)

    # transition score matrix: 0 if allowed & same, -switch_penalty if allowed &
    # different, -inf if forbidden.
    trans = np.where(transition_mask, 0.0, NEG_INF)
    off_diag = ~np.eye(C, dtype=bool)
    trans = trans - switch_penalty * (off_diag & transition_mask)

    dp = np.full((T, C), NEG_INF)
    back = np.zeros((T, C), dtype=np.int64)

    dp[0] = log_probs[0]
    if start_mask is not None:
        dp[0] = np.where(start_mask, dp[0], NEG_INF)

    for t in range(1, T):
        # cand[p, c] = dp[t-1, p] + trans[p, c]
        cand = dp[t - 1][:, None] + trans
        back[t] = np.argmax(cand, axis=0)
        dp[t] = log_probs[t] + cand[back[t], np.arange(C)]

    labels = np.zeros(T, dtype=np.int64)
    labels[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 1, 0, -1):
        labels[t - 1] = back[t, labels[t]]
    return labels, float(dp[-1, labels[-1]])


def greedy_decode(log_probs: np.ndarray) -> np.ndarray:
    """Unconstrained per-frame argmax (baseline for comparison)."""
    return np.asarray(log_probs).argmax(axis=1).astype(np.int64)


def is_valid(labels, transition_mask: np.ndarray) -> bool:
    """True if every consecutive transition in `labels` is permitted."""
    labels = np.asarray(labels)
    return all(bool(transition_mask[a, b]) for a, b in zip(labels[:-1], labels[1:]))


def num_blocks(labels) -> int:
    """Count of contiguous constant-label runs."""
    labels = np.asarray(labels)
    if len(labels) == 0:
        return 0
    return int(1 + (labels[1:] != labels[:-1]).sum())
