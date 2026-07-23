"""Bidirectional temporal head.

Consumes a whole video's per-frame features (from the backbone) and outputs
per-frame class logits. Bidirectional is valid because evaluation is offline
(all frames of a video are visible at once). Handles variable-length videos via
padding + packed sequences with a per-frame loss mask.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiGRUHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden: int = 256,
                 layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_dim, hidden_size=hidden, num_layers=layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(2 * hidden)
        self.classifier = nn.Linear(2 * hidden, num_classes)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None):
        """feats: [B, T, D] (padded). lengths: [B] true lengths (optional).
        Returns logits [B, T, C]."""
        if lengths is not None:
            packed = pack_padded_sequence(feats, lengths.cpu(), batch_first=True,
                                          enforce_sorted=False)
            out, _ = self.gru(packed)
            out, _ = pad_packed_sequence(out, batch_first=True,
                                         total_length=feats.size(1))
        else:
            out, _ = self.gru(feats)
        return self.classifier(self.norm(out))


def pad_collate(batch):
    """Collate (feats [T,D], labels [T], key) items into a padded batch.
    Returns feats [B,Tmax,D], labels [B,Tmax] (pad=-100), lengths [B], keys."""
    feats, labels, keys = zip(*batch)
    lengths = torch.tensor([f.size(0) for f in feats], dtype=torch.long)
    Tmax = int(lengths.max())
    D = feats[0].size(1)
    B = len(feats)
    fpad = torch.zeros(B, Tmax, D)
    lpad = torch.full((B, Tmax), -100, dtype=torch.long)  # -100 = ignore_index
    for i, (f, l) in enumerate(zip(feats, labels)):
        fpad[i, : f.size(0)] = f
        lpad[i, : l.size(0)] = l
    return fpad, lpad, lengths, list(keys)
