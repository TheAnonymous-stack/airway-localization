"""DINOv2 backbone + frame classifier.

The backbone produces a per-frame embedding; a linear head over it is the
frame-only baseline, and the same embeddings feed the temporal head. DINOv2 is
loaded from torch.hub (needs one-time download on the server).
"""
from __future__ import annotations
import os
import torch
import torch.nn as nn

DINOV2_EMBED_DIM = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
    "dinov2_vitg14": 1536,
}


def build_backbone(name: str = "dinov2_vitb14", repo_dir: str | None = None,
                   weights: str | None = None):
    """Load a DINOv2 ViT. Returns (model, embed_dim).

    Online: downloads from torch.hub (needs internet).
    Offline (air-gapped server): pass `repo_dir` = a local clone of
    github.com/facebookresearch/dinov2 and `weights` = a local
    dinov2_<name>_pretrain.pth. Both also read from env vars DINOV2_REPO /
    DINOV2_WEIGHTS so callers that don't plumb them through still work.
    """
    if name not in DINOV2_EMBED_DIM:
        raise ValueError(f"unknown backbone {name!r}; choices: {list(DINOV2_EMBED_DIM)}")
    repo_dir = repo_dir or os.environ.get("DINOV2_REPO")
    weights = weights or os.environ.get("DINOV2_WEIGHTS")

    if repo_dir:  # offline: build arch from local repo, load local weights
        model = torch.hub.load(repo_dir, name, source="local", pretrained=False)
        if not weights:
            raise ValueError(
                "offline load needs local weights: pass weights=/path/to/"
                f"{name}_pretrain.pth (or set DINOV2_WEIGHTS)")
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    else:
        model = torch.hub.load("facebookresearch/dinov2", name)
    return model, DINOV2_EMBED_DIM[name]


class FrameClassifier(nn.Module):
    """DINOv2 backbone + linear head. Also usable as a feature extractor.

    freeze_backbone=True gives a linear-probe (cheap; good first sanity run);
    False fine-tunes end-to-end (the plan's default for best performance).
    """

    def __init__(self, num_classes: int, name: str = "dinov2_vitb14",
                 freeze_backbone: bool = False, repo_dir: str | None = None,
                 weights: str | None = None):
        super().__init__()
        self.backbone, self.embed_dim = build_backbone(name, repo_dir, weights)
        self.frozen = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        self.head = nn.Linear(self.embed_dim, num_classes)

    def features(self, images: torch.Tensor) -> torch.Tensor:
        """images [B,3,H,W] -> embeddings [B, D]."""
        if self.frozen:
            with torch.no_grad():
                return self.backbone(images)
        return self.backbone(images)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(images))
