"""Cache per-frame DINOv2 features for every video, so the temporal head trains
on light [T, D] feature files instead of re-encoding pixels each epoch.

Run on the server (needs GPU + DINOv2 download):
    python -m airway_localization.extract_features \
        --root dataset --out features --backbone dinov2_vitb14 --batch 128
"""
from __future__ import annotations
import argparse
import os

import numpy as np
import torch

from .data import dataset as D
from .models.backbone import build_backbone


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--split_dir", default="Train_crop")
    ap.add_argument("--out", default="features")
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--repo_dir", default=None,
                    help="local dinov2 repo clone (for offline/air-gapped servers)")
    ap.add_argument("--weights", default=None,
                    help="local dinov2_<name>_pretrain.pth (for offline load)")
    ap.add_argument("--hf_model", default=None,
                    help="local HuggingFace model folder for DINOv3 (e.g. dinov3-vitb16)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    model, dim = build_backbone(args.backbone, args.repo_dir, args.weights, args.hf_model)
    model.eval().to(device)

    metas = D.build_index(args.root, args.split_dir)
    print(f"{len(metas)} videos -> {args.out} (embed_dim={dim}, device={device})")

    for k, m in enumerate(metas):
        paths = [os.path.join(m.dir, fn) for fn in m.frames]
        feats = []
        for i in range(0, len(paths), args.batch):
            imgs = torch.stack([D.load_image(p, args.size) for p in paths[i:i + args.batch]])
            feats.append(model(imgs.to(device)).float().cpu().numpy())
        feats = np.concatenate(feats, axis=0)          # [T, D]
        assert feats.shape[0] == len(m)
        out_dir = os.path.join(args.out, m.patient)
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, f"{m.video}.npy"), feats)
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(metas)}")
    print("done.")


if __name__ == "__main__":
    main()
