# Airway Localization

Video-based anatomical airway localization in bronchoscopy: classify each frame of
an endoscopic video into one of **26 airway locations**, exploiting the fact that a
video is a **monotonic descent** through the airway tree (trachea → main → lobe →
segment). Pipeline: `DINOv2 backbone → bidirectional temporal head → monotonic decoder`.

See `../.claude/plans/i-want-you-to-fuzzy-volcano.md` for the full plan/rationale.

## Layout
```
data/tree.py       label scheme (26 classes), airway topology, transition masks
data/dataset.py    parsing, patient split, class weights, torch datasets
decode/monotonic.py global Viterbi decoding over the transition graph
models/backbone.py  DINOv2 + linear frame classifier / feature extractor
models/temporal.py  BiGRU head + variable-length collate
eval.py            frame + sequence metrics (class-balanced; with/without decoder)
extract_features.py cache per-frame DINOv2 features
train.py           baseline (frame) and temporal training
```

## Usage (server, GPU)
```bash
pip install -r requirements.txt

# 1. cache DINOv2 features
python -m airway_localization.extract_features --root dataset --out features

# 2. train the temporal model (val = 2 held-out patients)
python -m airway_localization.train temporal --features features \
    --val_patients 509 679 --epochs 40 --save temporal.pt

# (optional) frame-only baseline
python -m airway_localization.train baseline --root dataset \
    --val_patients 509 679 --epochs 10 --freeze
```

## Notes
- Label 18 (LB7) is dropped (0 frames) → 26 classes.
- Split is **patient-level** (no leakage). Test set is deferred.
- Decoder transition prior is built from **train** sequences only.
- Frames are ordered by filename index (robust to non-contiguous numbering).
- Do **not** horizontal-flip in augmentation — L/R is anatomically meaningful.
