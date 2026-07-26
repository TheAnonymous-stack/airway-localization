"""Training entry point.

Modes:
  temporal  -- train the BiGRU head on cached per-frame features (main model).
  cv        -- leave-one-patient-out cross-validation of the temporal model,
               aggregating out-of-fold predictions for a robust score + confusion.
  baseline  -- fine-tune DINOv2 + linear head on individual frames.

temporal/cv keep the BEST-validation checkpoint (by decoder macro-F1) with early
stopping, and print a per-class error distribution + confusion heatmap. Validation
always reports metrics WITH and WITHOUT the monotonic decoder. The decoder's
transition prior is the mentor-confirmed anatomical tree.

Examples (server, --split_dir Train):
    python -m airway_localization.train temporal --features features \
        --split_dir Train --val_patients 509 679 --epochs 40 --save temporal.pt
    python -m airway_localization.train cv --features features --split_dir Train --epochs 40
"""
from __future__ import annotations
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import eval as E
from .data import dataset as D, tree
from .decode import monotonic as M
from .models.backbone import FrameClassifier
from .models.temporal import BiGRUHead, pad_collate
from .validate_testset import validate_video


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def _evaluate(model, loader, mask, dev, switch_penalty, tag=""):
    """Returns (raw_metrics, dec_metrics, dec_pairs). dec_pairs is the list of
    (y_true, y_pred) after the monotonic decoder, for confusion analysis."""
    model.eval()
    raw_pairs, dec_pairs = [], []
    for feats, labels, lengths, _ in loader:
        logits = model(feats.to(dev), lengths)[0, : lengths[0]]      # [T, C]
        lp = torch.log_softmax(logits, dim=1).cpu().numpy()
        y = labels[0, : lengths[0]].numpy()
        raw_pairs.append((y, lp.argmax(1)))
        dec, _ = M.viterbi_decode(lp, mask, switch_penalty=switch_penalty)
        dec_pairs.append((y, dec))
    raw_metrics = E.evaluate_videos(raw_pairs)
    dec_metrics = E.evaluate_videos(dec_pairs)
    if tag:
        print(f"\n### {tag}")
        print(E.format_report(raw_metrics, "raw per-frame argmax"))
        print(E.format_report(dec_metrics, "with monotonic decoder"))
    return raw_metrics, dec_metrics, dec_pairs


def _train_temporal_model(train, val, args, dev, verbose=True):
    """Train a BiGRU head; keep the best-val-macro-F1 checkpoint with early
    stopping. Returns dict: best {macro_f1, epoch, state, pairs}, history, in_dim."""
    weights = torch.tensor(D.class_weights(train))
    mask = tree.ANATOMICAL_MASK
    has_val = len(val) > 0                        # no val -> train all, fixed epochs
    tr_ds = D.VideoDataset(train, feature_dir=args.features)
    tr_ld = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, collate_fn=pad_collate)
    va_ld = (DataLoader(D.VideoDataset(val, feature_dir=args.features),
                        batch_size=1, collate_fn=pad_collate) if has_val else None)

    in_dim = tr_ds[0][0].shape[1]
    model = BiGRUHead(in_dim, tree.NUM_CLASSES, hidden=args.hidden,
                      layers=args.layers, dropout=args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    crit = nn.CrossEntropyLoss(weight=weights.to(dev), ignore_index=-100)

    best = {"macro_f1": -1.0, "epoch": 0, "state": None, "pairs": None, "metrics": None}
    since_improve, history = 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for feats, labels, lengths, _ in tr_ld:
            feats, labels = feats.to(dev), labels.to(dev)
            logits = model(feats, lengths)
            loss = crit(logits.reshape(-1, tree.NUM_CLASSES), labels.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * feats.size(0)
        rec = {"epoch": ep, "train_loss": tot / len(tr_ds)}

        if has_val and (ep % args.eval_every == 0 or ep == args.epochs):
            tag = f"epoch {ep} (train_loss {rec['train_loss']:.4f})" if verbose else ""
            raw_m, dec_m, dec_pairs = _evaluate(model, va_ld, mask, dev,
                                                args.switch_penalty, tag=tag)
            rec["val_macro_f1_raw"] = raw_m["macro_f1"]
            rec["val_macro_f1_dec"] = dec_m["macro_f1"]
            rec["val_balanced_acc_dec"] = dec_m["balanced_accuracy"]
            rec["val_per_video_acc_dec"] = dec_m["per_video_accuracy"]
            if dec_m["macro_f1"] > best["macro_f1"]:
                best = {"macro_f1": dec_m["macro_f1"], "epoch": ep, "metrics": dec_m,
                        "state": {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()},
                        "pairs": dec_pairs}
                since_improve = 0
            else:
                since_improve += 1
                if args.patience and since_improve >= args.patience:
                    history.append(rec)
                    if verbose:
                        print(f"early stop at epoch {ep} "
                              f"(no val gain for {args.patience} evals)")
                    break
        history.append(rec)
    if not has_val:                              # keep the final model (no selection)
        best = {"macro_f1": None, "epoch": args.epochs, "metrics": None, "pairs": None,
                "state": {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}}
    return best, history, in_dim


def _clean_index(root, split_dir):
    """build_index (auto-skips unlabeled videos), then drop any video the
    validator flags (partial labels, csv/json mismatch, invalid path)."""
    metas = D.build_index(root, split_dir)
    clean, excluded = [], []
    for m in metas:
        (excluded if validate_video(m.dir) else clean).append(m)
    if excluded:
        print(f"  excluded {len(excluded)} flagged test video(s): "
              f"{[m.key for m in excluded]}")
    return clean


def _eval_on_set(state, in_dim, metas, features_dir, args, dev, tag):
    """Load a model from `state` and evaluate it on `metas` (with cached features)."""
    model = BiGRUHead(in_dim, tree.NUM_CLASSES, hidden=args.hidden,
                      layers=args.layers, dropout=args.dropout).to(dev)
    model.load_state_dict(state)
    ld = DataLoader(D.VideoDataset(metas, feature_dir=features_dir),
                    batch_size=1, collate_fn=pad_collate)
    _, dec_m, dec_pairs = _evaluate(model, ld, tree.ANATOMICAL_MASK, dev,
                                    args.switch_penalty, tag=tag)
    try:
        print(E.error_locality_report(dec_pairs))
        print(E.confusion_report(dec_pairs))
        E.save_confusion_png(dec_pairs, args.confusion_png)
    except Exception as e:
        print("analysis skipped:", e)
    return dec_m


# --------------------------------------------------------------------------- #
def run_temporal(args):
    dev = _device()
    metas = D.build_index(args.root, args.split_dir)
    if args.exclude_patients:
        metas = [m for m in metas if m.patient not in set(args.exclude_patients)]
        print(f"excluded training patients {args.exclude_patients}")
    train, val = D.patient_split(metas, val_patients=args.val_patients, seed=args.seed)
    print(f"train {len(train)} vids / val {len(val)} vids "
          f"({len(D.patients_of(train))} train patients) | device {dev}")

    best, history, in_dim = _train_temporal_model(train, val, args, dev)
    with open(args.log, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nwrote log -> {args.log}")
    if best["macro_f1"] is not None:
        print(f"BEST val macro-F1 (decoder) = {best['macro_f1']:.4f} at epoch {best['epoch']}")
    else:
        print(f"trained {args.epochs} epochs on all patients (no val / no early stopping)")

    if args.save and best["state"]:
        torch.save({"state_dict": best["state"], "in_dim": in_dim}, args.save)
        print(f"saved checkpoint (epoch {best['epoch']}) -> {args.save}")

    # Final evaluation on a held-out test split, if requested.
    if args.test_split_dir and args.test_features:
        test_metas = _clean_index(args.test_root or args.root, args.test_split_dir)
        print(f"\n=== FINAL TEST EVALUATION on {args.test_split_dir}: "
              f"{len(test_metas)} clean videos, {len(D.patients_of(test_metas))} patients ===")
        _eval_on_set(best["state"], in_dim, test_metas, args.test_features, args,
                     dev, tag="TEST SET")
    elif best["pairs"]:                          # otherwise analyze the val set
        try:
            print(E.error_locality_report(best["pairs"]))
            print(E.confusion_report(best["pairs"]))
            E.save_confusion_png(best["pairs"], args.confusion_png)
        except Exception as e:
            print("analysis skipped:", e)


def run_cv(args):
    """Leave-one-patient-out CV. Trains a fresh model per held-out patient, keeps
    each fold's best-val predictions, and aggregates the out-of-fold predictions
    (which cover ALL patients -> all 26 classes) into one robust score + confusion."""
    dev = _device()
    metas = D.build_index(args.root, args.split_dir)
    patients = D.patients_of(metas)
    folds = [patients[i:i + args.n_val] for i in range(0, len(patients), args.n_val)]
    print(f"cross-validation: {len(folds)} folds over patients {patients} | device {dev}")

    oof_pairs, fold_scores = [], []
    for i, val_pats in enumerate(folds):
        train = [m for m in metas if m.patient not in val_pats]
        val = [m for m in metas if m.patient in val_pats]
        print(f"\n===== fold {i+1}/{len(folds)}: val={val_pats} "
              f"({len(train)} train / {len(val)} val vids) =====")
        best, _, _ = _train_temporal_model(train, val, args, dev, verbose=False)
        print(f"  fold best val macro-F1 (decoder) = {best['macro_f1']:.4f} "
              f"@ epoch {best['epoch']}")
        fold_scores.append(best["macro_f1"])
        oof_pairs.extend(best["pairs"])

    print("\n" + "=" * 60)
    print("fold macro-F1s:", [round(s, 3) for s in fold_scores],
          "| mean", round(float(np.mean(fold_scores)), 3),
          "+/-", round(float(np.std(fold_scores)), 3))
    agg = E.evaluate_videos(oof_pairs)
    print(E.format_report(agg, "CROSS-VALIDATED (out-of-fold, all patients, decoder)"))
    try:
        print(E.error_locality_report(oof_pairs))
        print(E.confusion_report(oof_pairs))
        E.save_confusion_png(oof_pairs, args.confusion_png)
    except Exception as e:
        print("analysis skipped:", e)


# --------------------------------------------------------------------------- #
def run_baseline(args):
    dev = _device()
    metas = D.build_index(args.root, args.split_dir)
    train, val = D.patient_split(metas, val_patients=args.val_patients, seed=args.seed)
    weights = torch.tensor(D.class_weights(train))
    mask = tree.ANATOMICAL_MASK
    print(f"train {len(train)} vids / val {len(val)} vids | device {dev}")

    tr_ld = DataLoader(D.FrameDataset(train), batch_size=args.batch,
                       shuffle=True, num_workers=args.workers)
    model = FrameClassifier(tree.NUM_CLASSES, name=args.backbone,
                            freeze_backbone=args.freeze).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    crit = nn.CrossEntropyLoss(weight=weights.to(dev))

    for ep in range(1, args.epochs + 1):
        model.train()
        tot = n = 0
        for imgs, labels in tr_ld:
            imgs, labels = imgs.to(dev), labels.to(dev)
            loss = crit(model(imgs), labels)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * imgs.size(0); n += imgs.size(0)
        print(f"epoch {ep}: train_loss {tot/n:.4f}")

    raw_pairs, dec_pairs = [], []
    with torch.no_grad():
        model.eval()
        for m in val:
            imgs = torch.stack([D.load_image(f"{m.dir}/{fn}") for fn in m.frames]).to(dev)
            lp = torch.log_softmax(model(imgs), dim=1).cpu().numpy()
            y = np.array(m.classes)
            raw_pairs.append((y, lp.argmax(1)))
            dec, _ = M.viterbi_decode(lp, mask, switch_penalty=args.switch_penalty)
            dec_pairs.append((y, dec))
    print(E.format_report(E.evaluate_videos(raw_pairs), "baseline raw per-frame"))
    print(E.format_report(E.evaluate_videos(dec_pairs), "baseline + decoder"))
    print(E.confusion_report(dec_pairs))
    if args.save:
        torch.save(model.state_dict(), args.save)


# --------------------------------------------------------------------------- #
def build_argparser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    for name in ("temporal", "cv", "baseline"):
        p = sub.add_parser(name)
        p.add_argument("--root", default="dataset")
        p.add_argument("--split_dir", default="Train_crop")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--epochs", type=int, default=40 if name != "baseline" else 10)
        p.add_argument("--batch", type=int, default=8 if name != "baseline" else 64)
        p.add_argument("--lr", type=float, default=1e-3 if name != "baseline" else 1e-4)
        p.add_argument("--weight_decay", type=float, default=1e-4)
        p.add_argument("--switch_penalty", type=float, default=0.5)
        p.add_argument("--confusion_png", default="confusion.png")
        p.add_argument("--save", default=None)
        if name in ("temporal", "cv"):
            p.add_argument("--features", required=True)
            p.add_argument("--hidden", type=int, default=256)
            p.add_argument("--layers", type=int, default=2)
            p.add_argument("--dropout", type=float, default=0.2)
            p.add_argument("--eval_every", type=int, default=5)
            p.add_argument("--patience", type=int, default=4,
                           help="stop after this many evals with no val gain (0=off)")
        if name == "temporal":
            p.add_argument("--val_patients", nargs="*", default=["509", "679"],
                           help="held-out val patients; pass with no args to train "
                                "on all patients (fixed epochs, no early stopping)")
            p.add_argument("--exclude_patients", nargs="*", default=[],
                           help="patients to drop from training entirely (e.g. 509)")
            p.add_argument("--log", default="train_log.json")
            p.add_argument("--test_split_dir", default=None,
                           help="if set (e.g. Test), evaluate the trained model on it")
            p.add_argument("--test_features", default=None,
                           help="cached features dir for the test split")
            p.add_argument("--test_root", default=None,
                           help="dataset root for the test split (default: --root)")
        elif name == "cv":
            p.add_argument("--n_val", type=int, default=1,
                           help="patients held out per fold (1 = leave-one-out)")
        else:  # baseline
            p.add_argument("--val_patients", nargs="+", default=["509", "679"])
            p.add_argument("--backbone", default="dinov2_vitb14")
            p.add_argument("--freeze", action="store_true")
            p.add_argument("--workers", type=int, default=4)
    return ap


def main():
    args = build_argparser().parse_args()
    {"temporal": run_temporal, "cv": run_cv, "baseline": run_baseline}[args.mode](args)


if __name__ == "__main__":
    main()
