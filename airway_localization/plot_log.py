"""Render training curves from the JSON log written by `train.py temporal`.

    python -m airway_localization.plot_log --log train_log.json --out train_curve.png

Left axis: per-epoch train loss. Right axis: validation macro-F1 (raw vs decoder)
at the epochs where evaluation ran. The server is headless, so this saves a PNG
(scp it to view); or copy train_log.json to your laptop and run this there.
"""
from __future__ import annotations
import argparse
import json

import matplotlib
matplotlib.use("Agg")            # headless: write a file, no display needed
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="train_log.json")
    ap.add_argument("--out", default="train_curve.png")
    args = ap.parse_args()

    hist = json.load(open(args.log))
    ep = [h["epoch"] for h in hist]
    loss = [h["train_loss"] for h in hist]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(ep, loss, color="tab:blue", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    # validation macro-F1 (only at epochs where eval ran)
    ve = [h["epoch"] for h in hist if "val_macro_f1_dec" in h]
    if ve:
        raw = [h["val_macro_f1_raw"] for h in hist if "val_macro_f1_raw" in h]
        dec = [h["val_macro_f1_dec"] for h in hist if "val_macro_f1_dec" in h]
        ax2 = ax1.twinx()
        ax2.plot(ve, raw, color="tab:orange", marker="o", ls="--", label="val macro-F1 (raw)")
        ax2.plot(ve, dec, color="tab:red", marker="o", label="val macro-F1 (decoder)")
        ax2.set_ylabel("val macro-F1", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")
        ax2.set_ylim(0, 1)
        ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
