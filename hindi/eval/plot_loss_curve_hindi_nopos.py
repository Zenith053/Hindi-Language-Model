"""
BONUS ABLATION -- plots the no-positional-embedding Hindi model's pretraining
loss curve (train + val loss vs. step) from loss_history_nopos.json, saved as
a PNG into report/figures/.

Run (from repo root, with the project venv):
    myenv/bin/python hindi/eval/plot_loss_curve_hindi_nopos.py
"""

import argparse
import json
import os

import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOSS_HISTORY = os.path.join(SCRIPT_DIR, "..", "train", "loss_history_nopos.json")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "..", "..", "report", "figures", "hindi_nopos_loss_curve.png")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loss_history", default=DEFAULT_LOSS_HISTORY)
    ap.add_argument("--out", default=DEFAULT_OUT)
    return ap.parse_args()


def main():
    args = parse_args()
    with open(args.loss_history, encoding="utf-8") as f:
        history = json.load(f)

    steps = [h["step"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(steps, train_loss, label="train loss", alpha=0.8)
    ax.plot(steps, val_loss, label="val loss", alpha=0.8)
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss (nats)")
    ax.set_title("Hindi Model H (no positional embedding, bonus ablation) — pretraining loss curve")
    ax.legend()
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=120)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
