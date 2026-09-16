"""
Plots the Nepali Model L reasoning-finetuning loss curve (train + val loss vs.
step) from reasoning_loss_history.json, saved as a PNG into report/figures/.
Same structure as ../eval/plot_loss_curve_nepali.py (Phase 2 pretraining curve)
and hindi/reasoning/plot_reasoning_loss_curve_hindi.py.

Run (from repo root, with the project venv):
    myenv/bin/python nepali/reasoning/plot_reasoning_loss_curve_nepali.py
"""

import argparse
import json
import os

import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOSS_HISTORY = os.path.join(SCRIPT_DIR, "reasoning_loss_history.json")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "..", "..", "report", "figures", "nepali_reasoning_loss_curve.png")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loss_history", default=DEFAULT_LOSS_HISTORY)
    ap.add_argument("--out", default=DEFAULT_OUT)
    return ap.parse_args()


def load_history(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_loss_curve(history: list, out_path: str):
    steps = [h["step"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(steps, train_loss, label="train loss", alpha=0.8, marker="o", markersize=3)
    ax.plot(steps, val_loss, label="val loss", alpha=0.8, marker="o", markersize=3)
    ax.set_xlabel("finetuning step")
    ax.set_ylabel("cross-entropy loss (nats)")
    ax.set_title("Nepali Model L — reasoning finetuning loss curve")
    ax.legend()
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    history = load_history(args.loss_history)
    plot_loss_curve(history, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
