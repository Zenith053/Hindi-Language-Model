"""
Follow-up experiment (report/Phase3_Report.md §4.3): does more finetuning
data fix Nepali's overfitting, or improve Hindi's accuracy? Both models were
refinetuned from their original Phase 2 pretrained checkpoints on a 5,000-
example synthetic reasoning train set (up from the official 2,000), for the
SAME 1,200-step budget as Hindi's official run (Nepali's official run had to
stop at 100 steps to avoid an overfitting collapse -- this follow-up asks
whether more data would have let it survive the full 1,200 steps instead).

Reads:
  {hindi,nepali}/reasoning/results/finetuned.json        -- official 2k results
  {hindi,nepali}/reasoning/results_5k/finetuned_5k.json  -- this follow-up's 5k results
  {hindi,nepali}/reasoning/reasoning_loss_history.json       -- official loss curve
  {hindi,nepali}/reasoning/reasoning_loss_history_5k.json    -- follow-up loss curve

Writes:
  report/figures/reasoning_data_scale_accuracy.png
  report/figures/reasoning_data_scale_loss_curves.png

Run (from repo root, with the project venv):
    myenv/bin/python report/compare_reasoning_data_scale.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.join(SCRIPT_DIR, "..")
FIGURES_DIR = os.path.join(SCRIPT_DIR, "figures")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_accuracy_comparison(out_path):
    langs = ["hindi", "nepali"]
    lang_labels = {"hindi": "Hindi Model H", "nepali": "Nepali Model L"}
    splits = ["test_seen", "test_novel_structure", "overall"]
    split_labels = ["test_seen", "test_novel_structure", "overall"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, lang in zip(axes, langs):
        res_2k = load_json(os.path.join(REPO_ROOT, lang, "reasoning", "results", "finetuned.json"))
        res_5k = load_json(os.path.join(REPO_ROOT, lang, "reasoning", "results_5k", "finetuned_5k.json"))

        acc_2k = [res_2k["splits"][s]["accuracy"] for s in splits[:2]] + [res_2k["overall_accuracy"]]
        acc_5k = [res_5k["splits"][s]["accuracy"] for s in splits[:2]] + [res_5k["overall_accuracy"]]

        x = np.arange(len(split_labels))
        width = 0.35
        bars_2k = ax.bar(x - width / 2, acc_2k, width, label="2,000 train examples", color="tab:blue")
        bars_5k = ax.bar(x + width / 2, acc_5k, width, label="5,000 train examples", color="tab:orange")
        pct_fmt = lambda v: f"{v:.1%}"  # noqa: E731 -- matplotlib's bar_label accepts a callable fmt
        ax.bar_label(bars_2k, fmt=pct_fmt, fontsize=8)
        ax.bar_label(bars_5k, fmt=pct_fmt, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(split_labels)
        ax.set_ylabel("exact-match accuracy")
        ax.set_ylim(0, 1.0)
        ax.legend()

    axes[0].set_title(f"{lang_labels['hindi']} (both at 1,200 steps)")
    axes[1].set_title(f"{lang_labels['nepali']} (2k: 100 steps early-stopped; 5k: 1,200 steps)")

    fig.suptitle("Reasoning finetuning accuracy: 2,000 (official) vs. 5,000 (follow-up) training examples")
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_loss_curves(out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Hindi: both runs used the full 1,200-step budget -- directly comparable
    ax = axes[0]
    hist_2k = load_json(os.path.join(REPO_ROOT, "hindi", "reasoning", "reasoning_loss_history.json"))
    hist_5k = load_json(os.path.join(REPO_ROOT, "hindi", "reasoning", "reasoning_loss_history_5k.json"))
    ax.plot([h["step"] for h in hist_2k], [h["val_loss"] for h in hist_2k], marker="o", markersize=3, label="2,000 examples")
    ax.plot([h["step"] for h in hist_5k], [h["val_loss"] for h in hist_5k], marker="o", markersize=3, label="5,000 examples")
    ax.set_xlabel("finetuning step")
    ax.set_ylabel("validation cross-entropy loss (nats)")
    ax.set_title("Hindi Model H (both at 1,200 steps)")
    ax.legend()

    # Nepali: 2k run's official curve is from its EARLY-STOPPED 100-step run (its
    # full 1,200-step run overfit and was discarded, its loss history not preserved).
    # The 5k run in this follow-up used the full 1,200 steps to test whether more
    # data would let it survive that long -- it didn't, so the x-axes intentionally
    # differ here; that difference IS the finding.
    ax = axes[1]
    hist_2k_n = load_json(os.path.join(REPO_ROOT, "nepali", "reasoning", "reasoning_loss_history.json"))
    hist_5k_n = load_json(os.path.join(REPO_ROOT, "nepali", "reasoning", "reasoning_loss_history_5k.json"))
    ax.plot([h["step"] for h in hist_2k_n], [h["val_loss"] for h in hist_2k_n], marker="o", markersize=3,
            label="2,000 examples (100 steps, early-stopped)")
    ax.plot([h["step"] for h in hist_5k_n], [h["val_loss"] for h in hist_5k_n], marker="o", markersize=3,
            label="5,000 examples (1,200 steps)")
    ax.set_xlabel("finetuning step")
    ax.set_ylabel("validation cross-entropy loss (nats)")
    ax.set_title("Nepali Model L (different step budgets -- see caption)")
    ax.legend()

    fig.suptitle("Reasoning finetuning validation loss: 2,000 vs. 5,000 training examples")
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    plot_accuracy_comparison(os.path.join(FIGURES_DIR, "reasoning_data_scale_accuracy.png"))
    plot_loss_curves(os.path.join(FIGURES_DIR, "reasoning_data_scale_loss_curves.png"))


if __name__ == "__main__":
    main()
