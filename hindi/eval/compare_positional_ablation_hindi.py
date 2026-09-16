"""
BONUS ABLATION -- standard Hindi Model H vs. the no-positional-embedding
variant: pulls together the outputs of the standard and _nopos pretraining
runs + eval scripts and produces the comparison figures/table for
report/Bonus_Ablation_Report.md. Run this LAST, after both models are trained
and all four `evaluate_lm_hindi*.py` / `generate_hindi*.py` /
`attention_analysis_hindi*.py` scripts have been run for both checkpoints.

Inputs (all defaults, override via flags if you moved anything):
    hindi/train/loss_history.json                      hindi/train/loss_history_nopos.json
    hindi/eval/lm_eval_results_hindi.json               hindi/eval/lm_eval_results_hindi_nopos.json
    hindi/eval/generation_eval_hindi.json               hindi/eval/generation_eval_hindi_nopos.json
    hindi/eval/attention_analysis_hindi.json            hindi/eval/attention_analysis_hindi_nopos.json

Outputs:
    report/figures/ablation_loss_curves.png
    report/figures/ablation_ppl_bpb.png
    report/figures/ablation_generation_metrics.png
    report/figures/ablation_attention_entropy_distance.png
    report/ablation_comparison_summary.json   (all numbers above, machine-readable, for pasting into the report)

Run (from repo root, with the project venv):
    myenv/bin/python hindi/eval/compare_positional_ablation_hindi.py
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(SCRIPT_DIR, "..", "train")
FIGURES_DIR = os.path.join(SCRIPT_DIR, "..", "..", "report", "figures")
DEFAULT_SUMMARY_OUT = os.path.join(SCRIPT_DIR, "..", "..", "report", "ablation_comparison_summary.json")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loss_history_standard", default=os.path.join(TRAIN_DIR, "loss_history.json"))
    ap.add_argument("--loss_history_nopos", default=os.path.join(TRAIN_DIR, "loss_history_nopos.json"))
    ap.add_argument("--lm_eval_standard", default=os.path.join(SCRIPT_DIR, "lm_eval_results_hindi.json"))
    ap.add_argument("--lm_eval_nopos", default=os.path.join(SCRIPT_DIR, "lm_eval_results_hindi_nopos.json"))
    ap.add_argument("--generation_standard", default=os.path.join(SCRIPT_DIR, "generation_eval_hindi.json"))
    ap.add_argument("--generation_nopos", default=os.path.join(SCRIPT_DIR, "generation_eval_hindi_nopos.json"))
    ap.add_argument("--attention_standard", default=os.path.join(SCRIPT_DIR, "attention_analysis_hindi.json"))
    ap.add_argument("--attention_nopos", default=os.path.join(SCRIPT_DIR, "attention_analysis_hindi_nopos.json"))
    ap.add_argument("--out_summary", default=DEFAULT_SUMMARY_OUT)
    return ap.parse_args()


def load_json(path):
    if not os.path.exists(path):
        print(f"WARNING: missing {path} -- run the corresponding eval script for both models first; skipping this section")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_loss_curves(history_standard, history_nopos, out_path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if history_standard is not None:
        steps = [h["step"] for h in history_standard]
        ax.plot(steps, [h["val_loss"] for h in history_standard], label="standard (learned pos. emb.) -- val loss", color="tab:blue")
    if history_nopos is not None:
        steps = [h["step"] for h in history_nopos]
        ax.plot(steps, [h["val_loss"] for h in history_nopos], label="no positional embedding -- val loss", color="tab:orange")
    ax.set_xlabel("training step")
    ax.set_ylabel("validation cross-entropy loss (nats)")
    ax.set_title("Hindi Model H — pretraining val loss, standard vs. no-positional-embedding ablation")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_ppl_bpb(lm_standard, lm_nopos, out_path):
    if lm_standard is None or lm_nopos is None:
        return
    metrics = ["perplexity", "bits_per_byte"]
    labels = ["Perplexity", "Bits-per-byte"]
    standard_vals = [lm_standard[m] for m in metrics]
    nopos_vals = [lm_nopos[m] for m in metrics]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, label, sv, nv in zip(axes, labels, standard_vals, nopos_vals):
        bars = ax.bar(["standard", "no pos. emb."], [sv, nv], color=["tab:blue", "tab:orange"])
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.bar_label(bars, fmt="%.3f")
    fig.suptitle("Hindi Model H — test-set LM metrics, standard vs. no-positional-embedding ablation")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_generation_metrics(gen_standard, gen_nopos, out_path):
    if gen_standard is None or gen_nopos is None:
        return
    strategies = list(gen_standard["strategies"].keys())
    metrics = ["bleu", "chrf", "rouge_l_f1", "distinct_2"]

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.5))
    x = np.arange(len(strategies))
    width = 0.35
    for ax, metric in zip(axes, metrics):
        standard_vals = [gen_standard["strategies"][s][metric] for s in strategies]
        nopos_vals = [gen_nopos["strategies"][s][metric] for s in strategies]
        ax.bar(x - width / 2, standard_vals, width, label="standard", color="tab:blue")
        ax.bar(x + width / 2, nopos_vals, width, label="no pos. emb.", color="tab:orange")
        ax.set_xticks(x)
        ax.set_xticklabels(strategies, rotation=30, ha="right")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.legend(fontsize=8)
    fig.suptitle("Hindi Model H — generation-quality metrics by decoding strategy, standard vs. ablation")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_attention_entropy_distance(attn_standard, attn_nopos, out_path):
    if attn_standard is None or attn_nopos is None:
        return

    def per_layer_mean(attn_json, key):
        n_layer = max(row["layer"] for row in attn_json["per_head"]) + 1
        vals = np.zeros(n_layer)
        counts = np.zeros(n_layer)
        for row in attn_json["per_head"]:
            vals[row["layer"]] += row[key]
            counts[row["layer"]] += 1
        return vals / counts

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(per_layer_mean(attn_standard, "entropy"), marker="o", label="standard", color="tab:blue")
    ax1.plot(per_layer_mean(attn_nopos, "entropy"), marker="o", label="no pos. emb.", color="tab:orange")
    ax1.set_xlabel("layer")
    ax1.set_ylabel("mean attention entropy (nats), averaged over heads")
    ax1.set_title("Attention entropy by layer")
    ax1.legend()

    ax2.plot(per_layer_mean(attn_standard, "mean_distance"), marker="o", label="standard", color="tab:blue")
    ax2.plot(per_layer_mean(attn_nopos, "mean_distance"), marker="o", label="no pos. emb.", color="tab:orange")
    ax2.set_xlabel("layer")
    ax2.set_ylabel("mean attention distance (positions), averaged over heads")
    ax2.set_title("Mean attention distance by layer")
    ax2.legend()

    fig.suptitle("Hindi Model H — attention entropy & distance, standard vs. no-positional-embedding ablation")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"wrote {out_path}")


def build_summary(lm_standard, lm_nopos, gen_standard, gen_nopos):
    summary = {}
    if lm_standard is not None and lm_nopos is not None:
        summary["lm_eval"] = {
            "standard": {k: lm_standard[k] for k in ("cross_entropy_nats", "perplexity", "bits_per_byte")},
            "no_positional_embedding": {k: lm_nopos[k] for k in ("cross_entropy_nats", "perplexity", "bits_per_byte")},
        }
    if gen_standard is not None and gen_nopos is not None:
        summary["generation_eval"] = {
            "standard": gen_standard["strategies"],
            "no_positional_embedding": gen_nopos["strategies"],
        }
    return summary


def main():
    args = parse_args()

    history_standard = load_json(args.loss_history_standard)
    history_nopos = load_json(args.loss_history_nopos)
    lm_standard = load_json(args.lm_eval_standard)
    lm_nopos = load_json(args.lm_eval_nopos)
    gen_standard = load_json(args.generation_standard)
    gen_nopos = load_json(args.generation_nopos)
    attn_standard = load_json(args.attention_standard)
    attn_nopos = load_json(args.attention_nopos)

    plot_loss_curves(history_standard, history_nopos, os.path.join(FIGURES_DIR, "ablation_loss_curves.png"))
    plot_ppl_bpb(lm_standard, lm_nopos, os.path.join(FIGURES_DIR, "ablation_ppl_bpb.png"))
    plot_generation_metrics(gen_standard, gen_nopos, os.path.join(FIGURES_DIR, "ablation_generation_metrics.png"))
    plot_attention_entropy_distance(attn_standard, attn_nopos, os.path.join(FIGURES_DIR, "ablation_attention_entropy_distance.png"))

    summary = build_summary(lm_standard, lm_nopos, gen_standard, gen_nopos)
    os.makedirs(os.path.dirname(args.out_summary), exist_ok=True)
    with open(args.out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {args.out_summary}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
