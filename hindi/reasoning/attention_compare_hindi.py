"""
Pretrained-vs-finetuned attention comparison for the Hindi monolingual LM
(Model H), per Phase 3 section 3.2: reuses the Phase 2 attention toolkit
(hindi/eval/attention_analysis_hindi.py's approach -- CausalSelfAttention.
last_attn, entropy, mean attention distance) but runs it on *both* the
pretrained and reasoning-finetuned checkpoints over the same comparative-
reasoning prompts, so heatmaps/entropy/distance are directly comparable
before vs. after finetuning. Independent of
nepali/reasoning/attention_compare_nepali.py -- no shared code.

Run (from repo root, with the project venv):
    myenv/bin/python hindi/reasoning/attention_compare_hindi.py
"""

import json
import os
import random
import sys

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import sentencepiece as spm
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "model"))  # sibling dir; not a package
from transformer_hindi import HindiTransformer, HindiTransformerConfig  # noqa: E402

DEFAULT_MODEL_CONFIG = os.path.join(SCRIPT_DIR, "..", "configs", "hindi_model_config.json")
DEFAULT_TOKENIZER = os.path.join(SCRIPT_DIR, "..", "tokenizer", "hindi_unigram_10000.model")
PRETRAINED_CKPT = os.path.join(SCRIPT_DIR, "..", "train", "checkpoints", "checkpoint.pt")
FINETUNED_CKPT = os.path.join(SCRIPT_DIR, "checkpoints", "checkpoint.pt")
TEST_JSONL = os.path.join(SCRIPT_DIR, "dataset", "test_seen.jsonl")
FIGURES_DIR = os.path.join(SCRIPT_DIR, "..", "..", "report", "figures")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "attention_compare_hindi.json")
ANSWER_CUE = "\nउत्तर: "  # matches prepare_reasoning_hindi.py / evaluate_reasoning_hindi.py

SEQ_LEN = 24  # short enough that most reasoning prompts (+ answer cue) reach this length
N_EXAMPLES = 20
SEED = 0

DEVANAGARI_FONT_PATH = "/usr/share/fonts/google-noto-vf/NotoSansDevanagari[wght].ttf"


def configure_devanagari_font():
    # fallback (not replacement) font so Latin axis labels/titles keep DejaVu Sans while
    # Devanagari glyphs resolve via Noto Sans Devanagari -- see hindi/eval/attention_analysis_hindi.py
    if os.path.exists(DEVANAGARI_FONT_PATH):
        fm.fontManager.addfont(DEVANAGARI_FONT_PATH)
        devanagari_name = fm.FontProperties(fname=DEVANAGARI_FONT_PATH).get_name()
        plt.rcParams["font.family"] = ["DejaVu Sans", devanagari_name]


def load_model(model_config_path: str, checkpoint_path: str, device: str):
    config = HindiTransformerConfig.from_json(model_config_path)
    model = HindiTransformer(config).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, config


def sample_sequences(test_jsonl_path: str, sp: spm.SentencePieceProcessor, n: int, seq_len: int):
    candidates = []
    with open(test_jsonl_path, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            ids = sp.encode(ex["prompt"] + ANSWER_CUE, out_type=int)  # same framing the model actually sees at inference
            if len(ids) >= seq_len:
                candidates.append(ids[:seq_len])
    random.seed(SEED)
    random.shuffle(candidates)
    return candidates[:n]


@torch.no_grad()
def collect_attn(model, sequences: list, device: str):
    """Runs a forward pass and returns attn[layer] with shape (n_examples, n_head, T, T)."""
    x = torch.tensor(sequences, dtype=torch.long, device=device)
    model(x)  # forward pass populates each block's attn.last_attn as a side effect
    return [block.attn.last_attn.cpu() for block in model.blocks]


def entropy_and_distance(attn_layers: list) -> dict:
    n_layer = len(attn_layers)
    n_head = attn_layers[0].shape[1]
    T = attn_layers[0].shape[-1]
    distance_matrix = torch.abs(torch.arange(T).unsqueeze(0) - torch.arange(T).unsqueeze(1)).float()

    stats = {"entropy": np.zeros((n_layer, n_head)), "distance": np.zeros((n_layer, n_head))}
    for layer_idx, attn in enumerate(attn_layers):
        eps = 1e-10
        entropy = -(attn * torch.log(attn + eps)).sum(dim=-1)
        distance = (attn * distance_matrix.unsqueeze(0).unsqueeze(0)).sum(dim=-1)
        stats["entropy"][layer_idx] = entropy.mean(dim=(0, 2)).numpy()
        stats["distance"][layer_idx] = distance.mean(dim=(0, 2)).numpy()
    return stats


def plot_heatmap_comparison(attn_pre: list, attn_ft: list, tokens: list, out_path: str, n_layer: int, n_head: int):
    """4-row grid: [pretrained-early, pretrained-late, finetuned-early, finetuned-late] x a few heads,
    for ONE example sequence -- lets the same layer/head be compared before vs. after at a glance."""
    example_idx = 0
    layers_to_show = [0, n_layer - 1]
    heads_to_show = list(range(min(3, n_head)))
    rows = [("pretrained", attn_pre, layers_to_show[0], "early"), ("pretrained", attn_pre, layers_to_show[1], "late"),
            ("finetuned", attn_ft, layers_to_show[0], "early"), ("finetuned", attn_ft, layers_to_show[1], "late")]

    fig, axes = plt.subplots(len(rows), len(heads_to_show), figsize=(4 * len(heads_to_show), 4 * len(rows)))
    for row, (tag, attn_layers, layer_idx, when) in enumerate(rows):
        for col, head_idx in enumerate(heads_to_show):
            ax = axes[row][col]
            weights = attn_layers[layer_idx][example_idx, head_idx].numpy()
            im = ax.imshow(weights, cmap="viridis", aspect="auto")
            ax.set_title(f"{tag}, layer {layer_idx} ({when}), head {head_idx}")
            ax.set_xlabel("key position")
            ax.set_ylabel("query position")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Hindi Model H -- pretrained vs. finetuned attention on a reasoning prompt\n" + "".join(tokens)[:70])
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_entropy_distance_comparison(stats_pre: dict, stats_ft: dict, out_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    n_layer, n_head = stats_pre["entropy"].shape

    for head in range(n_head):
        axes[0][0].plot(range(n_layer), stats_pre["entropy"][:, head], marker="o", label=f"head {head}")
        axes[0][1].plot(range(n_layer), stats_ft["entropy"][:, head], marker="o", label=f"head {head}")
        axes[1][0].plot(range(n_layer), stats_pre["distance"][:, head], marker="o", label=f"head {head}")
        axes[1][1].plot(range(n_layer), stats_ft["distance"][:, head], marker="o", label=f"head {head}")

    titles = [["Entropy -- pretrained", "Entropy -- finetuned"], ["Mean distance -- pretrained", "Mean distance -- finetuned"]]
    ylabels = [["mean attention entropy (nats)", "mean attention entropy (nats)"],
               ["mean attention distance (positions)", "mean attention distance (positions)"]]
    for r in range(2):
        for c in range(2):
            axes[r][c].set_xlabel("layer")
            axes[r][c].set_ylabel(ylabels[r][c])
            axes[r][c].set_title(titles[r][c])
            axes[r][c].legend(fontsize=7)

    fig.suptitle("Hindi Model H -- attention entropy & distance, pretrained vs. finetuned (reasoning prompts)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    configure_devanagari_font()

    sp = spm.SentencePieceProcessor(model_file=DEFAULT_TOKENIZER)
    model_pre, config = load_model(DEFAULT_MODEL_CONFIG, PRETRAINED_CKPT, device)
    model_ft, _ = load_model(DEFAULT_MODEL_CONFIG, FINETUNED_CKPT, device)
    print(f"loaded pretrained={PRETRAINED_CKPT} and finetuned={FINETUNED_CKPT} on {device}")

    sequences = sample_sequences(TEST_JSONL, sp, N_EXAMPLES, SEQ_LEN)
    print(f"sampled {len(sequences)} reasoning-prompt sequences of length {SEQ_LEN}")

    attn_pre = collect_attn(model_pre, sequences, device)
    attn_ft = collect_attn(model_ft, sequences, device)
    stats_pre = entropy_and_distance(attn_pre)
    stats_ft = entropy_and_distance(attn_ft)

    example_pieces = [sp.id_to_piece(i) for i in sequences[0]]
    plot_heatmap_comparison(attn_pre, attn_ft, example_pieces,
                             os.path.join(FIGURES_DIR, "hindi_reasoning_attention_heatmaps_compare.png"),
                             config.n_layer, config.n_head)
    plot_entropy_distance_comparison(stats_pre, stats_ft,
                                      os.path.join(FIGURES_DIR, "hindi_reasoning_attention_entropy_distance_compare.png"))

    per_head_summary = []
    for layer_idx in range(config.n_layer):
        for head_idx in range(config.n_head):
            per_head_summary.append({
                "layer": layer_idx, "head": head_idx,
                "entropy_pretrained": round(float(stats_pre["entropy"][layer_idx, head_idx]), 4),
                "entropy_finetuned": round(float(stats_ft["entropy"][layer_idx, head_idx]), 4),
                "distance_pretrained": round(float(stats_pre["distance"][layer_idx, head_idx]), 4),
                "distance_finetuned": round(float(stats_ft["distance"][layer_idx, head_idx]), 4),
            })

    results = {
        "language": "hindi", "pretrained_checkpoint": os.path.abspath(PRETRAINED_CKPT),
        "finetuned_checkpoint": os.path.abspath(FINETUNED_CKPT),
        "n_examples": len(sequences), "seq_len": SEQ_LEN,
        "per_head": per_head_summary,
        "heatmap_figure": os.path.abspath(os.path.join(FIGURES_DIR, "hindi_reasoning_attention_heatmaps_compare.png")),
        "summary_figure": os.path.abspath(os.path.join(FIGURES_DIR, "hindi_reasoning_attention_entropy_distance_compare.png")),
    }
    with open(DEFAULT_OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {DEFAULT_OUT}")
    print(f"wrote {results['heatmap_figure']}")
    print(f"wrote {results['summary_figure']}")


if __name__ == "__main__":
    main()
