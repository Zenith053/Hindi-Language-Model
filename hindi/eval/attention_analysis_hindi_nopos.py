"""
BONUS ABLATION -- attention analysis for the no-positional-embedding Hindi
model (hindi/model/transformer_hindi_nopos.py): heatmaps (early layer, late
layer, multiple heads), per-head/layer attention entropy, and mean attention
distance -- same methodology as attention_analysis_hindi.py, same example
sequences (same SEED/N_EXAMPLES/SEQ_LEN), so the two summary JSONs and figures
are directly comparable side by side.

Run (from repo root, with the project venv):
    myenv/bin/python hindi/eval/attention_analysis_hindi_nopos.py \\
        --checkpoint hindi/train/checkpoints_nopos/checkpoint.pt
"""

import argparse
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
from transformer_hindi_nopos import HindiTransformerConfig, HindiTransformerNoPos  # noqa: E402

DEFAULT_MODEL_CONFIG = os.path.join(SCRIPT_DIR, "..", "configs", "hindi_model_config_nopos.json")
DEFAULT_CHECKPOINT = os.path.join(SCRIPT_DIR, "..", "train", "checkpoints_nopos", "checkpoint.pt")
DEFAULT_TOKENIZER = os.path.join(SCRIPT_DIR, "..", "tokenizer", "hindi_unigram_10000.model")
DEFAULT_TEST_JSONL = os.path.join(SCRIPT_DIR, "..", "dataset", "splits", "test.jsonl")
FIGURES_DIR = os.path.join(SCRIPT_DIR, "..", "..", "report", "figures")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "attention_analysis_hindi_nopos.json")

SEQ_LEN = 32  # same as attention_analysis_hindi.py -- keeps the T x T heatmaps comparable
N_EXAMPLES = 20
SEED = 0  # same seed -- identical sampled sentences across both models

DEVANAGARI_FONT_PATH = "/usr/share/fonts/google-noto-vf/NotoSansDevanagari[wght].ttf"


def configure_devanagari_font():
    """matplotlib's default font (DejaVu Sans) has no Devanagari glyphs. Registering Noto Sans
    Devanagari as a FALLBACK (not a replacement) keeps Latin axis-label/title glyphs on DejaVu Sans
    while still resolving the Devanagari glyphs matplotlib can't find there."""
    if os.path.exists(DEVANAGARI_FONT_PATH):
        fm.fontManager.addfont(DEVANAGARI_FONT_PATH)
        devanagari_name = fm.FontProperties(fname=DEVANAGARI_FONT_PATH).get_name()
        plt.rcParams["font.family"] = ["DejaVu Sans", devanagari_name]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_config", default=DEFAULT_MODEL_CONFIG)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--test_jsonl", default=DEFAULT_TEST_JSONL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    return ap.parse_args()


def load_model(model_config_path: str, checkpoint_path: str, device: str):
    config = HindiTransformerConfig.from_json(model_config_path)
    model = HindiTransformerNoPos(config).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, config


def sample_sequences(test_jsonl_path: str, sp: spm.SentencePieceProcessor, n: int, seq_len: int):
    candidates = []
    with open(test_jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                text = json.loads(line)["text"]
            except json.JSONDecodeError:
                continue  # a handful of lines in this ~28k-line split are corrupted (pre-existing, unrelated to this ablation); skip rather than crash
            ids = sp.encode(text, out_type=int)
            if len(ids) >= seq_len:
                candidates.append(ids[:seq_len])
    random.seed(SEED)
    random.shuffle(candidates)
    return candidates[:n]


@torch.no_grad()
def collect_attn(model, config, sequences: list, device: str):
    """Runs a forward pass and returns attn[layer] with shape (n_examples, n_head, T, T).
    CausalSelfAttention.last_attn is stashed identically to the standard model -- attention
    itself is unmodified by this ablation, only its input representation is."""
    x = torch.tensor(sequences, dtype=torch.long, device=device)
    model(x)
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


def plot_heatmaps(attn_layers: list, tokens: list, out_path: str, n_layer: int, n_head: int):
    example_idx = 0
    layers_to_show = [0, n_layer - 1]
    heads_to_show = list(range(min(3, n_head)))

    fig, axes = plt.subplots(len(layers_to_show), len(heads_to_show), figsize=(4 * len(heads_to_show), 4 * len(layers_to_show)))
    for row, layer_idx in enumerate(layers_to_show):
        for col, head_idx in enumerate(heads_to_show):
            ax = axes[row][col]
            weights = attn_layers[layer_idx][example_idx, head_idx].numpy()
            im = ax.imshow(weights, cmap="viridis", aspect="auto")
            ax.set_title(f"layer {layer_idx} ({'early' if row == 0 else 'late'}), head {head_idx}")
            ax.set_xlabel("key position")
            ax.set_ylabel("query position")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Hindi Model H (no positional embedding, bonus ablation) -- attention weights\nexample: " + "".join(tokens)[:60])
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_entropy_distance_summary(stats: dict, out_path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    n_layer, n_head = stats["entropy"].shape

    for head in range(n_head):
        ax1.plot(range(n_layer), stats["entropy"][:, head], marker="o", label=f"head {head}")
    ax1.set_xlabel("layer")
    ax1.set_ylabel("mean attention entropy (nats)")
    ax1.set_title("Attention entropy by layer/head")
    ax1.legend(fontsize=8)

    for head in range(n_head):
        ax2.plot(range(n_layer), stats["distance"][:, head], marker="o", label=f"head {head}")
    ax2.set_xlabel("layer")
    ax2.set_ylabel("mean attention distance (positions)")
    ax2.set_title("Mean attention distance by layer/head")
    ax2.legend(fontsize=8)

    fig.suptitle("Hindi Model H (no positional embedding, bonus ablation) -- attention entropy & distance summary")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    configure_devanagari_font()

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    model, config = load_model(args.model_config, args.checkpoint, device)
    print(f"loaded checkpoint {args.checkpoint} on {device}")

    sequences = sample_sequences(args.test_jsonl, sp, N_EXAMPLES, SEQ_LEN)
    print(f"sampled {len(sequences)} sequences of length {SEQ_LEN}")

    attn_layers = collect_attn(model, config, sequences, device)
    stats = entropy_and_distance(attn_layers)

    example_pieces = [sp.id_to_piece(i) for i in sequences[0]]
    plot_heatmaps(attn_layers, example_pieces, os.path.join(FIGURES_DIR, "hindi_nopos_attention_heatmaps.png"), config.n_layer, config.n_head)
    plot_entropy_distance_summary(stats, os.path.join(FIGURES_DIR, "hindi_nopos_attention_entropy_distance.png"))

    per_head_summary = []
    for layer_idx in range(config.n_layer):
        for head_idx in range(config.n_head):
            per_head_summary.append({
                "layer": layer_idx,
                "head": head_idx,
                "entropy": round(float(stats["entropy"][layer_idx, head_idx]), 4),
                "mean_distance": round(float(stats["distance"][layer_idx, head_idx]), 4),
            })

    results = {
        "language": "hindi",
        "variant": "no_positional_embedding_ablation",
        "checkpoint": os.path.abspath(args.checkpoint),
        "n_examples": len(sequences),
        "seq_len": SEQ_LEN,
        "per_head": per_head_summary,
        "heatmap_figure": os.path.abspath(os.path.join(FIGURES_DIR, "hindi_nopos_attention_heatmaps.png")),
        "summary_figure": os.path.abspath(os.path.join(FIGURES_DIR, "hindi_nopos_attention_entropy_distance.png")),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {args.out}")
    print(f"wrote {results['heatmap_figure']}")
    print(f"wrote {results['summary_figure']}")


if __name__ == "__main__":
    main()
