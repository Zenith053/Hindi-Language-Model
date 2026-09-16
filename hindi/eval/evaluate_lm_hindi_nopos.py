"""
BONUS ABLATION -- intrinsic language-modeling evaluation for the no-positional-
embedding Hindi model (hindi/model/transformer_hindi_nopos.py). Identical
metric/methodology to evaluate_lm_hindi.py (deterministic non-overlapping pass
over the held-out TEST stream; cross-entropy, perplexity, bits-per-byte) --
only the model class and default paths differ, so the two results.json files
are directly comparable.

Run (from repo root, with the project venv):
    myenv/bin/python hindi/eval/evaluate_lm_hindi_nopos.py \\
        --checkpoint hindi/train/checkpoints_nopos/checkpoint.pt
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "model"))  # sibling dir; not a package
from transformer_hindi_nopos import HindiTransformerConfig, HindiTransformerNoPos  # noqa: E402

DEFAULT_MODEL_CONFIG = os.path.join(SCRIPT_DIR, "..", "configs", "hindi_model_config_nopos.json")
DEFAULT_CHECKPOINT = os.path.join(SCRIPT_DIR, "..", "train", "checkpoints_nopos", "checkpoint.pt")
DEFAULT_TEST_MANIFEST = os.path.join(SCRIPT_DIR, "..", "dataset", "tokenized", "hindi_unigram_10000_test.manifest.json")
DEFAULT_TEST_JSONL = os.path.join(SCRIPT_DIR, "..", "dataset", "splits", "test.jsonl")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "lm_eval_results_hindi_nopos.json")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_config", default=DEFAULT_MODEL_CONFIG)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--test_manifest", default=DEFAULT_TEST_MANIFEST)
    ap.add_argument("--test_jsonl", default=DEFAULT_TEST_JSONL, help="raw held-out text, used only to compute bytes-per-token for BPB")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default=None, help="auto-detects cuda if omitted")
    ap.add_argument("--out", default=DEFAULT_OUT)
    return ap.parse_args()


def load_model(model_config_path: str, checkpoint_path: str, device: str) -> HindiTransformerNoPos:
    config = HindiTransformerConfig.from_json(model_config_path)
    model = HindiTransformerNoPos(config).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()  # disables dropout -- evaluation must be deterministic given the weights
    return model, config


def compute_test_bytes(test_jsonl_path: str) -> int:
    total_bytes = 0
    with open(test_jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                text = json.loads(line)["text"]
            except json.JSONDecodeError:
                continue  # a handful of lines in this ~28k-line split are corrupted (pre-existing, unrelated to this ablation); skip rather than crash
            total_bytes += len(text.encode("utf-8"))
    return total_bytes


@torch.no_grad()
def evaluate(model, config, manifest_path: str, batch_size: int, device: str):
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    bin_filename = os.path.basename(manifest["bin_path"])
    bin_path = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), bin_filename)
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    stream_length = manifest["total_stream_length_with_eos"]

    block_size = config.block_size
    window = block_size + 1
    starts = list(range(0, stream_length - window, window))

    total_loss_sum = 0.0
    total_tokens = 0

    for i in range(0, len(starts), batch_size):
        batch_starts = starts[i : i + batch_size]
        x = torch.stack([torch.from_numpy(data[s : s + block_size].astype(np.int64)) for s in batch_starts]).to(device)
        y = torch.stack([torch.from_numpy(data[s + 1 : s + 1 + block_size].astype(np.int64)) for s in batch_starts]).to(device)

        _, loss = model(x, y)
        n_tokens_in_batch = x.numel()
        total_loss_sum += loss.item() * n_tokens_in_batch
        total_tokens += n_tokens_in_batch

    mean_loss_nats = total_loss_sum / total_tokens
    perplexity = math.exp(mean_loss_nats)
    return mean_loss_nats, perplexity, total_tokens


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model, config = load_model(args.model_config, args.checkpoint, device)
    print(f"loaded checkpoint {args.checkpoint} on {device}, {model.get_num_params():,} params")

    mean_loss_nats, perplexity, n_tokens_scored = evaluate(model, config, args.test_manifest, args.batch_size, device)

    test_bytes = compute_test_bytes(args.test_jsonl)
    with open(args.test_manifest, encoding="utf-8") as f:
        test_manifest = json.load(f)
    bytes_per_token = test_bytes / test_manifest["total_tokens_no_separators"]

    NATS_TO_BITS = 1.0 / math.log(2)
    bits_per_token = mean_loss_nats * NATS_TO_BITS
    bits_per_byte = bits_per_token / bytes_per_token

    results = {
        "language": "hindi",
        "variant": "no_positional_embedding_ablation",
        "checkpoint": os.path.abspath(args.checkpoint),
        "tokens_scored": n_tokens_scored,
        "test_bytes": test_bytes,
        "bytes_per_token": round(bytes_per_token, 4),
        "cross_entropy_nats": round(mean_loss_nats, 4),
        "perplexity": round(perplexity, 4),
        "bits_per_byte": round(bits_per_byte, 4),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
