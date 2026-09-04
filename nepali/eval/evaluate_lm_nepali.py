"""
Intrinsic language-modeling evaluation for the Nepali monolingual LM (Model L):
cross-entropy loss, perplexity, and bits-per-byte (BPB) on the held-out TEST
split (nepali_unigram_10000_test.bin) -- never touched during training or the
periodic validation checks, so this is the one true "final" number.

Unlike training's random-window sampling, this does a single deterministic
pass over every non-overlapping block_size window in the test stream, so the
result is reproducible and covers the full held-out set exactly once.
Independent of hindi/eval/evaluate_lm_hindi.py: no shared code.

Run (from repo root, with the project venv):
    myenv/bin/python nepali/eval/evaluate_lm_nepali.py \\
        --checkpoint nepali/train/checkpoints/checkpoint.pt
"""

import argparse
import json
import math
import os
import re
import sys

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "model"))  # sibling dir; not a package
from transformer_nepali import NepaliTransformer, NepaliTransformerConfig  # noqa: E402

DEFAULT_MODEL_CONFIG = os.path.join(SCRIPT_DIR, "..", "configs", "nepali_model_config.json")
DEFAULT_CHECKPOINT = os.path.join(SCRIPT_DIR, "..", "train", "checkpoints", "checkpoint.pt")
DEFAULT_TEST_MANIFEST = os.path.join(SCRIPT_DIR, "..", "dataset", "tokenized", "nepali_unigram_10000_test.manifest.json")
DEFAULT_TEST_JSONL = os.path.join(SCRIPT_DIR, "..", "dataset", "splits", "test.jsonl")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "lm_eval_results_nepali.json")
TEXT_RE = re.compile(r'"text":\s*"(.*)"\}\s*$')  # regex fallback for kantipur_epaper.jsonl's occasional malformed JSON lines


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


def load_model(model_config_path: str, checkpoint_path: str, device: str) -> NepaliTransformer:
    config = NepaliTransformerConfig.from_json(model_config_path)
    model = NepaliTransformer(config).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()  # disables dropout -- evaluation must be deterministic given the weights
    return model, config


def compute_test_bytes(test_jsonl_path: str) -> int:
    """Total UTF-8 byte length of the held-out text's `text` field, summed across
    every document -- the denominator for bits-per-byte. Encoding-based, not a
    character count, since BPB is specifically a bytes metric (comparable across
    languages/tokenizers regardless of how many bytes each character needs)."""
    total_bytes = 0
    with open(test_jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:  # try/except: fall back to regex when a line fails strict JSON parsing
                text = json.loads(line)["text"]
            except json.JSONDecodeError:
                m = TEXT_RE.search(line)
                if not m:
                    continue
                text = m.group(1)
            total_bytes += len(text.encode("utf-8"))
    return total_bytes


@torch.no_grad()
def evaluate(model, config, manifest_path: str, batch_size: int, device: str):
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    bin_filename = os.path.basename(manifest["bin_path"])
    bin_path = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), bin_filename)  # portable path, same trick as dataset_nepali.py
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    stream_length = manifest["total_stream_length_with_eos"]

    block_size = config.block_size
    window = block_size + 1  # x = window[:-1], y = window[1:]
    starts = list(range(0, stream_length - window, window))  # non-overlapping: every token scored exactly once

    total_loss_sum = 0.0  # sum of (per-window mean loss * window's token count), for a correctly weighted overall average
    total_tokens = 0

    for i in range(0, len(starts), batch_size):
        batch_starts = starts[i : i + batch_size]
        x = torch.stack([torch.from_numpy(data[s : s + block_size].astype(np.int64)) for s in batch_starts]).to(device)
        y = torch.stack([torch.from_numpy(data[s + 1 : s + 1 + block_size].astype(np.int64)) for s in batch_starts]).to(device)

        _, loss = model(x, y)  # mean cross-entropy over this batch's (batch_size * block_size) predictions
        n_tokens_in_batch = x.numel()
        total_loss_sum += loss.item() * n_tokens_in_batch  # un-average, so batches of different sizes weight correctly
        total_tokens += n_tokens_in_batch

    mean_loss_nats = total_loss_sum / total_tokens  # cross-entropy in nats/token (natural log, PyTorch's default base)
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
    bytes_per_token = test_bytes / test_manifest["total_tokens_no_separators"]  # avg over the FULL test set, matching how test_bytes was counted (no eos)

    NATS_TO_BITS = 1.0 / math.log(2)  # log2(e); converts natural-log cross-entropy to bits, since PyTorch's cross_entropy is base-e
    bits_per_token = mean_loss_nats * NATS_TO_BITS
    bits_per_byte = bits_per_token / bytes_per_token  # normalizes for tokenizer differences -- the whole point of BPB over raw PPL

    results = {
        "language": "nepali",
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
