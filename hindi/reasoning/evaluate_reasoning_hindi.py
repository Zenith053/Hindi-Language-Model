"""
Exact-match evaluation for the Hindi reasoning task (Phase 3, section 3.1/3.3
requires "pretrained vs. finetuned accuracy... on the synthetic test set").
Reusable against *any* checkpoint via --checkpoint/--tag -- run once now
against the pretrained checkpoint to capture a "before" baseline (so the
post-finetune comparison has something concrete to show a real behavior
change against, not just a claim), then again later against the finetuned
checkpoint. Independent of nepali/reasoning/evaluate_reasoning_nepali.py.

Greedy decoding only (deterministic, appropriate for a closed-form-answer
task -- no need for temperature sampling diagnostics here, unlike the
open-ended Phase 2 generation eval).

Run:
    myenv/bin/python hindi/reasoning/evaluate_reasoning_hindi.py \\
        --checkpoint hindi/train/checkpoints/checkpoint.pt --tag pretrained
    myenv/bin/python hindi/reasoning/evaluate_reasoning_hindi.py \\
        --checkpoint hindi/reasoning/checkpoints/checkpoint.pt --tag finetuned

Output: hindi/reasoning/results/{tag}.json -- per-example predictions plus
        aggregate exact-match accuracy, broken down by split/task-type.
"""

import argparse
import json
import os
import sys

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "model"))  # sibling dir; not a package
from transformer_hindi import HindiTransformer, HindiTransformerConfig  # noqa: E402

import sentencepiece as spm

DEFAULT_MODEL_CONFIG = os.path.join(SCRIPT_DIR, "..", "configs", "hindi_model_config.json")
DEFAULT_TOKENIZER = os.path.join(SCRIPT_DIR, "..", "tokenizer", "hindi_unigram_10000.model")
DEFAULT_DATA_DIR = os.path.join(SCRIPT_DIR, "dataset")
DEFAULT_OUT_DIR = os.path.join(SCRIPT_DIR, "results")
EOS_ID = 2
ANSWER_CUE = "\nउत्तर: "  # appended to every raw prompt at consumption time -- kept out of the stored JSONL so the raw dataset stays a clean question bank
MAX_NEW_TOKENS = 12  # answers are always a single name or "बराबर" -- a few tokens is ample headroom


def load_model(model_config_path: str, checkpoint_path: str, device: str):
    config = HindiTransformerConfig.from_json(model_config_path)
    model = HindiTransformer(config)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()
    return model, config


@torch.no_grad()
def generate_answer(model, sp, prompt: str, device: str, block_size: int) -> str:
    prefix_ids = sp.encode(prompt + ANSWER_CUE, out_type=int)
    prefix_ids = prefix_ids[-(block_size - MAX_NEW_TOKENS):]  # keep room for generation even if a rare prompt is long
    prefix_len = len(prefix_ids)
    ids = list(prefix_ids)
    for _ in range(MAX_NEW_TOKENS):
        x = torch.tensor([ids[-block_size:]], dtype=torch.long, device=device)
        logits, _ = model(x)
        next_id = torch.argmax(logits[0, -1, :]).item()  # greedy -- deterministic, appropriate for closed-form answers
        if next_id == EOS_ID:
            break
        ids.append(next_id)
    return sp.decode(ids[prefix_len:]).strip()  # only the newly generated ids, not the prompt


def load_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def evaluate_split(model, sp, examples: list, split_name: str, device: str, block_size: int) -> dict:
    results = []
    correct = 0
    for ex in examples:
        pred = generate_answer(model, sp, ex["prompt"], device, block_size)
        is_correct = pred == ex["answer"]
        correct += is_correct
        results.append({"prompt": ex["prompt"], "true_answer": ex["answer"], "predicted": pred, "correct": is_correct})
    accuracy = correct / len(examples) if examples else 0.0
    print(f"  {split_name}: {correct}/{len(examples)} = {accuracy:.4f}")
    return {"split": split_name, "accuracy": accuracy, "n": len(examples), "examples": results}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True, help="label for this run, e.g. 'pretrained' or 'finetuned' -- names the output file")
    ap.add_argument("--model_config", default=DEFAULT_MODEL_CONFIG)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="cap examples per split, for a quick smoke test")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    model, config = load_model(args.model_config, args.checkpoint, device)
    print(f"loaded {args.checkpoint} on {device} (tag={args.tag})")

    splits = {}
    for split_name in ["test_seen", "test_novel_structure"]:
        examples = load_jsonl(os.path.join(args.data_dir, f"{split_name}.jsonl"))
        if args.limit:
            examples = examples[: args.limit]
        splits[split_name] = evaluate_split(model, sp, examples, split_name, device, config.block_size)

    out = {
        "tag": args.tag, "checkpoint": os.path.abspath(args.checkpoint),
        "overall_accuracy": sum(s["accuracy"] * s["n"] for s in splits.values()) / sum(s["n"] for s in splits.values()),
        "splits": splits,
    }
    out_path = os.path.join(args.out_dir, f"{args.tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"overall accuracy: {out['overall_accuracy']:.4f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
