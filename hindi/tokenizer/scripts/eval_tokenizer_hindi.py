"""
Evaluates a trained Hindi SentencePiece tokenizer (from
train_tokenizer_hindi.py) by measuring fertility and compression on
held-out samples from every source in hindi/dataset/final/ -- not just
pib_hindi, which is all the tokenizer was actually trained on.

This split matters: fertility measured only on more PIB text would look
artificially good since the tokenizer's vocab was fit to exactly that
domain's word distribution. The real pretraining corpus is mostly
Wikipedia/news/bulk-import text the tokenizer never saw, so per-source
numbers here show whether the 10K-vocab-on-PIB-only choice actually
generalizes or whether it's overfit to government-announcement prose.

Metrics per source (sampled, not the full source -- fast to rerun at
different vocab sizes for comparison):
  - fertility        = tokens / whitespace-words (lower is better; >~1.5-2
                        on out-of-domain sources would signal poor fit)
  - compression_chars = characters / token (higher = more text per token,
                        directly determines effective context length)
  - compression_bytes = utf-8 bytes / token (same idea, byte-based)

Independent of the Nepali side (eval_tokenizer_nepali.py), no shared code.

Run with the project venv (works from any cwd):
    myenv/bin/python hindi/tokenizer/scripts/eval_tokenizer_hindi.py --model hindi/tokenizer/hindi_bpe_10000.model
"""

import argparse
import json
import os
import random

import sentencepiece as spm

from hindi_logging_setup import get_logger

log = get_logger("eval_tokenizer_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "..", "dataset", "final")
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "..", "hindi_bpe_10000.model")

SOURCE_NAMES = ["wikipedia", "wikisource", "pib_hindi", "jagran", "bhaskar", "gigalekh", "indiccorp", "iitb"]
SAMPLE_DOCS_PER_SOURCE = 2000


def sample_docs(path, n, seed=0):
    rng = random.Random(seed)  # seeded RNG instance for reproducible sampling
    reservoir = []
    with open(path, encoding="utf-8") as f:  # context manager, auto-closes file
        for i, line in enumerate(f):
            rec = json.loads(line)  # each JSONL line is one JSON record
            text = rec["text"]
            if len(reservoir) < n:
                reservoir.append(text)
            else:
                j = rng.randint(0, i)  # reservoir sampling: replace with decaying probability
                if j < n:
                    reservoir[j] = text
    return reservoir


def eval_source(sp, name, texts):
    total_words = total_tokens = total_chars = total_bytes = 0
    for text in texts:
        total_words += len(text.split())
        total_chars += len(text)
        total_bytes += len(text.encode("utf-8"))  # byte length of the utf-8 encoding, not char count
        total_tokens += len(sp.encode(text, out_type=int))  # SentencePiece encode, out_type=int -> token ids

    fertility = total_tokens / max(total_words, 1)
    compression_chars = total_chars / max(total_tokens, 1)
    compression_bytes = total_bytes / max(total_tokens, 1)

    log.info(f"  {name:<12} docs={len(texts):>5}  words={total_words:>9,}  tokens={total_tokens:>9,}  "
              f"fertility={fertility:.3f}  chars/tok={compression_chars:.3f}  bytes/tok={compression_bytes:.3f}")
    return {
        "source": name,
        "docs_sampled": len(texts),
        "words": total_words,
        "tokens": total_tokens,
        "fertility": round(fertility, 4),
        "compression_chars_per_token": round(compression_chars, 4),
        "compression_bytes_per_token": round(compression_bytes, 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse setup; reuses module docstring as --help text
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sample-docs", type=int, default=SAMPLE_DOCS_PER_SOURCE)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.model)  # load trained SentencePiece model
    log.info(f"loaded {args.model}, vocab_size={sp.get_piece_size()}")

    results = []
    for name in SOURCE_NAMES:
        path = os.path.join(DATASET_DIR, f"{name}.jsonl")
        texts = sample_docs(path, args.sample_docs)
        results.append(eval_source(sp, name, texts))

    trained_on = {"pib_hindi"}  # set literal, used for fast "in" membership checks below
    in_domain = [r for r in results if r["source"] in trained_on]  # list comprehension: filter by membership
    out_domain = [r for r in results if r["source"] not in trained_on]

    def weighted_avg(rows, key):  # unused helper (superseded by inline avg calc below); kept for reference
        tw = sum(r["tokens"] if key != "fertility" else r["words"] for r in rows)  # inline conditional expr
        return sum(getattr_val(r, key) * (r["tokens"] if key != "fertility" else r["words"]) for r in rows) / max(tw, 1)

    def getattr_val(r, key):
        return r[key]

    log.info("=== SUMMARY ===")
    for label, rows in [("trained-on (pib_hindi)", in_domain), ("held-out (everything else)", out_domain)]:
        if not rows:
            continue
        avg_fert = sum(r["fertility"] * r["words"] for r in rows) / max(sum(r["words"] for r in rows), 1)
        avg_comp = sum(r["compression_chars_per_token"] * r["tokens"] for r in rows) / max(sum(r["tokens"] for r in rows), 1)
        log.info(f"  {label:<28} avg_fertility={avg_fert:.3f}  avg_chars/tok={avg_comp:.3f}")

    # os.path.dirname/basename chaining: derive sibling output path from the model path
    out_path = os.path.join(os.path.dirname(args.model), os.path.basename(args.model).replace(".model", "_eval.json"))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "vocab_size": sp.get_piece_size(), "sources": results}, f, indent=2, ensure_ascii=False)  # ensure_ascii=False keeps Devanagari readable
    log.info(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
