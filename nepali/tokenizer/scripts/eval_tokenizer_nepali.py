"""
Evaluates a trained Nepali SentencePiece tokenizer (from
train_tokenizer_nepali.py) by measuring fertility and compression on
held-out samples from every source in nepali/dataset/final/. Independent
of the Hindi side (eval_tokenizer_hindi.py), no shared code.

Unlike Hindi's first (PIB-only) tokenizer, this one's training corpus
already draws from all 10 sources, so there's no single "trained-on vs.
held-out" domain split to report the way Hindi's eval does -- everything
here is in-distribution by construction. This still reports per-source
fertility/compression, which is a useful diagnostic on its own: it shows
whether any one source (e.g. the strict floor's effect on short-fragment
bulk imports) ends up notably worse-served than the others despite being
part of the training mix.

Metrics per source (sampled, not the full source):
  - fertility        = tokens / whitespace-words (lower is better)
  - compression_chars = characters / token (higher = more text per token)
  - compression_bytes = utf-8 bytes / token

Run with the project venv (works from any cwd):
    myenv/bin/python nepali/tokenizer/scripts/eval_tokenizer_nepali.py --model nepali/tokenizer/nepali_bpe_10000.model
"""

import argparse
import json
import os
import random

import sentencepiece as spm

from nepali_logging_setup import get_logger

log = get_logger("eval_tokenizer_nepali")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "..", "dataset", "final")
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "..", "nepali_bpe_10000.model")

SOURCE_NAMES = [
    "wikipedia", "wikibooks", "onlinekhabar", "nepalnews", "nepalpatra", "deshsanchar",
    "sangraha", "indiccorp", "nepali_text_corpus", "iitb",
]
SAMPLE_DOCS_PER_SOURCE = 2000


def sample_docs(path, n, seed=0):
    rng = random.Random(seed)  # seeded RNG for reproducible sampling
    reservoir = []
    with open(path, encoding="utf-8") as f:  # context manager: auto-closes the file
        for i, line in enumerate(f):
            rec = json.loads(line)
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
        total_bytes += len(text.encode("utf-8"))
        total_tokens += len(sp.encode(text, out_type=int))  # sentencepiece: encode text to token ids

    fertility = total_tokens / max(total_words, 1)
    compression_chars = total_chars / max(total_tokens, 1)
    compression_bytes = total_bytes / max(total_tokens, 1)

    log.info(f"  {name:<20} docs={len(texts):>5}  words={total_words:>9,}  tokens={total_tokens:>9,}  "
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
    ap = argparse.ArgumentParser(description=__doc__)  # argparse: reuses module docstring as CLI help text
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sample-docs", type=int, default=SAMPLE_DOCS_PER_SOURCE)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.model)  # sentencepiece: loads trained tokenizer model
    log.info(f"loaded {args.model}, vocab_size={sp.get_piece_size()}")

    results = []
    for name in SOURCE_NAMES:
        path = os.path.join(DATASET_DIR, f"{name}.jsonl")
        texts = sample_docs(path, args.sample_docs)
        results.append(eval_source(sp, name, texts))

    total_words = sum(r["words"] for r in results)
    total_tokens = sum(r["tokens"] for r in results)
    avg_fert = sum(r["fertility"] * r["words"] for r in results) / max(total_words, 1)
    avg_comp = sum(r["compression_chars_per_token"] * r["tokens"] for r in results) / max(total_tokens, 1)

    log.info("=== SUMMARY ===")
    log.info(f"  overall (all 10 sources)   avg_fertility={avg_fert:.3f}  avg_chars/tok={avg_comp:.3f}")

    # os.path tricks: swap model dir/basename to derive the sibling *_eval.json path
    out_path = os.path.join(os.path.dirname(args.model), os.path.basename(args.model).replace(".model", "_eval.json"))
    with open(out_path, "w", encoding="utf-8") as f:  # context manager: auto-closes the file
        json.dump({"model": args.model, "vocab_size": sp.get_piece_size(), "sources": results,
                    "overall_fertility": round(avg_fert, 4), "overall_compression_chars_per_token": round(avg_comp, 4)},
                   f, indent=2, ensure_ascii=False)  # ensure_ascii=False keeps Unicode readable in file
    log.info(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
