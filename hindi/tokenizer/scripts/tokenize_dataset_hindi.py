"""
Binarizes all of hindi/dataset/final/ with the final Hindi tokenizer
(hindi_unigram_10000.model) into a single flat token stream for
pretraining. Mirrors nepali/tokenizer/scripts/tokenize_dataset_nepali.py's
on-disk format exactly (uint16 token ids, one eos_id after every
document, an int64 offsets array for O(1) per-document slicing) so both
languages' `dataset/tokenized/` outputs are interchangeable in the
pretraining data loader. Independent of the Nepali side -- no shared code,
no malformed-JSON handling needed here since none of Hindi's 8 sources
have that issue.

Output:
  hindi/dataset/tokenized/hindi_unigram_10000.bin
      -- uint16, all docs concatenated, eos_id (2) appended after each doc
  hindi/dataset/tokenized/hindi_unigram_10000.offsets.npy
      -- int64, shape (total_docs + 1,); doc i's ids (incl. trailing eos)
         are bin[offsets[i]:offsets[i+1]]
  hindi/dataset/tokenized/hindi_unigram_10000.manifest.json
      -- language, model, vocab_size, eos_id, dtype, paths, totals,
         per-source breakdown

Run with the project venv (works from any cwd):
    myenv/bin/python hindi/tokenizer/scripts/tokenize_dataset_hindi.py
"""

import argparse
import json
import os
import time

import numpy as np
import sentencepiece as spm

from hindi_logging_setup import get_logger

log = get_logger("tokenize_dataset_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "..", "dataset", "final")
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "..", "dataset", "tokenized")
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "..", "hindi_unigram_10000.model")

SOURCE_NAMES = ["wikipedia", "wikisource", "pib_hindi", "jagran", "bhaskar", "gigalekh", "indiccorp", "iitb"]
DTYPE = np.uint16  # 2-byte unsigned int; vocab_size must fit within its range (checked below)
EOS_ID = 2


def iter_texts(path):  # generator: yields doc texts lazily instead of loading the whole file into memory
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)["text"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse setup; reuses module docstring as --help text
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.model)  # load trained SentencePiece model
    vocab_size = sp.get_piece_size()
    if vocab_size > np.iinfo(DTYPE).max + 1:  # np.iinfo: max representable value for the chosen integer dtype
        raise ValueError(f"vocab_size {vocab_size} doesn't fit in {DTYPE}")
    log.info(f"loaded {args.model}, vocab_size={vocab_size}, eos_id={EOS_ID}, dtype={DTYPE.__name__}")

    os.makedirs(args.out_dir, exist_ok=True)
    bin_path = os.path.join(args.out_dir, "hindi_unigram_10000.bin")
    offsets_path = os.path.join(args.out_dir, "hindi_unigram_10000.offsets.npy")
    manifest_path = os.path.join(args.out_dir, "hindi_unigram_10000.manifest.json")

    offsets = [0]
    source_stats = []
    total_docs = total_words = total_tokens = 0
    t_start = time.time()

    with open(bin_path, "wb") as bin_f:  # binary write mode; raw token ids written as fixed-width bytes
        for name in SOURCE_NAMES:
            path = os.path.join(DATASET_DIR, f"{name}.jsonl")
            t0 = time.time()
            src_docs = src_words = src_tokens = 0  # chained assignment: all three start at 0
            for text in iter_texts(path):
                ids = sp.encode(text, out_type=int)  # SentencePiece encode, out_type=int -> token ids
                ids.append(EOS_ID)
                bin_f.write(np.asarray(ids, dtype=DTYPE).tobytes())  # cast to fixed dtype, serialize to raw bytes
                offsets.append(offsets[-1] + len(ids))  # cumulative offset marks this doc's end in the stream
                src_docs += 1
                src_words += len(text.split())
                src_tokens += len(ids) - 1  # exclude the eos we just appended
            elapsed = time.time() - t0
            fertility = src_tokens / max(src_words, 1)
            log.info(f"  {name:<12} docs={src_docs:>9,} words={src_words:>12,} tokens={src_tokens:>12,} "
                      f"fertility={fertility:.4f} ({elapsed:.1f}s)")
            source_stats.append({"source": name, "docs": src_docs, "words": src_words,
                                  "tokens": src_tokens, "fertility": round(fertility, 4),
                                  "elapsed_seconds": round(elapsed, 1)})
            total_docs += src_docs
            total_words += src_words
            total_tokens += src_tokens

    offsets_arr = np.asarray(offsets, dtype=np.int64)
    np.save(offsets_path, offsets_arr)  # persists as a .npy binary array file

    total_stream_length_with_eos = int(offsets_arr[-1])
    overall_fertility = total_tokens / max(total_words, 1)
    elapsed_total = time.time() - t_start

    manifest = {
        "language": "hindi",
        "model": os.path.abspath(args.model),
        "vocab_size": vocab_size,
        "eos_id": EOS_ID,
        "dtype": DTYPE.__name__,
        "bin_path": os.path.abspath(bin_path),
        "offsets_path": os.path.abspath(offsets_path),
        "total_docs": total_docs,
        "total_words": total_words,
        "total_tokens_no_separators": total_tokens,
        "total_stream_length_with_eos": total_stream_length_with_eos,
        "fertility": round(overall_fertility, 4),
        "elapsed_seconds": round(elapsed_total, 1),
        "sources": source_stats,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)  # ensure_ascii=False keeps non-ASCII text readable

    log.info("=== TOTAL ===")
    log.info(f"docs={total_docs:,} words={total_words:,} tokens_no_separators={total_tokens:,} "
              f"stream_length_with_eos={total_stream_length_with_eos:,} fertility={overall_fertility:.4f}")
    log.info(f"Wrote {bin_path}")
    log.info(f"Wrote {offsets_path}")
    log.info(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
