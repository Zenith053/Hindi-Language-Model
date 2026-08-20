"""
Binarizes all of nepali/dataset/final/ with the final Nepali tokenizer
(nepali_unigram_10000.model) into a single flat token stream for
pretraining, replacing the stale nepali_unigram_10000.bin/.offsets.npy/
.manifest.json on disk -- those were generated before gorkhapatraonline
and kantipur_epaper were added to dataset/final/ (and before sangraha was
trimmed to make room for them), so their source list and totals no longer
match what's actually in dataset/final/ today. The script that produced
the original .bin/.offsets.npy isn't present anywhere in this repo, so
this is a fresh implementation, not a rerun of lost code -- the on-disk
format below (uint16 token ids, one eos_id after every document, an
int64 offsets array for O(1) per-document slicing) is inferred from the
old manifest.json's own fields (total_stream_length_with_eos ==
total_tokens_no_separators + total_docs, one eos per doc) and kept
compatible with it.

Independent of the Hindi side (no Hindi sources changed, so
hindi_unigram_10000.bin/.offsets.npy/.manifest.json don't need
regenerating) -- no shared code by the project's usual convention.

Output:
  nepali/dataset/tokenized/nepali_unigram_10000.bin
      -- uint16, all docs concatenated, eos_id (2) appended after each doc
  nepali/dataset/tokenized/nepali_unigram_10000.offsets.npy
      -- int64, shape (total_docs + 1,); doc i's ids (incl. trailing eos)
         are bin[offsets[i]:offsets[i+1]]
  nepali/dataset/tokenized/nepali_unigram_10000.manifest.json
      -- same schema as the previous manifest (language, model, vocab_size,
         eos_id, dtype, paths, totals, per-source breakdown)

Run with the project venv (works from any cwd):
    myenv/bin/python nepali/tokenizer/scripts/tokenize_dataset_nepali.py
"""

import argparse
import json
import os
import re
import time

import numpy as np
import sentencepiece as spm

from nepali_logging_setup import get_logger

log = get_logger("tokenize_dataset_nepali")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # absolute dir of this script, cwd-independent
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "..", "dataset", "final")  # os.path.join with ".." walks up dirs
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "..", "dataset", "tokenized")
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "..", "nepali_unigram_10000.model")

SOURCE_NAMES = [
    "wikipedia", "wikibooks", "onlinekhabar", "nepalnews", "nepalpatra", "deshsanchar",
    "sangraha", "indiccorp", "nepali_text_corpus", "iitb",
    "gorkhapatraonline", "kantipur_epaper",
]
DTYPE = np.uint16  # numpy dtype: 16-bit unsigned ints, must fit vocab_size (checked below)
EOS_ID = 2

TEXT_RE = re.compile(r'"text":\s*"(.*)"\}\s*$')  # regex: fallback extraction of "text" field from malformed JSON


def iter_texts(path):
    """Yield each doc's text; falls back to a regex text-field extraction
    for malformed JSON lines (kantipur_epaper.jsonl has a stray token
    spliced into some records) rather than dropping the source entirely."""
    with open(path, encoding="utf-8") as f:  # context manager: auto-closes the file
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:  # try/except: fall back to regex when a line fails strict JSON parsing
                yield json.loads(line)["text"]  # generator function: yields lazily, one doc at a time
            except json.JSONDecodeError:
                m = TEXT_RE.search(line)
                if m:
                    yield m.group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse: reuses module docstring as CLI help text
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.model)  # sentencepiece: loads trained tokenizer model
    vocab_size = sp.get_piece_size()
    if vocab_size > np.iinfo(DTYPE).max + 1:  # numpy: max representable value for the chosen dtype
        raise ValueError(f"vocab_size {vocab_size} doesn't fit in {DTYPE}")
    log.info(f"loaded {args.model}, vocab_size={vocab_size}, eos_id={EOS_ID}, dtype={DTYPE.__name__}")

    os.makedirs(args.out_dir, exist_ok=True)  # exist_ok=True: no error if dir already exists
    bin_path = os.path.join(args.out_dir, "nepali_unigram_10000.bin")
    offsets_path = os.path.join(args.out_dir, "nepali_unigram_10000.offsets.npy")
    manifest_path = os.path.join(args.out_dir, "nepali_unigram_10000.manifest.json")

    offsets = [0]
    source_stats = []
    total_docs = total_words = total_tokens = 0
    t_start = time.time()

    with open(bin_path, "wb") as bin_f:  # context manager: binary write mode, auto-closes
        for name in SOURCE_NAMES:
            path = os.path.join(DATASET_DIR, f"{name}.jsonl")
            t0 = time.time()
            src_docs = src_words = src_tokens = 0  # chained assignment: all three start at 0
            for text in iter_texts(path):
                ids = sp.encode(text, out_type=int)  # sentencepiece: encode text to token ids
                ids.append(EOS_ID)
                bin_f.write(np.asarray(ids, dtype=DTYPE).tobytes())  # numpy: cast ids to dtype, write raw bytes
                offsets.append(offsets[-1] + len(ids))
                src_docs += 1
                src_words += len(text.split())
                src_tokens += len(ids) - 1  # exclude the eos we just appended
            elapsed = time.time() - t0
            fertility = src_tokens / max(src_words, 1)
            log.info(f"  {name:<20} docs={src_docs:>9,} words={src_words:>12,} tokens={src_tokens:>12,} "
                      f"fertility={fertility:.4f} ({elapsed:.1f}s)")
            source_stats.append({"source": name, "docs": src_docs, "words": src_words,
                                  "tokens": src_tokens, "fertility": round(fertility, 4),
                                  "elapsed_seconds": round(elapsed, 1)})
            total_docs += src_docs
            total_words += src_words
            total_tokens += src_tokens

    offsets_arr = np.asarray(offsets, dtype=np.int64)
    np.save(offsets_path, offsets_arr)  # numpy: serializes array to .npy binary format

    total_stream_length_with_eos = int(offsets_arr[-1])
    overall_fertility = total_tokens / max(total_words, 1)
    elapsed_total = time.time() - t_start

    manifest = {
        "language": "nepali",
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
    with open(manifest_path, "w", encoding="utf-8") as f:  # context manager: auto-closes the file
        json.dump(manifest, f, indent=2, ensure_ascii=False)  # ensure_ascii=False keeps Unicode readable in file

    log.info("=== TOTAL ===")
    log.info(f"docs={total_docs:,} words={total_words:,} tokens_no_separators={total_tokens:,} "
              f"stream_length_with_eos={total_stream_length_with_eos:,} fertility={overall_fertility:.4f}")
    log.info(f"Wrote {bin_path}")
    log.info(f"Wrote {offsets_path}")
    log.info(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
