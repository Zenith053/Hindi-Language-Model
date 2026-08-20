"""
Stream Nepali text from ai4bharat/sangraha, "verified" config -- scraped
from human-verified websites, OCR'd from high-quality PDFs, and
transcribed audio/video, per the dataset card -- stopping once
TARGET_WORDS is collected (~1,822.5M tokens are stated available for this
split, well beyond what's needed here).

Split code is "nep", not "npi" -- confirmed by attempting "npi" first and
reading the resulting "Bad split" error's list of actual available splits
(['asm','ben','brx','doi','eng','gom','guj','hin','kan','kas','mai','mal',
'mar','mni','nep','ori','pan','san','sat','snd','tam','tel','urd']) rather
than assumed from the language's ISO code, since IndicCorpV2 and this
dataset don't use the same convention (IndicCorpV2 uses "npi_Deva").

The "verified" config's native-script Nepali is used, not the separate
Sangraha "synthetic" romanized/machine-translated Nepali subset (npi_Latn,
~10.6B tokens) -- wrong script for this corpus's Devanagari-majority
filter, and MT/synthetic text is a worse pretraining signal than the
verified native corpus anyway.

Resumable: if OUT_PATH already has partial content (e.g. from a run killed
mid-stream), this counts its current words, re-walks the stream from the
beginning skipping that many words (the stream order is stable across runs
-- no shuffling is applied), and appends from there rather than
restarting/duplicating.

Run with the project venv (works from any cwd):
    myenv/bin/python nepali/scripts/import_sangraha_nepali.py
"""

import json
import os
import time

from datasets import load_dataset

from logging_setup import get_logger

log = get_logger("import_sangraha_nepali")

TARGET_WORDS = 200_000_000

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # anchor paths to this file, not the cwd
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "imported", "sangraha")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "sangraha_nepali.txt")
STATS_PATH = os.path.join(OUT_DIR, "stats.json")

DATASET_NAME = "ai4bharat/sangraha"
CONFIG_NAME = "verified"
SPLIT_NAME = "nep"


def existing_word_count(path):
    if not os.path.exists(path):
        return 0
    total = 0
    with open(path, encoding="utf-8") as f:  # context manager auto-closes the file
        for line in f:
            total += len(line.split())
    return total


def main():
    already = existing_word_count(OUT_PATH)
    if already:
        log.info(f"Found {already:,} words already in {OUT_PATH} -- resuming "
                  f"(skipping that many words in the stream, appending the rest).")
    remaining = TARGET_WORDS - already
    if remaining <= 0:
        log.info(f"Already at/past target ({already:,} >= {TARGET_WORDS:,}), nothing to do.")
        return

    log.info(f"Streaming {DATASET_NAME} (config={CONFIG_NAME}, split={SPLIT_NAME}), "
              f"target {TARGET_WORDS:,} total words ({remaining:,} more needed) ...")
    ds = load_dataset(DATASET_NAME, CONFIG_NAME, split=SPLIT_NAME, streaming=True)  # lazy iterable, no full download

    skipped_words = 0
    new_words = 0
    new_docs = 0
    start = time.time()
    writing = already == 0

    with open(OUT_PATH, "a", encoding="utf-8") as out_f:  # "a" appends, resuming a prior partial run
        for example in ds:
            text = example.get("text", "")
            if not text or not text.strip():
                continue

            if not writing:  # re-walk the stream, skipping words already written on a prior run
                skipped_words += len(text.split())
                if skipped_words >= already:
                    writing = True
                continue

            line = text.strip() + "\n"
            out_f.write(line)
            new_words += len(text.split())
            new_docs += 1

            if new_docs % 100000 == 0:
                elapsed = time.time() - start
                log.info(f"[{elapsed:7.1f}s] new_docs={new_docs:,} new_words={new_words:,} "
                         f"(total {already + new_words:,}/{TARGET_WORDS:,})")

            if already + new_words >= TARGET_WORDS:
                break

    total_words = already + new_words
    stats = {
        "dataset": DATASET_NAME,
        "config": CONFIG_NAME,
        "split": SPLIT_NAME,
        "target_words": TARGET_WORDS,
        "collected_words": total_words,
        "new_docs_this_run": new_docs,
        "new_words_this_run": new_words,
        "elapsed_seconds": round(time.time() - start, 1),
    }
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)  # pretty-print JSON, keep non-ASCII as-is

    log.info("--- DONE ---")
    log.info(json.dumps(stats, indent=2, ensure_ascii=False))
    log.info(f"Text saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
