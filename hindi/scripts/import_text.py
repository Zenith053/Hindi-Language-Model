"""
Collect ~500M words of Hindi text from GigaLekh (Polygl0t/gigalekh-v1) via streaming.

Why streaming: GigaLekh is ~90B tokens total; we only need a ~357M-500M word
slice, so we stream and stop rather than downloading the full dataset.

Run this in your actual Colab/training environment (this sandbox cannot
reach huggingface.co).
"""

import csv
import json
import os
import time

from datasets import load_dataset

# ---- Config ----
TARGET_WORDS = 500_000_000     # change to 357_000_000 if you want ~500M tokens instead
BUFFER = 1.05                  # small buffer since word-count != final tokenizer count anyway
TARGET_WITH_BUFFER = int(TARGET_WORDS * BUFFER)

OUTPUT_DIR = "hindi_data/gigalekh"
os.makedirs(OUTPUT_DIR, exist_ok=True)  # create dir tree, no error if it already exists

RAW_TEXT_PATH = os.path.join(OUTPUT_DIR, "gigalekh_hindi_raw.txt")
LOG_PATH = os.path.join(OUTPUT_DIR, "collection_log.csv")
STATS_PATH = os.path.join(OUTPUT_DIR, "stats.json")

DATASET_NAME = "Polygl0t/gigalekh-v1"


def word_count(text: str) -> int:
    """Simple whitespace word count. Good enough for a collection-time proxy;
    exact token accounting happens later once the tokenizer is trained."""
    return len(text.split())  # str.split() with no args splits on any whitespace run


def main():
    print(f"Streaming {DATASET_NAME} ...")
    ds = load_dataset(DATASET_NAME, split="train", streaming=True)

    total_words = 0
    total_docs = 0
    total_chars = 0
    start = time.time()

    # two context managers in one `with`; newline="" is required so csv.writer doesn't double up line endings
    with open(RAW_TEXT_PATH, "w", encoding="utf-8") as out_f, \
         open(LOG_PATH, "w", newline="", encoding="utf-8") as log_f:

        log_writer = csv.writer(log_f)
        log_writer.writerow(["doc_index", "cumulative_words", "cumulative_chars"])  # CSV header row

        for example in ds:
            text = example.get("text", "")  # .get() with default avoids KeyError
            if not text or not text.strip():
                continue

            w = word_count(text)
            total_words += w
            total_chars += len(text)
            total_docs += 1

            out_f.write(text.strip() + "\n")

            # log every 1000 docs so the CSV doesn't explode in size
            if total_docs % 1000 == 0:
                log_writer.writerow([total_docs, total_words, total_chars])  # append one CSV row
                elapsed = time.time() - start
                print(f"[{elapsed:7.1f}s] docs={total_docs:,} "
                      f"words={total_words:,} chars={total_chars:,}")

            if total_words >= TARGET_WITH_BUFFER:
                break

    stats = {
        "dataset": DATASET_NAME,
        "target_words": TARGET_WORDS,
        "target_with_buffer": TARGET_WITH_BUFFER,
        "collected_words": total_words,
        "collected_docs": total_docs,
        "collected_chars": total_chars,
        "avg_chars_per_word": round(total_chars / max(total_words, 1), 2),  # max(...,1) guards div-by-zero
        "elapsed_seconds": round(time.time() - start, 1),
    }
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n--- DONE ---")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nRaw text saved to: {RAW_TEXT_PATH}")
    print(f"Per-1000-doc log saved to: {LOG_PATH}")
    print(f"Summary stats saved to: {STATS_PATH}")


if __name__ == "__main__":
    main()