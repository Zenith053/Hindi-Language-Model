"""
Continue streaming Hindi text from ai4bharat/IndicCorpV2 (split "hin_Deva"),
starting after the words already collected in a previous run.

SKIP_WORDS = 40,873,906 (words already in indiccorp_hindi.txt, per `wc -w`)
             + 100,000 (safety buffer so nothing gets re-downloaded)

We walk the stream from the beginning, counting whitespace-split words per
example exactly like the original collection run did, and start writing
only once cumulative word count passes SKIP_WORDS. New text is appended to
the same output file used by import_indiccorp_hindi.py.

Run with the project venv (works from any cwd -- output is anchored to
../dataset/imported/indiccorp/, not to this script's own location):
    myenv/bin/python hindi/scripts/import_next_indicorp_hindi.py
"""

import json
import os
import time

from datasets import load_dataset

SKIP_WORDS = 40_873_906 + 100_000
ADD_BYTES = 1 * 1024 * 1024 * 1024  # how much *new* text to add this run

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # anchor paths to this file, not cwd
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "imported", "indiccorp")  # ".." walks up a dir
os.makedirs(OUT_DIR, exist_ok=True)  # create dir tree, no error if it already exists
OUT_PATH = os.path.join(OUT_DIR, "indiccorp_hindi.txt")
STATS_PATH = os.path.join(OUT_DIR, "next_stats.json")

DATASET_NAME = "ai4bharat/IndicCorpV2"
SPLIT_NAME = "hin_Deva"


def main():
    print(f"Streaming {DATASET_NAME} (split={SPLIT_NAME}), "
          f"skipping until {SKIP_WORDS:,} words have passed ...")
    ds = load_dataset(DATASET_NAME, split=SPLIT_NAME, streaming=True)  # stream, don't fetch full split

    words_seen = 0
    new_bytes = 0
    new_docs = 0
    skipped_docs = 0
    start = time.time()
    writing = False  # flag flips once we've skipped past the previously-collected words

    with open(OUT_PATH, "a", encoding="utf-8") as out_f:  # append mode: continues the prior file
        for example in ds:
            text = example.get("text", "")  # .get() with default avoids KeyError
            if not text or not text.strip():
                continue

            w = len(text.split())  # whitespace word count

            if not writing:
                words_seen += w
                skipped_docs += 1
                if words_seen >= SKIP_WORDS:
                    writing = True
                    print(f"Reached skip target at {words_seen:,} words "
                          f"({skipped_docs:,} docs skipped) -- writing from here.")
                continue

            line = text.strip() + "\n"
            out_f.write(line)
            new_bytes += len(line.encode("utf-8"))  # byte length, not char length (UTF-8 encode)
            new_docs += 1

            if new_docs % 5000 == 0:
                elapsed = time.time() - start
                print(f"[{elapsed:7.1f}s] new_docs={new_docs:,} "
                      f"new_bytes={new_bytes:,} ({new_bytes / (1024**3):.2f} GB)")

            if new_bytes >= ADD_BYTES:
                break

    stats = {
        "dataset": DATASET_NAME,
        "split": SPLIT_NAME,
        "skip_words": SKIP_WORDS,
        "skipped_docs": skipped_docs,
        "new_docs": new_docs,
        "new_bytes": new_bytes,
        "elapsed_seconds": round(time.time() - start, 1),
    }
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)  # ensure_ascii=False keeps Unicode readable

    print("\n--- DONE ---")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nText appended to: {OUT_PATH}")


if __name__ == "__main__":
    main()
