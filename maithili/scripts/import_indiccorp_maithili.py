"""
Pull the full Maithili monolingual text from ai4bharat/IndicCorpV2, split
"mai_Deva" (backed by data/mai.txt). Unlike the Hindi pull, we don't cap
this one at a byte/word target -- the whole split is only ~13.8M words, so
we just take all of it. The split is streamed rather than loaded into
memory in full, since examples are written out incrementally as they
arrive.

Run with the project venv (works from any cwd -- output is anchored to
../dataset/imported/indiccorp/, not to this script's own location):
    myenv/bin/python maithili/scripts/import_indiccorp_maithili.py
"""

import json
import os
import time

from datasets import load_dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "imported", "indiccorp")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "indiccorp_maithili.txt")
STATS_PATH = os.path.join(OUT_DIR, "stats.json")

DATASET_NAME = "ai4bharat/IndicCorpV2"
SPLIT_NAME = "mai_Deva"


def main():
    print(f"Streaming {DATASET_NAME} (split={SPLIT_NAME}) ...")
    ds = load_dataset(DATASET_NAME, split=SPLIT_NAME, streaming=True)

    total_words = 0
    total_docs = 0
    start = time.time()

    with open(OUT_PATH, "w", encoding="utf-8") as out_f:
        for example in ds:
            text = example.get("text", "")
            if not text or not text.strip():
                continue

            line = text.strip() + "\n"
            out_f.write(line)
            total_words += len(text.split())
            total_docs += 1

            if total_docs % 20000 == 0:
                elapsed = time.time() - start
                print(f"[{elapsed:7.1f}s] docs={total_docs:,} words={total_words:,}")

    stats = {
        "dataset": DATASET_NAME,
        "split": SPLIT_NAME,
        "collected_words": total_words,
        "collected_docs": total_docs,
        "elapsed_seconds": round(time.time() - start, 1),
    }
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n--- DONE ---")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nText saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
