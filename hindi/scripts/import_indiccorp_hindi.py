"""
Stream ~1GB of Hindi monolingual text from ai4bharat/IndicCorpV2.

Dataset: ai4bharat/IndicCorpV2, split "hin_Deva" (backed by data/hi-*.txt).
Total Hindi subset is large, so we stream and stop once we've written
~TARGET_BYTES of raw text rather than downloading the full split.

Run with the project venv:
    myenv/bin/python hindi/dataset/imported/indiccorp/import_indiccorp_hindi.py
(works from any cwd -- output path is anchored to this script's location)
"""

import json
import os
import time

from datasets import load_dataset

TARGET_BYTES = 1 * 1024 * 1024 * 1024  # 1GB

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # anchor paths to this file, not cwd
OUT_PATH = os.path.join(SCRIPT_DIR, "indiccorp_hindi.txt")
STATS_PATH = os.path.join(SCRIPT_DIR, "stats.json")

DATASET_NAME = "ai4bharat/IndicCorpV2"
SPLIT_NAME = "hin_Deva"


def main():
    print(f"Streaming {DATASET_NAME} (split={SPLIT_NAME}) ...")
    ds = load_dataset(DATASET_NAME, split=SPLIT_NAME, streaming=True)  # stream, don't fetch full split

    total_bytes = 0
    total_docs = 0
    start = time.time()  # wall-clock reference for elapsed-time logging

    with open(OUT_PATH, "w", encoding="utf-8") as out_f:
        for example in ds:
            text = example.get("text", "")  # .get() with default avoids KeyError
            if not text or not text.strip():
                continue

            line = text.strip() + "\n"
            out_f.write(line)
            total_bytes += len(line.encode("utf-8"))  # byte length, not char length (UTF-8 encode)
            total_docs += 1

            if total_docs % 5000 == 0:
                elapsed = time.time() - start
                print(f"[{elapsed:7.1f}s] docs={total_docs:,} "
                      f"bytes={total_bytes:,} ({total_bytes / (1024**3):.2f} GB)")

            if total_bytes >= TARGET_BYTES:
                break

    stats = {
        "dataset": DATASET_NAME,
        "split": SPLIT_NAME,
        "target_bytes": TARGET_BYTES,
        "collected_bytes": total_bytes,
        "collected_docs": total_docs,
        "elapsed_seconds": round(time.time() - start, 1),
    }
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)  # ensure_ascii=False keeps Unicode readable

    print("\n--- DONE ---")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nText saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
