"""
Pull ~180M words of Maithili text from cfilt/IITB-IndicMonoDoc.

This dataset repo has no usable `datasets`-library split for per-language
access (only an empty "test" split gets auto-inferred) -- the real data is
plain .txt shards under a per-language directory, e.g. mai/shard-0.txt ..
mai/shard-4.txt, each document wrapped in <DOC_START>/<DOC_END> markers.
So we stream the raw shard files over HTTP instead of using load_dataset,
stripping the DOC markers as we go.

Run with the project venv (works from any cwd -- output is anchored to
../dataset/imported/iitb/, not to this script's own location):
    myenv/bin/python maithili/scripts/import_iitb_maithili.py
"""

import json
import os
import time

import requests

TARGET_WORDS = 180_000_000
NUM_SHARDS = 5  # mai/shard-0.txt .. mai/shard-4.txt

SHARD_URL_TMPL = (
    "https://huggingface.co/datasets/cfilt/IITB-IndicMonoDoc/"
    "resolve/main/mai/shard-{i}.txt"
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "imported", "iitb")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "iitb_maithili.txt")
STATS_PATH = os.path.join(OUT_DIR, "stats.json")


def stream_shard_lines(shard_index: int):
    url = SHARD_URL_TMPL.format(i=shard_index)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        # server sends text/plain with no charset, so requests' encoding
        # guess falls back to ISO-8859-1 and mangles the UTF-8 bytes --
        # decode raw bytes as UTF-8 explicitly instead.
        for raw_bytes in resp.iter_lines(decode_unicode=False):
            if raw_bytes is None:
                continue
            line = raw_bytes.decode("utf-8").strip()
            if line in ("<DOC_START>", "<DOC_END>", ""):
                continue
            yield line


def main():
    total_words = 0
    total_docs_lines = 0
    shards_used = 0
    start = time.time()

    with open(OUT_PATH, "w", encoding="utf-8") as out_f:
        for shard_index in range(NUM_SHARDS):
            print(f"Streaming shard {shard_index} ...")
            shards_used += 1
            for line in stream_shard_lines(shard_index):
                out_f.write(line + "\n")
                total_words += len(line.split())
                total_docs_lines += 1

                if total_docs_lines % 20000 == 0:
                    elapsed = time.time() - start
                    print(f"[{elapsed:7.1f}s] shard={shard_index} "
                          f"lines={total_docs_lines:,} words={total_words:,}")

                if total_words >= TARGET_WORDS:
                    break
            if total_words >= TARGET_WORDS:
                break

    stats = {
        "dataset": "cfilt/IITB-IndicMonoDoc",
        "language": "mai",
        "target_words": TARGET_WORDS,
        "collected_words": total_words,
        "collected_lines": total_docs_lines,
        "shards_used": shards_used,
        "shards_available": NUM_SHARDS,
        "hit_target": total_words >= TARGET_WORDS,
        "elapsed_seconds": round(time.time() - start, 1),
    }
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n--- DONE ---")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if not stats["hit_target"]:
        print(f"\nWARNING: ran out of shards ({NUM_SHARDS}) before reaching "
              f"the {TARGET_WORDS:,}-word target. Collected {total_words:,}.")
    print(f"\nText saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
