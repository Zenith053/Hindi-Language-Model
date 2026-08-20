"""
cfilt/IITB-IndicMonoDoc has no usable `datasets`-library split for
per-language access -- the real data is plain .txt shards under a
per-language directory, each document wrapped in
<DOC_START>/<DOC_END> markers. Streamed directly over HTTP rather than
via load_dataset, stripping the markers -- same approach as the Hindi and
(former) Maithili imports of this corpus.

Nepali's directory is "ne" (confirmed via the dataset's file listing --
not "npi" or "nep", unlike the other two Nepali imports in this repo,
each of which uses yet another code for the same language). Only 10
shards actually exist (shard-0.txt .. shard-9.txt) -- an earlier version
of this docstring claimed 12 based on a stale listing; shard-10.txt
returns a clean, consistent 404 (not a transient failure), which is what
main() now treats as "no more shards" rather than retrying and crashing.
All 10 are pulled, uncapped, same as the Maithili precedent of taking
every available shard rather than stopping at a word target this corpus
may not reach.

Run with the project venv (works from any cwd):
    myenv/bin/python nepali/scripts/import_iitb_nepali.py
"""

import json
import os
import re
import time

import requests

from logging_setup import get_logger

log = get_logger("import_iitb_nepali")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # anchor paths to this file, not the cwd
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "imported", "iitb")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "iitb_nepali.txt")
STATS_PATH = os.path.join(OUT_DIR, "stats.json")

BASE_URL = "https://huggingface.co/datasets/cfilt/IITB-IndicMonoDoc/resolve/main/ne"
MAX_SHARDS_TO_TRY = 30  # upper bound only -- the real stop condition is a 404

DOC_RE = re.compile(r"<DOC_START>(.*?)<DOC_END>", re.DOTALL)  # non-greedy match; DOTALL lets . span newlines
REQUEST_TIMEOUT = 60
MAX_RETRIES = 5


class ShardNotFound(Exception):
    """A confirmed 404 -- this shard index doesn't exist, distinct from a
    transient network failure that's worth retrying."""


def fetch_shard(shard_idx: int) -> str:
    url = f"{BASE_URL}/shard-{shard_idx}.txt"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 404:
                raise ShardNotFound(f"shard-{shard_idx}.txt does not exist (404)")
            resp.raise_for_status()  # raises HTTPError on other 4xx/5xx statuses
            # resp.text misdetects encoding as Latin-1 for these files (no
            # charset in the Content-Type header) -- decode the raw bytes
            # as UTF-8 explicitly instead, confirmed by comparing against
            # the mojibake .text produced when this used resp.text directly.
            return resp.content.decode("utf-8")  # explicit UTF-8 decode of raw bytes
        except ShardNotFound:
            raise  # re-raise: not a transient failure, propagate immediately
        except requests.RequestException as e:  # catches connection/timeout/HTTP errors
            log.warning(f"  shard-{shard_idx}: attempt {attempt}/{MAX_RETRIES} failed -- {e}")
            time.sleep(5 * attempt)  # linear backoff before retrying
    raise RuntimeError(f"could not fetch shard-{shard_idx}.txt after {MAX_RETRIES} attempts "
                        f"(transient failures, not a 404 -- not treated as end-of-shards)")


def main():
    total_docs = 0
    total_words = 0
    num_shards = 0
    start = time.time()

    with open(OUT_PATH, "w", encoding="utf-8") as out_f:  # "w" truncates; overwrites any prior run
        for shard_idx in range(MAX_SHARDS_TO_TRY):
            log.info(f"[iitb_nepali] fetching shard-{shard_idx}.txt ...")
            try:
                raw = fetch_shard(shard_idx)
            except ShardNotFound:  # confirmed 404 (not a transient error) signals end of shards
                log.info(f"[iitb_nepali] shard-{shard_idx} not found -- stopping "
                         f"({shard_idx} shards total)")
                break
            num_shards = shard_idx + 1
            shard_docs = 0
            shard_words = 0
            for m in DOC_RE.finditer(raw):  # iterate over all regex matches lazily
                doc = m.group(1).strip()
                if not doc:
                    continue
                out_f.write(doc.replace("\n", " ").strip() + "\n")
                shard_docs += 1
                shard_words += len(doc.split())
            total_docs += shard_docs
            total_words += shard_words
            log.info(f"[iitb_nepali] shard-{shard_idx}: {shard_docs:,} docs, "
                      f"{shard_words:,} words (running total: {total_docs:,} docs, "
                      f"{total_words:,} words)")

    stats = {
        "dataset": "cfilt/IITB-IndicMonoDoc",
        "language_dir": "ne",
        "num_shards": num_shards,
        "collected_docs": total_docs,
        "collected_words": total_words,
        "elapsed_seconds": round(time.time() - start, 1),
    }
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)  # pretty-print JSON, keep non-ASCII as-is

    log.info("--- DONE ---")
    log.info(json.dumps(stats, indent=2, ensure_ascii=False))
    log.info(f"Text saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
