"""
Stage 3 of Nepali preprocessing: near-duplicate removal via MinHash + LSH,
applied on top of postprocess_nepali.py's output (nepali/dataset/cleaned/*.jsonl).
Independent of the Hindi side (near_dedup_hindi.py) -- same method, no shared
code or data, per this project's convention. See near_dedup_hindi.py's
docstring for the full rationale; summary below.

Only documents with >=MIN_WORDS_FOR_NEAR_DEDUP words go through MinHash/LSH.
Measured on the actual cleaned corpus: sangraha and indiccorp (Nepali's two
biggest sources) are 21.7%/38.1% under 20 words and 75.8%/81.8% under 50 --
short line-per-document fragments where 5-word-shingle Jaccard similarity is
close to meaningless. Raising the floor to 50 words keeps the eligible pool
to ~2.5M of Nepali's 9.56M docs (measured), which also matters for memory on
this machine (14GB total / ~8GB free) -- at num_perm=64 that's roughly 1.3GB
of MinHash storage before LSH bucket overhead, vs. multiple GB more if every
short bulk-import fragment were included. Docs under the floor are already
exact-deduped (stages 1+2) and pass through unchanged.

Method: 5-word shingles (same tokenization as word-count -- text.split()),
MinHash with num_perm=64, LSH with Jaccard threshold=0.6. Sources are
processed in the same collected-before-imported order as postprocess_nepali.py
(query LSH, keep+insert if no match >=0.6, else drop) so a near-duplicate
collision still favors the collected copy.

Needs datasketch (`myenv/bin/pip install datasketch`).

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/near_dedup_nepali.py
"""

import argparse
import json
import os
import time

import xxhash
from datasketch import MinHash, MinHashLSH, LeanMinHash

from nepali_logging_setup import get_logger

log = get_logger("near_dedup_nepali")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "nepali", "dataset")
IN_DIR = os.path.join(DATASET_DIR, "cleaned")
OUT_DIR = os.path.join(DATASET_DIR, "final")

# Same order as postprocess_nepali.py's SOURCE_NAMES -- collected sources
# first so a near-dup collision favors the collected copy.
SOURCE_NAMES = [
    "wikipedia", "wikibooks", "onlinekhabar", "nepalnews", "nepalpatra", "deshsanchar",
    "sangraha", "indiccorp", "nepali_text_corpus", "iitb",
]

MIN_WORDS_FOR_NEAR_DEDUP = 50
SHINGLE_SIZE = 5
# 32, not Hindi's 64 -- a live run at num_perm=64 was killed after measured
# RSS hit 5.5GB with buff/cache down to 2.9GB and only ~200MB truly free,
# on pace to exceed this machine's 14GB total before finishing. Nepali's
# eligible (>=50-word) pool is ~2.5M docs vs Hindi's ~1.5M (bigger
# sangraha/indiccorp/nepali_text_corpus imports), so the same num_perm
# costs proportionally more here. Halving num_perm roughly halves both the
# LeanMinHash storage and the LSH band count, at the cost of a looser
# Jaccard estimate (~17.7% standard error vs ~12.5% at 64) -- acceptable
# for a near-dup heuristic pass, not worth risking an OOM over.
NUM_PERM = 32
JACCARD_THRESHOLD = 0.6


def shingles(words, k=SHINGLE_SIZE):
    if len(words) < k:
        yield " ".join(words)
        return
    for i in range(len(words) - k + 1):
        yield " ".join(words[i : i + k])


def fast_hash32(data):
    """xxhash instead of datasketch's default SHA-1-based hash -- see
    near_dedup_hindi.py's version of this function for why."""
    return xxhash.xxh32(data).intdigest()


def to_minhash(text, num_perm=NUM_PERM):
    """update_batch() instead of update() per shingle -- see
    near_dedup_hindi.py's version of this function for why (profiling
    showed the per-call numpy permutation step, not hashing, dominated)."""
    m = MinHash(num_perm=num_perm, hashfunc=fast_hash32)
    m.update_batch([sh.encode("utf-8") for sh in shingles(text.split())])
    return m


def process_source(name, in_path, out_dir, lsh, next_key, limit=None):
    out_path = os.path.join(out_dir, f"{name}.jsonl")
    docs_in = docs_kept = dropped_near_dup = skipped_check = 0
    words_kept = 0
    start = time.time()

    with open(in_path, encoding="utf-8") as in_f, open(out_path, "w", encoding="utf-8") as out_f:
        for line in in_f:
            line = line.strip()
            if not line:
                continue
            docs_in += 1
            rec = json.loads(line)
            text = rec["text"]
            words = rec["words"]

            if words < MIN_WORDS_FOR_NEAR_DEDUP:
                skipped_check += 1
            else:
                m = to_minhash(text)
                if lsh.query(m):
                    dropped_near_dup += 1
                    continue
                lsh.insert(str(next_key), LeanMinHash(m))
                next_key += 1

            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            docs_kept += 1
            words_kept += words

            if docs_in % 100000 == 0:
                log.info(f"[{name}] {docs_in:,} read | {docs_kept:,} kept | "
                         f"{dropped_near_dup:,} near-dup dropped | {words_kept:,} words so far")
            if limit is not None and docs_in >= limit:
                break

    elapsed = round(time.time() - start, 1)
    log.info(f"[{name}] DONE: {docs_in:,} read -> {docs_kept:,} kept "
              f"({dropped_near_dup:,} near-dupes dropped, {skipped_check:,} under "
              f"{MIN_WORDS_FOR_NEAR_DEDUP}-word floor and auto-kept), {words_kept:,} words, {elapsed}s")
    return next_key, {
        "source": name,
        "docs_in": docs_in,
        "docs_kept": docs_kept,
        "dropped_near_dup": dropped_near_dup,
        "skipped_near_dedup_check": skipped_check,
        "words_kept": words_kept,
        "elapsed_seconds": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="cap docs read per source (smoke testing only)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    lsh = MinHashLSH(threshold=JACCARD_THRESHOLD, num_perm=NUM_PERM)
    next_key = 0
    per_source = []

    for name in SOURCE_NAMES:
        in_path = os.path.join(IN_DIR, f"{name}.jsonl")
        log.info(f"[{name}] starting <- {in_path}")
        next_key, stats = process_source(name, in_path, OUT_DIR, lsh, next_key, args.limit)
        per_source.append(stats)

    total_words = sum(s["words_kept"] for s in per_source)
    total_docs_kept = sum(s["docs_kept"] for s in per_source)
    total_docs_in = sum(s["docs_in"] for s in per_source)
    total_near_dup = sum(s["dropped_near_dup"] for s in per_source)

    stats = {
        "language": "nepali",
        "stage": f"near-dedup (MinHash+LSH, {SHINGLE_SIZE}-word shingles, num_perm={NUM_PERM}, "
                 f"jaccard>={JACCARD_THRESHOLD}, docs>={MIN_WORDS_FOR_NEAR_DEDUP} words only)",
        "sources": per_source,
        "total_docs_in": total_docs_in,
        "total_docs_kept": total_docs_kept,
        "total_dropped_near_dup": total_near_dup,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info("=== NEPALI NEAR-DEDUP DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<20} {s['docs_kept']:>10,} docs  {s['dropped_near_dup']:>9,} near-dup  {s['words_kept']:>13,} words")
    log.info(f"  {'TOTAL':<20} {total_docs_kept:>10,} docs  {total_near_dup:>9,} near-dup  {total_words:>13,} words")
    log.info(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
