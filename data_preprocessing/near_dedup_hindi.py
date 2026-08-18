"""
Stage 3 of Hindi preprocessing: near-duplicate removal via MinHash + LSH,
applied on top of postprocess_hindi.py's output (hindi/dataset/cleaned/*.jsonl).
Catches paraphrased/lightly-edited copies that exact-dedup (SHA-256, stages 1
and 2) can't -- e.g. a news article re-published with a different byline
sentence, or a wire-service piece picked up by two outlets with a tweaked
opening line.

Only documents with >=MIN_WORDS_FOR_NEAR_DEDUP words go through MinHash/LSH.
Measured on the actual cleaned corpus: indiccorp (the biggest source) is
30.8% single documents under 20 words and 56.5% under 50 -- these are
IndicCorpV2's short line-per-document fragments (median ~9 words, see
preprocess_hindi.py's docstring), and 5-word-shingle Jaccard similarity on a
9-word fragment is close to meaningless (one shared shingle out of ~5 total
swings the score by 20%), producing false positives that would gut the bulk
import for no real quality reason. Raising the floor to 50 words keeps the
eligible pool to ~1.5M of Hindi's 2.81M docs (measured), which also matters
for memory: at num_perm=128 x 2.81M docs, MinHash storage alone would be
~2.9GB before LSH bucket overhead, risky on this machine's 14GB total / ~8GB
free RAM. num_perm=64 halves that again. Docs under the floor are already
exact-deduped (stages 1+2) and pass through unchanged.

Method: 5-word shingles (same tokenization as word-count -- text.split()),
MinHash with num_perm=64, LSH with Jaccard threshold=0.6. Sources are
processed in the same collected-before-imported order as postprocess_hindi.py
(query LSH, keep+insert if no match >=0.6, else drop) so a near-duplicate
collision still favors the collected copy.

Needs datasketch (`myenv/bin/pip install datasketch`).

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/near_dedup_hindi.py
"""

import argparse
import json
import os
import time

import xxhash
from datasketch import MinHash, MinHashLSH, LeanMinHash

from hindi_logging_setup import get_logger

log = get_logger("near_dedup_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "hindi", "dataset")
IN_DIR = os.path.join(DATASET_DIR, "cleaned")
OUT_DIR = os.path.join(DATASET_DIR, "final")

# Same order as postprocess_hindi.py's SOURCE_NAMES -- collected sources
# first so a near-dup collision favors the collected copy.
SOURCE_NAMES = ["wikipedia", "wikisource", "pib_hindi", "jagran", "bhaskar", "gigalekh", "indiccorp", "iitb", "iitb_shard1"]

MIN_WORDS_FOR_NEAR_DEDUP = 50
SHINGLE_SIZE = 5
NUM_PERM = 64
JACCARD_THRESHOLD = 0.6


def shingles(words, k=SHINGLE_SIZE):
    if len(words) < k:
        yield " ".join(words)
        return
    for i in range(len(words) - k + 1):
        yield " ".join(words[i : i + k])


def fast_hash32(data):
    """xxhash instead of datasketch's default SHA-1-based hash -- SHA-1 is
    cryptographic and unnecessarily slow for this non-adversarial use case;
    measured ~13ms/doc with the default hashfunc (would be hours for the
    full corpus), xxh32 is a large speedup for the same MinHash semantics."""
    return xxhash.xxh32(data).intdigest()


def to_minhash(text, num_perm=NUM_PERM):
    """update_batch() instead of calling update() per shingle -- profiling
    showed update()'s per-call numpy permutation step (not the hash
    function) dominates cost; batching applies the num_perm permutations
    to all of a document's shingles in one vectorized pass instead of
    hundreds of tiny ones (measured ~5-6x faster on real Wikipedia docs)."""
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
        "language": "hindi",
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

    log.info("=== HINDI NEAR-DEDUP DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<12} {s['docs_kept']:>10,} docs  {s['dropped_near_dup']:>9,} near-dup  {s['words_kept']:>13,} words")
    log.info(f"  {'TOTAL':<12} {total_docs_kept:>10,} docs  {total_near_dup:>9,} near-dup  {total_words:>13,} words")
    log.info(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
