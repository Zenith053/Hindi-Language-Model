"""
Measure content overlap between each sampled news source and the existing
IndicCorpV2 Maithili corpus, to decide which sources justify a full scrape.

METHOD NOTE -- why this does not compare whole documents:
IndicCorpV2 Maithili is stored as short fragments: median 9 words per line,
75% of lines under 30 words. The samples are full articles (median 380-884
words). Jaccard is symmetric and length-sensitive, so a 400-word article
compared against a 9-word corpus line has a maximum possible Jaccard of
about 5/400 = 0.01 -- meaning a document-level threshold of 0.6 would report
"0% overlap, all sources novel" even if every article had been republished
verbatim. That result would be an artifact of granularity, not evidence.

So we compare at matched granularity, and report two independent measures:

  1. SEGMENT NEAR-DUPLICATES (the MinHash+LSH check).
     Both sides are split into danda-delimited segments; only segments of
     >= MIN_SEG_WORDS words are compared (shorter ones carry too few
     shingles to judge, and news is full of formulaic short fragments that
     would false-positive). 5-word shingles, 128 permutations, Jaccard 0.6.
     Threshold kept at 0.6 as specified: at sentence granularity a 20-word
     segment has 16 shingles, so 0.6 means ~10 shared -- the same sentence
     with light edits, which is exactly the reuse we care about. Going
     lower would start matching formulaic datelines and agency credits.

  2. 5-GRAM CONTAINMENT (exact, no approximation).
     What fraction of the sample's 5-word shingles occur anywhere in the
     corpus. This is immune to the segmentation choice above, so it acts as
     a check on measure 1. If the two disagree, trust this one.

Run with the project venv (works from any cwd):
    myenv/bin/python maithili/scripts/check_source_overlap.py
"""

import argparse
import hashlib
import json
import os
import re
import time

import numpy as np
from datasketch import MinHash, MinHashLSH

from logging_setup import get_logger

log = get_logger("check_source_overlap")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_ROOT = os.path.join(SCRIPT_DIR, "..", "dataset", "samples")
CORPUS_PATH = os.path.join(SCRIPT_DIR, "..", "dataset", "imported",
                           "indiccorp", "indiccorp_maithili.txt")
SITES = ["esamaad", "maithilijindabaad", "mppdainik"]

SHINGLE_SIZE = 5
NUM_PERM = 128
THRESHOLD = 0.6
MIN_SEG_WORDS = 12

SEG_SPLIT_RE = re.compile(r"[।॥\n]+")
MASK64 = 0xFFFFFFFFFFFFFFFF


def segments(text: str):
    """Split into sentence-level units and keep those long enough to judge."""
    for part in SEG_SPLIT_RE.split(text):
        part = part.strip()
        if len(part.split()) >= MIN_SEG_WORDS:
            yield part


def shingles(text: str):
    words = text.split()
    for i in range(len(words) - SHINGLE_SIZE + 1):
        yield " ".join(words[i:i + SHINGLE_SIZE])


def exact_hash(text: str) -> str:
    return hashlib.md5(" ".join(text.split()).encode("utf-8")).hexdigest()


def make_minhash(text: str) -> MinHash:
    m = MinHash(num_perm=NUM_PERM)
    m.update_batch([s.encode("utf-8") for s in shingles(text)])
    return m


def load_samples(label: str):
    """site -> {docs: [text], segs: [(doc_idx, seg_text)]}"""
    data = {}
    for site in SITES:
        path = os.path.join(SAMPLES_ROOT, site, label, "sample.txt")
        if not os.path.exists(path):
            log.warning(f"[{site}] no sample at {path}, skipping "
                        f"(run sample_news_sources.py --label {label} first)")
            continue
        docs = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
        segs = [(i, s) for i, d in enumerate(docs) for s in segments(d)]
        data[site] = {"docs": docs, "segs": segs}
        seg_words = sum(len(s.split()) for _, s in segs)
        doc_words = sum(len(d.split()) for d in docs)
        log.info(f"[{site}] {len(docs)} docs / {doc_words:,} words -> "
                 f"{len(segs):,} comparable segments "
                 f"({seg_words / max(doc_words, 1):.0%} of sample words)")
    return data


def build_indexes(data):
    """One LSH holding every site's segments, so a single corpus pass
    serves all three. Memory stays O(sample), not O(corpus)."""
    lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
    exact_map = {}
    for site in data:
        for j, (_, seg) in enumerate(data[site]["segs"]):
            key = f"{site}||{j}"
            lsh.insert(key, make_minhash(seg))
            exact_map.setdefault(exact_hash(seg), []).append(key)
    return lsh, exact_map


def scan_corpus(lsh, exact_map):
    """Single streaming pass: near-dup queries + exact-match lookups +
    collect corpus 5-gram hashes for the containment measure."""
    near_hits, exact_hits = set(), set()
    gram_chunks, buf = [], []
    lines = 0
    start = time.time()

    with open(CORPUS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            lines += 1

            for g in shingles(line):
                buf.append(hash(g) & MASK64)
            if len(buf) >= 4_000_000:
                gram_chunks.append(np.fromiter(buf, dtype=np.uint64, count=len(buf)))
                buf = []

            for seg in segments(line):
                h = exact_hash(seg)
                if h in exact_map:
                    exact_hits.update(exact_map[h])
                near_hits.update(lsh.query(make_minhash(seg)))

            if lines % 100_000 == 0:
                log.info(f"  [{time.time() - start:6.1f}s] {lines:,} lines | "
                         f"near-dup hits {len(near_hits):,}")

    if buf:
        gram_chunks.append(np.fromiter(buf, dtype=np.uint64, count=len(buf)))
    corpus_grams = np.unique(np.concatenate(gram_chunks))
    log.info(f"corpus scanned: {lines:,} lines, "
             f"{len(corpus_grams):,} distinct 5-grams, "
             f"{time.time() - start:.1f}s")
    return near_hits, exact_hits, corpus_grams


def containment(docs, corpus_grams):
    """Exact fraction of the sample's 5-grams present in the corpus."""
    total = found = 0
    per_doc = []
    for d in docs:
        g = np.fromiter((hash(s) & MASK64 for s in shingles(d)),
                        dtype=np.uint64)
        if g.size == 0:
            per_doc.append(0.0)
            continue
        idx = np.searchsorted(corpus_grams, g)
        idx[idx >= corpus_grams.size] = 0
        hit = int((corpus_grams[idx] == g).sum())
        total += g.size
        found += hit
        per_doc.append(hit / g.size)
    return (found / total if total else 0.0), per_doc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="recent",
                    help="which sample_news_sources.py --label set to check "
                         "(default: 'recent')")
    args = ap.parse_args()

    data = load_samples(args.label)
    if not data:
        log.error(f"no samples found for label={args.label!r} -- run "
                  f"sample_news_sources.py --label {args.label} first")
        return
    log.info("building LSH over sample segments ...")
    lsh, exact_map = build_indexes(data)

    log.info(f"streaming corpus: {os.path.abspath(CORPUS_PATH)}")
    near_hits, exact_hits, corpus_grams = scan_corpus(lsh, exact_map)

    report = {
        "corpus": "IndicCorpV2 mai_Deva",
        "label": args.label,
        "params": {"shingle_size": SHINGLE_SIZE, "num_perm": NUM_PERM,
                   "jaccard_threshold": THRESHOLD,
                   "min_segment_words": MIN_SEG_WORDS},
        "sites": {},
    }

    for site in data:
        docs, segs = data[site]["docs"], data[site]["segs"]
        n = len(segs)
        near = sum(1 for j in range(n) if f"{site}||{j}" in near_hits)
        exact = sum(1 for j in range(n) if f"{site}||{j}" in exact_hits)
        cont, per_doc = containment(docs, corpus_grams)

        # docs where most content was matched
        matched_by_doc = {}
        for j, (di, _) in enumerate(segs):
            matched_by_doc.setdefault(di, []).append(f"{site}||{j}" in near_hits)
        heavy = sum(1 for v in matched_by_doc.values()
                    if v and sum(v) / len(v) >= 0.5)

        report["sites"][site] = {
            "sample_docs": len(docs),
            "sample_words": sum(len(d.split()) for d in docs),
            "segments_compared": n,
            "exact_duplicate_segments": exact,
            "near_duplicate_segments": near,
            "segment_overlap_pct": round(100 * near / n, 2) if n else 0.0,
            "fivegram_containment_pct": round(100 * cont, 2),
            "docs_half_or_more_matched": heavy,
            "max_doc_containment_pct": round(100 * max(per_doc), 2) if per_doc else 0.0,
        }

    report_path = os.path.join(SAMPLES_ROOT, f"overlap_report_{args.label}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    log.info("=" * 72)
    log.info(f"label={args.label}")
    log.info(f"{'site':<20}{'segs':>7}{'exact':>7}{'near':>7}"
             f"{'seg-ovl':>10}{'5gram':>9}")
    log.info("-" * 72)
    for site in data:
        s = report["sites"][site]
        log.info(f"{site:<20}{s['segments_compared']:>7,}"
                 f"{s['exact_duplicate_segments']:>7}"
                 f"{s['near_duplicate_segments']:>7}"
                 f"{s['segment_overlap_pct']:>9.2f}%"
                 f"{s['fivegram_containment_pct']:>8.2f}%")
    log.info("=" * 72)
    log.info(f"Report written to: {report_path}")


if __name__ == "__main__":
    main()
