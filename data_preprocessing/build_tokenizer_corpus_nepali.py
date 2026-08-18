"""
Builds a strict-quality, English-free, link-free Nepali corpus.txt for
SentencePiece tokenizer training, from the *entire*
nepali/dataset/final/*.jsonl (all 10 sources, near-deduped output of
near_dedup_nepali.py) -- no per-source word budget/sampling this time, per
instruction to use all processed data. Independent of the Hindi side
(build_tokenizer_corpus_hindi.py), no shared code, identical strict-floor
thresholds though (see below).

Not the same corpus used for LM pretraining -- the pretraining corpus
(nepali/dataset/final/) deliberately keeps its natural code-mixed English
and inline URLs as-is, since that reflects real usage. This corpus strips
both, so SentencePiece's merge budget goes entirely to clean Devanagari
morphology. byte_fallback=True at training time is what reconciles the
two.

Per-document cleanup, in order:
  1. NFC normalization (explicit here even though preprocess_nepali.py
     already NFC-normalizes upstream -- defensive, not a no-op risk).
  2. Link removal: strips every URL, not just lines that are nothing but
     a URL -- deletes the URL text outright rather than a placeholder,
     same rationale as the Hindi side.
  3. English-line strip: drop the entire line if it contains any English
     token (word matching LATIN_TOKEN_RE); numbers are never treated as
     English.
  4. Strict length/script floor: MIN_WORDS=30, MIN_CHARS=100,
     DEVANAGARI_MIN_RATIO=0.75. The ratio was originally targeted at 0.9
     per instruction, but measured against 182 real >=30-word Nepali
     Wikipedia docs first: genuine, fully-Nepali prose only averages 0.821
     (max 0.862) on this ratio once spaces/punctuation (not Devanagari
     characters) count against the denominator -- 0.9 would reject nearly
     all real content, so it was recalibrated to 0.75 before running at
     scale.

Unlike the prior version of this script, there's no per-source word
budget/sqrt-weighting here -- every document in every source that clears
the filters above is included, per instruction to use all processed data
this time rather than a fixed-size curated sample.

Output: nepali/train/dataset/corpus.txt (one doc's text per line,
shuffled) plus stats.json.

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/build_tokenizer_corpus_nepali.py
"""

import argparse
import json
import os
import random
import re
import time
import unicodedata

from nepali_logging_setup import get_logger

log = get_logger("build_tokenizer_corpus_nepali")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "nepali", "dataset", "final")
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "nepali", "train", "dataset")
CORPUS_PATH = os.path.join(OUT_DIR, "corpus.txt")

SOURCE_NAMES = [
    "wikipedia", "wikibooks", "onlinekhabar", "nepalnews", "nepalpatra", "deshsanchar",
    "sangraha", "indiccorp", "nepali_text_corpus", "iitb",
]

MIN_CHARS = 100
MIN_WORDS = 30
DEVANAGARI_MIN_RATIO = 0.75

LATIN_CHARS_ONLY_RE = re.compile(r"^[A-Za-z0-9.,;:!?'\"()\-]+$")
HAS_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
URL_RE = re.compile(r"https?://\S+")


def is_english_token(w):
    return bool(LATIN_CHARS_ONLY_RE.match(w) and HAS_LATIN_LETTER_RE.search(w))


def remove_links(text):
    return URL_RE.subn("", text)


def strip_english_lines(text):
    kept_lines = []
    dropped = 0
    for line in text.split("\n"):
        words = line.split()
        if any(is_english_token(w) for w in words):
            dropped += 1
            continue
        kept_lines.append(line)
    out = "\n".join(kept_lines)
    out = MULTI_SPACE_RE.sub(" ", out)
    out = "\n".join(l.strip() for l in out.split("\n"))
    out = MULTI_BLANK_RE.sub("\n\n", out).strip()
    return out, dropped


def passes_floor(text):
    if len(text) < MIN_CHARS:
        return False, 0
    words = text.split()
    if len(words) < MIN_WORDS:
        return False, 0
    ratio = len(DEVANAGARI_RE.findall(text)) / max(len(text), 1)
    if ratio < DEVANAGARI_MIN_RATIO:
        return False, 0
    return True, len(words)


def process_source(name, limit=None):
    in_path = os.path.join(DATASET_DIR, f"{name}.jsonl")
    docs_in = docs_kept = dropped_too_short = 0
    words_kept = urls_removed = english_lines_dropped = 0
    lines_out = []
    start = time.time()

    with open(in_path, encoding="utf-8") as in_f:
        for line in in_f:
            line = line.strip()
            if not line:
                continue
            docs_in += 1
            rec = json.loads(line)
            text = rec["text"]

            text = unicodedata.normalize("NFC", text)
            text, n_urls = remove_links(text)
            urls_removed += n_urls

            text, n_eng = strip_english_lines(text)
            english_lines_dropped += n_eng

            ok, words = passes_floor(text)
            if not ok:
                dropped_too_short += 1
                continue

            lines_out.append(text.replace("\n", " "))
            docs_kept += 1
            words_kept += words

            if docs_in % 500000 == 0:
                log.info(f"[{name}] {docs_in:,} read | {docs_kept:,} kept | {words_kept:,} words so far")
            if limit is not None and docs_in >= limit:
                break

    elapsed = round(time.time() - start, 1)
    log.info(f"[{name}] DONE: {docs_in:,} read -> {docs_kept:,} kept "
              f"({dropped_too_short:,} dropped by strict floor, {urls_removed:,} urls removed, "
              f"{english_lines_dropped:,} english-lines dropped), {words_kept:,} words, {elapsed}s")
    return lines_out, {
        "source": name,
        "docs_in": docs_in,
        "docs_kept": docs_kept,
        "dropped_by_strict_floor": dropped_too_short,
        "urls_removed": urls_removed,
        "english_lines_dropped": english_lines_dropped,
        "words_kept": words_kept,
        "elapsed_seconds": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="cap docs read per source (smoke testing only)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    all_lines = []
    per_source = []

    for name in SOURCE_NAMES:
        log.info(f"[{name}] starting (full source, strict floor: >={MIN_WORDS}w, >={DEVANAGARI_MIN_RATIO*100:.0f}% Devanagari, links removed)")
        lines_out, stats = process_source(name, args.limit)
        all_lines.extend(lines_out)
        per_source.append(stats)

    random.Random(0).shuffle(all_lines)
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        for line in all_lines:
            f.write(line + "\n")

    total_words = sum(s["words_kept"] for s in per_source)
    total_docs = sum(s["docs_kept"] for s in per_source)

    stats = {
        "language": "nepali",
        "stage": "strict-quality, link-free, English-free tokenizer-corpus build (all 10 sources, full corpus, no sampling)",
        "sources": per_source,
        "total_docs_kept": total_docs,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info("=== NEPALI STRICT TOKENIZER CORPUS BUILD DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<20} {s['docs_kept']:>10,} docs  {s['words_kept']:>13,} words")
    log.info(f"  {'TOTAL':<20} {total_docs:>10,} docs  {total_words:>13,} words")
    log.info(f"Output: {CORPUS_PATH}")


if __name__ == "__main__":
    main()
