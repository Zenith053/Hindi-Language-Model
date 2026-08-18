"""
Builds a strict-quality, English-free, link-free Hindi corpus.txt for
SentencePiece tokenizer training, from the *entire*
hindi/dataset/final/*.jsonl (all 8 sources, near-deduped output of
near_dedup_hindi.py) -- no per-source word budget/sampling this time, per
instruction to use all processed data. Independent of the Nepali side
(build_tokenizer_corpus_nepali.py), no shared code, but uses the identical
strict-floor thresholds this time (see below) -- previously Hindi used the
pipeline's standard floor while only Nepali got the strict one; both now
match.

Not the same corpus used for LM pretraining -- the pretraining corpus
(hindi/dataset/final/) deliberately keeps its natural code-mixed English
and inline URLs as-is, since that reflects real usage. This corpus strips
both, so SentencePiece's merge budget goes entirely to clean Devanagari
morphology. byte_fallback=True at training time is what reconciles the
two: the tokenizer still handles the pretraining corpus's residual English
losslessly (raw-byte fallback) without ever needing English in its vocab.

Per-document cleanup, in order:
  1. PIB-specific header/initials strip (pib_hindi only, unchanged from
     the prior version): keep text from the 2nd "\\n\\n" split onward
     (drops the ministry-name/headline/entry-date-label block), then drop
     officer-initials-only lines (Devanagari or Latin, e.g. "AK/AP").
  2. NFC normalization (explicit here even though preprocess_hindi.py
     already NFC-normalizes upstream -- defensive, not a no-op risk).
  3. Link removal: strips *every* URL, not just lines that are nothing
     but a URL (postprocess_hindi.py's PURE_URL_RE only catches the
     latter). Inline URLs mid-sentence -- found in pib_hindi (235/20K
     sampled docs), wikipedia (37/20K), and elsewhere -- were a known,
     explicitly flagged gap; this is where they finally get handled, by
     deleting the URL text outright (not a placeholder -- unlike PII
     redaction in the pretraining corpus, this corpus's whole point is
     having nothing non-Devanagari in it for the tokenizer to spend vocab
     on).
  4. English-line strip: drop the entire line if it contains any English
     token (word matching LATIN_TOKEN_RE); numbers are never treated as
     English.
  5. Strict length/script floor: MIN_WORDS=30, MIN_CHARS=100,
     DEVANAGARI_MIN_RATIO=0.75 -- the same numbers used for Nepali's
     corpus (recalibrated there from an originally-planned 0.9 after
     measuring that real >=30-word Devanagari prose only averages ~0.82
     on this ratio once spaces/punctuation are counted against it; reused
     directly here rather than re-deriving, since the underlying
     character-frequency reason is the same for Hindi text).

Output: hindi/train/dataset/corpus.txt (one doc's text per line, shuffled
-- SentencePiece computes vocab statistics over the whole file in one
global pass, so the shuffle doesn't change what gets trained) plus
stats.json.

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/build_tokenizer_corpus_hindi.py
"""

import argparse
import json
import os
import random
import re
import time
import unicodedata

from hindi_logging_setup import get_logger

log = get_logger("build_tokenizer_corpus_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "hindi", "dataset", "final")
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "hindi", "train", "dataset")
CORPUS_PATH = os.path.join(OUT_DIR, "corpus.txt")

SOURCE_NAMES = ["wikipedia", "wikisource", "pib_hindi", "jagran", "bhaskar", "gigalekh", "indiccorp", "iitb"]

MIN_CHARS = 100
MIN_WORDS = 30
DEVANAGARI_MIN_RATIO = 0.75

LATIN_CHARS_ONLY_RE = re.compile(r"^[A-Za-z0-9.,;:!?'\"()\-]+$")
HAS_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
URL_RE = re.compile(r"https?://\S+")

INITIALS_DEVANAGARI_RE = re.compile(r"^[ऀ-ॿ]{1,6}(?:/[ऀ-ॿ]{1,6}){1,4}$")
INITIALS_LATIN_RE = re.compile(r"^[A-Za-z]{1,4}(?:/[A-Za-z]{1,4}){1,4}$")


def strip_pib_header(text):
    parts = text.split("\n\n")
    if len(parts) >= 3:
        return "\n\n".join(parts[2:])
    return text


def is_initials_line(s):
    return bool(INITIALS_DEVANAGARI_RE.match(s) or INITIALS_LATIN_RE.match(s))


def is_english_token(w):
    return bool(LATIN_CHARS_ONLY_RE.match(w) and HAS_LATIN_LETTER_RE.search(w))


def remove_links(text):
    return URL_RE.subn("", text)


def clean_lines(text, drop_initials):
    kept_lines = []
    dropped_initials = dropped_english = 0
    for line in text.split("\n"):
        s = line.strip()
        if drop_initials and s and is_initials_line(s):
            dropped_initials += 1
            continue
        words = line.split()
        if any(is_english_token(w) for w in words):
            dropped_english += 1
            continue
        kept_lines.append(line)
    out = "\n".join(kept_lines)
    out = MULTI_SPACE_RE.sub(" ", out)
    out = "\n".join(l.strip() for l in out.split("\n"))
    out = MULTI_BLANK_RE.sub("\n\n", out).strip()
    return out, dropped_initials, dropped_english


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
    words_kept = urls_removed = initials_dropped = english_lines_dropped = 0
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

            if name == "pib_hindi":
                text = strip_pib_header(text)

            text = unicodedata.normalize("NFC", text)
            text, n_urls = remove_links(text)
            urls_removed += n_urls

            text, n_init, n_eng = clean_lines(text, drop_initials=(name == "pib_hindi"))
            initials_dropped += n_init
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
              f"{initials_dropped:,} initials-lines, {english_lines_dropped:,} english-lines dropped), "
              f"{words_kept:,} words, {elapsed}s")
    return lines_out, {
        "source": name,
        "docs_in": docs_in,
        "docs_kept": docs_kept,
        "dropped_by_strict_floor": dropped_too_short,
        "urls_removed": urls_removed,
        "initials_lines_dropped": initials_dropped,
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
        "language": "hindi",
        "stage": "strict-quality, link-free, English-free tokenizer-corpus build (all 8 sources, full corpus, no sampling)",
        "sources": per_source,
        "total_docs_kept": total_docs,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info("=== HINDI STRICT TOKENIZER CORPUS BUILD DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<12} {s['docs_kept']:>10,} docs  {s['words_kept']:>13,} words")
    log.info(f"  {'TOTAL':<12} {total_docs:>10,} docs  {total_words:>13,} words")
    log.info(f"Output: {CORPUS_PATH}")


if __name__ == "__main__":
    main()
