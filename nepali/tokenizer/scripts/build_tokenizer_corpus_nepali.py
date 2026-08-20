"""
Builds a strict-quality, English-free, link-free, ~20M-word Nepali
corpus.txt for SentencePiece tokenizer training, sampled from
nepali/dataset/final/*.jsonl -- now all 12 sources (near-deduped output of
near_dedup_nepali.py, plus gorkhapatraonline and kantipur_epaper, the two
scrapers added after the tokenizer was originally trained). This is the
budgeted-sampling version nepali_unigram_10000.model was actually trained
on (on the original 10 sources); a later "full corpus, no sampling"
variant of this script briefly replaced it (every filtered doc from all
10 sources, ~395M words) but was reverted, since that variant's
corpus.txt no longer matched what the already-trained, already-final
tokenizer model was built from. Including the 2 new sources here means
this corpus.txt is not byte-identical to the original training run --
only relevant if the tokenizer gets retrained against it. Independent of
the Hindi side (build_tokenizer_corpus_hindi.py), no shared code,
identical strict-floor thresholds though (see below).

Per-source word budgets: unlike Hindi (which exempts pib_hindi), every
source here is sampled -- **sqrt(source size)**-weighted against a ~20M
target, source size taken from each source's near-deduped word count in
dataset/final/ (sangraha/indiccorp/nepali_text_corpus are large enough
that proportional sampling would dominate the mix). Sampling within a
budgeted source: collect every doc that passes the filters below, shuffle
(seeded), then take docs in that order until the word budget is hit -- an
unbiased random subset of the filtered pool, not a prefix of file order.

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
    myenv/bin/python nepali/tokenizer/scripts/build_tokenizer_corpus_nepali.py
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # absolute dir of this script, cwd-independent
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "..", "dataset", "final")  # os.path.join with ".." walks up dirs
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "..", "train", "dataset")
CORPUS_PATH = os.path.join(OUT_DIR, "corpus.txt")

SOURCE_NAMES = [
    "wikipedia", "wikibooks", "onlinekhabar", "nepalnews", "nepalpatra", "deshsanchar",
    "sangraha", "indiccorp", "nepali_text_corpus", "iitb",
    "gorkhapatraonline", "kantipur_epaper",
]
TARGET_WORDS = 20_000_000

# Near-deduped word counts per source (nepali/dataset/final/), used only to
# compute sqrt-weighted sampling budgets below -- not the actual word
# counts kept (those depend on how many docs pass the strict floor).
# sangraha reflects its current (trimmed) size, not the original pre-trim
# figure in stats.json; gorkhapatraonline/kantipur_epaper are new sources
# with no near_dedup stats.json entry yet, counted directly off the
# "words" field already present in their jsonl records.
SOURCE_SIZES = {
    "wikipedia": 6_361_266,
    "wikibooks": 430_013,
    "onlinekhabar": 3_695_403,
    "nepalnews": 2_771_593,
    "nepalpatra": 2_196_843,
    "deshsanchar": 399_041,
    "sangraha": 176_811_251,
    "indiccorp": 137_238_552,
    "nepali_text_corpus": 136_693_790,
    "iitb": 9_063_092,
    "gorkhapatraonline": 8_252_108,
    "kantipur_epaper": 11_223_142,
}

MIN_CHARS = 100
MIN_WORDS = 30
DEVANAGARI_MIN_RATIO = 0.75

LATIN_CHARS_ONLY_RE = re.compile(r"^[A-Za-z0-9.,;:!?'\"()\-]+$")  # regex: token made only of Latin chars/punct
HAS_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")  # regex: at least one Latin letter present
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")  # regex: matches any char in the Devanagari Unicode block
MULTI_SPACE_RE = re.compile(r"[ \t]+")  # regex: collapses runs of spaces/tabs
MULTI_BLANK_RE = re.compile(r"\n{3,}")  # regex: collapses 3+ consecutive newlines
URL_RE = re.compile(r"https?://\S+")  # regex: matches http(s) URLs
TEXT_RE = re.compile(r'"text":\s*"(.*)"\}\s*$')  # regex: fallback extraction of "text" field from malformed JSON


def is_english_token(w):
    return bool(LATIN_CHARS_ONLY_RE.match(w) and HAS_LATIN_LETTER_RE.search(w))  # combines two regex checks


def remove_links(text):
    return URL_RE.subn("", text)  # subn returns (new_text, num_substitutions) tuple


def strip_english_lines(text):
    kept_lines = []
    dropped = 0
    for line in text.split("\n"):
        words = line.split()
        if any(is_english_token(w) for w in words):  # generator expr, short-circuits on first match
            dropped += 1
            continue
        kept_lines.append(line)
    out = "\n".join(kept_lines)
    out = MULTI_SPACE_RE.sub(" ", out)
    out = "\n".join(l.strip() for l in out.split("\n"))  # generator expression strips each line
    out = MULTI_BLANK_RE.sub("\n\n", out).strip()  # chained regex sub + str.strip
    return out, dropped


def passes_floor(text):
    if len(text) < MIN_CHARS:
        return False, 0
    words = text.split()
    if len(words) < MIN_WORDS:
        return False, 0
    ratio = len(DEVANAGARI_RE.findall(text)) / max(len(text), 1)  # findall counts all Devanagari chars
    if ratio < DEVANAGARI_MIN_RATIO:
        return False, 0
    return True, len(words)


def compute_budgets(sizes, target_words):
    """sqrt(source size)-weighted split of target_words across sources."""
    sqrt_weights = {k: v ** 0.5 for k, v in sizes.items()}  # dict comprehension
    total_weight = sum(sqrt_weights.values())
    return {k: round(target_words * w / total_weight) for k, w in sqrt_weights.items()}  # dict comprehension


def subsample_to_budget(lines_with_words, budget, seed=0):
    """Shuffle then take docs (as an unbiased random subset of the filtered
    pool, not a prefix of file order) until the word budget is hit."""
    pool = list(lines_with_words)
    random.Random(seed).shuffle(pool)  # seeded RNG instance for a reproducible shuffle
    sampled, sampled_words = [], 0
    for text, w in pool:
        if sampled_words >= budget:
            break
        sampled.append(text)
        sampled_words += w
    return sampled, sampled_words, len(sampled)


def read_record_text(line):
    """Parse one jsonl line's "text" field; falls back to a regex
    extraction for malformed lines (kantipur_epaper.jsonl has a stray
    token spliced into some records) rather than dropping the source."""
    try:  # try/except: fall back to regex when a line fails strict JSON parsing
        return json.loads(line)["text"]
    except json.JSONDecodeError:
        m = TEXT_RE.search(line)
        return m.group(1) if m else None  # ternary: None if the fallback regex also failed


def process_source(name, budget, limit=None):
    in_path = os.path.join(DATASET_DIR, f"{name}.jsonl")
    docs_in = docs_filtered = dropped_too_short = 0
    words_filtered = urls_removed = english_lines_dropped = 0
    filtered = []  # (text, words) pairs that passed the strict floor
    start = time.time()

    with open(in_path, encoding="utf-8") as in_f:  # context manager: auto-closes the file
        for line in in_f:
            line = line.strip()
            if not line:
                continue
            docs_in += 1
            text = read_record_text(line)
            if text is None:
                continue

            text = unicodedata.normalize("NFC", text)
            text, n_urls = remove_links(text)
            urls_removed += n_urls

            text, n_eng = strip_english_lines(text)
            english_lines_dropped += n_eng

            ok, words = passes_floor(text)
            if not ok:
                dropped_too_short += 1
                continue

            filtered.append((text.replace("\n", " "), words))
            docs_filtered += 1
            words_filtered += words

            if docs_in % 500000 == 0:
                log.info(f"[{name}] {docs_in:,} read | {docs_filtered:,} pass filter | {words_filtered:,} words so far")
            if limit is not None and docs_in >= limit:
                break

    lines_out, words_kept, docs_kept = subsample_to_budget(filtered, budget)

    elapsed = round(time.time() - start, 1)
    log.info(f"[{name}] DONE: {docs_in:,} read -> {docs_filtered:,} pass filter -> {docs_kept:,} sampled "
              f"(budget={budget:,}) ({dropped_too_short:,} dropped by strict floor, {urls_removed:,} urls removed, "
              f"{english_lines_dropped:,} english-lines dropped), {words_kept:,} words, {elapsed}s")
    return lines_out, {
        "source": name,
        "docs_in": docs_in,
        "docs_pass_filter": docs_filtered,
        "docs_kept": docs_kept,
        "word_budget": budget,
        "dropped_by_strict_floor": dropped_too_short,
        "urls_removed": urls_removed,
        "english_lines_dropped": english_lines_dropped,
        "words_kept": words_kept,
        "elapsed_seconds": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse: reuses module docstring as CLI help text
    ap.add_argument("--limit", type=int, default=None, help="cap docs read per source (smoke testing only)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)  # exist_ok=True: no error if dir already exists
    budgets = compute_budgets(SOURCE_SIZES, TARGET_WORDS)
    log.info(f"word budgets (sqrt(source size)-weighted, target {TARGET_WORDS:,}): {budgets}")

    all_lines = []
    per_source = []

    for name in SOURCE_NAMES:
        log.info(f"[{name}] starting (budget={budgets[name]:,} words, strict floor: "
                 f">={MIN_WORDS}w, >={DEVANAGARI_MIN_RATIO*100:.0f}% Devanagari, links removed)")
        lines_out, stats = process_source(name, budgets[name], args.limit)
        all_lines.extend(lines_out)
        per_source.append(stats)

    random.Random(0).shuffle(all_lines)  # seeded shuffle for reproducible output ordering
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:  # context manager: auto-closes the file
        for line in all_lines:
            f.write(line + "\n")

    total_words = sum(s["words_kept"] for s in per_source)
    total_docs = sum(s["docs_kept"] for s in per_source)

    stats = {
        "language": "nepali",
        "stage": f"strict-quality, link-free, English-free tokenizer-corpus build "
                 f"(all 12 sources, ~{TARGET_WORDS:,}-word budget, sqrt(source-size)-weighted)",
        "sources": per_source,
        "total_docs_kept": total_docs,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)  # ensure_ascii=False keeps Unicode readable in file

    log.info("=== NEPALI STRICT TOKENIZER CORPUS BUILD DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<20} {s['docs_kept']:>10,} docs  {s['words_kept']:>13,} words")
    log.info(f"  {'TOTAL':<20} {total_docs:>10,} docs  {total_words:>13,} words")
    log.info(f"Output: {CORPUS_PATH}")


if __name__ == "__main__":
    main()
