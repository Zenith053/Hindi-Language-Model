"""
Builds a strict-quality, English-free, link-free, ~20M-word Hindi
corpus.txt for SentencePiece tokenizer training, sampled from
hindi/dataset/final/*.jsonl (all 8 sources, near-deduped output of
near_dedup_hindi.py). This is the budgeted-sampling version that
hindi_unigram_10000.model was actually trained on -- a later "full
corpus, no sampling" variant of this script briefly replaced it (every
filtered doc from all 8 sources, ~314M words) but was reverted, since
that variant's corpus.txt no longer matched what the already-trained,
already-final tokenizer model was built from. Independent of the Nepali
side (build_tokenizer_corpus_nepali.py), no shared code, but uses the
identical strict-floor thresholds (see below) -- previously Hindi used
the pipeline's standard floor while only Nepali got the strict one; both
now match.

Per-source word budgets: pib_hindi is kept in full (not sampled -- it was
singled out as good, cleanly-curated data), then the remaining ~18M-word
budget is split across the other 7 sources by **sqrt(source size)**
rather than linear-proportional, source size taken from each source's
near-deduped word count in dataset/final/ -- gigalekh/indiccorp alone are
large enough that proportional sampling would reproduce the narrow-domain
problem this weighting was meant to avoid. Target composition: pib_hindi
~10.0%, gigalekh ~29.9%, indiccorp ~21.3%, iitb ~14.9%, wikipedia ~13.2%,
wikisource ~9.0%, jagran ~1.0%, bhaskar ~0.8% (matches the originally
reported 20,003,372-word split within rounding). Sampling within a
budgeted source: collect every doc that passes the filters below, shuffle
(seeded), then take docs in that order until the word budget is hit --
an unbiased random subset of the filtered pool, not a prefix of file
order.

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
    myenv/bin/python hindi/tokenizer/scripts/build_tokenizer_corpus_hindi.py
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
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "..", "dataset", "final")
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "..", "train", "dataset")
CORPUS_PATH = os.path.join(OUT_DIR, "corpus.txt")

SOURCE_NAMES = ["wikipedia", "wikisource", "pib_hindi", "jagran", "bhaskar", "gigalekh", "indiccorp", "iitb"]
BUDGETED_SOURCES = [n for n in SOURCE_NAMES if n != "pib_hindi"]  # list comprehension: exclude pib_hindi
TARGET_WORDS = 20_000_000

# Near-deduped word counts per source (hindi/dataset/final/stats.json), used
# only to compute sqrt-weighted sampling budgets below -- not the actual
# word counts kept (those depend on how many docs pass the strict floor).
SOURCE_SIZES = {
    "wikipedia": 47_083_035,
    "wikisource": 22_082_770,
    "jagran": 233_771,
    "bhaskar": 181_722,
    "gigalekh": 241_528_060,
    "indiccorp": 122_431_249,
    "iitb": 59_824_639,
}

MIN_CHARS = 100
MIN_WORDS = 30
DEVANAGARI_MIN_RATIO = 0.75

# precompiled regexes: reused per-line/per-doc across the whole corpus, so compile once
LATIN_CHARS_ONLY_RE = re.compile(r"^[A-Za-z0-9.,;:!?'\"()\-]+$")  # whole token is ASCII punctuation/letters/digits
HAS_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")  # token contains at least one Latin letter
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")  # matches any Devanagari Unicode block codepoint
MULTI_SPACE_RE = re.compile(r"[ \t]+")  # collapse runs of spaces/tabs to a single space
MULTI_BLANK_RE = re.compile(r"\n{3,}")  # collapse 3+ newlines down to a blank line
URL_RE = re.compile(r"https?://\S+")  # matches http(s) URLs up to the next whitespace

INITIALS_DEVANAGARI_RE = re.compile(r"^[ऀ-ॿ]{1,6}(?:/[ऀ-ॿ]{1,6}){1,4}$")  # e.g. "एके/एपी" initials-only line
INITIALS_LATIN_RE = re.compile(r"^[A-Za-z]{1,4}(?:/[A-Za-z]{1,4}){1,4}$")  # e.g. "AK/AP" initials-only line


def strip_pib_header(text):
    parts = text.split("\n\n")
    if len(parts) >= 3:
        return "\n\n".join(parts[2:])
    return text


def is_initials_line(s):
    return bool(INITIALS_DEVANAGARI_RE.match(s) or INITIALS_LATIN_RE.match(s))  # bool() coerces Match/None to True/False


def is_english_token(w):
    return bool(LATIN_CHARS_ONLY_RE.match(w) and HAS_LATIN_LETTER_RE.search(w))


def remove_links(text):
    return URL_RE.subn("", text)  # subn returns (new_text, num_substitutions) tuple


def clean_lines(text, drop_initials):
    kept_lines = []
    dropped_initials = dropped_english = 0
    for line in text.split("\n"):
        s = line.strip()
        if drop_initials and s and is_initials_line(s):
            dropped_initials += 1
            continue
        words = line.split()
        if any(is_english_token(w) for w in words):  # generator + any(): short-circuits on first match
            dropped_english += 1
            continue
        kept_lines.append(line)
    out = "\n".join(kept_lines)
    out = MULTI_SPACE_RE.sub(" ", out)
    out = "\n".join(l.strip() for l in out.split("\n"))  # generator expr strips each line before rejoining
    out = MULTI_BLANK_RE.sub("\n\n", out).strip()
    return out, dropped_initials, dropped_english


def passes_floor(text):
    if len(text) < MIN_CHARS:
        return False, 0
    words = text.split()
    if len(words) < MIN_WORDS:
        return False, 0
    ratio = len(DEVANAGARI_RE.findall(text)) / max(len(text), 1)  # max(..., 1) guards divide-by-zero
    if ratio < DEVANAGARI_MIN_RATIO:
        return False, 0
    return True, len(words)


def compute_budgets(sizes, target_words):
    """sqrt(source size)-weighted split of target_words across sources."""
    sqrt_weights = {k: v ** 0.5 for k, v in sizes.items()}  # dict comprehension: sqrt of each source's size
    total_weight = sum(sqrt_weights.values())
    return {k: round(target_words * w / total_weight) for k, w in sqrt_weights.items()}  # dict comprehension: normalize to budgets


def subsample_to_budget(lines_with_words, budget, seed=0):
    """Shuffle then take docs (as an unbiased random subset of the filtered
    pool, not a prefix of file order) until the word budget is hit."""
    if budget is None:
        # list/gen comprehensions unpack (text, words) tuples; "_" discards the unused element
        return [text for text, _ in lines_with_words], sum(w for _, w in lines_with_words), len(lines_with_words)
    pool = list(lines_with_words)
    random.Random(seed).shuffle(pool)  # seeded RNG instance for reproducible shuffling
    sampled, sampled_words = [], 0
    for text, w in pool:
        if sampled_words >= budget:
            break
        sampled.append(text)
        sampled_words += w
    return sampled, sampled_words, len(sampled)


def process_source(name, budget=None, limit=None):
    in_path = os.path.join(DATASET_DIR, f"{name}.jsonl")
    docs_in = docs_filtered = dropped_too_short = 0
    words_filtered = urls_removed = initials_dropped = english_lines_dropped = 0
    filtered = []  # (text, words) pairs that passed the strict floor
    start = time.time()

    with open(in_path, encoding="utf-8") as in_f:  # context manager: file auto-closed even on error
        for line in in_f:
            line = line.strip()
            if not line:
                continue
            docs_in += 1
            rec = json.loads(line)  # each line is one JSON record (JSONL format)
            text = rec["text"]

            if name == "pib_hindi":
                text = strip_pib_header(text)

            text = unicodedata.normalize("NFC", text)  # canonical composition, e.g. base+combining -> precomposed
            text, n_urls = remove_links(text)  # unpacks the (text, count) tuple from subn()
            urls_removed += n_urls

            text, n_init, n_eng = clean_lines(text, drop_initials=(name == "pib_hindi"))  # 3-way unpack
            initials_dropped += n_init
            english_lines_dropped += n_eng

            ok, words = passes_floor(text)
            if not ok:
                dropped_too_short += 1
                continue

            filtered.append((text.replace("\n", " "), words))
            docs_filtered += 1
            words_filtered += words

            if docs_in % 500000 == 0:  # periodic progress log every 500k docs
                log.info(f"[{name}] {docs_in:,} read | {docs_filtered:,} pass filter | {words_filtered:,} words so far")
            if limit is not None and docs_in >= limit:
                break

    lines_out, words_kept, docs_kept = subsample_to_budget(filtered, budget)

    elapsed = round(time.time() - start, 1)
    budget_note = f", budget={budget:,}" if budget is not None else " (no budget -- kept in full)"
    log.info(f"[{name}] DONE: {docs_in:,} read -> {docs_filtered:,} pass filter -> {docs_kept:,} sampled{budget_note} "
              f"({dropped_too_short:,} dropped by strict floor, {urls_removed:,} urls removed, "
              f"{initials_dropped:,} initials-lines, {english_lines_dropped:,} english-lines dropped), "
              f"{words_kept:,} words, {elapsed}s")
    return lines_out, {
        "source": name,
        "docs_in": docs_in,
        "docs_pass_filter": docs_filtered,
        "docs_kept": docs_kept,
        "word_budget": budget,
        "dropped_by_strict_floor": dropped_too_short,
        "urls_removed": urls_removed,
        "initials_lines_dropped": initials_dropped,
        "english_lines_dropped": english_lines_dropped,
        "words_kept": words_kept,
        "elapsed_seconds": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse setup; reuses module docstring as --help text
    ap.add_argument("--limit", type=int, default=None, help="cap docs read per source (smoke testing only)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)  # exist_ok=True: no error if dir already exists
    all_lines = []
    per_source_by_name = {}

    log.info(f"[pib_hindi] starting (kept in full, not budget-sampled; strict floor: "
             f">={MIN_WORDS}w, >={DEVANAGARI_MIN_RATIO*100:.0f}% Devanagari, links removed)")
    lines_out, stats = process_source("pib_hindi", budget=None, limit=args.limit)
    all_lines.extend(lines_out)
    per_source_by_name["pib_hindi"] = stats

    remaining_budget = TARGET_WORDS - stats["words_kept"]
    budgets = compute_budgets(SOURCE_SIZES, remaining_budget)
    log.info(f"pib_hindi kept {stats['words_kept']:,} words; remaining budget {remaining_budget:,} "
             f"split across {len(budgets)} sources by sqrt(source size): {budgets}")

    for name in BUDGETED_SOURCES:
        log.info(f"[{name}] starting (budget={budgets[name]:,} words, strict floor: "
                 f">={MIN_WORDS}w, >={DEVANAGARI_MIN_RATIO*100:.0f}% Devanagari, links removed)")
        lines_out, stats = process_source(name, budget=budgets[name], limit=args.limit)
        all_lines.extend(lines_out)
        per_source_by_name[name] = stats

    per_source = [per_source_by_name[name] for name in SOURCE_NAMES]

    random.Random(0).shuffle(all_lines)  # fixed-seed shuffle for reproducible corpus order
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:  # context manager, explicit utf-8 for Devanagari
        for line in all_lines:
            f.write(line + "\n")

    total_words = sum(s["words_kept"] for s in per_source)
    total_docs = sum(s["docs_kept"] for s in per_source)

    stats = {
        "language": "hindi",
        "stage": f"strict-quality, link-free, English-free tokenizer-corpus build "
                 f"(all 8 sources, ~{TARGET_WORDS:,}-word budget, pib_hindi kept in full, "
                 f"remaining sqrt(source-size)-weighted across the other 7)",
        "sources": per_source,
        "total_docs_kept": total_docs,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)  # ensure_ascii=False keeps Devanagari unescaped

    log.info("=== HINDI STRICT TOKENIZER CORPUS BUILD DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<12} {s['docs_kept']:>10,} docs  {s['words_kept']:>13,} words")
    log.info(f"  {'TOTAL':<12} {total_docs:>10,} docs  {total_words:>13,} words")
    log.info(f"Output: {CORPUS_PATH}")


if __name__ == "__main__":
    main()
