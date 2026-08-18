"""
Single combined clean + normalize + dedup pass over every Hindi source
collected so far (hindi/dataset/imported/* and hindi/dataset/collected/*),
independent of the Nepali pipeline (preprocess_nepali.py) -- no code, data,
or output is shared between the two beyond the same *shape* of script.
Lives in data_preprocessing/ (moved here from hindi/scripts/, which keeps
the collection scripts) alongside its Nepali counterpart, so every
preprocessing script for every language sits in one place.

Per document: NFC-normalize, strip HTML remnants/control chars, collapse
whitespace, drop docs that are too short or not majority-Devanagari. No
dedup here -- exact-dedup (SHA-256 content hash, global across all sources)
happens exactly once, at the end of postprocess_hindi.py, after PII
redaction/encoding repair/boilerplate stripping. Deduping here too used to
be redundant with that: since the whole pipeline is deterministic, anything
this stage's dedup caught would also be caught by postprocess's, so a
second pass here added no correctness value, only extra hashing work and
skipped some of postprocess's per-doc cost for docs that were already exact
duplicates pre-cleaning -- not worth the complexity of two dedup passes for
that. See postprocess_hindi.py's docstring for the dedup-ordering rationale.

SOURCES below lists every "collected" source before any "imported" one --
postprocess_hindi.py's single dedup pass processes sources in this same
order, so on a cross-source duplicate the collected (scraped/curated) copy
is kept and the imported (bulk-dataset) copy is the one dropped, since
collected docs carry provenance (url, curation) that bulk imports don't.

Each source is read in the format it was actually written in:
  - "linedoc"  -- hindi/dataset/imported/*.txt, one document per line (this
                  is the source datasets' own granularity for IndicCorpV2 --
                  see maithili/README.md's median-9-words-per-line note --
                  not an artifact introduced here). GigaLekh is written the
                  same way; if any individual GigaLekh document happened to
                  contain internal newlines it will come back as several
                  line-fragments rather than one record -- accepted rather
                  than worked around, since nothing in this repo recorded
                  per-document boundaries for it.
  - "marked"   -- hindi/dataset/imported/iitb/shard-0(1).txt, which still
                  has its original <DOC_START>/<DOC_END> markers, so
                  multi-line documents are reconstructed by joining
                  everything between a pair.
  - "jsonl"    -- hindi/dataset/collected/**/*.jsonl, one {"text": ...}
                  record per line (wikipedia/wikisource also carry
                  source/url/title/words, only "text" is trusted here --
                  word counts are recomputed post-clean rather than
                  reusing the stored ones).

wikisource is a new addition (wikidump_hindi_wikisource.py) -- proofread
book-page text, already filtered to ProofreadPage quality>=3 at collection
time, so no additional source-specific quality gate is needed here beyond
the standard length/script floor every source gets.

Output: hindi/dataset/preprocessed_partial/<source>.jsonl (one cleaned
record per line, not yet deduped: id, source, source_type, url, words,
text) plus a stats.json with per-source and total counts. "partial"
because dedup (exact, then near-dup) and PII/encoding/boilerplate
cleanup still happen downstream before this is final pretraining data.

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/preprocess_hindi.py
"""

import argparse
import html
import json
import os
import re
import time
import unicodedata

from hindi_logging_setup import get_logger

log = get_logger("preprocess_hindi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "hindi", "dataset")
OUT_DIR = os.path.join(DATASET_DIR, "preprocessed_partial")

# (name, source_type, format, path relative to hindi/dataset/) -- collected
# sources listed first so they win over imported ones on a dedup collision.
SOURCES = [
    ("wikipedia", "collected", "jsonl", "collected/wikipedia/wikipedia_hindi.jsonl"),
    ("wikisource", "collected", "jsonl", "collected/wikisource/wikisource_hindi.jsonl"),
    ("pib_hindi", "collected", "jsonl", "collected/WebScrape/pib_hindi.jsonl"),
    ("jagran", "collected", "jsonl", "collected/WebScrape/jagran.jsonl"),
    ("bhaskar", "collected", "jsonl", "collected/WebScrape/bhaskar.jsonl"),
    ("gigalekh", "imported", "linedoc", "imported/GigaLekh/gigalekh_hindi_raw.txt"),
    ("indiccorp", "imported", "linedoc", "imported/indiccorp/indiccorp_hindi.txt"),
    ("iitb", "imported", "marked", "imported/iitb/shard-0(1).txt"),
    ("iitb_shard1", "imported", "marked", "imported/iitb/shard-1.txt"),
]

# IndicCorpV2/GigaLekh fragments run short (median ~9 words for the
# IndicCorpV2 line-granularity, see maithili/README.md) -- a stricter
# word floor would gut the bulk imports, so this only clears out
# effectively-empty junk, not real short fragments.
MIN_CHARS = 8
MIN_WORDS = 3
DEVANAGARI_MIN_RATIO = 0.5

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HTML_TAG_RE = re.compile(r"<[^>]+>")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")


def clean_text(raw: str):
    """NFC-normalize, strip HTML/control chars, collapse whitespace, then
    apply the length + script-majority floor. Returns (text, word_count)
    or None if the doc doesn't clear the floor."""
    if not raw:
        return None
    text = html.unescape(raw)
    text = HTML_TAG_RE.sub(" ", text)
    text = unicodedata.normalize("NFC", text)
    text = CONTROL_CHARS_RE.sub("", text)
    text = MULTI_SPACE_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = MULTI_BLANK_RE.sub("\n\n", text).strip()

    if len(text) < MIN_CHARS:
        return None
    words = text.split()
    if len(words) < MIN_WORDS:
        return None
    devanagari_chars = len(DEVANAGARI_RE.findall(text))
    if devanagari_chars / max(len(text), 1) < DEVANAGARI_MIN_RATIO:
        return None
    return text, len(words)


def iter_linedoc(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line, None


def iter_marked(path):
    buf = []
    in_doc = False
    with open(path, encoding="utf-8") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if stripped == "<DOC_START>":
                buf, in_doc = [], True
                continue
            if stripped == "<DOC_END>":
                if in_doc:
                    doc = "\n".join(buf).strip()
                    if doc:
                        yield doc, None
                buf, in_doc = [], False
                continue
            if in_doc:
                buf.append(raw_line.rstrip("\n"))


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = rec.get("text", "")
            if text:
                yield text, rec.get("url")


READERS = {"linedoc": iter_linedoc, "marked": iter_marked, "jsonl": iter_jsonl}


def process_source(name, source_type, fmt, path, out_dir, limit=None):
    out_path = os.path.join(out_dir, f"{name}.jsonl")
    docs_in = docs_kept = dropped_low_quality = 0
    words_kept = 0
    start = time.time()

    with open(out_path, "w", encoding="utf-8") as out_f:
        for raw_text, url in READERS[fmt](path):
            docs_in += 1
            cleaned = clean_text(raw_text)
            if cleaned is None:
                dropped_low_quality += 1
                continue
            text, words = cleaned

            rec = {
                "id": docs_kept,
                "source": name,
                "source_type": source_type,
                "url": url,
                "words": words,
                "text": text,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            docs_kept += 1
            words_kept += words

            if docs_in % 200000 == 0:
                log.info(f"[{name}] {docs_in:,} read | {docs_kept:,} kept | "
                         f"{words_kept:,} words so far")
            if limit is not None and docs_in >= limit:
                break

    elapsed = round(time.time() - start, 1)
    log.info(f"[{name}] DONE: {docs_in:,} read -> {docs_kept:,} kept "
              f"({dropped_low_quality:,} low-quality dropped, not yet "
              f"deduped), {words_kept:,} words, {elapsed}s")
    return {
        "source": name,
        "source_type": source_type,
        "docs_in": docs_in,
        "docs_kept": docs_kept,
        "dropped_low_quality": dropped_low_quality,
        "words_kept": words_kept,
        "elapsed_seconds": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None,
                     help="cap docs read per source (smoke testing only)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    per_source = []

    for name, source_type, fmt, rel_path in SOURCES:
        path = os.path.join(DATASET_DIR, rel_path)
        log.info(f"[{name}] starting ({fmt}, {source_type}) <- {path}")
        per_source.append(
            process_source(name, source_type, fmt, path, OUT_DIR, args.limit)
        )

    total_words = sum(s["words_kept"] for s in per_source)
    total_docs_kept = sum(s["docs_kept"] for s in per_source)
    total_docs_in = sum(s["docs_in"] for s in per_source)

    stats = {
        "language": "hindi",
        "sources": per_source,
        "total_docs_in": total_docs_in,
        "total_docs_kept": total_docs_kept,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info("=== HINDI PREPROCESSING DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<12} ({s['source_type']:<9}) "
                  f"{s['docs_kept']:>10,} docs  {s['words_kept']:>13,} words")
    log.info(f"  {'TOTAL':<12} {'':<11}{total_docs_kept:>10,} docs  {total_words:>13,} words")
    log.info(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
