"""
Single combined clean + normalize + dedup pass over every Nepali source
collected so far (nepali/dataset/imported/* and nepali/dataset/collected/*),
independent of the Hindi pipeline (preprocess_hindi.py) -- no code, data,
or output is shared between the two beyond the same *shape* of script.
This is Nepali's first preprocessing pass -- unlike Hindi (and the old
Maithili), nothing here has been cleaned or deduped yet.

Per document: NFC-normalize, strip HTML remnants/control chars, collapse
whitespace, drop docs that are too short or not majority-Devanagari. No
dedup here -- exact-dedup (SHA-256 content hash, global across all sources)
happens exactly once, at the end of postprocess_nepali.py, after PII
redaction/encoding repair/boilerplate stripping. Deduping here too used to
be redundant with that: since the whole pipeline is deterministic, anything
this stage's dedup caught would also be caught by postprocess's, so a
second pass here added no correctness value, only extra hashing work -- not
worth the complexity of two dedup passes for that. See postprocess_nepali.py's
docstring for the dedup-ordering rationale.

SOURCES below lists every "collected" source before any "imported" one --
postprocess_nepali.py's single dedup pass processes sources in this same
order, so on a cross-source duplicate the collected (scraped/curated) copy
is kept and the imported (bulk-dataset) copy is the one dropped, since
collected docs carry provenance (url, curation) that bulk imports don't.

Each source is read in the format it was actually written in:
  - "linedoc" -- nepali/dataset/imported/*.txt, one document per line.
                 This includes iitb here (unlike Hindi's, which kept
                 <DOC_START>/<DOC_END> markers) since
                 import_iitb_nepali.py already flattened each document
                 to one line at collection time, same convention as the
                 old Maithili IITB import.
  - "jsonl"   -- nepali/dataset/collected/**/*.jsonl, one {"text": ...}
                 record per line -- word counts are recomputed post-clean
                 rather than reusing each record's stored "words" field.

Output: nepali/dataset/preprocessed/<source>.jsonl (one cleaned record per
line, not yet deduped: id, source, source_type, url, words, text) plus a
stats.json with per-source and total counts.

Run with the project venv (works from any cwd):
    myenv/bin/python data_preprocessing/preprocess_nepali.py
"""

import argparse
import html
import json
import os
import re
import time
import unicodedata

from nepali_logging_setup import get_logger

log = get_logger("preprocess_nepali")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "nepali", "dataset")
OUT_DIR = os.path.join(DATASET_DIR, "preprocessed")

# (name, source_type, format, path relative to nepali/dataset/) -- collected
# sources listed first so they win over imported ones on a dedup collision.
SOURCES = [
    ("wikipedia", "collected", "jsonl", "collected/wikipedia/wikipedia_nepali.jsonl"),
    ("wikibooks", "collected", "jsonl", "collected/wikibooks/wikibooks_nepali.jsonl"),
    ("onlinekhabar", "collected", "jsonl", "collected/onlinekhabar/onlinekhabar.jsonl"),
    ("nepalnews", "collected", "jsonl", "collected/nepalnews/nepalnews.jsonl"),
    ("nepalpatra", "collected", "jsonl", "collected/nepalpatra/nepalpatra.jsonl"),
    ("deshsanchar", "collected", "jsonl", "collected/deshsanchar/deshsanchar.jsonl"),
    ("sangraha", "imported", "linedoc", "imported/sangraha/sangraha_nepali.txt"),
    ("indiccorp", "imported", "linedoc", "imported/indiccorp/indiccorp_nepali.txt"),
    ("nepali_text_corpus", "imported", "linedoc", "imported/nepali_text_corpus/nepali_text_corpus.txt"),
    ("iitb", "imported", "linedoc", "imported/iitb/iitb_nepali.txt"),
]

# IndicCorpV2/Sangraha fragments run short (same short-line-per-document
# granularity documented on the Hindi/Maithili side) -- a stricter word
# floor would gut the bulk imports, so this only clears out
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


READERS = {"linedoc": iter_linedoc, "jsonl": iter_jsonl}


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
        "language": "nepali",
        "sources": per_source,
        "total_docs_in": total_docs_in,
        "total_docs_kept": total_docs_kept,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info("=== NEPALI PREPROCESSING DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<20} ({s['source_type']:<9}) "
                  f"{s['docs_kept']:>10,} docs  {s['words_kept']:>13,} words")
    log.info(f"  {'TOTAL':<20} {'':<11}{total_docs_kept:>10,} docs  {total_words:>13,} words")
    log.info(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
