"""
Single combined clean + normalize + dedup pass over every Maithili source
collected so far (dataset/imported/* and dataset/collected/*), independent
of the Hindi pipeline (preprocess_hindi.py) -- no code, data, or output is
shared between the two beyond the same *shape* of script.

Per document: NFC-normalize, strip HTML remnants/control chars, collapse
whitespace, drop docs that are too short or not majority-Devanagari, then
drop exact duplicates via a SHA-256 content hash. Exact-dedup only -- no
near-duplicate (MinHash etc.) pass here, unlike check_source_overlap.py's
sampling checks against IndicCorpV2, which only ever decided what to
scrape, not what to keep at preprocessing time.

SOURCES below is every source under dataset/imported and dataset/collected
that's meant for training, including ones maithili/README.md's totals
table predates: mithimedia, the Maithili Wikipedia dump, and the
dataset/collected/WebScrape/*.jsonl sources whose own script docstrings
record that an earlier "not worth scraping" call (esamaad's redundancy,
maithilijindabaad's pre-2022 window) was later overridden in favor of
collecting everything and leaving filtering to a downstream step -- this
script is that downstream step, and it filters by quality/script/duplication
only, not by source, so all of them go through the same pass with their
provenance kept in the "source" field. The one deliberate exception is
archive_books_dictionaries -- the ~22 dictionary/glossary works
import_archive.py already keeps out of the prose archive_books set; they
were collected anyway for completeness but are excluded here too, since
they were never meant for training (see the SOURCES comment below).

Dedup is global across all sources for one language (e.g. a document both
in IndicCorpV2 and re-scraped from a news site collapses to one record).
SOURCES below lists every "collected" source before any "imported" one, so
on a cross-source duplicate the collected (scraped/curated) copy is kept
and the imported (bulk-dataset) copy is the one dropped -- collected docs
carry provenance (url, curation) that the bulk imports don't, so they're
worth keeping over an imported duplicate.

Each source is read in the format it was actually written in:
  - "linedoc"  -- dataset/imported/*.txt, one document per line. This is
                  also true of the IITB import here (unlike Hindi's), since
                  import_iitb_maithili.py already stripped the source's
                  <DOC_START>/<DOC_END> markers down to one line per doc.
  - "filedir"  -- dataset/collected/{archive_books,mppdainik,
                  maithilijindabaad,navmithila,mithimedia}/*.txt, one
                  document per file (manifest.csv/stats.json alongside
                  them are metadata, not documents, and are skipped).
  - "jsonl"    -- dataset/collected/wikipedia/*.jsonl and
                  dataset/collected/WebScrape/*.jsonl, one {"text": ...}
                  record per line -- word counts are recomputed post-clean
                  rather than reusing each record's stored "words" field.

Output: dataset/preprocessed/<source>.jsonl (one cleaned/deduped record per
line: id, source, source_type, url, words, text) plus a stats.json with
per-source and total counts. Exact-dedup only, same caveat as the Hindi
side -- not yet final pretraining data.

Run with the project venv (works from any cwd):
    myenv/bin/python maithili/scripts/preprocess_maithili.py
"""

import argparse
import hashlib
import html
import json
import os
import re
import time
import unicodedata

from logging_setup import get_logger

log = get_logger("preprocess_maithili")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "dataset")
OUT_DIR = os.path.join(DATASET_DIR, "preprocessed")

# (name, source_type, format, path relative to dataset/) -- collected
# sources listed first so they win over imported ones on a dedup collision.
SOURCES = [
    ("archive_books", "collected", "filedir", "collected/archive_books"),
    ("mppdainik", "collected", "filedir", "collected/mppdainik"),
    ("maithilijindabaad", "collected", "filedir", "collected/maithilijindabaad"),
    ("navmithila", "collected", "filedir", "collected/navmithila"),
    ("mithimedia", "collected", "filedir", "collected/mithimedia"),
    ("wikipedia", "collected", "jsonl", "collected/wikipedia/wikipedia_maithili.jsonl"),
    ("esamaad", "collected", "jsonl", "collected/WebScrape/esamaad.jsonl"),
    ("maithilijindabaad_pre2024_09", "collected", "jsonl", "collected/WebScrape/maithilijindabaad_pre2024-09.jsonl"),
    ("simanchal", "collected", "jsonl", "collected/WebScrape/simanchal.jsonl"),
    ("videha_sadeha", "collected", "jsonl", "collected/WebScrape/videha_sadeha.jsonl"),
    ("videha_issues", "collected", "jsonl", "collected/WebScrape/videha_issues.jsonl"),
    # archive_books_dictionaries intentionally excluded: these are the
    # ~22 "word: definition" dictionary/glossary works import_archive.py
    # already keeps out of the main archive_books prose set. They were
    # collected anyway for completeness (see the source's own script
    # docstring) but were never meant for training.
    ("indiccorp", "imported", "linedoc", "imported/indiccorp/indiccorp_maithili.txt"),
    ("sangraha", "imported", "linedoc", "imported/sangraha/sangraha_maithili.txt"),
    ("iitb", "imported", "linedoc", "imported/iitb/iitb_maithili.txt"),
]

# IndicCorpV2/Sangraha fragments run short (median 9 words/line per
# maithili/README.md's own measurement) -- a stricter word floor would gut
# the bulk imports, so this only clears out effectively-empty junk, not
# real short fragments.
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


def iter_filedir(dir_path):
    for name in sorted(os.listdir(dir_path)):
        if not name.endswith(".txt"):
            continue  # skips manifest.csv / stats.json / *.log siblings
        with open(os.path.join(dir_path, name), encoding="utf-8") as f:
            text = f.read()
        if text.strip():
            yield text, name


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


READERS = {"linedoc": iter_linedoc, "filedir": iter_filedir, "jsonl": iter_jsonl}


def process_source(name, source_type, fmt, path, out_dir, seen_hashes, limit=None):
    out_path = os.path.join(out_dir, f"{name}.jsonl")
    docs_in = docs_kept = dropped_low_quality = dropped_dup = 0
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

            digest = hashlib.sha256(text.encode("utf-8")).digest()
            if digest in seen_hashes:
                dropped_dup += 1
                continue
            seen_hashes.add(digest)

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

            if docs_in % 50000 == 0:
                log.info(f"[{name}] {docs_in:,} read | {docs_kept:,} kept | "
                         f"{words_kept:,} words so far")
            if limit is not None and docs_in >= limit:
                break

    elapsed = round(time.time() - start, 1)
    log.info(f"[{name}] DONE: {docs_in:,} read -> {docs_kept:,} kept "
              f"({dropped_low_quality:,} low-quality, {dropped_dup:,} exact "
              f"dupes dropped), {words_kept:,} words, {elapsed}s")
    return {
        "source": name,
        "source_type": source_type,
        "docs_in": docs_in,
        "docs_kept": docs_kept,
        "dropped_low_quality": dropped_low_quality,
        "dropped_exact_dup": dropped_dup,
        "words_kept": words_kept,
        "elapsed_seconds": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None,
                     help="cap docs read per source (smoke testing only)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    seen_hashes = set()
    per_source = []

    for name, source_type, fmt, rel_path in SOURCES:
        path = os.path.join(DATASET_DIR, rel_path)
        log.info(f"[{name}] starting ({fmt}, {source_type}) <- {path}")
        per_source.append(
            process_source(name, source_type, fmt, path, OUT_DIR, seen_hashes, args.limit)
        )

    total_words = sum(s["words_kept"] for s in per_source)
    total_docs_kept = sum(s["docs_kept"] for s in per_source)
    total_docs_in = sum(s["docs_in"] for s in per_source)

    stats = {
        "language": "maithili",
        "sources": per_source,
        "total_docs_in": total_docs_in,
        "total_docs_kept": total_docs_kept,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info("=== MAITHILI PREPROCESSING DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<28} ({s['source_type']:<9}) "
                  f"{s['docs_kept']:>9,} docs  {s['words_kept']:>12,} words")
    log.info(f"  {'TOTAL':<28} {'':<11}{total_docs_kept:>9,} docs  {total_words:>12,} words")
    log.info(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
