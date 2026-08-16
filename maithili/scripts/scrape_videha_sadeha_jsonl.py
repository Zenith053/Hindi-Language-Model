"""
Collect the OCR'd text (_djvu.txt) from archive.org/details/videha-sadeha
-- "Videha Sadeha", the archival-editions collection of the Maithili
e-journal www.videha.co.in -- one JSONL record per file under
dataset/collected/WebScrape/.

Unlike import_archive.py's maithili-books item, this collection has no
dictionary/glossary works to exclude: every _djvu.txt here is journal-issue
prose (short stories, poetry, essays, drama, criticism). It does mix two
scripts of the same underlying content -- Devanagari and Tirhuta versions
of several issues both exist as separate files -- but they're kept as
distinct records rather than deduped, matching this repo's convention of
one record per source file (see archive_books_dictionaries.jsonl) rather
than judging content equivalence across scripts here.

Reuses import_archive.py's get_item_with_retry(), DOWNLOAD_TIMEOUT,
DOWNLOAD_RETRIES rather than redefining them. Downloads to a scratch temp
directory (deleted at the end) rather than into dataset/collected/, same
approach as scrape_archive_dictionaries_jsonl.py -- avoids the internetarchive
library's fileobj= closing the caller's stream before returning.

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/WebScrape/, not to this script's own location):
    myenv/bin/python maithili/scripts/scrape_videha_sadeha_jsonl.py
"""

import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from import_archive import (  # noqa: E402
    DOWNLOAD_TIMEOUT, DOWNLOAD_RETRIES, get_item_with_retry,
)
from logging_setup import get_logger  # noqa: E402

log = get_logger("scrape_videha_sadeha_jsonl")

IDENTIFIER = "videha-sadeha"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(SCRIPT_DIR, "..", "dataset", "collected", "WebScrape",
                        "videha_sadeha.jsonl")


def doc_source_name(fname: str) -> str:
    """e.g. 'VIDEHA_SADEHA_11_djvu.txt' -> 'videha_sadeha_VIDEHA_SADEHA_11'."""
    stem = re.sub(r"_djvu\.txt$", "", fname)
    return f"videha_sadeha_{stem}"


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    seen_urls = set()
    saved = 0
    total_words = 0
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                seen_urls.add(rec["url"])
                saved += 1
                total_words += rec["words"]
        log.info(f"resuming: {saved} records already in {OUT_PATH}")

    log.info(f"Fetching item metadata for '{IDENTIFIER}' ...")
    item = get_item_with_retry(IDENTIFIER)

    all_txt_files = [f for f in item.files if f["name"].endswith("_djvu.txt")]
    log.info(f"Text files to collect: {len(all_txt_files)}")

    errors = []
    tmp_dir = tempfile.mkdtemp(prefix="videha_sadeha_")
    try:
        with open(OUT_PATH, "a", encoding="utf-8") as out_f:
            for i, f in enumerate(all_txt_files, 1):
                fname = f["name"]
                url = f"https://archive.org/download/{IDENTIFIER}/{fname}"
                if url in seen_urls:
                    log.info(f"[{i}/{len(all_txt_files)}] Skipping (already collected): {fname}")
                    continue

                log.info(f"[{i}/{len(all_txt_files)}] Downloading: {fname}")
                try:
                    item.download(
                        files=[fname], destdir=tmp_dir, no_directory=True,
                        timeout=DOWNLOAD_TIMEOUT, retries=DOWNLOAD_RETRIES,
                    )
                    tmp_path = os.path.join(tmp_dir, fname)
                    with open(tmp_path, encoding="utf-8", errors="ignore") as fh:
                        text = fh.read().strip()
                    os.remove(tmp_path)

                    words = len(text.split())
                    if not text:
                        log.warning(f"  empty text, skipping: {fname}")
                        continue

                    rec = {"source": doc_source_name(fname), "url": url,
                           "text": text, "words": words}
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    saved += 1
                    total_words += words
                except Exception as e:
                    log.error(f"FAILED: {fname} -- {e}")
                    errors.append(fname)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    log.info("--- DONE ---")
    log.info(f"Collected {saved}/{len(all_txt_files)} files, {total_words:,} words")
    log.info(f"Saved to: {OUT_PATH}")
    if errors:
        log.warning(f"{len(errors)} file(s) failed -- re-run to retry "
                    f"(already-collected ones are skipped):")
        for fname in errors:
            log.warning(f"  - {fname}")


if __name__ == "__main__":
    main()
