"""
Download all pre-OCR'd text (_djvu.txt) from archive.org/details/maithili-books,
EXCLUDING dictionary/glossary/word-list works.

Why exclude these: dictionaries are "word: definition" structured entries,
not natural prose -- bad signal for language modeling even though they're
large files. Real narrative/prose/grammar-explanation text is more valuable
per word for training.

Install first:
    pip install internetarchive --break-system-packages

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/archive_books/, not to this script's own location).
Each book is saved as its own file (not merged), since this is a
collected/curated source rather than a bulk imported corpus:
    myenv/bin/python maithili/scripts/import_archive.py
"""

import os
import re
import time

from internetarchive import get_item

from logging_setup import get_logger

log = get_logger("import_archive")

IDENTIFIER = "maithili-books"
DOWNLOAD_TIMEOUT = 60   # seconds -- library default (12s) is too short for
                        # archive.org's occasional slow responses
DOWNLOAD_RETRIES = 5    # library default is 2
METADATA_RETRIES = 3    # get_item() itself has no built-in retry
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "collected", "archive_books")
os.makedirs(OUT_DIR, exist_ok=True)

# Keywords that identify dictionary/glossary/word-list works, based on the
# actual titles in this collection (Hindi/Maithili terms for dictionary,
# glossary, word-treasury, etc.) -- case-insensitive substring match.
DICTIONARY_KEYWORDS = [
    "dictionary",
    "kosh",           # कोश -- "treasury/dictionary"
    "shabdavali",     # शब्दावली -- "glossary/word-list"
    "sabdavali",       # alt transliteration
    "shabda_kalpadrum",  # शब्द कल्पद्रुम -- classical Sanskrit/Maithili dictionary
    "shabda kalpadrum",
    "shabda_sanchayan",  # शब्द संचयन -- "word collection"
    "shabda sanchayan",
]


def is_dictionary_work(filename: str) -> bool:
    lower = filename.lower()
    return any(keyword in lower for keyword in DICTIONARY_KEYWORDS)


def get_item_with_retry(identifier: str, attempts: int = METADATA_RETRIES):
    """get_item() has no built-in retry -- a single timed-out metadata
    fetch would otherwise kill the whole run before any download starts."""
    for attempt in range(1, attempts + 1):
        try:
            return get_item(identifier)
        except Exception as e:
            if attempt == attempts:
                raise
            log.warning(f"metadata fetch failed ({e}), retrying ({attempt}/{attempts})...")
            time.sleep(3)


def main():
    log.info(f"Fetching item metadata for '{IDENTIFIER}' ...")
    item = get_item_with_retry(IDENTIFIER)

    all_txt_files = [f for f in item.files if f["name"].endswith("_djvu.txt")]

    excluded = [f for f in all_txt_files if is_dictionary_work(f["name"])]
    included = [f for f in all_txt_files if not is_dictionary_work(f["name"])]

    log.info(f"Total text files found: {len(all_txt_files)}")
    log.info(f"Excluded (dictionary/glossary works): {len(excluded)}")
    for f in excluded:
        log.info(f"  - {f['name']}")
    log.info(f"To download: {len(included)}")

    total_size = sum(int(f.get("size", 0)) for f in included)
    log.info(f"Total download size (prose only): {total_size / 1e6:.1f} MB")

    failed = []
    for i, f in enumerate(included, 1):
        fname = f["name"]
        out_path = os.path.join(OUT_DIR, fname)
        if os.path.exists(out_path):
            log.info(f"[{i}/{len(included)}] Skipping (already downloaded): {fname}")
            continue
        log.info(f"[{i}/{len(included)}] Downloading: {fname}")
        try:
            # timeout/retries here are on top of item.download()'s own
            # internal retry loop (default was too short for archive.org's
            # occasional slow responses) -- a persistent failure on one
            # file shouldn't take down the whole run.
            item.download(
                files=[fname],
                destdir=OUT_DIR,
                no_directory=True,
                timeout=DOWNLOAD_TIMEOUT,
                retries=DOWNLOAD_RETRIES,
            )
        except Exception as e:
            log.error(f"FAILED: {fname} -- {e}")
            failed.append(fname)

    # Quick word-count summary once everything's downloaded
    total_words = 0
    downloaded = 0
    for f in included:
        path = os.path.join(OUT_DIR, f["name"])
        if os.path.exists(path):
            downloaded += 1
            with open(path, encoding="utf-8", errors="ignore") as fh:
                total_words += len(fh.read().split())

    log.info("--- DONE ---")
    log.info(f"Downloaded {downloaded}/{len(included)} prose files (dictionaries excluded)")
    log.info(f"Total words collected: {total_words:,}")
    log.info(f"Saved under: {OUT_DIR} ({downloaded} separate files, one per book)")
    if failed:
        log.warning(f"{len(failed)} file(s) failed after retries -- re-run the script "
                    f"to retry them (already-downloaded files are skipped):")
        for fname in failed:
            log.warning(f"  - {fname}")


if __name__ == "__main__":
    main()