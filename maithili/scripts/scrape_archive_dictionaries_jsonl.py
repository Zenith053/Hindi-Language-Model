"""
Collect the dictionary/glossary/word-list works from archive.org/details/
maithili-books that import_archive.py deliberately excludes -- one JSONL
record per book (source/url/text/words) under dataset/collected/WebScrape/.

Context: import_archive.py's stated reasoning still holds structurally --
dictionaries are "word: definition" entries, not natural prose, so they
stay excluded from the main prose collection (dataset/collected/
archive_books/). That redundancy/quality call has been overridden for
raw-collection purposes: this fills in the 22 excluded works separately
rather than leaving them uncollected, so nothing from the archive.org
item is left out entirely. Downstream filtering by content type, if still
wanted, is a separate step, not done here.

Reuses import_archive.py's get_item_with_retry(), is_dictionary_work(),
and DICTIONARY_KEYWORDS rather than redefining them, so the two scripts
can never disagree about which books count as dictionaries.

Downloads to a scratch temp directory (deleted at the end), not into
dataset/collected/archive_books/ -- these are DICTIONARY_KEYWORDS-matched
books only, kept separate from the real prose .txt files. (An earlier
version tried streaming straight into an in-memory BytesIO via internetarchive's
fileobj= param, but that library wraps the caller's fileobj in its own
`with` block and closes it before returning -- every download silently
failed with "I/O operation on closed file". Downloading to a real temp
file avoids that, and matches the already-proven pattern in
import_archive.py.)

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/WebScrape/, not to this script's own location):
    myenv/bin/python maithili/scripts/scrape_archive_dictionaries_jsonl.py
"""

import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from import_archive import (  # noqa: E402
    IDENTIFIER, DOWNLOAD_TIMEOUT, DOWNLOAD_RETRIES,
    is_dictionary_work, get_item_with_retry,
)
from logging_setup import get_logger  # noqa: E402

log = get_logger("scrape_archive_dictionaries_jsonl")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(SCRIPT_DIR, "..", "dataset", "collected", "WebScrape",
                        "archive_books_dictionaries.jsonl")


def book_source_name(fname: str) -> str:
    """e.g. 'KIRTILATA_djvu.txt' -> 'archive_books_KIRTILATA'."""
    stem = re.sub(r"_djvu\.txt$", "", fname)
    return f"archive_books_{stem}"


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
    dictionaries = [f for f in all_txt_files if is_dictionary_work(f["name"])]
    log.info(f"Dictionary/glossary works to collect: {len(dictionaries)}")

    errors = []
    tmp_dir = tempfile.mkdtemp(prefix="archive_dict_")
    try:
        with open(OUT_PATH, "a", encoding="utf-8") as out_f:
            for i, f in enumerate(dictionaries, 1):
                fname = f["name"]
                url = f"https://archive.org/download/{IDENTIFIER}/{fname}"
                if url in seen_urls:
                    log.info(f"[{i}/{len(dictionaries)}] Skipping (already collected): {fname}")
                    continue

                log.info(f"[{i}/{len(dictionaries)}] Downloading: {fname}")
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

                    rec = {"source": book_source_name(fname), "url": url,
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
    log.info(f"Collected {saved}/{len(dictionaries)} dictionary works, "
             f"{total_words:,} words")
    log.info(f"Saved to: {OUT_PATH}")
    if errors:
        log.warning(f"{len(errors)} file(s) failed -- re-run to retry "
                    f"(already-collected ones are skipped):")
        for fname in errors:
            log.warning(f"  - {fname}")


if __name__ == "__main__":
    main()
