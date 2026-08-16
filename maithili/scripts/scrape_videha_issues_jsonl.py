"""
Collect the Devanagari-script OCR text (_djvu.txt) from three more Videha
Maithili e-journal archive.org items -- one JSONL record per file under
dataset/collected/WebScrape/, same layout as
scrape_videha_sadeha_jsonl.py's videha_sadeha.jsonl:

  - archive.org/details/videha_01_50   ("Videha Issues 01 to 50")
  - archive.org/details/videha-205     ("Videha issues 150 to 250")
  - archive.org/details/videha-262     ("Videha Issues 251 to 371 & links
                                         to Devanagari/Tirhuta/Braille 001-149")

Devanagari-only: unlike videha-sadeha (2 scripts total, kept as separate
records), these items -- especially videha-262 -- bundle each issue in up
to a dozen scripts (Tirhuta, Kaithi, Braille, IPA, Brahmi, Kharoshthi,
Newari, Ranjana, Tibetan variants, Urdu, Prachalit). Collecting all of them
would multiply near-duplicate content across scripts the tokenizer/model
won't otherwise see (only Devanagari is used elsewhere in this corpus), so
SCRIPT_KEYWORDS below filters filenames down to the plain-Devanagari
release of each issue -- confirmed against the actual per-item file listing
(fetched via `archive.org/metadata/<id>`) rather than assumed, since the
naming isn't fully consistent (e.g. "Videha172_djvu.txt" vs.
"Videha_172_djvu.txt" both exist in videha-205 as separate uploads of the
same issue -- kept as separate records rather than deduped, matching this
repo's one-record-per-source-file convention).

STUB_FILES excludes a handful of non-issue files found only in videha-262:
placeholder/pointer files to *other* archive.org items (by name) plus
GT_djvu.txt, whose OCR output was checked by hand and is garbage (a wall of
"0"/"O" characters, not real text) rather than assumed unusable from size
alone.

Reuses import_archive.py's get_item_with_retry(), DOWNLOAD_TIMEOUT,
DOWNLOAD_RETRIES. Downloads to a scratch temp dir (deleted at the end),
same as the other WebScrape jsonl scripts.

Run with the project venv (works from any cwd -- output is anchored to
../dataset/collected/WebScrape/, not to this script's own location):
    myenv/bin/python maithili/scripts/scrape_videha_issues_jsonl.py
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

log = get_logger("scrape_videha_issues_jsonl")

IDENTIFIERS = ["videha_01_50", "videha-205", "videha-262"]
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(SCRIPT_DIR, "..", "dataset", "collected", "WebScrape",
                        "videha_issues.jsonl")

# Non-Devanagari script tags used in these items' filenames -- case-insensitive
# substring match, same style as import_archive.py's DICTIONARY_KEYWORDS.
SCRIPT_KEYWORDS = [
    "tirhuta", "kaithi", "braille", "ipa", "brahmi", "kharoshthi",
    "kharosthi", "newari", "ranjana", "tibetan", "urdu", "prachalit",
]

# Non-issue stub files found in videha-262 only: pointers to other
# archive.org items, and one file (GT_djvu.txt) whose OCR is garbage
# (hand-checked -- not real Devanagari text).
STUB_FILES = {
    "GT_djvu.txt",
    "VIDEHA_001_149_ARCHIVE_DOR_ORG_LINK_djvu.txt",
    "VIDEHA_001to149_djvu.txt",
    "VIDEHA_1_50_Archive_Dot_Org_djvu.txt",
}


def is_non_devanagari(filename: str) -> bool:
    lower = filename.lower()
    return any(keyword in lower for keyword in SCRIPT_KEYWORDS)


def doc_source_name(identifier: str, fname: str) -> str:
    """e.g. ('videha-205', 'Videha205_djvu.txt') -> 'videha_205_Videha205'."""
    stem = re.sub(r"_djvu\.txt$", "", fname)
    ident_slug = identifier.replace("-", "_")
    return f"{ident_slug}_{stem}"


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

    tmp_dir = tempfile.mkdtemp(prefix="videha_issues_")
    errors = []
    try:
        with open(OUT_PATH, "a", encoding="utf-8") as out_f:
            for identifier in IDENTIFIERS:
                log.info(f"Fetching item metadata for '{identifier}' ...")
                item = get_item_with_retry(identifier)

                all_txt = [f for f in item.files if f["name"].endswith("_djvu.txt")]
                devanagari = [
                    f for f in all_txt
                    if f["name"] not in STUB_FILES and not is_non_devanagari(f["name"])
                ]
                skipped_script = [f for f in all_txt if is_non_devanagari(f["name"])]
                skipped_stub = [f for f in all_txt if f["name"] in STUB_FILES]
                log.info(f"{identifier}: {len(all_txt)} total, "
                         f"{len(devanagari)} Devanagari, "
                         f"{len(skipped_script)} non-Devanagari skipped, "
                         f"{len(skipped_stub)} stub file(s) skipped")

                for i, f in enumerate(devanagari, 1):
                    fname = f["name"]
                    url = f"https://archive.org/download/{identifier}/{fname}"
                    if url in seen_urls:
                        log.info(f"[{identifier} {i}/{len(devanagari)}] "
                                 f"Skipping (already collected): {fname}")
                        continue

                    log.info(f"[{identifier} {i}/{len(devanagari)}] Downloading: {fname}")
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

                        rec = {"source": doc_source_name(identifier, fname),
                               "url": url, "text": text, "words": words}
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_f.flush()
                        saved += 1
                        total_words += words
                    except Exception as e:
                        log.error(f"FAILED: {identifier}/{fname} -- {e}")
                        errors.append(f"{identifier}/{fname}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    log.info("--- DONE ---")
    log.info(f"Collected {saved} Devanagari files total, {total_words:,} words")
    log.info(f"Saved to: {OUT_PATH}")
    if errors:
        log.warning(f"{len(errors)} file(s) failed -- re-run to retry "
                    f"(already-collected ones are skipped):")
        for name in errors:
            log.warning(f"  - {name}")


if __name__ == "__main__":
    main()
