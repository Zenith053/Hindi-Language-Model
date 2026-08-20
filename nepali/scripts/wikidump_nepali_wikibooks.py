"""
Nepali Wikibooks dump pipeline -- downloads the latest newikibooks
pages-articles XML dump straight from dumps.wikimedia.org and extracts
plain-text book/chapter bodies from the raw wikitext. Same pipeline as
wikidump_nepali.py (Wikipedia), just retargeted at the newikibooks
project -- confirmed live (HTTP 200 on the dump URL, distinct from
Wikisource/Wikiquote/Wikinews/Wikiversity/Wikivoyage, which all 404 for
Nepali) before writing this.

Deliberately not Wiktionary (newiktionary, which does exist for Nepali):
dictionary/glossary "word: definition" entries were already judged bad LM
signal for this project when the Maithili side's archive.org dictionary
works were excluded from training -- same call applies here, so
Wiktionary isn't collected at all rather than collected-and-excluded.

Per <page>:
  - only ns==0 (main/article namespace) is kept -- Talk:, Category:,
    Template:, etc. are skipped.
  - <redirect> pages (empty stub pointing elsewhere) are skipped.
  - wikitext is cleaned before stripping: <ref>/<table>/<gallery>/
    <timeline>/<math>/<score> tags and File:/Image:/Category: wikilinks
    are removed first (mwparserfromhell's strip_code alone would leave
    citation/caption text inline as running prose), then strip_code()
    converts the remainder to plaintext.
  - same clean_text filter as the rest of this project: NFC normalize,
    collapse blank lines, reject too-short or non-Devanagari-majority
    text.

Output: dataset/collected/wikibooks/wikibooks_nepali.jsonl, one
{"source", "url", "title", "text", "words"} record per line. Resumable
via wikibooks_nepali.done_titles.txt -- a re-run skips titles already
written and appends rather than overwriting.

Run with the project venv (works from any cwd):
    myenv/bin/python nepali/scripts/wikidump_nepali_wikibooks.py
    myenv/bin/python nepali/scripts/wikidump_nepali_wikibooks.py --limit 500   # smoke test
"""

import argparse
import bz2
import json
import re
import unicodedata
from pathlib import Path
from xml.etree import ElementTree as ET

import mwparserfromhell
import requests

from logging_setup import get_logger

log = get_logger("wikidump_nepali_wikibooks")

WIKI_DB = "newikibooks"
LANG_CODE = "ne"
WIKI_SUBDOMAIN = "wikibooks"
SOURCE_NAME = "wikibooks"
DUMP_URL = f"https://dumps.wikimedia.org/{WIKI_DB}/latest/{WIKI_DB}-latest-pages-articles.xml.bz2"
# dumps.wikimedia.org 403s the default python-requests UA; Wikimedia's
# policy requires a descriptive UA with contact info for bulk downloads.
HEADERS = {"User-Agent": "LMA-Project-Research-Bot/1.0 (academic data collection; contact: peeyushprashant2003@gmail.com)"}

MIN_WORDS = 20
MIN_CHARS = 200
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")  # regex matches Devanagari Unicode block
DEVANAGARI_MIN_RATIO = 0.5

STRIPPED_TAGS = {"ref", "table", "gallery", "timeline", "math", "score"}
DROPPED_LINK_PREFIXES = {"file", "image", "category"}

DOWNLOAD_CHUNK = 1024 * 1024  # 1MB
LOG_EVERY_BYTES = 5 * 1024 * 1024  # 5MB -- wikibooks dump is much smaller than wikipedia's
LOG_EVERY_PAGES = 500


def download_dump(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        log.info(f"[wikidump_nepali_wikibooks] dump already present at {dest} ({dest.stat().st_size:,} bytes), skipping download")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")  # Path chaining; write to a .part file until complete
    log.info(f"[wikidump_nepali_wikibooks] downloading {url} ...")
    with requests.get(url, headers=HEADERS, stream=True, timeout=60) as resp:  # stream=True avoids loading whole body into memory
        resp.raise_for_status()  # raises HTTPError on 4xx/5xx statuses
        total = int(resp.headers.get("content-length", 0))
        written = 0
        next_log = LOG_EVERY_BYTES
        with tmp.open("wb") as f:  # binary write mode for the compressed dump
            for chunk in resp.iter_content(chunk_size=DOWNLOAD_CHUNK):  # stream in fixed-size chunks
                f.write(chunk)
                written += len(chunk)
                if written >= next_log:
                    pct = f" ({100 * written / total:.1f}%)" if total else ""  # inline conditional expr
                    log.info(f"[wikidump_nepali_wikibooks]   {written:,}/{total:,} bytes{pct}")
                    next_log += LOG_EVERY_BYTES
    tmp.rename(dest)  # atomic rename once fully downloaded, avoiding partial files being reused
    log.info(f"[wikidump_nepali_wikibooks] download complete: {dest} ({dest.stat().st_size:,} bytes)")


def clean_text(raw: str):
    if not raw:
        return None
    text = unicodedata.normalize("NFC", raw)  # canonicalize Unicode (composed form)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()  # collapse 3+ blank lines to one
    if len(text) < MIN_CHARS:
        return None
    devanagari_chars = len(DEVANAGARI_RE.findall(text))  # count Devanagari-script characters
    if devanagari_chars / max(len(text), 1) < DEVANAGARI_MIN_RATIO:
        return None
    return text


def wikitext_to_text(wikitext: str):
    code = mwparserfromhell.parse(wikitext)

    for tag in code.filter_tags(recursive=True):  # walk all wikitext tag nodes, including nested
        if tag.tag.lower() in STRIPPED_TAGS:
            try:
                code.remove(tag)
            except ValueError:  # node already removed as a side effect of removing its parent
                pass  # already removed as part of a parent node

    for link in code.filter_wikilinks(recursive=True):  # walk all [[wikilink]] nodes
        prefix = str(link.title).split(":", 1)[0].strip().lower()  # split(":", 1): only the first colon
        if prefix in DROPPED_LINK_PREFIXES:
            try:
                code.remove(link)
            except ValueError:
                pass

    return code.strip_code(normalize=True, collapse=True)  # render remaining wikitext as plain text


def local_tag(elem_tag: str) -> str:
    """Strip the MediaWiki export namespace off an ET tag, e.g.
    '{http://www.mediawiki.org/xml/export-0.11/}page' -> 'page'."""
    return elem_tag.rsplit("}", 1)[-1]


def iter_dump_pages(dump_path: Path):
    """Stream (title, ns, is_redirect, wikitext) for every <page> in the
    dump, clearing each element after use so memory stays flat regardless
    of dump size."""
    with bz2.BZ2File(dump_path, "rb") as f:  # decompress the bz2 dump as a stream, not all at once
        context = ET.iterparse(f, events=("end",))  # incremental XML parser; fires on closing tags
        for _, elem in context:
            if local_tag(elem.tag) != "page":
                continue
            ns_elem = elem.find("./{*}ns")  # {*} wildcard namespace match on child elements
            title_elem = elem.find("./{*}title")
            redirect_elem = elem.find("./{*}redirect")
            text_elem = elem.find("./{*}revision/{*}text")

            ns = ns_elem.text if ns_elem is not None else None  # inline conditional expr
            title = title_elem.text if title_elem is not None else None
            wikitext = text_elem.text if text_elem is not None else None
            is_redirect = redirect_elem is not None

            yield title, ns, is_redirect, wikitext  # generator: pauses here until next() is called
            elem.clear()  # free the parsed element's memory (keeps peak memory flat)


def load_done_titles(path: Path):
    return set(path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()  # inline conditional expr


def extract(dump_path: Path, out_path: Path, limit=None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_name(out_path.stem + ".done_titles.txt")

    done_titles = load_done_titles(ckpt_path)
    saved = 0
    total_words = 0
    seen_pages = 0

    with out_path.open("a", encoding="utf-8") as out_f, ckpt_path.open("a", encoding="utf-8") as ckpt_f:  # two context managers, one line
        for title, ns, is_redirect, wikitext in iter_dump_pages(dump_path):  # tuple-unpack each yielded page
            if ns != "0" or is_redirect or not title or not wikitext:
                continue
            seen_pages += 1
            if title in done_titles:
                continue

            text = clean_text(wikitext_to_text(wikitext))
            if text:
                words = len(text.split())
                if words >= MIN_WORDS:
                    url = f"https://{LANG_CODE}.{WIKI_SUBDOMAIN}.org/wiki/{title.replace(' ', '_')}"
                    rec = {"source": SOURCE_NAME, "url": url, "title": title, "text": text, "words": words}
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")  # ensure_ascii=False keeps Devanagari unescaped
                    saved += 1
                    total_words += words

            ckpt_f.write(title + "\n")
            done_titles.add(title)

            if seen_pages % LOG_EVERY_PAGES == 0:
                log.info(f"[wikidump_nepali_wikibooks] {seen_pages:,} pages seen | {saved:,} saved | {total_words:,} words")
            if limit is not None and saved >= limit:
                break

    log.info(f"[wikidump_nepali_wikibooks] DONE: {saved:,} pages saved, {total_words:,} words")
    log.info(f"[wikidump_nepali_wikibooks] saved to: {out_path}")
    return saved, total_words


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # reuse the module docstring as CLI help text
    ap.add_argument("--out", default=None, help="Output JSONL path (default: ../dataset/collected/wikibooks/wikibooks_nepali.jsonl)")
    ap.add_argument("--raw-dir", default=None, help="Directory to store the downloaded dump (default: ../dataset/collected/wikibooks/raw)")
    ap.add_argument("--limit", type=int, default=None, help="Cap on pages to save (default: none -- full dump)")
    ap.add_argument("--force-download", action="store_true", help="Re-download the dump even if already present")  # boolean flag, default False
    args = ap.parse_args()  # parses sys.argv into a Namespace

    script_dir = Path(__file__).resolve().parent  # Path chaining: resolve to absolute, take parent dir
    out_path = Path(args.out) if args.out else script_dir / ".." / "dataset" / "collected" / "wikibooks" / "wikibooks_nepali.jsonl"  # / operator joins path segments
    raw_dir = Path(args.raw_dir) if args.raw_dir else script_dir / ".." / "dataset" / "collected" / "wikibooks" / "raw"
    dump_path = raw_dir / f"{WIKI_DB}-latest-pages-articles.xml.bz2"

    if args.force_download and dump_path.exists():
        dump_path.unlink()

    download_dump(DUMP_URL, dump_path)
    extract(dump_path, out_path, limit=args.limit)


if __name__ == "__main__":
    main()
