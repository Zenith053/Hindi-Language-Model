"""
Hindi Wikipedia dump pipeline -- downloads the latest hiwiki
pages-articles XML dump straight from dumps.wikimedia.org and extracts
plain-text article bodies from the raw wikitext, no external extractor
(wikiextractor et al.) needed: streams the bz2 dump directly through
xml.etree.ElementTree.iterparse (never holds the decompressed dump on
disk or in memory as a whole) and converts each article's wikitext to
plaintext with mwparserfromhell.

Per <page>:
  - only ns==0 (main/article namespace) is kept -- Talk:, Category:,
    Template:, etc. are skipped.
  - <redirect> pages (empty stub pointing elsewhere) are skipped.
  - wikitext is cleaned before stripping: <ref>/<table>/<gallery>/
    <timeline>/<math>/<score> tags and File:/Image:/Category: wikilinks
    are removed first (mwparserfromhell's strip_code alone would leave
    citation/caption text inline as running prose), then strip_code()
    converts the remainder to plaintext.
  - same clean_text filter as hindi_scraper.py/pib_scraper.py: NFC
    normalize, collapse blank lines, reject too-short or
    non-Devanagari-majority text.

Output: dataset/collected/wikipedia/wikipedia_hindi.jsonl, one
{"source", "url", "title", "text", "words"} record per line. Resumable
via wikipedia_hindi.done_titles.txt (same checkpoint convention as
pib_scraper's .done_urls.txt) -- a re-run skips titles already written
and appends rather than overwriting.

Run with the project venv (works from any cwd):
    myenv/bin/python hindi/scripts/wikidump_hindi.py
    myenv/bin/python hindi/scripts/wikidump_hindi.py --limit 500   # smoke test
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

log = get_logger("wikidump_hindi")

WIKI_DB = "hiwiki"
LANG_CODE = "hi"
SOURCE_NAME = "wikipedia"
DUMP_URL = f"https://dumps.wikimedia.org/{WIKI_DB}/latest/{WIKI_DB}-latest-pages-articles.xml.bz2"
# dumps.wikimedia.org 403s the default python-requests UA; Wikimedia's
# policy requires a descriptive UA with contact info for bulk downloads.
HEADERS = {"User-Agent": "LMA-Project-Research-Bot/1.0 (academic data collection; contact: peeyushprashant2003@gmail.com)"}

MIN_WORDS = 20
MIN_CHARS = 200
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")  # precompiled regex, matches Devanagari codepoint block
DEVANAGARI_MIN_RATIO = 0.5

STRIPPED_TAGS = {"ref", "table", "gallery", "timeline", "math", "score"}
DROPPED_LINK_PREFIXES = {"file", "image", "category"}

DOWNLOAD_CHUNK = 1024 * 1024  # 1MB
LOG_EVERY_BYTES = 20 * 1024 * 1024  # 20MB
LOG_EVERY_PAGES = 2000


def download_dump(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        log.info(f"[wikidump_hindi] dump already present at {dest} ({dest.stat().st_size:,} bytes), skipping download")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)  # pathlib chaining: parent dir, then create it
    tmp = dest.with_suffix(dest.suffix + ".part")  # download to a .part file first (atomic-ish rename below)
    log.info(f"[wikidump_hindi] downloading {url} ...")
    with requests.get(url, headers=HEADERS, stream=True, timeout=60) as resp:  # stream=True avoids loading full body into memory
        resp.raise_for_status()  # raises HTTPError on 4xx/5xx status codes
        total = int(resp.headers.get("content-length", 0))
        written = 0
        next_log = LOG_EVERY_BYTES
        with tmp.open("wb") as f:  # binary write mode for the compressed dump
            for chunk in resp.iter_content(chunk_size=DOWNLOAD_CHUNK):  # iterate the response in fixed-size chunks
                f.write(chunk)
                written += len(chunk)
                if written >= next_log:
                    pct = f" ({100 * written / total:.1f}%)" if total else ""  # ternary guards missing content-length
                    log.info(f"[wikidump_hindi]   {written:,}/{total:,} bytes{pct}")
                    next_log += LOG_EVERY_BYTES
    tmp.rename(dest)  # atomically move .part into place once fully downloaded
    log.info(f"[wikidump_hindi] download complete: {dest} ({dest.stat().st_size:,} bytes)")


def clean_text(raw: str):
    if not raw:
        return None
    text = unicodedata.normalize("NFC", raw)  # canonicalize Unicode composition
    text = re.sub(r"\n{3,}", "\n\n", text).strip()  # collapse 3+ blank lines, chain .strip()
    if len(text) < MIN_CHARS:
        return None
    devanagari_chars = len(DEVANAGARI_RE.findall(text))  # count Devanagari codepoints
    if devanagari_chars / max(len(text), 1) < DEVANAGARI_MIN_RATIO:
        return None
    return text


def wikitext_to_text(wikitext: str):
    code = mwparserfromhell.parse(wikitext)  # parse wikitext into a mutable node tree

    for tag in code.filter_tags(recursive=True):  # walk all tag nodes, including nested ones
        if tag.tag.lower() in STRIPPED_TAGS:
            try:
                code.remove(tag)
            except ValueError:
                pass  # already removed as part of a parent node

    for link in code.filter_wikilinks(recursive=True):
        prefix = str(link.title).split(":", 1)[0].strip().lower()  # split(":", 1) isolates the namespace prefix
        if prefix in DROPPED_LINK_PREFIXES:
            try:
                code.remove(link)
            except ValueError:
                pass

    return code.strip_code(normalize=True, collapse=True)  # render remaining wikicode as plain text


def local_tag(elem_tag: str) -> str:
    """Strip the MediaWiki export namespace off an ET tag, e.g.
    '{http://www.mediawiki.org/xml/export-0.11/}page' -> 'page'."""
    return elem_tag.rsplit("}", 1)[-1]


def iter_dump_pages(dump_path: Path):
    """Stream (title, ns, is_redirect, wikitext) for every <page> in the
    dump, clearing each element after use so memory stays flat regardless
    of dump size."""
    with bz2.BZ2File(dump_path, "rb") as f:  # decompress the .bz2 dump on the fly, binary mode
        context = ET.iterparse(f, events=("end",))  # streaming XML parse: yields elements as they close
        for _, elem in context:  # underscore discards the unused event-name half of the tuple
            if local_tag(elem.tag) != "page":
                continue
            ns_elem = elem.find("./{*}ns")  # {*} wildcard matches any XML namespace
            title_elem = elem.find("./{*}title")
            redirect_elem = elem.find("./{*}redirect")
            text_elem = elem.find("./{*}revision/{*}text")

            ns = ns_elem.text if ns_elem is not None else None  # ternary guards missing element
            title = title_elem.text if title_elem is not None else None
            wikitext = text_elem.text if text_elem is not None else None
            is_redirect = redirect_elem is not None

            yield title, ns, is_redirect, wikitext  # generator: yields one page at a time
            elem.clear()  # free the parsed element's memory; keeps peak RAM flat on huge dumps


def load_done_titles(path: Path):
    return set(path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()  # ternary + chained calls


def extract(dump_path: Path, out_path: Path, limit=None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_name(out_path.stem + ".done_titles.txt")

    done_titles = load_done_titles(ckpt_path)
    saved = 0
    total_words = 0
    seen_pages = 0

    with out_path.open("a", encoding="utf-8") as out_f, ckpt_path.open("a", encoding="utf-8") as ckpt_f:  # two context managers, append mode
        for title, ns, is_redirect, wikitext in iter_dump_pages(dump_path):  # 4-way tuple unpacking from generator
            if ns != "0" or is_redirect or not title or not wikitext:
                continue
            seen_pages += 1
            if title in done_titles:
                continue

            text = clean_text(wikitext_to_text(wikitext))
            if text:
                words = len(text.split())
                if words >= MIN_WORDS:
                    url = f"https://{LANG_CODE}.wikipedia.org/wiki/{title.replace(' ', '_')}"
                    rec = {"source": SOURCE_NAME, "url": url, "title": title, "text": text, "words": words}
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    saved += 1
                    total_words += words

            ckpt_f.write(title + "\n")
            done_titles.add(title)

            if seen_pages % LOG_EVERY_PAGES == 0:
                log.info(f"[wikidump_hindi] {seen_pages:,} articles seen | {saved:,} saved | {total_words:,} words")
            if limit is not None and saved >= limit:
                break

    log.info(f"[wikidump_hindi] DONE: {saved:,} articles saved, {total_words:,} words")
    log.info(f"[wikidump_hindi] saved to: {out_path}")
    return saved, total_words


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse setup; reuses module docstring as help text
    ap.add_argument("--out", default=None, help="Output JSONL path (default: ../dataset/collected/wikipedia/wikipedia_hindi.jsonl)")
    ap.add_argument("--raw-dir", default=None, help="Directory to store the downloaded dump (default: ../dataset/collected/wikipedia/raw)")
    ap.add_argument("--limit", type=int, default=None, help="Cap on articles to save (default: none -- full dump)")
    ap.add_argument("--force-download", action="store_true", help="Re-download the dump even if already present")  # flag: True if present, else False
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent  # resolve() makes __file__ absolute before taking parent
    out_path = Path(args.out) if args.out else script_dir / ".." / "dataset" / "collected" / "wikipedia" / "wikipedia_hindi.jsonl"  # ternary + pathlib chaining
    raw_dir = Path(args.raw_dir) if args.raw_dir else script_dir / ".." / "dataset" / "collected" / "wikipedia" / "raw"
    dump_path = raw_dir / f"{WIKI_DB}-latest-pages-articles.xml.bz2"

    if args.force_download and dump_path.exists():
        dump_path.unlink()  # delete the cached dump so download_dump() re-fetches it

    download_dump(DUMP_URL, dump_path)
    extract(dump_path, out_path, limit=args.limit)


if __name__ == "__main__":
    main()
