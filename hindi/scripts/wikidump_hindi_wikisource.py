"""
Hindi Wikisource dump pipeline -- downloads the latest hiwikisource
pages-articles XML dump and extracts plain-text book pages, via
mwparserfromhell same as wikidump_hindi.py (Wikipedia) -- but Wikisource's
structure required two real fixes over that script, both verified against
the live dump before writing this, not assumed:

1. **Wrong namespace.** Unlike Wikipedia, ns==0 ("main") pages on
   Wikisource are just transclusion stubs -- a "work" page like
   `कर्मभूमि` contains only `<pages index="कर्मभूमि.pdf" from=1 to=4 />`,
   which pulls its actual content from the "पृष्ठ" (Page) namespace at
   render time. mwparserfromhell can't expand that transclusion (no wiki
   API access), so extracting from ns==0 would yield almost nothing. The
   real text lives in **ns==250** (Page), one wiki page per scanned page
   of the source book -- confirmed 96.6% of all pages in this dump are
   ns==250, vs. 1% ns==0.

2. **Formatting templates eat real text by default.** Wikisource pages
   lean heavily on typography templates -- `{{c|...}}` (center),
   `{{x-larger|...}}`/`{{xx-larger|...}}`/`{{xxx-larger|...}}` (font
   size), `{{right|...}}`/`{{left|...}}`/`{{outdent|...}}` -- often
   nested 2-3 deep around a title or heading. mwparserfromhell's
   strip_code() treats templates as opaque and drops them entirely by
   default, which on a live sample turned a title page's `{{c|{{xxx-larger|
   '''क र्म भू मि'''}}}}` into an empty string. unwrap_formatting_templates()
   below walks the template tree first and replaces each template *in this
   specific allowlist* with its first positional parameter's own wikicode
   (looping until no allowlisted templates remain, since they nest) --
   verified on a 3,000-page sample to cut the near-empty-after-strip rate
   from 7.5% to 2.9%, with the remainder being genuinely blank/image-only
   scanned pages, not a parsing failure. Templates *not* on the allowlist
   (page-number/running-header templates like "rh", spacing templates like
   "gap"/"dhr"/"rule") keep the default drop-entirely behavior, which is
   correct for them -- they're page furniture, not content.

Also filters on **ProofreadPage quality level** (embedded as
`<pagequality level="N" .../>` inside a `<noinclude>` block in the
wikitext itself, not a separate XML field): 0=no text, 1=not proofread
(raw OCR), 2=problematic, 3=proofread once, 4=validated twice. Only
level >=3 is kept -- this is what actually distinguishes Wikisource from
a raw-OCR source like archive.org: the whole value of a proofread wiki is
the community verification step, so a script that pulled level-1 pages
indiscriminately would just be collecting unverified OCR with extra
steps. On the same sample, 79.5% of pages are level 3-4. `<noinclude>`
blocks (which hold the pagequality tag and running-header templates, not
book content -- confirmed by inspection) are stripped like ref/table/etc.

Per <page> (ns==250 only):
  - pagequality parsed from raw wikitext; page skipped if <3 or absent.
  - noinclude/ref/table/gallery/timeline/math/score tags and
    File/Image/Category wikilinks stripped before unwrapping/stripping.
  - allowlisted formatting templates unwrapped to their first param
    (recursively) before strip_code() runs.
  - same clean_text filter as the rest of this project: NFC normalize,
    collapse blank lines, reject too-short or non-Devanagari-majority
    text.

Output: dataset/collected/wikisource/wikisource_hindi.jsonl, one
{"source", "url", "title", "pagequality", "text", "words"} record per
line. Resumable via wikisource_hindi.done_titles.txt.

Run with the project venv (works from any cwd):
    myenv/bin/python hindi/scripts/wikidump_hindi_wikisource.py
    myenv/bin/python hindi/scripts/wikidump_hindi_wikisource.py --limit 500   # smoke test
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

log = get_logger("wikidump_hindi_wikisource")

WIKI_DB = "hiwikisource"
LANG_CODE = "hi"
WIKI_SUBDOMAIN = "wikisource"
SOURCE_NAME = "wikisource"
PAGE_NAMESPACE = "250"  # "पृष्ठ" -- confirmed via this dump's own siteinfo/namespaces block
DUMP_URL = f"https://dumps.wikimedia.org/{WIKI_DB}/latest/{WIKI_DB}-latest-pages-articles.xml.bz2"
# dumps.wikimedia.org 403s the default python-requests UA; Wikimedia's
# policy requires a descriptive UA with contact info for bulk downloads.
HEADERS = {"User-Agent": "LMA-Project-Research-Bot/1.0 (academic data collection; contact: peeyushprashant2003@gmail.com)"}

MIN_WORDS = 20
MIN_CHARS = 200
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")  # precompiled regex, matches Devanagari codepoint block
DEVANAGARI_MIN_RATIO = 0.5
MIN_PAGEQUALITY = 3  # 3=proofread once, 4=validated twice; below is raw/unverified OCR
PAGEQUALITY_RE = re.compile(r'<pagequality\s+level="(\d)"')  # captures the ProofreadPage quality digit

STRIPPED_TAGS = {"ref", "table", "gallery", "timeline", "math", "score", "noinclude"}
DROPPED_LINK_PREFIXES = {"file", "image", "category"}

# Typography wrapper templates confirmed (via a 3,000-page live sample) to
# commonly wrap real title/heading/paragraph text -- unwrapped to their
# first positional param rather than dropped. Page-furniture templates
# (rh, gap, dhr, rule, css image crop, ...) are deliberately NOT here, so
# they keep strip_code()'s default drop-entirely behavior.
UNWRAP_TEMPLATES = {  # set literal -> O(1) membership checks in unwrap_formatting_templates()
    "c", "block center", "block centre", "larger", "x-larger", "xx-larger",
    "xxx-larger", "xxxx-larger", "smaller", "right", "left", "center", "centre",
    "outdent", "ditto",
}

DOWNLOAD_CHUNK = 1024 * 1024  # 1MB
LOG_EVERY_BYTES = 5 * 1024 * 1024  # 5MB -- wikisource dump is smaller than wikipedia's
LOG_EVERY_PAGES = 2000


def download_dump(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        log.info(f"[wikidump_hindi_wikisource] dump already present at {dest} ({dest.stat().st_size:,} bytes), skipping download")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)  # pathlib chaining: parent dir, then create it
    tmp = dest.with_suffix(dest.suffix + ".part")  # download to a .part file first (atomic-ish rename below)
    log.info(f"[wikidump_hindi_wikisource] downloading {url} ...")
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
                    log.info(f"[wikidump_hindi_wikisource]   {written:,}/{total:,} bytes{pct}")
                    next_log += LOG_EVERY_BYTES
    tmp.rename(dest)  # atomically move .part into place once fully downloaded
    log.info(f"[wikidump_hindi_wikisource] download complete: {dest} ({dest.stat().st_size:,} bytes)")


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


def unwrap_formatting_templates(code):
    """Replace allowlisted formatting templates with their first
    positional param's own wikicode, looping since they nest (e.g. {{c|
    {{xxx-larger|text}}}}). Non-allowlisted templates are left for
    strip_code() to drop, which is correct for page-furniture templates."""
    changed = True
    while changed:  # loop until a full pass makes no more replacements (handles nested templates)
        changed = False
        for t in code.filter_templates(recursive=True):  # walk all template nodes, including nested ones
            name = str(t.name).strip().lower()
            if name in UNWRAP_TEMPLATES and t.params:
                try:
                    code.replace(t, t.params[0].value)  # swap the template for its first positional param
                    changed = True
                    break  # tree mutated -- restart the scan
                except ValueError:
                    continue
    return code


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

    unwrap_formatting_templates(code)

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
    skipped_low_quality = 0

    with out_path.open("a", encoding="utf-8") as out_f, ckpt_path.open("a", encoding="utf-8") as ckpt_f:  # two context managers, append mode
        for title, ns, is_redirect, wikitext in iter_dump_pages(dump_path):  # 4-way tuple unpacking from generator
            if ns != PAGE_NAMESPACE or is_redirect or not title or not wikitext:
                continue
            seen_pages += 1
            if title in done_titles:
                continue

            m = PAGEQUALITY_RE.search(wikitext)  # regex search for the embedded quality tag
            pagequality = int(m.group(1)) if m else None  # ternary: None if no match found
            if pagequality is None or pagequality < MIN_PAGEQUALITY:
                skipped_low_quality += 1
                ckpt_f.write(title + "\n")
                done_titles.add(title)
                continue

            text = clean_text(wikitext_to_text(wikitext))
            if text:
                words = len(text.split())
                if words >= MIN_WORDS:
                    url = f"https://{LANG_CODE}.{WIKI_SUBDOMAIN}.org/wiki/{title.replace(' ', '_')}"
                    rec = {
                        "source": SOURCE_NAME, "url": url, "title": title,
                        "pagequality": pagequality, "text": text, "words": words,
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    saved += 1
                    total_words += words

            ckpt_f.write(title + "\n")
            done_titles.add(title)

            if seen_pages % LOG_EVERY_PAGES == 0:
                log.info(f"[wikidump_hindi_wikisource] {seen_pages:,} pages seen | {saved:,} saved | "
                         f"{skipped_low_quality:,} skipped (quality<{MIN_PAGEQUALITY}) | {total_words:,} words")
            if limit is not None and saved >= limit:
                break

    log.info(f"[wikidump_hindi_wikisource] DONE: {saved:,} pages saved, {total_words:,} words "
              f"({skipped_low_quality:,} skipped for quality<{MIN_PAGEQUALITY})")
    log.info(f"[wikidump_hindi_wikisource] saved to: {out_path}")
    return saved, total_words


def main():
    ap = argparse.ArgumentParser(description=__doc__)  # argparse setup; reuses module docstring as help text
    ap.add_argument("--out", default=None, help="Output JSONL path (default: ../dataset/collected/wikisource/wikisource_hindi.jsonl)")
    ap.add_argument("--raw-dir", default=None, help="Directory to store the downloaded dump (default: ../dataset/collected/wikisource/raw)")
    ap.add_argument("--limit", type=int, default=None, help="Cap on pages to save (default: none -- full dump)")
    ap.add_argument("--force-download", action="store_true", help="Re-download the dump even if already present")  # flag: True if present, else False
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent  # resolve() makes __file__ absolute before taking parent
    out_path = Path(args.out) if args.out else script_dir / ".." / "dataset" / "collected" / "wikisource" / "wikisource_hindi.jsonl"  # ternary + pathlib chaining
    raw_dir = Path(args.raw_dir) if args.raw_dir else script_dir / ".." / "dataset" / "collected" / "wikisource" / "raw"
    dump_path = raw_dir / f"{WIKI_DB}-latest-pages-articles.xml.bz2"

    if args.force_download and dump_path.exists():
        dump_path.unlink()  # delete the cached dump so download_dump() re-fetches it

    download_dump(DUMP_URL, dump_path)
    extract(dump_path, out_path, limit=args.limit)


if __name__ == "__main__":
    main()
