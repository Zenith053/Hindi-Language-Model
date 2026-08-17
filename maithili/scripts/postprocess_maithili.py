"""
Stage 2 of Maithili preprocessing: PII redaction, encoding repair, wrong-
script segment filtering, and source-specific boilerplate stripping --
applied on top of preprocess_maithili.py's output
(dataset/preprocessed/*.jsonl), independent of the Hindi side
(postprocess_hindi.py). Every rule below is grounded in an actual pattern
found by sampling the stage-1 output, not guessed:

  - PII: archive_books' first sampled book has, on its own cover page,
    "EmaillD -sjha.jha7@gmail.com" and "Mobile No. — 08506069789" --
    a real email and phone number, not a hypothetical.
  - Boilerplate: videha_sadeha/videha_issues (the Videha e-journal
    archive.org scans) repeat "http://www.videha.co.in/..." as a running
    watermark -- 573 hits in videha_sadeha, 21,186 in videha_issues -- and
    "Scanned by CamScanner" appears verbatim in archive_books. Standalone
    page-number lines (a line that's just digits) were found across all
    archive.org sources. mithimedia has an inline "- - - - -" dash-run
    separator (a Blogger post-divider artifact). wikipedia_maithili's
    "श्रेणी:<category>" lines (9,084/10,981 docs) and trailing सन्दर्भ
    सामग्रीसभ/बाह्य जडीसभ/एहो सभ देखी section headers -- left empty once
    the wikitext extractor's own <ref> stripping removed their content --
    match the same pattern found on the Hindi Wikipedia side. The
    WordPress/Blogger news sources (mppdainik, maithilijindabaad, esamaad,
    simanchal) were sampled for repeated short lines and came back clean --
    their html_to_text() helper collapses each post to one line with no
    separable nav cruft, so they get the generic rules only.
  - Per-book running headers: archive_books' "मिथिलाक लोककला : अरिपन/ N"
    repeats on effectively every page with only the page number (N)
    changing, so it can't be caught as an exact-repeated line or with a
    hardcoded pattern -- there are ~400 individual archive.org items in
    this corpus, each with its own title, so hardcoding per-title patterns
    doesn't scale. strip_repeated_lines() instead normalizes embedded
    digits to a placeholder before counting repeats *within each
    document*, so ".../ 3" and ".../4" collapse to the same normalized key
    and both get caught once that key repeats often enough.
  - Table-of-contents blocks: the same book's ToC is ~20 consecutive short
    lines shaped like "<num>. <title> <num>" (OCR-garbled at either end in
    practice -- e.g. "a नयना-योगिन भित्ति चित्र : 56" where a page number
    got misread as the letter "a"). strip_toc_blocks() detects a
    contiguous *run* of lines matching that shape rather than requiring
    every individual line to match exactly, so OCR damage to a few entries
    in the run doesn't prevent the whole block from being recognized.

Order per document: ftfy encoding repair (drop if unrecoverable) -> PII
redaction -> repeated-line stripping (per-book running headers/footers) ->
boilerplate stripping (source-specific + generic) -> table-of-contents
block stripping (archive.org sources only) -> wrong-script *segment*
filtering (drops individual non-Devanagari-majority lines -- this is what
catches most remaining archive.org OCR noise, e.g. garbled Latin/symbol
fragments from a mis-OCR'd title-page graphic or a stray "PREFACE"/
"FOREWORD" section header, without discarding an otherwise-fine document)
-> re-apply the same length/script floor as stage 1, since stripping can
push a document under it -> re-hash and re-dedup (exact only, same as
stage 1; a doc that only became identical to another after stripping
wouldn't have been caught by stage 1's hashes).

In-line character-level OCR garbling that survives all of the above (e.g.
stray Latin/Cyrillic-lookalike fragments mixed into an otherwise-real
line, or garbled dot-leaders inside a kept ToC-adjacent line) is treated
as an accepted quality floor for this corpus, not chased further --
fixing it reliably needs a real per-character OCR-confidence signal this
pipeline doesn't have, not another regex.

archive_books_dictionaries is intentionally excluded from SOURCE_NAMES --
these are the ~22 "word: definition" dictionary/glossary works
import_archive.py already keeps out of the main archive_books prose set;
they were collected anyway (see the source's own script docstring) for
completeness, but they were never meant for training and stay out of this
pipeline's output entirely.

Needs ftfy (`myenv/bin/pip install ftfy`).

Run with the project venv (works from any cwd):
    myenv/bin/python maithili/scripts/postprocess_maithili.py
"""

import argparse
import hashlib
import json
import os
import re
import time

import ftfy

from logging_setup import get_logger

log = get_logger("postprocess_maithili")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "..", "dataset")
IN_DIR = os.path.join(DATASET_DIR, "preprocessed")
OUT_DIR = os.path.join(DATASET_DIR, "cleaned")

# Collected sources first, same rationale as preprocess_maithili.py: on a
# cross-source duplicate (possible now that boilerplate stripping can make
# two previously-distinct docs identical) the collected copy wins.
SOURCE_NAMES = [
    "archive_books", "mppdainik", "maithilijindabaad", "navmithila", "mithimedia",
    "wikipedia", "esamaad", "maithilijindabaad_pre2024_09", "simanchal",
    "videha_sadeha", "videha_issues",
    "indiccorp", "sangraha", "iitb",
]
OCR_SOURCE_NAMES = {"archive_books", "videha_sadeha", "videha_issues"}

MIN_CHARS = 8
MIN_WORDS = 3
DEVANAGARI_MIN_RATIO = 0.5
# Lowered from an earlier 15: short English/foreign fragments like
# "and culture." (12 chars) or "purposes." (9 chars) -- both found
# verbatim in archive_books -- were slipping through under a 15-char
# floor. Kept above ~5 so single tokens/short Devanagari words aren't
# second-guessed on length alone.
SEGMENT_MIN_CHARS = 6
SEGMENT_DEVANAGARI_MIN_RATIO = 0.3
MAX_REPLACEMENT_CHAR_RATIO = 0.01  # above this, encoding damage is unrecoverable

DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")

EMAIL_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._%+\-]*[A-Za-z0-9])?@[A-Za-z0-9](?:[A-Za-z0-9.\-]*[A-Za-z0-9])?\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+91[\-\s]?)?0?[6-9]\d{4}[\-\s]?\d{5}(?!\d)"  # mobile, optional +91/0, optional mid-split
    r"|(?<!\d)0\d{2,4}[\-\s]\d{6,8}(?!\d)"                    # landline, STD code - number
)

# ---- boilerplate rules -----------------------------------------------
# line_rules fire on a stripped line; inline_subs run over the whole text.
PURE_URL_RE = re.compile(r"^https?://\S+$")
GENERIC_LINE_RULES = [("regex", PURE_URL_RE)]

WIKI_TRUNCATE_RE = re.compile(
    r"^(सन्दर्भ|सन्दर्भ सामग्रीसभ|बाह्य कड़ियाँ|बाह्य जडीसभ|यह भी देखें|एहो सभ देखी|इन्हें भी देखें)\s*$",
    re.MULTILINE,
)
CATEGORY_LINE_RE = re.compile(r"^श्रेणी\s*:")

PAGE_NUMBER_RE = re.compile(r"^\d{1,4}$")
CAMSCANNER_LINE = "Scanned by CamScanner"
VIDEHA_WATERMARK_RE = re.compile(r"videha\.co\.in", re.IGNORECASE)
OCR_LINE_RULES = [
    ("regex", PAGE_NUMBER_RE),
    ("exact", {CAMSCANNER_LINE}),
    ("regex", VIDEHA_WATERMARK_RE),
]

DASH_SEPARATOR_RE = re.compile(r"(?:-\s){2,}-?")

SOURCE_RULES = {
    "wikipedia": {"truncate_at": WIKI_TRUNCATE_RE, "line_rules": [("regex", CATEGORY_LINE_RE)]},
    "archive_books": {"line_rules": OCR_LINE_RULES},
    "videha_sadeha": {"line_rules": OCR_LINE_RULES},
    "videha_issues": {"line_rules": OCR_LINE_RULES},
    "mithimedia": {"inline_subs": [(DASH_SEPARATOR_RE, " ")]},
}

# ---- repeated per-document running headers/footers ---------------------
# Digits (and surrounding whitespace) get collapsed to a single "#" before
# counting repeats, so a page-numbered running header like
# "मिथिलाक लोककला : अरिपन/ 3" / ".../4" / ".../ 5" -- identical except for
# the page number and incidental spacing -- normalizes to the same key and
# gets caught as one repeated pattern instead of N distinct one-off lines.
REPEAT_NUMERIC_RE = re.compile(r"\s*[0-9०-९]+\s*")
REPEAT_MIN_LEN = 6
REPEAT_MIN_COUNT = 3


def strip_repeated_lines(text):
    lines = text.split("\n")
    counts = {}
    norms = []
    for raw_line in lines:
        s = raw_line.strip()
        norm = REPEAT_NUMERIC_RE.sub("#", s) if len(s) >= REPEAT_MIN_LEN else None
        norms.append(norm)
        if norm:
            counts[norm] = counts.get(norm, 0) + 1
    kept = []
    dropped = 0
    for raw_line, norm in zip(lines, norms):
        if norm and counts[norm] >= REPEAT_MIN_COUNT:
            dropped += 1
            continue
        kept.append(raw_line)
    return "\n".join(kept), dropped


# ---- table-of-contents blocks (archive.org book/journal sources) -------
# A ToC entry looks like "<num>. <title> <num>" -- numbered, short, page
# number at the end -- but OCR often damages one end or the other (e.g.
# "a नयना-योगिन भित्ति चित्र : 56", where "27." misread as "a"). Matching
# on *either* end and requiring a dense contiguous *run* of such lines
# (not every individual line) tolerates that damage while still only
# firing on genuine ToC listings, not stray numbered sentences in prose.
TOC_LEADING_RE = re.compile(r"^[|!oO०-९0-9\s]{0,4}[0-9०-९]{1,3}[.)]")
TOC_TRAILING_NUM_RE = re.compile(r"\s[0-9०-९]{1,4}[\s.:।]{0,3}$")
TOC_MAX_LINE_LEN = 80
TOC_MIN_RUN = 6
TOC_MATCH_RATIO = 0.6
TOC_MAX_GAP = 2


def _looks_like_toc_entry(s):
    if not s or len(s) > TOC_MAX_LINE_LEN:
        return False
    return bool(TOC_LEADING_RE.match(s) or TOC_TRAILING_NUM_RE.search(s))


def strip_toc_blocks(text):
    lines = text.split("\n")
    flags = [_looks_like_toc_entry(ln.strip()) for ln in lines]
    n = len(lines)
    keep = [True] * n
    dropped = 0

    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        last_match = i
        gap = 0
        while j < n:
            if flags[j]:
                last_match = j
                gap = 0
            else:
                gap += 1
                if gap > TOC_MAX_GAP:
                    break
            j += 1
        end = last_match + 1
        run_len = end - i
        matched = sum(1 for k in range(i, end) if flags[k])
        if run_len >= TOC_MIN_RUN and matched / run_len >= TOC_MATCH_RATIO:
            for k in range(i, end):
                keep[k] = False
            dropped += run_len
            i = end
        else:
            i += 1

    kept_lines = [ln for k, ln in enumerate(lines) if keep[k]]
    return "\n".join(kept_lines), dropped


def repair_encoding(text):
    """ftfy-repair mojibake/HTML-entities/etc. Returns (text, unrecoverable)."""
    fixed = ftfy.fix_text(text)
    if not fixed:
        return None, True
    fffd = fixed.count("�")
    if fffd / max(len(fixed), 1) > MAX_REPLACEMENT_CHAR_RATIO:
        return None, True
    if fffd:
        fixed = fixed.replace("�", "")
    return fixed, False


def redact_pii(text):
    text, n_email = EMAIL_RE.subn("[EMAIL]", text)
    text, n_phone = PHONE_RE.subn("[PHONE]", text)
    return text, n_email, n_phone


def strip_boilerplate(text, source_name):
    text, _ = strip_repeated_lines(text)

    rules = SOURCE_RULES.get(source_name, {})

    truncate = rules.get("truncate_at")
    if truncate:
        m = truncate.search(text)
        if m:
            text = text[: m.start()]

    for sub_re, repl in rules.get("inline_subs", []):
        text = sub_re.sub(repl, text)

    line_rules = GENERIC_LINE_RULES + rules.get("line_rules", [])
    kept = []
    dropped = 0
    for raw_line in text.split("\n"):
        s = raw_line.strip()
        hit = False
        if s:
            for kind, spec in line_rules:
                if kind == "exact" and s in spec:
                    hit = True
                    break
                if kind == "regex" and spec.search(s):
                    hit = True
                    break
        if hit:
            dropped += 1
            continue
        kept.append(raw_line)
    return "\n".join(kept), dropped


def filter_wrong_script_segments(text):
    kept = []
    dropped = 0
    for raw_line in text.split("\n"):
        s = raw_line.strip()
        if len(s) >= SEGMENT_MIN_CHARS:
            ratio = len(DEVANAGARI_RE.findall(s)) / len(s)
            if ratio < SEGMENT_DEVANAGARI_MIN_RATIO:
                dropped += 1
                continue
        kept.append(raw_line)
    return "\n".join(kept), dropped


def normalize_whitespace(text):
    text = MULTI_SPACE_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return MULTI_BLANK_RE.sub("\n\n", text).strip()


def passes_floor(text):
    if len(text) < MIN_CHARS:
        return False, 0
    words = text.split()
    if len(words) < MIN_WORDS:
        return False, 0
    ratio = len(DEVANAGARI_RE.findall(text)) / max(len(text), 1)
    if ratio < DEVANAGARI_MIN_RATIO:
        return False, 0
    return True, len(words)


def process_source(name, in_path, out_dir, seen_hashes, limit=None):
    out_path = os.path.join(out_dir, f"{name}.jsonl")
    docs_in = docs_kept = 0
    dropped_encoding = dropped_too_short = dropped_dup = 0
    redacted_emails = redacted_phones = 0
    words_kept = 0
    start = time.time()

    with open(in_path, encoding="utf-8") as in_f, open(out_path, "w", encoding="utf-8") as out_f:
        for line in in_f:
            line = line.strip()
            if not line:
                continue
            docs_in += 1
            rec = json.loads(line)
            text = rec["text"]

            text, unrecoverable = repair_encoding(text)
            if unrecoverable:
                dropped_encoding += 1
                continue

            text, n_email, n_phone = redact_pii(text)
            redacted_emails += n_email
            redacted_phones += n_phone

            text, _ = strip_boilerplate(text, name)
            if name in OCR_SOURCE_NAMES:
                text, _ = strip_toc_blocks(text)
            text, _ = filter_wrong_script_segments(text)
            text = normalize_whitespace(text)

            ok, words = passes_floor(text)
            if not ok:
                dropped_too_short += 1
                continue

            digest = hashlib.sha256(text.encode("utf-8")).digest()
            if digest in seen_hashes:
                dropped_dup += 1
                continue
            seen_hashes.add(digest)

            out_rec = {
                "id": docs_kept,
                "source": rec["source"],
                "source_type": rec["source_type"],
                "url": rec.get("url"),
                "words": words,
                "text": text,
            }
            out_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            docs_kept += 1
            words_kept += words

            if docs_in % 50000 == 0:
                log.info(f"[{name}] {docs_in:,} read | {docs_kept:,} kept | {words_kept:,} words so far")
            if limit is not None and docs_in >= limit:
                break

    elapsed = round(time.time() - start, 1)
    log.info(
        f"[{name}] DONE: {docs_in:,} read -> {docs_kept:,} kept "
        f"({dropped_encoding:,} unrecoverable encoding, {dropped_too_short:,} "
        f"too short after stripping, {dropped_dup:,} exact dupes; "
        f"{redacted_emails:,} emails / {redacted_phones:,} phones redacted), "
        f"{words_kept:,} words, {elapsed}s"
    )
    return {
        "source": name,
        "docs_in": docs_in,
        "docs_kept": docs_kept,
        "dropped_unrecoverable_encoding": dropped_encoding,
        "dropped_too_short_after_stripping": dropped_too_short,
        "dropped_exact_dup": dropped_dup,
        "redacted_emails": redacted_emails,
        "redacted_phones": redacted_phones,
        "words_kept": words_kept,
        "elapsed_seconds": elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="cap docs read per source (smoke testing only)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    seen_hashes = set()
    per_source = []

    for name in SOURCE_NAMES:
        in_path = os.path.join(IN_DIR, f"{name}.jsonl")
        log.info(f"[{name}] starting <- {in_path}")
        per_source.append(process_source(name, in_path, OUT_DIR, seen_hashes, args.limit))

    total_words = sum(s["words_kept"] for s in per_source)
    total_docs_kept = sum(s["docs_kept"] for s in per_source)
    total_docs_in = sum(s["docs_in"] for s in per_source)

    stats = {
        "language": "maithili",
        "stage": "postprocess (PII redaction, encoding repair, wrong-script segment filtering, boilerplate stripping, re-dedup)",
        "sources": per_source,
        "total_docs_in": total_docs_in,
        "total_docs_kept": total_docs_kept,
        "total_words": total_words,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info("=== MAITHILI POSTPROCESSING DONE ===")
    for s in per_source:
        log.info(f"  {s['source']:<28} {s['docs_kept']:>9,} docs  {s['words_kept']:>12,} words")
    log.info(f"  {'TOTAL':<28} {total_docs_kept:>9,} docs  {total_words:>12,} words")
    log.info(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
